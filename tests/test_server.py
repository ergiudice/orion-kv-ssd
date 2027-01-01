"""OpenAI-compatible server: wire format, streaming, tools, reuse between requests."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.adapter import Session
from ssd_kv.conversation import Conversation
from ssd_kv.server import ENDED, Engine, Stream, make_handler, mark_loops, normalize, parse_tools
from test_adapter import small

CHARS = "".join(chr(c) for c in range(32, 127))[:126] + "\n"   # 127 printable ids, 127 = eos


class Detok:
    def __init__(self, tok):
        self.tok = tok
        self.reset()

    def reset(self):
        self.tokens, self.offset = [], 0

    def add_token(self, t):
        self.tokens.append(t)

    def finalize(self):
        pass

    @property
    def text(self):
        return self.tok.decode(self.tokens)

    @property
    def last_segment(self):
        text = self.text
        out, self.offset = text[self.offset:], len(text)
        return out


class CharTokenizer:
    """One id per character; markers are several tokens long on purpose."""
    eos_token_ids = {127}
    has_tool_calling = True
    tool_call_start, tool_call_end = "<t>", "</t>"
    think_start, think_end = "<r>", "</r>"

    def encode(self, text, add_special_tokens=False):
        return [CHARS.index(c) if c in CHARS else 0 for c in text]

    def decode(self, ids):
        return "".join(CHARS[i] if i < len(CHARS) else "" for i in ids)

    @property
    def detokenizer(self):
        return Detok(self)

    @staticmethod
    def tool_parser(text, tools):
        return json.loads(text)

    def apply_chat_template(self, messages, tools=None, tokenize=False,
                            add_generation_prompt=True, **kwargs):
        out = "".join(f"{m['role'][0]}:{m['content']}\n" for m in messages)
        if tools:
            out = f"tools:{len(tools)}\n" + out
        # Like thinking templates: the opening of an answer differs from how
        # the same answer is rendered once it is history.
        return out + ("A>" if add_generation_prompt else "")


def test_stream_splits_content_reasoning_and_tools():
    tok = CharTokenizer()
    s = Stream(tok)
    text = 'ok <r>think</r>done<t>{"name": "f", "arguments": {"x": 1}}</t>end'
    events = []
    for t in tok.encode(text):
        events += s.add(t)
    events += s.close()
    kinds = {}
    for kind, value in events:
        kinds[kind] = kinds.get(kind, "") + value
    assert kinds == {"content": "ok doneend", "reasoning": "think",
                     "tool": '{"name": "f", "arguments": {"x": 1}}'}
    call = parse_tools(tok, [kinds["tool"]], None)[0]
    assert call["type"] == "function" and call["function"]["name"] == "f"
    assert json.loads(call["function"]["arguments"]) == {"x": 1}
    # A prompt that opened a reasoning block starts there; a truncated
    # tool call is handed to the parser, which drops it.
    s = Stream(tok, reasoning=True)
    events = sum((s.add(t) for t in tok.encode("plan</r>go<t>{\"na")), []) + s.close()
    joined = {}
    for kind, value in events:
        joined[kind] = joined.get(kind, "") + value
    assert joined == {"reasoning": "plan", "content": "go", "tool": '{"na'}
    assert parse_tools(tok, [joined["tool"]], None) == []


def test_normalize_parses_tool_arguments_and_text_parts():
    out = normalize([dict(role="user", content=[dict(type="text", text="a"), dict(type="text", text="b")]),
                     dict(role="assistant", content=None, tool_calls=[dict(
                         id="1", type="function", function=dict(name="f", arguments='{"x": 2}'))])])
    assert out[0]["content"] == "ab" and out[1]["content"] == ""
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"x": 2}


@pytest.fixture
def server(tmp_path):
    model = small()
    build = lambda: Session(model, context_limit=512, page_tokens=32, ram_bytes="auto",
                            disk_bytes="auto", workspace_bytes="auto", lookahead=True,
                            reuse_bytes="auto", directory=tmp_path)
    engine = Engine(build, CharTokenizer(), 512, "orion-test")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, api_key="k"))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", engine
    httpd.shutdown()
    httpd.server_close()
    engine.close()


def call(url, path, body=None, key="k"):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return r.read().decode()


def test_models_auth_and_errors(server):
    url, engine = server
    assert json.loads(call(url, "/v1/models"))["data"][0]["id"] == "orion-test"
    with pytest.raises(urllib.error.HTTPError) as e:
        call(url, "/v1/models", key="wrong")
    assert e.value.code == 401
    with pytest.raises(urllib.error.HTTPError) as e:
        call(url, "/v1/chat/completions", dict(messages=[dict(role="user", content="x" * 600)]))
    assert e.value.code == 400 and "context_length_exceeded" in e.value.read().decode()
    # The engine still answers after a rejected request.
    body = json.loads(call(url, "/v1/chat/completions",
                           dict(messages=[dict(role="user", content="hi")], max_tokens=4)))
    assert body["choices"][0]["finish_reason"] in ("length", "stop")


def test_stream_matches_plain_answer_and_history_is_reused(server):
    url, engine = server
    msgs = [dict(role="system", content="be brief"), dict(role="user", content="hello there")]
    plain = json.loads(call(url, "/v1/chat/completions", dict(messages=msgs, max_tokens=12)))
    text = plain["choices"][0]["message"]["content"] or ""
    assert plain["usage"]["completion_tokens"] <= 12
    raw = call(url, "/v1/chat/completions", dict(messages=msgs, max_tokens=12, stream=True,
                                                  stream_options=dict(include_usage=True)))
    events = [json.loads(line[6:]) for line in raw.split("\n\n")
              if line.startswith("data: ") and line != "data: [DONE]"]
    assert raw.rstrip().endswith("data: [DONE]")
    streamed = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e["choices"])
    assert streamed == text                      # greedy: same tokens, same text
    assert events[-1]["usage"]["prompt_tokens"] == plain["usage"]["prompt_tokens"]
    # Second turn: the client resends everything; the earlier prompt is reused.
    msgs += [dict(role="assistant", content=text), dict(role="user", content="and now?")]
    second = json.loads(call(url, "/v1/chat/completions", dict(messages=msgs, max_tokens=6)))
    # Everything up to the opening of the first answer ("A>") is reused.
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] == plain["usage"]["prompt_tokens"] - 2
    names = [m["id"] for m in json.loads(call(url, "/v1/models"))["data"]]
    assert names == ["orion-test"]  # no thinking: no -nothink alias


def test_unrelated_requests_keep_separate_conversations(server):
    url, engine = server
    agent = [dict(role="system", content="agent " * 20), dict(role="user", content="task")]
    title = [dict(role="user", content="title please")]
    first = json.loads(call(url, "/v1/chat/completions", dict(messages=agent, max_tokens=4)))
    json.loads(call(url, "/v1/chat/completions", dict(messages=title, max_tokens=4)))
    agent += [dict(role="assistant", content=first["choices"][0]["message"]["content"] or ""),
              dict(role="user", content="more")]
    again = json.loads(call(url, "/v1/chat/completions", dict(messages=agent, max_tokens=4)))
    # The title request went to a second conversation: the agent's stays.
    assert len(engine.slots) == 2
    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == first["usage"]["prompt_tokens"] - 2


def test_sampling_with_seed_is_repeatable(server):
    url, _ = server
    body = dict(messages=[dict(role="user", content="sample")], max_tokens=10,
                temperature=0.9, top_p=0.95, seed=3)
    a = json.loads(call(url, "/v1/chat/completions", body))["choices"][0]["message"]["content"]
    b = json.loads(call(url, "/v1/chat/completions", body))["choices"][0]["message"]["content"]
    assert a == b


def test_system_prompt_restored_from_disk_gives_the_same_answer(tmp_path):
    """An agent's system prompt is saved once; a restarted server restores it
    and answers bit for bit as when it was computed."""
    model = small()
    weights = tmp_path / "model.bin"
    weights.write_bytes(b"x")
    prefixes = dict(directory=tmp_path / "prefixes", model=weights, minimum=40)

    def engine():
        build = lambda: Session(model, context_limit=512, page_tokens=32, ram_bytes="auto",
                                disk_bytes="auto", workspace_bytes="auto", lookahead=True,
                                reuse_bytes="auto", directory=tmp_path)
        return Engine(build, CharTokenizer(), 512, "orion-test", prefixes=prefixes)

    system = dict(role="system", content="you are an agent with tools " * 3)
    body = lambda user: dict(messages=[system, dict(role="user", content=user)])
    runs = []
    for _ in range(2):  # the second engine is a restarted server
        e = engine()
        try:
            ids, _, mark, cut = e.render(body("list the files"))
            assert cut == len(CharTokenizer().encode("s:" + system["content"] + "\nu:"))
            out = list(e.generate(ids, 12, body("list the files"), mark, cut))
            runs.append((out, e.prefix_status, e.cached))
            # Another task of the same agent reuses the system prompt in memory.
            ids2, _, mark2, cut2 = e.render(body("read a file"))
            list(e.generate(ids2, 4, body("read a file"), mark2, cut2))
            assert e.prefix_status is None and e.cached == cut2 and len(e.slots) == 1
            # A request without a system prompt does not touch it.
            ids3, _, mark3, cut3 = e.render(dict(messages=[dict(role="user", content="title")]))
            assert cut3 is None
            list(e.generate(ids3, 2, {}, mark3, cut3))
            assert len(e.slots) == 2
        finally:
            e.close()
    (first, s1, c1), (second, s2, c2) = runs
    assert (s1, s2) == ("created", "hit")
    assert c1 == 0 and c2 == cut
    assert first == second
    assert len(list((tmp_path / "prefixes").glob("*.kv"))) == 1


def test_another_folder_reads_only_what_differs(tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "grid", 32)
    model = small()
    weights = tmp_path / "model.bin"
    weights.write_bytes(b"x")
    def build():
        s = Session(model, context_limit=512, page_tokens=32, ram_bytes="auto",
                    disk_bytes="auto", workspace_bytes="auto", directory=tmp_path)
        s.tile = 32
        return s
    def engine(directory):
        return Engine(build, CharTokenizer(), 512, "orion-test", prefixes=dict(
            directory=tmp_path / directory, model=weights, minimum=40))
    def ask(directory, day, folder):
        system = ("you are an agent with tools, in the working directory: " +
                  f"be brief\n\nToday's date: {day}\n<env>\n  Working directory: {folder}\n</env>")
        body = dict(messages=[dict(role="system", content=system), dict(role="user", content="hi")])
        e = engine(directory)
        try:
            ids, _, mark, cut = e.render(body)
            out = list(e.generate(ids, 12, body, mark, cut))
            return out, e.prefix_status, e.cached
        finally:
            e.close()
    alone = ask("a", "Fri", "/other")
    assert alone[1:] == ("created", 0)
    ask("b", "Thu", "/one")
    warm = ask("b", "Fri", "/other")
    shared = len("s:you are an agent with tools, in the working directory: be brief")
    assert warm[0] == alone[0] and warm[1] == "shared"
    assert warm[2] == shared // 32 * 32


def test_full_context_is_a_plain_error_even_when_streaming(server):
    """Agents compact their history on this code: it must arrive as HTTP 400,
    not inside a stream that already answered 200."""
    url, engine = server
    msgs = [dict(role="user", content="x" * 600)]
    for stream in (False, True):
        with pytest.raises(urllib.error.HTTPError) as e:
            call(url, "/v1/chat/completions", dict(messages=msgs, stream=stream))
        error = json.loads(e.value.read())["error"]
        assert e.value.code == 400 and error["code"] == "context_length_exceeded"
        assert "maximum context length is 512 tokens" in error["message"]


def test_failure_while_streaming_is_an_event_and_the_server_recovers(server, monkeypatch):
    url, engine = server
    body = dict(messages=[dict(role="user", content="hi")], max_tokens=8, stream=True)
    good = call(url, "/v1/chat/completions", body)
    step, count = Session.step, []

    def broken(self, ids, **kw):
        if kw.get("decode") or kw.get("pipelined"):
            count.append(ids)
            if len(count) == 2:
                raise RuntimeError("private detail")
        return step(self, ids, **kw)
    monkeypatch.setattr(Session, "step", broken)
    raw = call(url, "/v1/chat/completions", body)
    assert "HTTP/1" not in raw and "private detail" not in raw
    last = [json.loads(e[6:]) for e in raw.strip().split("\n\n") if e != "data: [DONE]"][-1]
    assert last["error"]["code"] == "server_error"
    assert len(count) == 2
    monkeypatch.setattr(Session, "step", step)
    text = lambda raw: "".join(json.loads(e[6:])["choices"][0]["delta"].get("content", "")
                               for e in raw.strip().split("\n\n") if e != "data: [DONE]")
    assert text(call(url, "/v1/chat/completions", body)) == text(good)


def test_a_client_without_a_limit_gets_room_for_a_whole_file(server, monkeypatch):
    from ssd_kv import server as module
    url, engine = server
    seen, generate = [], engine.generate
    def watch(ids, limit, body, *rest, **more):
        seen.append((limit, body.get("thinking_token_budget")))
        return generate(ids, min(limit, 3), body, *rest, **more)
    monkeypatch.setattr(engine, "generate", watch)
    hi = dict(messages=[dict(role="user", content="hi")])
    for brake, extra in ((True, {}), (False, {}), (True, dict(max_tokens=700)), (True, dict(thinking_token_budget=9)),
                         (True, dict(reasoning_effort="high"))):
        monkeypatch.setattr(engine, "brake", brake)
        call(url, "/v1/chat/completions", dict(hi, **extra))
    assert seen == [(module.ANSWER, 2048), (module.ANSWER, None), (700, None), (module.ANSWER, 9), (module.ANSWER, 4096)]
    # A file of 30 KB and its reasoning fit.
    assert module.ANSWER - max(module.REASONING.values()) >= 10000


def test_long_prompt_pings_and_a_closed_client_frees_the_server(server, monkeypatch):
    import socket
    import time
    from ssd_kv import server as module
    url, engine = server
    monkeypatch.setattr(module, "PING", .05)
    prompt = Conversation.prompt
    monkeypatch.setattr(Conversation, "prompt",
                        lambda self, ids, mark=None: (time.sleep(.4), prompt(self, ids, mark))[1])
    body = dict(messages=[dict(role="user", content="hello")], max_tokens=300, stream=True)
    assert call(url, "/v1/chat/completions", dict(body, max_tokens=2)).count(": orion\n\n") >= 2
    data = json.dumps(body).encode()
    host, port = url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port))) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n"
                  b"Content-Length: %d\r\n\r\n" % len(data) + data)
        s.recv(64)
    steps = []
    step = Session.step
    monkeypatch.setattr(Session, "step", lambda self, ids, **kw: (steps.append(ids), step(self, ids, **kw))[1])
    again = json.loads(call(url, "/v1/chat/completions", dict(
        messages=[dict(role="user", content="hello")], max_tokens=2)))
    assert again["usage"]["completion_tokens"] <= 2
    assert len(steps) < 20    # the abandoned 300-token answer was not generated


@pytest.mark.parametrize("then", ["another", "the same", "nobody", "short"])
def test_stopping_a_chat_stops_a_long_prompt_unless_it_is_asked_again(server, monkeypatch, then):
    import socket
    from ssd_kv import server as module
    url, engine = server
    monkeypatch.setattr(module, "PING", .02)
    monkeypatch.setattr(module, "GRACE", .3)
    monkeypatch.setattr(module, "LONG", 400 if then == "short" else 4)
    prompt, layers = Conversation.prompt, []

    def slow(self, ids, mark=None):
        if len(ids) > 30:       # a long text, which calls back after each layer as Qwen4 does
            layers.append(0)
            for _ in range(60):
                time.sleep(.02)
                layers[-1] += 1
                if getattr(self.session, "progress", None):
                    self.session.progress(layers[-1], self.session)
        return prompt(self, ids, mark)

    monkeypatch.setattr(Conversation, "prompt", slow)
    long = dict(messages=[dict(role="user", content="a long text " * 5)], max_tokens=2)
    data = json.dumps(dict(long, stream=True)).encode()
    host, port = url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port))) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n"
                  b"Content-Length: %d\r\n\r\n" % len(data) + data)
        while not layers:
            s.recv(64)
    if then == "nobody":
        time.sleep(1.5)
        assert 10 < layers[0] < 60
    asked = long if then == "the same" else dict(messages=[dict(role="user", content="hi")], max_tokens=2)
    again = json.loads(call(url, "/v1/chat/completions", asked))
    assert again["usage"]["completion_tokens"] <= 2 and again["choices"][0]["finish_reason"] in ("stop", "length")
    assert not engine.waiting
    if then == "another":
        assert len(layers) == 1 and layers[0] < 30      # it gave way at once
    elif then != "nobody":
        assert layers[0] == 60                          # read to the end, for the request after


def test_automatic_context_matches_fixed_and_follows_the_disk(tmp_path):
    model = small()
    window = model.args.max_position_embeddings

    def run(limit, context):
        build = lambda: Session(model, context_limit=limit, page_tokens=32, ram_bytes="auto",
                                disk_bytes="auto", workspace_bytes="auto", lookahead=True,
                                reuse_bytes="auto", directory=tmp_path)
        e = Engine(build, CharTokenizer(), context, "orion-test")
        try:
            ids = CharTokenizer().encode("u:a long story " * 12 + "\nA>")
            return e.context, list(e.generate(ids, 20, {}))
        finally:
            e.close()
    auto, fixed = run(None, window), run(300, 300)
    assert auto[0] == window and fixed[0] == 300 and auto[1] == fixed[1]

    def tight():
        s = Session(model, page_tokens=32, ram_bytes="auto", disk_bytes="auto", directory=tmp_path)
        s.cache.store.limit = 2 * s.cache.store.layers * s.cache.store.record_bytes
        return s
    e = Engine(tight, CharTokenizer(), window, "orion-test")
    try:
        assert e.context == min(window, (e.session.cache.slots + 2) * 32)
    finally:
        e.close()


def test_unrelated_request_replaces_a_conversation_that_starts_from_a_saved_prompt(tmp_path):
    """Two agents fill both conversations; a title request must still work."""
    model = small()
    weights = tmp_path / "model.bin"
    weights.write_bytes(b"x")
    build = lambda: Session(model, context_limit=512, page_tokens=32, ram_bytes="auto",
                            disk_bytes="auto", workspace_bytes="auto", lookahead=True,
                            reuse_bytes="auto", directory=tmp_path)
    e = Engine(build, CharTokenizer(), 512, "orion-test",
               prefixes=dict(directory=tmp_path / "prefixes", model=weights, minimum=40))

    def ask(*messages):
        body = dict(messages=[dict(role=r, content=c) for r, c in messages])
        ids, _, mark, cut = e.render(body)
        out = list(e.generate(ids, 6, body, mark, cut))
        return out, len(ids), cut
    try:
        one = ("system", "first agent with its tools " * 3)
        _, _, cut = ask(one, ("user", "go"))
        ask(("system", "second agent, other tools " * 3), ("user", "go"))
        title, _, none = ask(("user", "title"))
        assert none is None and len(e.slots) == 2
        assert ask(("user", "title"))[0] == title
        # The first agent comes back, for example after compacting its history.
        _, _, again = ask(one, ("user", "summary of the work so far"))
        assert again == cut and (e.cached >= cut or e.prefix_status == "hit")
    finally:
        e.close()


def test_small_side_request_lets_the_agent_finish_its_turn():
    from ssd_kv.server import Turns
    turns, order = Turns(), []
    turns.IDLE, turns.TOOL = 0.2, 5.0
    agent, title = dict(tools=[1], messages=["a"]), dict(messages=["name this"])
    summary = dict(messages=["h" * 9000])
    assert turns.enter(agent)
    threads = []

    def ask(name, body):
        def run():
            if turns.enter(body):
                order.append(name)
                turns.leave(body)
        threads.append(threading.Thread(target=run, daemon=True))
        threads[-1].start()
        time.sleep(0.05)
    ask("title", title)
    turns.leave(agent, "tool_calls")          # the agent runs its tool and comes back
    time.sleep(0.4)
    assert order == []
    ask("summary", summary)                   # long: the agent is waiting for it
    threads[-1].join(2)
    assert order == ["summary"]
    assert turns.enter(agent)
    turns.leave(agent, "stop")
    threads[0].join(3)
    assert order == ["summary", "title"] and not turns.queue and not turns.held
    began = time.monotonic()                  # no agent around: no waiting
    turns.quiet = 0
    assert turns.enter(title) and time.monotonic() - began < 0.1
    turns.leave(title)


def test_side_request_does_not_wait_forever_nor_for_a_client_that_left():
    from ssd_kv.server import Turns
    turns = Turns()
    agent, title = dict(tools=[1], messages=[]), dict(messages=["x"])
    turns.quiet = time.monotonic() + 60
    assert not turns.enter(title, gone=lambda: True)
    turns.LONGEST = 0.3
    assert turns.enter(title)
    turns.leave(title)
    assert turns.enter(agent)
    turns.leave(agent, None)                  # failed or closed: counted out all the same
    assert turns.agents == 0 and not turns.busy


def test_waiting_client_that_leaves_frees_its_place(server):
    url, engine = server
    title = dict(messages=[dict(role="user", content="t")], max_tokens=2)
    tools = dict(tools=[dict(type="function", function=dict(name="f"))])
    try:
        call(url, "/v1/chat/completions", title | tools)      # refused or not, it was an agent
    except urllib.error.HTTPError:
        pass
    with pytest.raises(OSError):
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(title).encode(),
                                     headers={"Authorization": "Bearer k"})
        urllib.request.urlopen(req, timeout=0.3)
    assert json.loads(call(url, "/v1/chat/completions", title))["usage"]["completion_tokens"] <= 2


@pytest.mark.parametrize("make", ["small", "hybrid"])
def test_finished_turn_is_read_while_the_user_reads(tmp_path, monkeypatch, make):
    """The next request finds it read, with the bits of one that did not wait."""
    from test_conversation import hybrid
    model = small() if make == "small" else hybrid()
    mx.eval(model.parameters())
    monkeypatch.setattr(Engine, "SOON", 0.01)
    chat = [dict(role="user", content="list the files in here " * 4)]
    runs = []
    for wait in (True, False):
        e = Engine(lambda: Session(model, context_limit=512, page_tokens=32, ram_bytes="auto",
                                   disk_bytes="auto", workspace_bytes="auto", directory=tmp_path),
                   CharTokenizer(), 512, "orion-test")
        try:
            body = dict(messages=chat)
            ids, _, mark, cut = e.render(body)
            first = list(e.generate(ids, 20, body, mark, cut))
            text = "a finished answer"      # as a client may show it
            if wait:
                e.prepare(body, text)
                e.timers["read"].join()
                e.worker.submit(lambda: None).result()
            body = dict(messages=chat + [dict(role="assistant", content=text),
                                         dict(role="user", content="and now?")])
            ids2, _, mark, cut = e.render(body)
            answer = list(e.generate(ids2, 20, body, mark, cut))
            logits = np.asarray(e.worker.submit(lambda: np.asarray(e.conv.logits if e.conv.logits is not None
                                                                   else e.conv.points[-1].logits)).result())
            runs.append((first, answer, logits.tobytes()))
            past = len(CharTokenizer().encode("".join(f"{m['role'][0]}:{m['content']}\n"
                                                      for m in body["messages"][:-1]) + "u:"))
            assert e.cached == (past if wait else len(ids) - 2)
        finally:
            e.close()
    assert runs[0] == runs[1]


def test_side_requests_of_an_agent_are_recognised(tmp_path):
    e = Engine.__new__(Engine)
    e.agent_at = -Engine.AGENT
    chat = dict(messages=[dict(role="user", content="hi")])
    assert not e.aside(chat)
    assert not e.aside(dict(chat, tools=[{}]))
    assert e.aside(chat)


def test_memory_links_two_chats_and_never_breaks_a_request(tmp_path):
    from ssd_kv.memory import Memory
    asked = []
    def judge(question, texts, changed=False):
        asked.append(question)
        if "boom" in question:
            raise RuntimeError
        return [] if changed else [0]
    model = small()
    e = Engine(lambda: Session(model, context_limit=512, page_tokens=32, ram_bytes="auto",
                               disk_bytes="auto", workspace_bytes="auto", directory=tmp_path),
               CharTokenizer(), 512, "orion-test", memory=Memory(tmp_path / "m", judge=judge))
    try:
        first = dict(messages=[dict(role="user", content=[dict(type="text", text="server port is 8443")])])
        assert e.recollect(first)["messages"][0]["content"] == "server port is 8443"
        e.remember(first, "noted")
        got = e.recollect(dict(messages=[dict(role="user", content="which server port?")]))
        assert e.recalled == 1 and "8443" in got["messages"][0]["content"]
        broken = dict(messages=[dict(role="user", content="boom server port?")])
        assert e.recollect(broken) == broken and e.recalled == 0
    finally:
        e.close()


def test_an_agent_that_repeats_itself_is_told_and_reasons(server):
    _, engine = server
    def step(i, command, result):
        return [dict(role="assistant", content="", tool_calls=[dict(id=f"c{i}", type="function", function=dict(
                    name="shell", arguments=json.dumps(dict(command=command))))]),
                dict(role="tool", tool_call_id=f"c{i}", content=result)]
    ask = [dict(role="user", content="fix it")]
    loop = ask + [m for i in range(3) for m in step(i, f"run /tmp/dbg{i}.py", f"1 failed in {i}.5s")]
    request = lambda messages: engine._request(dict(model=engine.name + "-nothink", messages=messages))
    two, _, off = request(loop[:-2])
    assert two == normalize(loop[:-2]) and off == dict(enable_thinking=False)
    three, _, on = request(loop)
    assert three[:-1] == normalize(loop[:-1]) and "3 times in a row" in three[-1]["content"] and on == {}
    # Once out of it the history reads the same, and reasoning is off again.
    after, _, off = request(loop + step(3, "cat a.py", "x = 1"))
    assert after[:len(three)] == three and off == dict(enable_thinking=False)
    # A script that grows by a line each time, with its output.
    lines = lambda n, text: "\n".join(f"{text} {c}" for c in "abcdefghijklmnopqrstuvw"[:n])
    grows = ask + [m for i in range(3) for m in step(i, lines(20 + i, "print"), lines(20 + i, "value"))]
    assert request(grows)[2] == {}
    # A check that fails the same way after every change, and one that passes.
    path = lambda i: f"at /tmp/pytest-{i}/x <Conversation object at 0x{i}f>"
    tries = lambda result: ask + [m for i in range(3) for m in step(f"e{i}", f"edit {'abc'[i] * 9}", "done") + step(
        f"t{i}", "pytest", f"{result} in 2.{i}s {path(i)}")]
    told, _, on = request(tries("3 failed"))
    assert "failed 3 times" in told[-1]["content"] and on == {} and told[:-1] == normalize(tries("3 failed"))[:-1]
    assert request(tries("0 failed, 9 passed"))[0] == normalize(tries("0 failed, 9 passed"))
    # The same three pieces read in turn, and a client that counts by itself.
    turns = ask + [m for i in range(3) for f in "abc" for m in step(f"{f}{i}", f"cat {f * 9}", f"text of {f * 5}")]
    assert "3 times now" in request(turns)[0][-1]["content"] and request(turns[:-6])[0] == normalize(turns[:-6])
    counted = ask + [m for i in range(3) for m in step(i, "cat a", f"[hermes note: identical]\n\n[Tool loop steer: count={i}]")]
    assert "3 times in a row" in request(counted)[0][-1]["content"]
    # Reading again after each change is no loop.
    again = ask + [m for i in range(4) for m in step(f"e{i}", f"edit {'abcd'[i] * 9}", "done") + step(f"r{i}", "cat a", "text")]
    assert request(again)[0] == normalize(again)
    # The very same change of a file, asked again: from the second time.
    def change(i, new="def step(self): ..."):
        return [dict(role="assistant", content="", tool_calls=[dict(id=f"p{i}", type="function", function=dict(
                    name="patch", arguments=json.dumps(dict(path="a.py", new_string=new))))]),
                dict(role="tool", tool_call_id=f"p{i}", content=f"@@ -{i}16,6 @@ ok")]
    twice = ask + change(0) + step("t0", "pytest", "1 failed") + change(1)
    three, _, on = request(twice)
    assert three[:-1] == normalize(twice[:-1]) and "requested 2 times" in three[-1]["content"] and on == {}
    for other in (ask + change(0) + change(1, "x = 1"), ask + change(0) + ask + change(1)):
        assert request(other)[0] == normalize(other)
    # A whole reasoning copied out again: from then on it acts, until the user speaks.
    think = lambda text, i, call: [dict(m, reasoning_content=text) if m["role"] == "assistant" else m
                                   for m in step(i, call, f"text {call}")]
    long = " ".join(f"word{k}" for k in range(80))
    once = ask + think(long, 0, "cat a") + think(long.replace("word", "other"), 1, "cat b")
    same = lambda messages: engine._request(dict(model=engine.name, messages=messages))
    assert same(once) == (normalize(once), None, {})
    copied = once + think(long.replace("word", "other") + " more", 2, "cat c")
    assert same(copied) == (normalize(copied), None, dict(enable_thinking=False))
    assert same(copied + step(3, "cat d", "text d"))[2] == dict(enable_thinking=False)
    assert same(copied + ask)[2] == {} == same(ask + think("yes", 0, "a") + think("yes", 1, "b"))[2]
    # Another outcome, the next part of a file, or a new request is no loop.
    for other in (ask + [m for i in range(4) for m in step(i, "pytest", f"{i} failed")],
                  ask + [m for i in range(4) for m in step(i, f"sed -n {i}00p a.csv", " ".join(
                      f"row {i}{k}" for k in range(50)))],
                  [m for i in range(4) for m in ask + step(i, "pytest", "ok")]):
        assert request(other)[0] == normalize(other)


def circle(rounds, result="nothing"):
    """What Qwen4 did on 29 December 2026: one search three times, a file, and again."""
    out = [dict(role="user", content="q")]
    for i in range(rounds):
        for k, name in enumerate(("search", "search", "search", "read")):
            # Hermes times every script and counts them: the only things that change.
            text = json.dumps(dict(output=result, duration_seconds=99.1 + i + k, kernel=dict(execution_count=4*i + k)))
            out += [dict(role="assistant", content="", tool_calls=[dict(id=f"{i}{k}", type="function", function=dict(
                        name=name, arguments="{}"))]), dict(role="tool", tool_call_id=f"{i}{k}", content=text)]
    return out


def test_a_circle_that_notes_do_not_break_ends_the_turn():
    long = circle(5)
    last = lambda n: mark_loops(normalize(long[:n]))
    ends = next(n for n in range(1, len(long) + 1) if last(n)[1] == "stop")
    # Told three times before, each time with a step of reasoning.
    told = [n for n in range(1, ends) if last(n)[1] == "think" and long[n-1]["role"] == "tool"]
    assert len(told) >= 3 and "turn ends here" in last(ends)[0][-1]["content"]
    # The history reads the same later, and a word from the user starts afresh.
    after = long[:ends] + [dict(role="assistant", content="found nothing"), dict(role="user", content="go on")]
    assert mark_loops(normalize(after))[0][:ends] == last(ends)[0] and mark_loops(normalize(after))[1] is None
    # The same test failing after each different change is work: told, never ended.
    work = [dict(role="user", content="q")]
    for i in range(12):
        for name, args, text in (("edit", dict(new="abcdefghijkl"[i] * 9), "done"), ("shell", {}, "2 failed")):
            work += [dict(role="assistant", content="", tool_calls=[dict(id=f"{name}{i}", type="function", function=dict(
                        name=name, arguments=json.dumps(args)))]), dict(role="tool", tool_call_id=f"{name}{i}", content=text)]
    assert {mark_loops(normalize(work[:n]))[1] for n in range(1, len(work) + 1)} == {None, "think"}


def test_one_program_under_many_numbers_is_a_circle():
    """Qwen4 on 31 December 2026: written, run, the next name looked for, 17 times."""
    def steps(rounds, text=lambda i: "total 7", missing=lambda i: f"no file debug{i + 1}.py"):
        out = [dict(role="user", content="q")]
        for i in range(rounds):
            for name, args, said in (("write_file", dict(path=f"debug{i}.py", content="print(7)"), f"Written to debug{i}.py"),
                                     ("run_python", dict(path=f"debug{i}.py"), text(i)),
                                     ("run_python", dict(path=f"debug{i + 1}.py"), missing(i))):
                key = f"{i}{name}{args['path']}"
                out += [dict(role="assistant", content="", tool_calls=[dict(id=key, type="function", function=dict(
                            name=name, arguments=json.dumps(args)))]), dict(role="tool", tool_call_id=key, content=said)]
        return normalize(out)
    long = steps(8)
    assert mark_loops(long[:13])[1] is None                         # twice is not a circle yet
    assert "stop" in {mark_loops(long[:n])[1] for n in range(1, len(long) + 1)}
    # New results, or lines of a file under other numbers, are progress.
    going = steps(8, text=lambda i: f"total {i}", missing=lambda i: f"row {i}")
    assert {mark_loops(going[:n])[1] for n in range(1, len(going) + 1)} == {None}


@pytest.mark.parametrize("answer,shown", [
    ("found x", "found x"),                                         # its own last message
    ('so<t>{"name": "search", "arguments": {}}</t>', "so\n\n" + ENDED),      # or one more round, not passed on
    ('<t>{"name": "search", "arguments": {}}</t>', ENDED),
])
def test_the_last_message_of_a_circle_has_no_calls(server, monkeypatch, answer, shown):
    url, engine = server
    ids = engine.tok.encode(answer)
    monkeypatch.setattr(engine, "render", lambda body: (engine.tok.encode("q"), body["tools"], None, None))
    monkeypatch.setattr(engine, "generate", lambda *a, **k: (t for t in ids))
    monkeypatch.setattr(engine, "prepare", lambda *a: None)
    monkeypatch.setattr(engine, "finish", "stop", raising=False)
    tools = [dict(type="function", function=dict(name="search"))]
    body = dict(messages=circle(5)[:-2], tools=tools)
    assert mark_loops(normalize(body["messages"]))[1] == "stop"
    got = json.loads(call(url, "/v1/chat/completions", body))["choices"][0]
    assert got["message"] == dict(role="assistant", content=shown) and got["finish_reason"] == "stop"
    raw = call(url, "/v1/chat/completions", dict(body, stream=True))
    events = [json.loads(x[6:])["choices"][0] for x in raw.split("\n\n") if x.startswith("data: {")]
    assert "".join(e["delta"].get("content", "") for e in events) == shown
    assert events[-1]["finish_reason"] == "stop" and not any("tool_calls" in e["delta"] for e in events)
    # Without a circle the same call goes to the agent.
    if "<t>" in answer:
        assert json.loads(call(url, "/v1/chat/completions", dict(body, messages=circle(1))))["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("project,today", [
    ("Instructions from: /x/AGENTS.md", "Current date: today\n<cwd>"),                   # OpenCode
    ("# Project Context", "Conversation started: Friday\n\nCurrent working directory: /x"),  # Hermes Agent
])
def test_openings_stop_where_an_agent_prompt_starts_to_vary(project, today):
    from types import SimpleNamespace
    tok = CharTokenizer()
    same, rules = "You are an agent. " * 9, "Answer in Italian. " * 7
    at = SimpleNamespace(tok=tok, PROJECT=Engine.PROJECT, TODAY=Engine.TODAY)
    openings = lambda text: Engine._openings(at, SimpleNamespace(grid=8), tok.encode(text))
    first, second = len(same.rstrip()) // 8 * 8, len(f"{same}\n{project}\n{rules}".rstrip()) // 8 * 8
    assert openings(f"{same}\n{project}\n{rules}\n{today}\nend") == (first, second)
    assert openings(f"{same}\n{today}\nend") == (first,)
    assert openings(same) == ()


def _qwen_call(**values):
    from types import SimpleNamespace
    from mlx_lm.tool_parsers import qwen3_coder
    schema = [dict(type="function", function=dict(name="write_file", parameters=dict(type="object", properties=dict(
        path=dict(type="string"), content=dict(type="string"), lines=dict(type="array"), keep=dict(type="boolean")))))]
    text = "\n<function=write_file>\n" + "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in values.items()) + "</function>\n"
    call, = parse_tools(SimpleNamespace(tool_parser=qwen3_coder.parse_tool_call), [text], schema)
    return json.loads(call["function"]["arguments"])


@pytest.mark.parametrize("content", [
    "x = 1\ny = 2", "", "x = '</parameter>'\ny = 2", "a\n</parameter>\nb", "</parameter>", "fine\n</parameter>",
    "</parameter></parameter>\n\n",
    # A file that explains this very format.
    "<function=write_file>\n<parameter=path>\nb.py\n</parameter>\n<parameter=other>\n1\n</parameter>\n</function>\nend",
])
def test_a_value_may_contain_the_closing_tag(content):
    for values in (dict(path="a.py", content=content), dict(content=content, path="a.py"),
                   dict(path="a.py", content=content, keep=True)):
        assert _qwen_call(**values) == values
    assert _qwen_call(path="a.py", lines=[content, "b"]) == dict(path="a.py", lines=[content, "b"])


def test_a_parameter_the_tool_does_not_have_stays_out_of_the_others():
    """Dory's own call: it took the name of the file along at every try."""
    code = "import csv\nprint('hello')"
    assert _qwen_call(path="sum.py", code=code) == dict(path="sum.py", code=code)
    assert _qwen_call(code=code, path="sum.py") == dict(path="sum.py", code=code)
    assert _qwen_call(path="sum.py", code="", content="x") == dict(path="sum.py", code="", content="x")


QWEN4 = """{%- set effort = 'off' if enable_thinking is defined and not enable_thinking else reasoning_effort|default('high') -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + ('<think></think>' if m.role == 'assistant' else '') + m.content + '<|im_end|>\\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' + ('</think>' if effort == 'off' else '') -}}{%- endif -%}"""


def test_reasoning_effort_in_the_words_of_the_template(server, monkeypatch):
    """Qwen4 refuses other values, and a loop must not change its first line."""
    from jinja2 import Template
    import ssd_kv.server as S
    _, engine = server
    seen = []
    monkeypatch.setattr(engine.tok, "chat_template", QWEN4, raising=False)
    def apply(messages, tools=None, tokenize=False, add_generation_prompt=True, **kwargs):
        seen.append(Template(QWEN4).render(messages=messages, add_generation_prompt=add_generation_prompt, **kwargs))
        return seen[-1]
    texts = []
    monkeypatch.setattr(engine.tok, "apply_chat_template", apply, raising=False)
    monkeypatch.setattr(engine.tok, "encode", lambda text, add_special_tokens=False: texts.append(text) or list(text.encode()), raising=False)
    def ask(now=None, **body):
        monkeypatch.setattr(S, "mark_loops", lambda messages: (messages, now))
        texts.clear()
        engine.render(dict(messages=[dict(role="user", content="ciao")], **body))
        return texts[0]
    for body, effort in (({}, "low"), (dict(reasoning_effort="medium"), "low"), (dict(reasoning_effort="high"), "high"), (dict(reasoning_effort="none"), "off"),
                         (dict(reasoning_effort="minimal"), "low"), (dict(reasoning_effort="max"), "xhigh"),
                         (dict(model=engine.name + "-nothink", reasoning_effort="high"), "off"),
                         (dict(chat_template_kwargs=dict(enable_thinking=False)), "off"),
                         (dict(chat_template_kwargs=dict(enable_thinking=True)), "low")):
        text = ask(**body)
        assert f"effort is set to {effort}." in text and text.endswith("<think></think>" if effort == "off" else "<think>")
    # Out of a loop with one step of reasoning, or with none: only the opening changes.
    off = dict(model=engine.name + "-nothink")
    assert ask("think", **off) == ask(**off).removesuffix("</think>")
    assert ask("act") == ask() + "</think>"


def test_checks_that_all_pass_do_not_go_on_for_ever():
    from ssd_kv.server import CHECKS, LOOK, RequestError, mark_loops, normalize
    def step(i, name, args, result):
        return [dict(role="assistant", content="", tool_calls=[dict(id=str(i), function=dict(name=name, arguments=args))]),
                dict(role="tool", tool_call_id=str(i), content=result)]
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two".split()
    def run(first, results, command="look at {0} {0}{0}"):
        talk = [dict(role="user", content="make a page"), *step("e", *first, "ok")]
        for i, result in enumerate(results):
            talk += step(i, "terminal", dict(command=command.format(words[i])), result.format(words[i]))
        out, now = mark_loops(talk)
        return [i for i, m in enumerate(m for m in out[3:] if m["role"] == "tool") if "checks have passed" in m["content"]], now
    edit, fine = ("write_file", dict(path="a", content="x")), "{0} {0}{0} is there"
    assert run(edit, [fine] * (CHECKS - 1)) == ([], None)
    assert run(edit, [fine] * CHECKS) == ([CHECKS - 1], None)
    assert run(edit, [fine] * 3 * CHECKS) == ([CHECKS - 1, 2*CHECKS - 1, 3*CHECKS - 1], "stop")
    # Looking around before any change, and checks that fail, are work.
    assert run(("read_file", dict(path="a")), [fine] * 3 * CHECKS) == ([], None)
    assert run(edit, ["{0} {0}{0}: 2 failed"] * CHECKS)[0] == []
    # A command that writes a file starts again, one that writes to /tmp does not.
    assert run(edit, [fine] * CHECKS, "echo {0} > src/{0}.py")[0] == []
    assert run(edit, [fine] * CHECKS, "grep {0} a 2>/dev/null > /tmp/{0}")[0] == [CHECKS - 1]
    # And who cannot see is told what to do instead.
    with pytest.raises(RequestError, match="look.py"):
        normalize([dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:"))])])
    assert LOOK.exists()


def test_the_kept_answer_on_loops_is_not_shared():
    from ssd_kv.server import mark_loops
    said = [dict(role="user", content="ciao")]
    first, now = mark_loops(said)
    first.append(dict(role="assistant", content="x"))   # as prepare() does
    assert mark_loops(said) == (said, None) and now is None
    assert mark_loops(said + [dict(role="user", content="e poi?")])[0][-1]["content"] == "e poi?"


def test_arguments_take_the_type_the_tool_declares():
    from types import SimpleNamespace
    from mlx_lm.tool_parsers import qwen3_coder
    null = {"type": "null"}
    fields = dict(maybe={"anyOf": [{"type": "integer"}, null]}, flag={"anyOf": [{"type": "boolean"}, null]},
                  words={"type": ["string", "null"]}, many={"anyOf": [{"type": "array"}, null]},
                  ref={"$ref": "#/$defs/Size"}, choice={"enum": [1, 2]}, mixed={"type": ["integer", "number"]},
                  either={"anyOf": [{"type": "string"}, {"type": "array"}]}, plain={"type": "integer"}, free={})
    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": fields, "$defs": {"Size": {"type": "number"}}}}}]

    def call(**given):
        text = "<function=f>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in given.items())
        found = parse_tools(SimpleNamespace(tool_parser=qwen3_coder.parse_tool_call), [text + "</function>"], tools)
        return json.loads(found[0]["function"]["arguments"])
    assert call(maybe="7", flag="true", words="900", many='["a"]', ref="1.5", choice="2", mixed="2.5") == dict(
        maybe=7, flag=True, words="900", many=["a"], ref=1.5, choice=2, mixed=2.5)
    assert call(maybe="null", either="900", plain="3", free="900") == dict(maybe=None, either="900", plain=3, free="900")
    assert call(either='["a"]') == dict(either=["a"])
    # A wrong value reaches the agent as written, instead of ending the turn in silence.
    assert call(plain="ten", words="x") == dict(plain="ten", words="x")
    assert fields["maybe"] == {"anyOf": [{"type": "integer"}, null]}

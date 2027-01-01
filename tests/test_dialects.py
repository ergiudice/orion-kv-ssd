"""Claude Code's and Codex's formats: what they send, what they get back, and the same conversation as in chat completions."""
import json
import urllib.error

import pytest

from ssd_kv import dialects
from ssd_kv.server import mark_loops, normalize
from test_server import call, server  # noqa: F401  (a fixture)

CALLS = [dict(id="call_1", type="function", function=dict(name="mcp__web__open", arguments='{"url": "a"}')),
         dict(id="call_2", type="function", function=dict(name="apply_patch", arguments='{"input": "*** Begin"}'))]
NAMES = {"mcp__web__open": ("function", "mcp__web", "open"), "apply_patch": ("custom", None, "apply_patch")}


def events(raw):
    """[(event name, data)] of a stream."""
    out = []
    for part in raw.split("\n\n"):
        name, data = None, None
        for line in part.split("\n"):
            name = line[7:] if line.startswith("event: ") else name
            data = line[6:] if line.startswith("data: ") else data
        if data and data != "[DONE]":
            out.append((name, json.loads(data)))
    return out


def answer(dialect, stream, finish="tool_calls", names=None, calls=CALLS):
    """One answer with a reasoning, a text and two calls, as the server gives it."""
    sent, whole = [], []
    r = dialects.reply(dialect)(sent.append, lambda status, d: whole.append(d), "m", stream, 100, names=names)
    r.start()
    if stream:
        for kind, text in (("thought", "\n"), ("thought", "I th"), ("thought", "ink"), ("text", "\n\n"), ("text", "Do"), ("text", "ne.\n")):
            getattr(r, kind)(text)
        r.ping()
        for c in calls:
            r.call(c)
    r.end(finish, "\n\nDone.\n", "\nI think", calls, 7, 60)
    return events(b"".join(sent).decode()) if stream else whole[0]


def test_what_claude_code_sends():
    body, names = dialects.from_messages(dict(
        model="orion-qwen4", max_tokens=32000, stream=True, metadata=dict(user_id="x"),
        system=[dict(type="text", text="x-anthropic-billing-header: cc_version=2; cch=1;"),
                dict(type="text", text="You are an agent.", cache_control=dict(type="ephemeral")), dict(type="text", text="Be brief.")],
        thinking=dict(type="adaptive"), output_config=dict(effort="high"),
        tools=[dict(name="Bash", description="Runs", input_schema=dict(type="object", properties=dict(command=dict(type="string")))),
               dict(type="web_search_20250305", name="web_search")],
        messages=[dict(role="user", content="list"),
                  dict(role="assistant", content=[dict(type="thinking", thinking="hm", signature="orion"), dict(type="text", text="Sure."),
                                                  dict(type="tool_use", id="toolu_1", name="Bash", input=dict(command="ls"))]),
                  dict(role="user", content=[dict(type="tool_result", tool_use_id="toolu_1", content=[dict(type="text", text="a.py")]),
                                             dict(type="text", text="<system-reminder>todo</system-reminder>")]),
                  dict(role="system", content="New rule."),
                  dict(role="user", content=[dict(type="image", source=dict(type="base64", media_type="image/png", data="QQ==")),
                                             dict(type="text", text="and this?")])]))
    assert names == {} and body["max_tokens"] == 32000 and body["reasoning_effort"] == "high"
    assert [t["function"]["name"] for t in body["tools"]] == ["Bash"]
    m = body["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "system", "user"]
    assert m[0]["content"] == "You are an agent.\n\nBe brief."
    assert m[2]["reasoning_content"] == "hm" and m[2]["tool_calls"][0]["function"] == dict(name="Bash", arguments='{"command": "ls"}')
    assert m[3] == dict(role="tool", tool_call_id="toolu_1", content="a.py\n\n<system-reminder>todo</system-reminder>")
    assert m[5]["content"][0]["image_url"]["url"] == "data:image/png;base64,QQ=="
    assert normalize(m, see=lambda data: f"<{len(data)}>")[5]["content"] == "<1>and this?"
    assert dialects.from_messages(dict(messages=[], thinking=dict(type="disabled")))[0]["reasoning_effort"] == "none"


def test_what_the_user_says_after_a_result_stays_theirs():
    body, _ = dialects.from_messages(dict(messages=[dict(role="user", content=[
        dict(type="tool_result", tool_use_id="1", content="x"), dict(type="text", text="stop, do this instead")])]))
    assert [m["role"] for m in body["messages"]] == ["tool", "user"]


def test_reminders_do_not_hide_an_agent_in_circles():
    turns = [dict(role="user", content="find it")]
    for i in range(4):
        turns += [dict(role="assistant", content=[dict(type="tool_use", id=f"t{i}", name="Grep", input=dict(pattern="x"))]),
                  dict(role="user", content=[dict(type="tool_result", tool_use_id=f"t{i}", content="nothing here"),
                                             dict(type="text", text="<system-reminder>go on</system-reminder>")])]
    assert mark_loops(normalize(dialects.from_messages(dict(messages=turns))[0]["messages"]))[1] == "think"


def test_what_codex_sends():
    grammar = dict(type="grammar", syntax="lark", definition="start: PATCH")
    body, names = dialects.from_responses(dict(
        model="orion-qwen4", stream=True, store=False, instructions="You are Codex.", reasoning=dict(effort="medium", summary="auto"),
        include=["reasoning.encrypted_content"], tool_choice="auto",
        tools=[dict(type="function", name="exec_command", description="Runs", strict=False, parameters=dict(type="object", properties={})),
               dict(type="custom", name="apply_patch", description="Edits", format=grammar), dict(type="web_search"),
               dict(type="namespace", name="mcp__web", description="", tools=[dict(type="function", name="open", parameters=dict(type="object"))])],
        input=[dict(type="message", role="developer", content=[dict(type="input_text", text="Sandbox on.")]),
               dict(type="message", role="user", content=[dict(type="input_text", text="fix it")]),
               dict(type="reasoning", summary=[], encrypted_content=dialects._hide("perché no")),
               dict(type="message", role="assistant", content=[dict(type="output_text", text="Looking.")]),
               dict(type="function_call", namespace="mcp__web", name="open", arguments='{"url": "a"}', call_id="c1"),
               dict(type="custom_tool_call", name="apply_patch", input="*** Begin", call_id="c2"),
               dict(type="function_call_output", call_id="c1", output="page"),
               dict(type="custom_tool_call_output", call_id="c2", output=[dict(type="input_text", text="ok")]),
               dict(type="reasoning", summary=[], encrypted_content="from-another-model"),
               dict(type="message", role="assistant", content=[dict(type="output_text", text="Done.")])]))
    assert [t["function"]["name"] for t in body["tools"]] == ["exec_command", "apply_patch", "mcp__web__open"]
    assert "start: PATCH" in body["tools"][1]["function"]["description"] and names["apply_patch"] == NAMES["apply_patch"]
    assert body["reasoning_effort"] == "medium" and "max_tokens" not in body
    m = body["messages"]
    assert [x["role"] for x in m] == ["system", "developer", "user", "assistant", "tool", "tool", "assistant"]
    assert m[3]["reasoning_content"] == "perché no" and m[3]["content"] == "Looking."
    assert [c["function"]["name"] for c in m[3]["tool_calls"]] == ["mcp__web__open", "apply_patch"]
    assert json.loads(m[3]["tool_calls"][1]["function"]["arguments"]) == dict(input="*** Begin")
    assert m[4]["content"] == "page" and m[5]["content"] == "ok" and m[6]["content"] == "Done."
    with pytest.raises(ValueError):
        dialects.from_responses(dict(previous_response_id="r", input="x"))


def test_an_answer_for_claude_code():
    whole, seen = answer("messages", False), answer("messages", True)
    assert [n for n, d in seen] == [d["type"] for n, d in seen]
    kinds = [n for n, _ in seen]
    assert kinds[0] == "message_start" and kinds[-2:] == ["message_delta", "message_stop"] and "ping" in kinds
    assert kinds.count("content_block_start") == kinds.count("content_block_stop") == 4
    blocks, parts = [], {}
    for _, d in seen:       # as a client puts them together
        if d["type"] == "content_block_start":
            assert d["index"] == len(blocks)
            blocks.append(dict(d["content_block"]))
        elif d["type"] == "content_block_delta":
            x = d["delta"]
            key = dict(text_delta="text", thinking_delta="thinking", signature_delta="signature").get(x["type"])
            if key:
                blocks[d["index"]][key] += x[key]
            else:
                parts[d["index"]] = parts.get(d["index"], "") + x["partial_json"]
    for i, text in parts.items():
        blocks[i]["input"] = json.loads(text)
    assert [b["type"] for b in blocks] == [b["type"] for b in whole["content"]] == ["thinking", "text", "tool_use", "tool_use"]
    assert blocks[2] == whole["content"][2] == dict(type="tool_use", id="toolu_1", name="mcp__web__open", input=dict(url="a"))
    assert blocks[0]["thinking"].strip() == "I think" and blocks[1]["text"].strip() == "Done."
    assert whole["stop_reason"] == seen[-2][1]["delta"]["stop_reason"] == "tool_use"
    assert whole["usage"]["input_tokens"] == 40 and whole["usage"]["cache_read_input_tokens"] == 60
    # Sent back, it is the same turn that chat completions would show.
    for content in (blocks, whole["content"]):
        m = dialects.from_messages(dict(messages=[dict(role="assistant", content=content)]))[0]["messages"][0]
        assert m["reasoning_content"].strip() == "I think" and m["content"].strip() == "Done."
        assert [json.loads(c["function"]["arguments"]) for c in m["tool_calls"]] == [dict(url="a"), dict(input="*** Begin")]
    assert answer("messages", False, "length", calls=[])["stop_reason"] == "max_tokens"


def test_an_answer_for_codex():
    whole, seen = answer("responses", False, names=NAMES), answer("responses", True, names=NAMES)
    assert [d["sequence_number"] for _, d in seen if d["type"] != "ping"] == list(range(len(seen)))
    assert seen[0][0] == "response.created" and seen[-1][0] == "response.completed"
    done = [d["item"] for n, d in seen if n == "response.output_item.done"]
    assert done == seen[-1][1]["response"]["output"]
    assert [i["type"] for i in done] == [i["type"] for i in whole["output"]] == ["reasoning", "message", "function_call", "custom_tool_call"]
    assert (done[2]["namespace"], done[2]["name"], done[2]["arguments"]) == ("mcp__web", "open", '{"url": "a"}')
    assert done[3]["input"] == "*** Begin" and done[3]["call_id"] == "call_2"
    assert "".join(d["delta"] for n, d in seen if n == "response.output_text.delta").strip() == "Done."
    assert whole["usage"]["input_tokens_details"]["cached_tokens"] == 60
    # Codex sends back the encrypted reasoning only.
    back = [{k: v for k, v in i.items() if not (i["type"] == "reasoning" and k == "content")} for i in done]
    m = dialects.from_responses(dict(input=back))[0]["messages"]
    assert len(m) == 1 and m[0]["reasoning_content"].strip() == "I think" and m[0]["content"].strip() == "Done."
    assert [c["function"]["name"] for c in m[0]["tool_calls"]] == ["mcp__web__open", "apply_patch"]
    assert answer("responses", False, "length", calls=[])["incomplete_details"] == dict(reason="max_output_tokens")


def test_the_same_words_in_every_format(server):
    url, engine = server
    ask = dict(messages=[dict(role="user", content="hello there")], max_tokens=12)
    chat = json.loads(call(url, "/v1/chat/completions", ask))["choices"][0]["message"]["content"] or ""
    whole = json.loads(call(url, "/v1/messages?beta=true", ask))
    assert "".join(b["text"] for b in whole["content"]).strip() == chat.strip()
    assert whole["usage"]["cache_read_input_tokens"] > 0        # the same conversation
    raw = events(call(url, "/v1/messages", dict(ask, stream=True)))
    assert "".join(d["delta"].get("text", "") for _, d in raw if d["type"] == "content_block_delta").strip() == chat.strip()
    ask = dict(input="hello there", max_output_tokens=12)
    whole = json.loads(call(url, "/v1/responses", ask))
    assert "".join(p["text"] for i in whole["output"] for p in i["content"]).strip() == chat.strip()
    raw = events(call(url, "/v1/responses", dict(ask, stream=True)))
    assert raw[-1][0] in ("response.completed", "response.incomplete")
    assert "".join(d["delta"] for n, d in raw if n == "response.output_text.delta").strip() == chat.strip()


def test_errors_in_the_words_of_each(server, monkeypatch):
    url, engine = server
    long = "x" * 600
    for path, body, words in (("/v1/messages", dict(messages=[dict(role="user", content=long)], max_tokens=5), "prompt is too long"),
                              ("/v1/responses", dict(input=long), "context_length_exceeded"),
                              ("/v1/messages", dict(messages=[dict(role="user", content=[dict(type="video")])]), "invalid_request_error"),
                              ("/v1/responses", dict(input=[5]), "invalid_request_error")):
        with pytest.raises(urllib.error.HTTPError) as e:
            call(url, path, body)
        assert e.value.code == 400 and words in e.value.read().decode()
    with pytest.raises(urllib.error.HTTPError) as e:
        call(url, "/v1/messages", dict(messages=[]), key="wrong")
    assert e.value.code == 401 and json.loads(e.value.read())["error"]["type"] == "authentication_error"

    def broken(*a, **k):
        yield engine.tok.encode("o")[0]
        raise OSError("disk")
    monkeypatch.setattr(engine, "generate", broken)
    raw = events(call(url, "/v1/messages", dict(messages=[dict(role="user", content="a")], max_tokens=5, stream=True)))
    assert raw[-1][0] == "error" and raw[-1][1]["error"]["type"] == "api_error"
    raw = events(call(url, "/v1/responses", dict(input="a", stream=True)))
    assert raw[-1][0] == "response.failed" and raw[-1][1]["response"]["status"] == "failed"

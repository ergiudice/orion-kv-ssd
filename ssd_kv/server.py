"""OpenAI-compatible HTTP server for one local Orion model.

    .venv/bin/python -m ssd_kv.server --model defiant

Clients and agents (OpenCode, Unsloth Studio Connections, the OpenAI SDK)
point their base URL at http://127.0.0.1:8080/v1. Endpoints:
GET /v1/models, GET /health, POST /v1/chat/completions (streaming or not,
tools, reasoning), and the same engine in the formats of Claude Code and Codex,
POST /v1/messages and POST /v1/responses (ssd_kv/dialects.py). One request runs at a time; every request reuses the part
of the conversation already in the session (ssd_kv.conversation), so an
agent that resends its whole history only pays for the new messages.

Greedy by default (temperature 0): the same request gives the same answer,
token for token. A temperature above 0 samples with MLX-LM's sampler, with the
same proposals and copies (speculative.Drawn).
A conversation grows up to the model's window (or --context, or the SSD). Past
it the request fails with OpenAI's context_length_exceeded, on which agents
compact their own history: Orion never drops messages by itself.
Prompts and answers never reach the logs. Conversations are kept in two private
folders on this Mac (ssd_kv/archive.py, ssd_kv/memory.py) unless --no-chats and
--no-memory. Reference for the wire format:
MLX-LM's server (mlx_lm/server.py) and the OpenAI chat completions API.
"""
import argparse
import base64
import bisect
import json
import os
import queue
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx

from . import dialects
from .brake import Brake
from .conversation import Conversation
from .sight import MARK, Sight

PAGES = {"smol": (128, 4), "llama8": (512, 96), "defiant": (512, 32), "dory": (512, 64), "qwen3moe": (512, 64)}

PING = 5.0  # seconds of silence before an SSE comment
LONG = 16384    # tokens still to read, about a minute, past which a prompt nobody wants stops halfway
GRACE = 30.0    # seconds such a prompt goes on for, in case the same request comes back


class Unwanted(Exception):
    """The client left while its prompt was being read."""


class RequestError(ValueError):
    def __init__(self, message, status=400, code="invalid_request_error"):
        super().__init__(message)
        self.status, self.code = status, code


class Stream:
    """Turn generated token ids into content, reasoning and tool-call text.

    Markers (think and tool-call tokens) can span several tokens: ids that
    may still start a marker wait in `pending` and never reach the text."""

    def __init__(self, tok, reasoning=False):
        self.tok = tok
        markers = {}
        for state, start, end in (("reasoning", "think_start", "think_end"),
                                  ("tool", "tool_call_start", "tool_call_end")):
            a, b = getattr(tok, start, None), getattr(tok, end, None)
            if a and b:
                markers[tuple(tok.encode(a, add_special_tokens=False))] = ("open", state)
                markers[tuple(tok.encode(b, add_special_tokens=False))] = ("close", state)
        self.markers = markers
        self.state = "reasoning" if reasoning else "content"
        self.pending = []
        self.detok = tok.detokenizer
        self.tool = ""

    def _flush(self, token):
        self.detok.add_token(token)
        return self._take()

    def _take(self):
        text = self.detok.last_segment
        if not text:
            return []
        if self.state == "tool":
            self.tool += text
            return []
        return [(self.state, text)]

    def _switch(self, kind, state):
        self.detok.finalize()
        events = self._take()
        self.detok = self.tok.detokenizer
        if kind == "open":
            self.state = state
            self.tool = ""
        elif state == self.state:
            if state == "tool":
                events.append(("tool", self.tool))
                self.tool = ""
            self.state = "content"
        return events

    def add(self, token):
        self.pending.append(token)
        events = []
        while self.pending:
            seq = tuple(self.pending)
            hit = next(((m, v) for m, v in self.markers.items() if seq[-len(m):] == m), None)
            if hit is not None:
                marker, (kind, state) = hit
                for t in self.pending[:-len(marker)]:
                    events += self._flush(t)
                self.pending = []
                events += self._switch(kind, state)
                break
            if any(m[:len(seq)] == seq for m in self.markers):
                break  # may still become a marker: wait
            events += self._flush(self.pending.pop(0))
        return events

    def close(self):
        events = []
        for t in self.pending:
            events += self._flush(t)
        self.pending = []
        self.detok.finalize()
        events += self._take()
        if self.state == "tool" and self.tool:
            events.append(("tool", self.tool))  # truncated call: parser decides
        return events


# What clients ask for, in the words Qwen4 knows. It has nothing between low and
# high: "medium" is what Hermes sends when nobody chose, and gets our default.
# On 160 questions and 24 agent tasks low was as good as high and faster.
EFFORT = "low"
# For a client that names no limit, like Hermes. With 4096 for everything no file
# above some 12 KB could be written, and an answer of four minutes was thrown
# away half done (results/sito-31dec/). The reasoning keeps a limit of its own:
# at low none of 98 agent steps needed 2048 tokens, and 160 questions lost one
# right answer out of 144. Reviewing a page it took 4096 three times in a row.
ANSWER, REASONING = 16384, dict(low=2048, high=4096, xhigh=4096)
EFFORTS = dict(off="off", low="low", high="high", xhigh="xhigh",
               none="off", minimal="low", medium=EFFORT, max="xhigh")


LOOK = Path(__file__).with_name("look.py")


def _image(part, see):
    """The mark that stands for an image of a message (sight.Sight.add)."""
    url = part.get("image_url") or part.get("image") or part.get("url") or ""
    url = url.get("url", "") if isinstance(url, dict) else url
    head, _, data = url.partition(",") if isinstance(url, str) else ("", "", "")
    if not (head.startswith("data:") and head.endswith(";base64")):
        # Never fetched from here: the address would be the client's to choose.
        raise RequestError("Send images inside the message, as data:image/...;base64,...")
    try:
        return see(base64.b64decode(data, validate=True))
    except ValueError as exc:
        raise RequestError(f"This image cannot be opened: {exc}")


def blind(data):
    """For who looks only at the words of a conversation."""
    return ""


def normalize(messages, see=None):
    """OpenAI messages -> what chat templates expect (as MLX-LM's server).
    `see` takes the bytes of an image and gives the mark that stands for it."""
    out = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise RequestError("Messaggio non valido")
        m = dict(m)
        content = m.get("content")
        if isinstance(content, list):
            image = lambda p: p.get("type") in ("image_url", "image")
            if any(p.get("type") != "text" and not (see and image(p)) for p in content):
                raise RequestError("Solo contenuti di testo: this model cannot see images. Sending the same "
                                   "image again, or in another format, will fail too. To check a web page run "
                                   f"python3 '{LOOK}' PAGE_OR_URL: it opens the page on a computer and on a phone, "
                                   "light and dark, and says in words what is wrong and where things are")
            m["content"] = "".join(_image(p, see) if image(p) else MARK.sub("", p["text"]) for p in content)
        elif content is None:
            m["content"] = ""
        calls = []
        for call in m.get("tool_calls") or []:
            call = dict(call)
            func = dict(call.get("function") or {})
            if isinstance(func.get("arguments"), str):
                try:
                    func["arguments"] = json.loads(func["arguments"] or "{}")
                except json.JSONDecodeError as exc:
                    raise RequestError(f"Argomenti dello strumento non JSON: {exc}")
            call["function"] = func
            calls.append(call)
        if calls:
            m["tool_calls"] = calls
        out.append(m)
    return out


def _alike(a, b):
    """Share of the words two texts have in common, repetitions counted."""
    a, b = Counter(a), Counter(b)
    return (a & b).total() / max(a.total(), b.total(), 1)


def mark_loops(messages):
    """At temperature 0 a model that sees the same result can go on writing the
    same call: Qwen4 ran one script 26 times, renaming only the file, and then
    another that grew by a line each time. From the third call in a row that is
    alike, with a result alike, the result says so, and the second value is
    "think" while the last message is one of those. The same goes for a check that fails
    for the third time exactly as before, whatever was changed in between: Qwen4
    edited one file four times without moving the test. And to a round of calls
    already made, all with the results they had: it read three pieces of a file
    over and over, or wrote, ran and looked for debug3.py to debug19.py, one
    program under 17 names. And, from the second time, to the very same change of a file:
    it added one method three times. With reasoning the loop is another: it had
    found the fault, then copied that whole reasoning out before each of eleven
    more files, two minutes each. After the first copy the second value is "act"
    until the user speaks: its conclusions are there already. Nor does one step
    of reasoning always help: Qwen4 wrote the same one 23 times and went back to
    the same search for four hours. The fourth time the same action is told so,
    the value is "stop": the turn ends with what it found, without more calls.
    Checks that all pass can go on too, each a little different: with a site
    finished, Qwen4 examined it 48 times in 20 minutes and changed nothing. So
    every CHECKS passed since the last change of a file the result says so, and
    the third time the turn ends.
    All depend on the history alone, so a resent conversation still matches the
    saved one.

    A request asks three times: the last answer is kept."""
    global _judged
    if _judged is None or _judged[0] != messages:
        _judged = list(messages), _judge(messages)
    out, now = _judged[1]
    return list(out), now


_judged = None


def _judge(messages):
    out, last, times, calls, stuck, checks, news, edits = [], None, 1, {}, False, {}, 0, Counter()
    thought, copied, told, passed = [], False, [], None
    for m in messages:
        stuck = False
        for call in m.get("tool_calls") or []:
            func = call["function"]
            calls[call.get("id")] = func.get("name"), json.dumps(
                func.get("arguments"), sort_keys=True, ensure_ascii=False).replace("\\n", " ")
        if m["role"] == "user":
            last, checks, edits = None, {}, Counter()
            thought, copied, told, passed = [], False, [], None
        elif m["role"] == "assistant":
            words = re.findall(r"\w+", m.get("reasoning_content") or m.get("reasoning") or "")
            if len(words) >= 60:
                copied = copied or bool(thought) and _alike(thought, words) >= ALIKE
                thought = words
        elif m["role"] == "tool" and m.get("tool_call_id") in calls:
            name, args = calls[m["tool_call_id"]]
            result = _METER.sub("", _CLIENT.sub("", m["content"]))
            # The call without its numbers (dbg1.py, dbg2.py), the result without
            # how long it took. A result where only other numbers change is
            # progress if the call is equal, and the next part of a file if not.
            now = name, args, re.findall(r"[^\W\d]+", args), re.findall(
                r"\w+", re.sub(r"\b\d+(\.\d+)?\s*m?s\b", "", result))
            same = last and last[0] == name and (
                last[3] == now[3] if last[1] == args else
                _alike(last[2], now[2]) >= ALIKE and _alike(last[3], now[3]) >= ALIKE)
            times, last = times + 1 if same else 1, now
            # A copy under the next number (debug3.py, debug4.py) is the same check.
            check = name, _NAMED.sub("", args), _NAMED.sub("", " ".join(_VARIES.sub(" ", result).split()))
            count, seen = checks.get(check, (0, 0))
            checks[check] = count, _ = count + 1, len(out)
            if count == 1:
                news = len(out)
            again = 0
            if _EDITS.search(name or ""):
                edits[name, args] += 1
                again = edits[name, args]
            stuck = times >= 3 or again >= 2 or count >= 3 and (news < seen or bool(_FAILED.search(result)))
            if stuck:
                note = (LOOP.format(times) if times >= 3 else SAME.format(again) if again >= 2 else
                        ROUND.format(count) if news < seen else UNMOVED.format(count))
                # A test that keeps failing between different changes is work, not a circle.
                if times >= 3 or again >= 2 or news < seen:
                    past = next((p for p in told if p[0] == name and (
                        p[1] == args or _alike(p[2], now[2]) >= ALIKE)), None)
                    if past is None:
                        told.append(past := [name, args, now[2], 0])
                    past[3] += 1
                    if past[3] >= ENOUGH_NOTES:
                        stuck, note = "stop", END.format(past[3])
                m = dict(m, content=m["content"] + note)
            # None until a file changes: looking around before is not checking. A
            # command that may write only starts the count again.
            if _EDITS.search(name or "") or passed and _RUNS.search(name or "") and _WRITES.search(args):
                passed = 0
            elif passed is not None and _RUNS.search(name or "") and not _FAILED.search(result):
                passed += 1
                if passed % CHECKS == 0 and not stuck:
                    if passed >= 3 * CHECKS:
                        stuck = "stop"
                    m = dict(m, content=m["content"] + (DONE if stuck else CHECKED).format(passed))
        out.append(m)
    return out, "stop" if stuck == "stop" else "think" if stuck else "act" if copied else None


def plain_files(text):
    """What a tool showed, as an agent writes it back: the strings of a JSON
    result without their escapes, a file without the numbers of its lines.
    Nothing if the text is already so. Only proposed as copies, never read by
    the model: AgSpec (arXiv 2610.01108) calls it the emission format."""
    try:
        values = json.loads(_CLIENT.sub("", text))
        shown = [v for v in values.values() if isinstance(v, str)] if isinstance(values, dict) else []
    except ValueError:
        shown = []
    out = []
    for body in shown or [text]:
        lines = body.split("\n")
        numbers = [_NUMBER.match(line) for line in lines]
        found = [int(m[1]) for m in numbers if m]
        if len(found) >= 3 and all(b == a+1 for a, b in zip(found, found[1:])):
            out.append("\n".join(line[m.end():] for line, m in zip(lines, numbers) if m))
        elif shown and len(lines) > 3:
            out.append(body)
    return "\n\n".join(out)


_NUMBER = re.compile(r"\s*(\d+)(?:\||\t|\u2192|: ?)")
_VARIES = re.compile(r"\b\d+(?:\.\d+)?\s*m?s\b|0x\w+|/\S+")      # times, addresses, temporary paths
_NAMED = re.compile(r"(?<=[^\W\d])\d+\b")      # the number that ends a name: debug12.py, not line 12
_CLIENT = re.compile(r"\s*\[(?:hermes note|Tool loop \w+): .*\Z", re.S)     # Hermes counts the repetitions itself
_METER = re.compile(r'"(?:duration|elapsed)\w*": *[\d.]+,?|"execution_count": *\d+,?')      # as Hermes reports a script
_FAILED = re.compile(r"\b[1-9]\d* (?:failed|failures?|errors?)\b|\bTraceback\b|\berror(?:\[\w+\])?:"
                     r"|\bexit\w*[ _](?:with )?code\W{0,3}[1-9]", re.I)
_EDITS = re.compile(r"patch|edit|write|replace", re.I)      # the tools that change a file, by name
_RUNS = re.compile(r"terminal|exec|bash|shell|run|browser|vision", re.I)     # the tools that run something
# A command that changes files: when in doubt it does, and the count starts again.
_WRITES = re.compile(r"\bsed -i|\btee |\b(?:mv|cp|rm|mkdir|touch|ln|unzip|tar|make|npm|pip|cargo|git) |write_text|write_bytes"
                     r"|open\([^)]*,\s*\W{0,2}[wax]b?\W|(?<![\d&=<-])>>?\s*(?!/dev/null|/tmp/|/private/tmp/|[&=\s\d])[\w./~$]")
ALIKE = 0.8     # recorded sessions: loops 0.8 to 1, other calls in a row at most 0.64
LOOP = ("\n\n[Automatic note, not from the user: this is practically the same action with the same result, {} times in a row. "
        "Repeating it adds nothing. Do something different now: read the code you have not read yet, test another "
        "hypothesis or make the change. If you cannot go on, say what you found and what is missing.]")

ROUND = ("\n\n[Automatic note, not from the user: the last calls only repeat earlier ones with the same results, {} times now. "
         "You already have everything they say. Use it: state what you know, choose one hypothesis and act on it. If you "
         "cannot go on, say what you found and what is missing.]")
SAME = ("\n\n[Automatic note, not from the user: this very change has now been requested {} times. It was already made the first "
        "time: made again it does nothing or leaves a copy in the file. Read the file as it is now, remove any copy, and look "
        "for the cause somewhere else before the next change.]")
UNMOVED = ("\n\n[Automatic note, not from the user: this check has now failed {} times with exactly the same result, so the "
           "changes made in between did not touch the cause. Undo them and look elsewhere: follow the failing case line by "
           "line through the code it runs, with its real values, before the next change.]")
ENOUGH_NOTES = 4    # recorded sessions: at most 3 notes on one action where the agent got out by itself, 5 to 92 in circles
END = ("\n\n[Automatic note, not from the user: these same actions have now come back {} times after a note like this, with the "
       "same results. This turn ends here and no other tool call will run. Write your last message to the user now, in the "
       "user's language: what you were asked, what the results show, what is still missing, and the one thing you would try "
       "next or need from them. Do not claim anything the results do not show.]")
CHECKS = 8      # recorded sessions: at most 5 passed in a row, 9 with the failed ones, before another change
CHECKED = ("\n\n[Automatic note, not from the user: {} checks have passed since your last change to a file, and none led to another "
           "change. If the request is met, write your final message now and say what you could not check. If something is "
           "missing, change it now. Another check of the same thing adds nothing.]")
DONE = ("\n\n[Automatic note, not from the user: {} checks have passed since your last change to a file. This turn ends here and no "
        "other tool call will run. Write your last message to the user now, in the user's language: what you did, what the "
        "checks show, and what you could not check. Do not claim anything the results do not show.]")
ENDED = "Mi sono fermato: stavo ripetendo le stesse azioni con gli stessi risultati. Dimmi come vuoi procedere o dammi un'altra indicazione."


class Engine:
    """Up to `slots` conversations, each a session on the same weights.

    Agents interleave unrelated requests (OpenCode titles a session while
    its agent works). Each request goes to the conversation that already
    holds the longest prefix of it; a request that matches none opens a new
    conversation or replaces the least recently used one. A failed step
    rebuilds only its conversation.

    MLX binds lazy work to the thread that created it, so every MLX call
    runs on one worker thread; HTTP threads only exchange token ids."""

    # Seconds without requests before the conversations are saved, and before
    # the finished turn is read as the next request will show it.
    QUIET, SOON = 10.0, 1.0
    ONE_PASS = 4096     # new tokens read together with the opening of the answer
    # A request without tools this soon after an agent's serves the agent (a
    # title, a summary): it is not a conversation of its own.
    AGENT = 600.0

    def __init__(self, build, tok, context, name, stop=(), slots=2, prefixes=None,
                 drafts=True, converse=Conversation, stream=Stream, archive=None, memory=None,
                 brake=True):
        """prefixes: dict(directory=, model=, minimum=) to keep the system
        prompt of agents on disk (ssd_kv.persistence), or None.
        drafts: greedy answers propose text already in the conversation and
        verify it (Conversation.generate); same tokens, fewer passes.
        archive: ssd_kv.archive.Archive to resume conversations after a
        restart, or None. Saved when the server is quiet, when a conversation
        makes way for another, and at the end."""
        sight = getattr(tok, "sight", None)
        self.see = sight and sight.add      # images, if the model has its encoder
        self.brake = brake      # close a reasoning that goes round in circles (brake.py)
        # ssd_kv.memory.Memory: what other conversations add to a question, or None
        self.memory, self.recalled = memory, 0
        self.archive, self.timers, self.agent_at = archive, {}, -self.AGENT
        self.drafts, self.converse, self.stream = drafts, converse, stream
        self.plain = {}         # tool result -> its tokens as an agent writes them back
        self.build, self.tok, self.context, self.name = build, tok, context, name
        self.prefixes = prefixes
        self.prefix_status = None
        self.stop = set(tok.eos_token_ids) | set(stop)
        self.lock = threading.Lock()
        self.waiting = []       # prompts the worker has not started on
        self.slots, self.max_slots, self.clock = [], max(1, slots), 0
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="orion-mlx")
        self.worker.submit(self._open).result()
        # The window is a ceiling: free SSD space may allow less.
        c = self.session.cache
        if c is not None:
            pages = c.store.limit // (c.store.layers * c.store.record_bytes)
            self.context = min(context, (c.slots + pages) * c.page)

    @property
    def conv(self):
        return self.slots[0]["conv"]

    @property
    def session(self):
        return self.slots[0]["session"]

    def close(self):
        for timer in list(self.timers.values()):
            timer.cancel()
        def shut():
            for slot in self.slots:
                self._keep(slot)
                slot["session"].close()
        self.worker.submit(shut).result()
        if self.memory:
            self.memory.close()
        self.worker.shutdown()

    def _keep(self, slot):
        """Save a conversation. Never at the cost of an answer: a full disk
        only means that it will be read again."""
        if self.archive is None:
            return
        try:
            self.archive.save(slot["conv"])
        except Exception as exc:
            print(json.dumps(dict(archive=type(exc).__name__)), file=sys.stderr, flush=True)

    def _later(self):
        """After an answer: save once nobody has asked anything for a while."""
        if self.archive is not None:
            def save():
                for slot in list(self.slots):
                    self._keep(slot)
            self._idle("save", self.QUIET, save)

    def _idle(self, name, seconds, job):
        """Run `job` on the worker after that long, unless a request came first."""
        if name in self.timers:
            self.timers[name].cancel()
        turn = self.clock
        def fire():
            try:
                self.worker.submit(lambda: job() if turn == self.clock else None)
            except RuntimeError:
                pass    # closed meanwhile
        self.timers[name] = timer = threading.Timer(seconds, fire)
        timer.daemon = True
        timer.start()

    def aside(self, body):
        """Called once per request: is it a side request of an agent at work?"""
        now = time.monotonic()
        if body.get("tools"):
            self.agent_at = now
        return not body.get("tools") and now - self.agent_at < self.AGENT

    def recollect(self, body, search=True):
        """The request with the passages other conversations add to it. Never
        an error: without the memory, the request as it is."""
        self.recalled = 0
        messages = normalize(body.get("messages") or [], blind)
        if self.memory is None or not messages:
            return body
        try:
            messages, self.recalled = self.memory.recall(messages, search)
        except Exception as exc:
            print(json.dumps(dict(memory=type(exc).__name__)), file=sys.stderr, flush=True)
            return body
        return dict(body, messages=messages)

    def remember(self, body, answer, aside=False):
        if self.memory is not None:
            try:
                if aside:
                    self.memory.aside(answer)
                else:
                    self.memory.add(normalize(body["messages"], blind), answer)
            except Exception as exc:
                print(json.dumps(dict(memory=type(exc).__name__)), file=sys.stderr, flush=True)

    def prepare(self, body, answer):
        """After an answer, while the user reads it. Templates that drop the
        reasoning render a finished turn differently, so the next request
        shares the session only up to the last question: read the rest now.
        generate() cuts the history at the same place, waited or not, so the
        bits are the same."""
        if self.converse is not Conversation or not answer:
            return
        messages, tools, kwargs = self._request(body)
        messages.append(dict(role="assistant", content=answer))
        ids = self._head(messages, tools, kwargs)
        if not ids or len(ids) >= self.context:
            return
        def read():
            slot = max(self.slots, key=lambda sl: (sl["conv"].match(ids), sl["used"]))
            if 0 < slot["conv"].match(ids) < len(ids):
                try:
                    slot["conv"].prompt(ids)
                except Exception:
                    self._open(slot, keep=False)
        self._idle("read", self.SOON, read)

    def _open(self, slot=None, keep=True):
        if slot is not None:
            if keep:
                self._keep(slot)
            slot["session"].close()
            self.slots.remove(slot)
        session = self.build()
        slot = dict(session=session, conv=self.converse(session), used=self.clock)
        self.slots.insert(0, slot)
        return slot

    def _fresh(self):
        """A slot whose session has read nothing yet."""
        for sl in self.slots:
            cache = sl["session"].cache      # Muse-Glimmer keeps its KV elsewhere
            if not sl["conv"].tokens and (cache is None or cache.store.written == 0
                                          and cache.store.snapshot is None):
                return sl
        if len(self.slots) < self.max_slots:
            return self._open()
        return self._open(min(self.slots, key=lambda sl: sl["used"]))

    def _resume(self, ids, held):
        """The conversation from disk, if it saves more reading than the best
        one in memory, which already holds `held` tokens."""
        from .archive import MIN_NEW
        from .persistence import InvalidSnapshot
        found = self.archive.find(self.session, ids)
        if found is None or len(found[1]) < max(held, 0) + MIN_NEW:
            return None
        slot = self._fresh()
        session = slot["session"]
        if hasattr(session, "_claim"):
            session._claim()
        try:
            slot["conv"] = self.archive.open(session, found)
            return slot
        except InvalidSnapshot:
            self.archive.drop(found)
            self._open(slot, keep=False)
            return None

    def _pick(self, ids, cut=None):
        """The conversation sharing the longest prefix; else an empty one, a
        new one, or the least recently used. The chosen one goes first, so
        self.conv is the one serving.

        With `cut` (the end of the system prompt) a conversation must already
        hold the whole system prompt; otherwise a fresh session restores it
        from disk, or computes and saves it. Either way the prompt is
        processed as the same two pieces, so a restored system prompt gives
        the same bits as a computed one."""
        best = max(self.slots, key=lambda sl: (sl["conv"].match(ids), sl["used"]))
        self.prefix_status = None
        saved = self._resume(ids, best["conv"].match(ids)) if self.archive else None
        if saved is None and best not in self.slots:    # a damaged file cost its slot
            best = max(self.slots, key=lambda sl: (sl["conv"].match(ids), sl["used"]))
        if saved is not None:
            best = saved
            self.prefix_status = "chat"
        elif cut and best["conv"].match(ids) < cut:
            from .persistence import persistent_prefix
            best = self._fresh()
            session = best["session"]
            if hasattr(session, "_claim"):
                session._claim()  # Qwen4: the restored routes go to this conversation
            doc, self.prefix_status = persistent_prefix(
                session, ids[:cut], self.prefixes["directory"], self.prefixes["model"],
                openings=self._openings(session, ids[:cut]))
            self.unread = cut - doc.restored
            best["conv"] = Conversation(session, start=doc)
        elif best["conv"].match(ids) <= 0:
            empty = [sl for sl in self.slots if not sl["conv"].tokens]
            if empty:
                best = empty[0]
            elif len(self.slots) < self.max_slots:
                best = self._open()
            else:
                best = min(self.slots, key=lambda sl: sl["used"])
                if best["conv"].match(ids) < 0:
                    best = self._open(best)  # it starts from another system prompt
        self.slots.remove(best)
        self.slots.insert(0, best)
        self.clock += 1
        best["used"] = self.clock
        return best

    def _request(self, body):
        messages, now = mark_loops(normalize(body.get("messages") or [], self.see))
        if not messages:
            raise RequestError("Servono dei messaggi")
        tools = body.get("tools") or None
        if tools and not getattr(self.tok, "has_tool_calling", False):
            raise RequestError("Questo modello non supporta le chiamate di strumenti")
        kwargs = dict(body.get("chat_template_kwargs") or {})
        if body.get("reasoning_effort"):
            kwargs.setdefault("reasoning_effort", body["reasoning_effort"])
        if body.get("model") == self.name + "-nothink":
            kwargs["enable_thinking"] = False
        if "Reasoning effort is set to" in (getattr(self.tok, "chat_template", None) or ""):
            # Qwen4 writes how much to reason in its first line: one of four
            # words, and no other value. Changing it would have the whole
            # conversation read again, so a loop changes only how the next
            # answer opens (render).
            effort = kwargs.pop("reasoning_effort", None) or EFFORT
            if kwargs.pop("enable_thinking", None) is False:
                effort = "off"
            kwargs["reasoning_effort"] = effort = EFFORTS.get(effort, EFFORT)
            kwargs["enable_thinking"] = effort != "off"     # or MLX-LM says true
            if now:
                kwargs["opening"] = now
            return messages, tools, kwargs
        if now == "think":      # the note alone did not stop Qwen4, one step with reasoning did
            kwargs.pop("enable_thinking", None)
        elif now == "act":      # nor did a note this: it wrote the same 1,446 tokens again
            kwargs["enable_thinking"] = False
        return messages, tools, kwargs

    def render(self, body):
        messages, tools, kwargs = self._request(body)
        try:
            text = self.tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                                add_generation_prompt=True, **kwargs)
            bare = self.tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                                add_generation_prompt=False, **kwargs)
        except Exception as exc:  # template errors are the client's input
            raise RequestError(f"Template chat: {exc}")
        opening = kwargs.get("opening")
        if opening == "think":
            text = text.removesuffix("</think>")
        elif opening == "act" and text.endswith("<think>"):
            text += "</think>"
        ids = self.tok.encode(text, add_special_tokens=False)
        cut = self._system_end(messages, tools, kwargs, ids)
        # Where the messages end and the opening of the answer begins: the
        # next request shares the history up to here (Conversation.prompt).
        mark = None
        if text.startswith(bare) and len(bare) < len(text):
            head = self.tok.encode(bare, add_special_tokens=False)
            if ids[:len(head)] == head:
                mark = len(head)
        return ids, tools, mark, cut

    PLACEHOLDER = "\u2063orion\u2063"

    def _system_end(self, messages, tools, kwargs, ids):
        """Token count of the leading system messages and tools, as every
        conversation of the same agent renders them; None when too short, off,
        or not a clean token boundary."""
        if not self.prefixes:
            return None
        k = next((i for i, m in enumerate(messages) if m.get("role") not in ("system", "developer")),
                 len(messages))
        head = k and self._head(messages[:k], tools, kwargs)
        n = len(head or ())
        if n < self.prefixes.get("minimum", 1024) or n >= len(ids) or ids[:n] != head:
            return None
        return n

    # Lines where the system prompts of one agent start to differ: the project's
    # instructions, then the date and the folder. OpenCode, then Hermes Agent.
    PROJECT = re.compile(r"^(?:Instructions from: |# Project Context$)", re.M)
    TODAY = re.compile(r"^[ \t]*(?:(?:today'?s|current) date\b[^:\n]{0,20}:|Conversation started: |<env>|<cwd>|"
                       r"(?:(?:primary|current) )?working directory\b[^:\n]{0,20}:)", re.M | re.I)

    def _openings(self, session, ids):
        """Lengths of the parts of a system prompt that other folders and other
        days share, where the prefill may stop and go on with the same bits."""
        text, out = self.tok.decode(ids), []
        for line in (self.PROJECT, self.TODAY):
            found = line.search(text)
            # Counted on the tokens themselves: Qwen4's are encoded in pieces,
            # and the same text encoded again in one go gives others.
            end = len(text[:found.start()].rstrip()) if found else 0
            n = bisect.bisect_right(range(len(ids)+1), end, key=lambda i: len(self.tok.decode(ids[:i]))) - 1
            n = min(n, len(ids) - 1) // session.grid * session.grid
            if n > (out[-1] if out else 0):
                out.append(n)
        return tuple(out)

    def _head(self, messages, tools, kwargs):
        """Tokens of `messages` as they appear before a new user message."""
        try:
            probe = self.tok.apply_chat_template(
                messages + [dict(role="user", content=self.PLACEHOLDER)], tools=tools,
                tokenize=False, add_generation_prompt=False, **kwargs)
        except Exception:
            return None
        at = probe.find(self.PLACEHOLDER)
        return self.tok.encode(probe[:at], add_special_tokens=False) if at > 0 else None

    def _finished(self, body, ids):
        """How many tokens of a new question's prompt are finished turns."""
        if (self.converse is not Conversation
                or [m["role"] for m in (body.get("messages") or [])[-2:]] != ["assistant", "user"]):
            return 0
        messages, tools, kwargs = self._request(body)
        head = self._head(messages[:-1], tools, kwargs)
        return len(head) if head and len(head) < len(ids) and ids[:len(head)] == head else 0

    def reasoning_open(self, ids):
        """The prompt itself opened a reasoning block (thinking templates)."""
        start, end = getattr(self.tok, "think_start", None), getattr(self.tok, "think_end", None)
        if not start or not end:
            return False
        a = tuple(self.tok.encode(start, add_special_tokens=False))
        b = tuple(self.tok.encode(end, add_special_tokens=False))
        def last(seq):      # from the end, where it usually is
            n = len(seq)
            return next((i for i in range(len(ids) - n, -1, -1)
                         if ids[i] == seq[0] and tuple(ids[i:i+n]) == seq), -1)
        return last(a) > last(b)

    def _brake(self, body, ids, limit):
        """What closes the reasoning of this answer, or None. Only the end mark is
        written: Qwen's own sentence before it ("Considering the limited time...")
        gave 23 right answers out of 35, the mark alone 25."""
        budget = body.get("thinking_token_budget")      # as vLLM calls it
        if budget is not None and (not isinstance(budget, int) or isinstance(budget, bool) or budget < 0):
            raise RequestError("thinking_token_budget deve essere un intero positivo")
        if not (self.brake or budget is not None) or not self.reasoning_open(ids):
            return None
        end = self.tok.think_end
        plain = "Reasoning effort is set to" in (getattr(self.tok, "chat_template", None) or "")
        encode = lambda text: self.tok.encode(text, add_special_tokens=False)
        ends = [encode(m) for m in (end, getattr(self.tok, "tool_call_start", None)) if m]
        if any(len(e) != 1 for e in ends):
            return None         # a marker of several tokens: not a Qwen
        return Brake(limit, encode(end if plain else f"\n{end}\n\n"),
                     [e[0] for e in ends], budget)

    def _stop_at(self, mark, new):
        """Where the reading of `new` tokens stops to save a point, or None.
        Qwen4's own format opens an answer as the history will show it, whatever
        the client does with the reasoning: the end of the prompt is as good a
        point, and one pass over the model instead of two takes half a second
        less at 131,072 tokens. A long message keeps its point: a client that
        left before the answer may go on without that opening."""
        own = "Reasoning effort is set to" in (getattr(self.tok, "chat_template", None) or "")
        return None if own and new <= self.ONE_PASS else mark

    def check(self, ids):
        """OpenAI's wording and code: clients match them to compact the history."""
        if len(ids) + 1 > self.context:
            raise RequestError(f"This model's maximum context length is {self.context} tokens. "
                               f"However, your messages resulted in {len(ids)} tokens. "
                               "Please reduce the length of the messages.",
                               code="context_length_exceeded")

    def _copies(self, body):
        """Tokens of the files the agent was shown (plain_files), the last one
        last. Kept from one request to the next."""
        if not (self.drafts and body.get("tools")):
            return ()
        kept, out = {}, []
        for m in normalize(body.get("messages") or [], blind):
            if m["role"] == "tool":
                text = m["content"]
                if text not in kept:
                    plain = self.plain.get(text)
                    if plain is None:
                        plain = plain_files(text)
                        plain = array("i", self.tok.encode(plain, add_special_tokens=False) if plain else ())
                    kept[text] = plain
                    out += plain
        self.plain = kept
        return out

    def generate(self, ids, max_tokens, body, mark=None, cut=None, ping=None):
        """Yield token ids; stops on end-of-turn tokens (not yielded) or length.
        With `ping`, also yields None after that many silent seconds. Closing
        the generator stops the worker after its current token. A prompt being
        read is finished first, so the same request sent again reuses it; a
        long one stops, or 480,000 tokens would hold every other chat for half
        an hour (_wanted)."""
        self.check(ids)
        max_tokens = min(max_tokens, self.context - len(ids))
        past, copies = self._finished(body, ids), self._copies(body)
        brake = self._brake(body, ids, max_tokens) if self.converse is Conversation else None
        self.braked = None
        out, cancel, left = queue.Queue(), threading.Event(), []

        def reading(*_):    # Qwen4 calls it after each layer of a prompt
            if left and not self._wanted(ids, left[0]):
                raise Unwanted

        def work():
            slot = None
            self.waiting.remove(ids)
            if cancel.is_set():
                return
            try:
                from .speculative import Drawn
                sampler = sampler_for(body)
                slot = self._pick(ids, cut)
                conv = slot["conv"]
                self.cached = max(0, conv.match(ids))
                # Stopping closes the session: not when it holds more than is left to read.
                if len(ids) - self.cached > max(LONG, self.cached):
                    slot["session"].progress = reading
                if self.cached < past:
                    conv.prompt(ids[:past])
                y = conv.prompt(ids, self._stop_at(mark, len(ids) - max(self.cached, past)))
                slot["session"].progress = None
                if cancel.is_set():
                    return
                if self.prefix_status not in (None, "chat"):
                    self.cached -= self.unread  # computed now, only saved for the next time
                if sampler is None or getattr(conv, "draws", False):
                    conv.sources = copies
                    answer = conv.generate(max_tokens, self.stop, drafts=self.drafts,
                                           **(dict(brake=brake) if brake else {}),
                                           **(dict(pick=Drawn(sampler, body.get("seed"))) if sampler else {}))
                    count = 0
                    try:
                        for token in answer:
                            count += 1
                            out.put(("token", token))
                            if cancel.is_set():
                                return out.put(("end", "stop"))
                    finally:
                        answer.close()  # record what the session holds
                        self.braked = brake and brake.why
                    return out.put(("end", "length" if count == max_tokens else "stop"))
                forced = []
                for i in range(max_tokens):
                    token = forced.pop(0) if forced else int(sampler((y - mx.logsumexp(y))[None]).item())
                    if token in self.stop:
                        return out.put(("end", "stop"))
                    out.put(("token", token))
                    if cancel.is_set():
                        return out.put(("end", "stop"))
                    if brake and not self.braked and brake.add(token):
                        self.braked, forced = brake.why, list(brake.closing)
                    if i + 1 < max_tokens:
                        y = conv.step(token)
                out.put(("end", "length"))
            except RequestError as exc:
                out.put(("error", exc))
            except BaseException as exc:
                # A failed step closes the session: start a fresh one for the next request.
                try:
                    if slot is not None:
                        self._open(slot, keep=False)
                finally:
                    out.put(("error", exc))

        def turn():
            try:
                work()
            finally:
                self._later()

        self.waiting.append(ids)
        self.worker.submit(turn)
        try:
            while True:
                try:
                    kind, value = out.get(timeout=ping)
                except queue.Empty:
                    yield None
                    continue
                if kind == "token":
                    yield value
                elif kind == "end":
                    self.finish = value
                    return
                else:
                    raise value
        finally:
            left.append(time.monotonic())
            cancel.set()

    def _wanted(self, ids, left):
        """Is a prompt worth reading to the end, now that its client has left?
        Yes if the request in line goes on from it; with no request in line,
        for GRACE seconds: agents send the same one again after an error."""
        if line := list(self.waiting):
            half = len(ids) // 2
            return any(other[:half] == ids[:half] for other in line)
        return time.monotonic() - left < GRACE


def sampler_for(body):
    """Runs on the MLX worker: the seed and sampler state live there."""
    temp = float(body.get("temperature") or 0.0)
    if temp < 0:
        raise RequestError("Temperatura negativa")
    if temp == 0:
        return None
    if body.get("seed") is not None:
        mx.random.seed(int(body["seed"]))
    from mlx_lm.sample_utils import make_sampler
    return make_sampler(temp, top_p=float(body.get("top_p") or 0.0),
                        min_p=float(body.get("min_p") or 0.0), top_k=int(body.get("top_k") or 0))


_CLOSE, _HIDDEN = "</parameter>", "\ue0f2"
_AFTER = re.compile(r"\s*(?:</function>\s*$|<parameter=([^\s<>]+)>)")


def _hide(text, tools):
    """Qwen's calls end a value with </parameter>, and MLX-LM stops at the first
    one: a file with that word in it was written cut there, without a warning.
    A real one comes before the end of the call or a parameter still to give.
    A model may also give a parameter the tool does not have: that is a real end
    too, unless a parameter was opened inside the value, as in a file about
    calls. Taken for text it became part of the value: a file name with a
    script in it, at every try.
    The others are hidden from the parser, and parse_tools puts them back."""
    name = re.match(r"\s*<function=([^\s<>]+)>", text)
    if not name or _HIDDEN in text:
        return text
    known = next(((t["function"].get("parameters") or {}).get("properties") for t in tools or []
                  if (t.get("function") or {}).get("name") == name[1]), None)
    first = re.compile(r"\s*<parameter=([^\s<>]+)>").match(text, name.end())
    seen, out, start = {first[1]} if first else set(), [], 0
    began = first.end() if first else 0
    while (at := text.find(_CLOSE, start)) >= 0:
        end = at + len(_CLOSE)
        after = _AFTER.match(text, end)
        inside = text.count("<parameter=", began, at) > text.count(_CLOSE, began, at)
        real = after and (after[1] is None or after[1] not in seen and
                          (not known or after[1] in known or not inside))
        if real and after[1]:
            seen.add(after[1])
            began = after.end()
        out += text[start:at], _CLOSE if real else _HIDDEN
        start = end
    return "".join(out) + text[start:]


def _show(value):
    if isinstance(value, str):
        return value.replace(_HIDDEN, _CLOSE)
    if isinstance(value, list):
        return [_show(v) for v in value]
    if isinstance(value, dict):
        return {_show(k): _show(v) for k, v in value.items()}
    return value


def _type(schema, defs, depth=0):
    """One JSON type for a parameter, or None when its schema leaves a choice."""
    if not isinstance(schema, dict) or depth > 8:
        return None
    if ref := schema.get("$ref"):
        return _type(defs.get(str(ref).rsplit("/", 1)[-1]), defs, depth+1)
    kinds = schema.get("type")
    if kinds is None:
        if some := schema.get("anyOf") or schema.get("oneOf") or schema.get("allOf"):
            kinds = [_type(x, defs, depth+1) for x in some]
        elif values := schema.get("enum") or ("const" in schema and [schema["const"]]):
            kinds = [{bool: "boolean", int: "integer", float: "number", str: "string",
                      type(None): "null"}.get(type(v)) for v in values]
    kinds = {kinds} if isinstance(kinds, str) else set(kinds or [None])
    if len(kinds) > 1:
        kinds.discard("null")
    if kinds == {"integer", "number"}:
        return "number"
    return kinds.pop() if len(kinds) == 1 else None


def _typed(tools):
    """The tools with one plain type for each parameter. MLX-LM's parser reads
    only "type": a number that may be missing, which Pydantic and many MCP
    servers write as anyOf, reached the agent as text and was refused."""
    out = []
    for tool in tools or []:
        func = tool.get("function") or {}
        schema = func.get("parameters") or {}
        if not isinstance(schema.get("properties"), dict):
            out.append(tool)
            continue
        defs = {**(schema.get("definitions") or {}), **(schema.get("$defs") or {})}
        plain = {}
        for name, value in schema["properties"].items():
            kind = _type(value, defs)
            plain[name] = ({"type": kind} if kind else value if not isinstance(value, dict)
                           else {k: v for k, v in value.items() if k != "type"})
        out.append({**tool, "function": {**func, "parameters": {**schema, "properties": plain}}})
    return out or None


def parse_tools(tok, blocks, tools):
    calls, typed = [], _typed(tools)
    for text in blocks:
        hidden = _hide(text, tools)
        try:
            parsed = tok.tool_parser(hidden, typed)
        except (ValueError, KeyError, json.JSONDecodeError):
            # A value that does not fit its type, as "ten" for a number: the
            # agent gets it as written, and its refusal tells the model what to
            # correct. Dropped, the turn ended without a word.
            try:
                parsed = tok.tool_parser(hidden, None) if typed and "</function>" in hidden else None
            except (ValueError, KeyError, json.JSONDecodeError):
                parsed = None
            if parsed is None:
                continue  # truncated or malformed: dropped, as MLX-LM does
        for call in parsed if isinstance(parsed, list) else [parsed]:
            call = _show(call) if hidden != text else dict(call)
            args = call.get("arguments", {})
            calls.append(dict(id=call.pop("id", None) or f"call_{uuid.uuid4().hex[:24]}",
                              type="function",
                              function=dict(name=call.get("name"),
                                            arguments=args if isinstance(args, str)
                                            else json.dumps(args, ensure_ascii=False))))
    return calls


class Turns:
    """One request at a time, in order, except that a small request without
    tools gives way to an agent at work. OpenCode asks for a session title next
    to the first message: served in between, it delayed the agent's next step
    by 10-14 s on Qwen4 (results/avvio-23dec/tempi.log). A summary of the
    history also has no tools, but it is long and the agent waits for it."""
    SMALL = 8000      # characters of messages
    IDLE = 3.0        # after an answer, before a side request may start
    TOOL = 60.0       # after a tool call: the agent is running it and will be back
    LONGEST = 240.0   # a side request never waits more than this

    def __init__(self):
        self.ready = threading.Condition()
        # arrival order; the held ones among them; agents waiting or served
        self.queue, self.held = [], set()
        self.busy, self.agents, self.quiet = False, 0, 0.0

    def side(self, body):
        return not body.get("tools") and len(json.dumps(body.get("messages") or [])) < self.SMALL

    def enter(self, body, gone=lambda: False):
        """Waits for the turn. False if the client left in the meantime."""
        me, agent, side = object(), bool(body.get("tools")), self.side(body)
        limit = time.monotonic() + self.LONGEST
        with self.ready:
            self.queue.append(me)
            self.agents += agent
            try:
                while True:
                    now = time.monotonic()
                    held = side and now < limit and (self.agents or now < self.quiet)
                    first = next(q for q in self.queue if q is me or q not in self.held)
                    if not self.busy and not held and first is me:
                        self.busy = True
                        return True
                    if side:
                        self.held.add(me) if held else self.held.discard(me)
                    self.ready.wait(0.25 if side else 1.0)
                    if gone():
                        self.agents -= agent
                        return False
            finally:
                self.queue.remove(me)
                self.held.discard(me)
                self.ready.notify_all()

    def leave(self, body, finish=None):
        with self.ready:
            self.busy = False
            if body.get("tools"):
                self.agents -= 1
                self.quiet = time.monotonic() + (self.TOOL if finish == "tool_calls" else self.IDLE)
            self.ready.notify_all()


def make_handler(engine, api_key=None, stats=False):
    turns = Turns()

    class Handler(BaseHTTPRequestHandler):
        server_version = "Orion"
        dialect = "chat"

        def log_message(self, *args):
            pass  # never log prompts, paths or clients

        def _json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status, message, code="invalid_request_error"):
            self._json(status, dialects.failure(self.dialect, status, message, code))

        def _send(self, data):
            self.wfile.write(data)
            self.wfile.flush()

        def _fail(self, status, message, code):
            """Once a stream has answered 200, an error can only be an event."""
            try:
                if not self.streaming:
                    return self._error(status, message, code)
                self.reply.broken(message, code)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _authorized(self):
            if api_key is None:
                return True
            if api_key in (self.headers.get("x-api-key"), (self.headers.get("Authorization") or "").removeprefix("Bearer ")):
                return True
            self._error(401, "Chiave API non valida", "invalid_api_key")
            return False

        def do_HEAD(self):      # Claude Code opens its connection with one
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            if not self._authorized():
                return
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                names = [engine.name]
                if getattr(engine.tok, "has_thinking", False):
                    names.append(engine.name + "-nothink")  # same model, no reasoning
                self._json(200, dict(object="list", data=[dict(
                    id=n, object="model", created=0, owned_by="orion",
                    context_length=engine.context) for n in names]))
            elif self.path.rstrip("/") in ("/health", "/v1/health"):
                self._json(200, dict(status="ok"))
            else:
                self._error(404, "Percorso sconosciuto", "not_found")

        def do_POST(self):
            dialect = dialects.route(self.path)
            self.dialect = dialect or "chat"
            if not self._authorized():
                return
            if dialect is None:
                return self._error(404, "Percorso sconosciuto", "not_found")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._error(400, "Corpo JSON non valido")
            try:
                body, self.names = dialects.convert(dialect, body)
            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                return self._error(400, f"Richiesta non valida: {exc}")
            if not turns.enter(body, self._gone):
                return
            self.result = {}
            try:
                self._serve(body)
            finally:
                turns.leave(body, self.result.get("finish"))

        def _gone(self):
            """The client closed the connection while waiting."""
            try:
                return bool(select.select([self.connection], [], [], 0)[0]
                            and not self.connection.recv(1, socket.MSG_PEEK))
            except OSError:
                return True

        def _serve(self, body):
            with engine.lock:
                self.result, self.streaming = dict(error=None), False
                start = time.time()
                try:
                    self._chat(body)
                except RequestError as exc:
                    self.result["error"] = exc.code
                    self._fail(exc.status, str(exc), exc.code)
                except (BrokenPipeError, ConnectionResetError):
                    self.result["error"] = "client_closed"  # tokens so far stay in the conversation
                except Exception as exc:
                    self.result["error"] = type(exc).__name__
                    self._fail(500, "Errore interno del motore", "server_error")
                finally:
                    if stats:
                        # Numbers only: never the prompt or the answer.
                        print(json.dumps(dict(self.result, seconds=round(time.time() - start, 1),
                                              slots=len(engine.slots))),
                              file=sys.stderr, flush=True)

        def _chat(self, body):
            aside, asked = engine.aside(body), body
            body = engine.recollect(body, search=not aside)
            ids, tools, mark, cut = engine.render(body)
            engine.check(ids)
            if float(body.get("temperature") or 0.0) < 0:
                raise RequestError("Temperatura negativa")
            asked_for = body.get("max_completion_tokens") or body.get("max_tokens")
            limit = asked_for or ANSWER
            make = dialects.reply(self.dialect)
            own = body.get("thinking_token_budget")
            if engine.brake and (make.capped or not asked_for and own is None):
                effort = body.get("reasoning_effort") or (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
                most = REASONING.get(EFFORTS.get(effort, EFFORT), REASONING["low"])
                body = dict(body, thinking_token_budget=min(own or most, most))
            if int(limit) < 1:
                raise RequestError("max_tokens deve essere positivo")
            stops = body.get("stop") or []
            stops = [stops] if isinstance(stops, str) else list(stops)
            stream = bool(body.get("stream"))
            reply = self.reply = make(self._send, self._json, engine.name, stream, len(ids), names=self.names)
            reply.usage = bool((body.get("stream_options") or {}).get("include_usage"))
            parser = engine.stream(engine.tok, reasoning=engine.reasoning_open(ids))
            over = mark_loops(normalize(body.get("messages") or [], blind))[1] == "stop"
            self.result.update(prompt=len(ids), tools=len(tools or []))
            tokens = engine.generate(ids, int(limit), body, mark, cut, ping=PING)
            content, reasoning, blocks, count = "", "", [], 0
            finish = stopped = None

            if stream:
                self.streaming = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
            reply.start()

            def emit(events):
                nonlocal content, reasoning, finish, stopped
                for kind, text in events:
                    if kind == "content":
                        if stops:
                            # Stop sequences end the answer; the text after them is dropped.
                            joined = content + text
                            cut, which = min(((joined.find(s), s) for s in stops if s and s in joined), default=(-1, None))
                            if cut >= 0:
                                stopped = which
                                text = joined[len(content):cut] if cut > len(content) else ""
                                finish = "stop"
                        content += text
                        if stream and text:
                            reply.text(text)
                    elif kind == "reasoning":
                        reasoning += text
                        if stream:
                            reply.thought(text)
                    else:
                        blocks.append(text)
                        if stream:
                            for call in parse_tools(engine.tok, [text], tools):
                                reply.call(call)
                    if finish:
                        return

            try:
                for token in tokens:
                    if token is None:
                        if stream:
                            # Keeps the client waiting and notices one that left.
                            reply.ping()
                        elif self._gone():
                            raise BrokenPipeError
                        continue
                    count += 1
                    emit(parser.add(token))
                    if over and parser.state == "tool":     # it would go round once more
                        emit([("content", ("\n\n" if content.strip() else "") + ENDED)])
                        finish = "stop"
                    if finish:
                        break
            finally:
                tokens.close()
            if not finish:
                emit(parser.close())
                finish = getattr(engine, "finish", "stop")
            calls = parse_tools(engine.tok, blocks, tools) if blocks else []
            if calls and finish == "stop":
                finish = "tool_calls"
            if finish != "tool_calls" and not aside:
                engine.prepare(body, content)
                engine.remember(asked, content)
            elif finish != "tool_calls":
                engine.remember(asked, content, aside=True)
            self.result.update(cached=getattr(engine, "cached", 0), completion=count,
                               prefix=engine.prefix_status, recalled=engine.recalled,
                               finish=finish, tool_calls=len(calls),
                               braked=getattr(engine, "braked", None))
            reply.end(finish, content, reasoning, calls, count, getattr(engine, "cached", 0), stopped)

    return Handler


def open_archive(args, model):
    if not args.chats:
        return None
    from .archive import Archive
    return Archive(args.chats, model)


def open_memory(args):
    if not args.memory:
        return None
    from .memory import Memory
    from .semantic import check_install
    try:
        check_install()
    except FileNotFoundError:
        return None     # optional models, docs/memoria.md
    return Memory(args.memory)


def load(args):
    if args.model == "glimmer":
        from .glimmer_chat import load as load_glimmer
        engine = load_glimmer(args.context or 32768, slots=args.slots, chats=args.chats)
        engine.memory = open_memory(args)
        return engine
    from mlx_lm.utils import load_tokenizer
    if args.model == "qwen4":
        from .qwen4_run import Qwen4, chat_template, find_local
        tok, path = load_tokenizer(Path(".models/qwen-tokenizer")), args.gguf or find_local()
        from . import qwen4_chat
        if qwen4_chat.EFFORT in (chat_template(path) or ""):
            tok = qwen4_chat.ChatTokenizer(tok, ".models/qwen-tokenizer/tokenizer.json")
            tok.sight = Sight.find()
        live = []
        # Saved chats and prefixes belong to these very weights.
        model = (path, args.variant) if args.variant else path
        prefixes = args.prefix_cache and dict(directory=args.prefix_cache, model=model,
                                               minimum=args.prefix_min)

        def build():
            # context None: grow on demand up to the native window.
            # Conversations share the weights and the expert cache; each has its own KV.
            live[:] = [m for m in live if m.cache is not None]
            m = (live[0].sibling(args.context) if live else
                 Qwen4(path, args.context, memory_gib=args.memory_gib,
                       packed_reuse=args.packed_reuse, global_experts=args.global_experts,
                       variant=args.variant))
            m.shared["sight"] = getattr(tok, "sight", None)
            if args.drafts and not m.draft:
                from .qwen4_dflash import attach
                attach(m)
            live.append(m)
            return m
        return Engine(build, tok, args.context or 1 << 20, "orion-qwen4", stop=(248044, 248046),
                      slots=args.slots, prefixes=prefixes, drafts=args.drafts, brake=args.brake,
                      archive=open_archive(args, model), memory=open_memory(args))
    from .adapter import Session
    from .model import load_local
    model, tok = load_local(Path(".models") / args.model, loops=args.loops)
    page, ram = PAGES[args.model]
    window = model.args.max_position_embeddings
    context = window if args.context is None else min(args.context, window)
    build = lambda: Session(model, context_limit=None if args.context is None else context, page_tokens=page, ram_bytes=ram << 20,
                            disk_bytes="auto", workspace_bytes="auto", lookahead=True,
                            reuse_bytes="auto", spill_hidden=True, directory=args.directory)
    prefixes = args.prefix_cache and dict(directory=args.prefix_cache,
                                          model=Path(".models") / args.model,
                                          minimum=args.prefix_min)
    return Engine(build, tok, context, f"orion-{args.model}", slots=args.slots,
                  prefixes=prefixes, brake=False,     # measured on Qwen4 only
                  drafts=args.drafts and args.model != "qwen3moe",
                  archive=open_archive(args, Path(".models") / args.model), memory=open_memory(args))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=("smol", "llama8", "defiant", "dory", "qwen3moe", "qwen4", "glimmer"),
                        default="defiant")
    parser.add_argument("--context", type=int,
                        help="token massimi per conversazione (predefinito: cresce fino alla "
                             "finestra del modello e allo spazio SSD)")
    parser.add_argument("--host", default="127.0.0.1", help="solo questo Mac, predefinito")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--api-key", help="richiedi 'Authorization: Bearer CHIAVE'")
    parser.add_argument("--memory-gib", type=int, default=8,
                        help="budget Qwen4 (8 predefinito: docs/qwen4.md, Budget e velocità)")
    parser.add_argument("--variant", type=Path, help="Qwen4: GGUF con le sole matrici diverse di un altro modello della famiglia")
    parser.add_argument("--gguf", type=Path, help="Qwen4: un altro file con la stessa struttura, Q4_K_M")
    parser.add_argument("--loops", type=int, choices=(1, 2, 3, 4),
                        help="Dory: giri degli strati centrali per ogni token (2 predefinito, 4 il più accurato)")
    parser.add_argument("--global-experts", action="store_true", help="LRU globale Qwen4 sperimentale")
    parser.add_argument("--packed-reuse", action="store_true",
                        help="Qwen4, riuso delle pagine miste compresse fuori dal mirror")
    parser.add_argument("--directory", default=".", help="volume per il file KV temporaneo")
    parser.add_argument("--slots", type=int, default=2,
                        help="conversazioni tenute aperte insieme (Qwen4: sempre 1)")
    parser.add_argument("--prefix-cache", type=Path,
                        default=Path.home() / "Library/Caches/Orion/prefixes",
                        help="cartella privata dove restano i prompt di sistema degli agenti")
    parser.add_argument("--no-prefix-cache", dest="prefix_cache", action="store_const", const=None,
                        help="non salvare i prompt di sistema su disco")
    parser.add_argument("--chats", type=Path, default=Path.home() / "Library/Caches/Orion/chats",
                        help="cartella privata dove restano le conversazioni, non cifrate, "
                             "per riprenderle dopo un riavvio")
    parser.add_argument("--no-chats", dest="chats", action="store_const", const=None,
                        help="non salvare le conversazioni su disco")
    parser.add_argument("--memory", type=Path, default=Path.home() / "Library/Caches/Orion/memory",
                        help="cartella privata con i testi delle conversazioni, non cifrati, "
                             "da cui una domanda può ricevere brani di altre chat")
    parser.add_argument("--no-memory", dest="memory", action="store_const", const=None,
                        help="non ricordare i testi e non collegare le conversazioni")
    parser.add_argument("--prefix-min", type=int, default=256,
                        help="token minimi del prompt di sistema da salvare")
    parser.add_argument("--no-drafts", dest="drafts", action="store_false",
                        help="non proporre testo già presente nella conversazione")
    parser.add_argument("--no-brake", dest="brake", action="store_false",
                        help="Qwen4: non chiude i ragionamenti che si ripetono o che non lascerebbero posto alla risposta")
    parser.add_argument("--with-parent", action="store_true",
                        help="chiudi il server quando termina il processo che lo ha avviato")
    parser.add_argument("--stats", action="store_true",
                        help="una riga di numeri per richiesta su stderr (mai testi)")
    args = parser.parse_args()
    if args.global_experts and (args.model != "qwen4" or not args.memory_gib):
        parser.error("--global-experts richiede Qwen4 con --memory-gib")
    if args.loops and args.model != "dory":
        parser.error("--loops richiede --model dory")
    if args.variant and (args.model != "qwen4" or not args.variant.is_file()):
        parser.error("--variant richiede --model qwen4 e un file che esiste")
    if args.gguf and (args.model != "qwen4" or not args.gguf.is_file()):
        parser.error("--gguf richiede --model qwen4 e un file che esiste")
    if args.packed_reuse and args.model != "qwen4":
        parser.error("--packed-reuse richiede --model qwen4")
    if args.context is not None and args.context < 256:
        parser.error("Contesto troppo piccolo")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        if not args.api_key:
            parser.error("Fuori da questo Mac serve --api-key")
        args.memory = None  # it would mix the conversations of different people
    mx.set_cache_limit(128 << 20)
    engine = load(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.api_key, args.stats))
    print(json.dumps(dict(model=engine.name, context=engine.context,
                          url=f"http://{args.host}:{args.port}/v1")), file=sys.stderr, flush=True)
    def stop(*_):
        raise KeyboardInterrupt
    # A process started in the background by a shell ignores Ctrl-C's signal.
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if args.with_parent:
        def watch(parent=os.getppid()):
            while os.getppid() == parent:
                time.sleep(1)
            os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=watch, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    from .budget import give_back_freed_memory
    give_back_freed_memory()
    main()

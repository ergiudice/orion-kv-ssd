"""The three ways a program may talk to the server, over one engine.

OpenAI's chat completions is the one the engine works with. Claude Code speaks
Anthropic's Messages (POST /v1/messages), Codex OpenAI's Responses (POST
/v1/responses): their requests are rewritten here as chat completions, and the
answer is written back in the words of whoever asked. Nothing else changes, so
the conversation, its copies and its limits are the same for all three.

The reasoning goes back to the program and returns with the next request, as a
conversation saved by Orion expects: without it every turn would be read again.
Codex leaves plain reasoning out of its history and keeps only the encrypted
one, so there it travels as base64. It is not a secret: it never leaves this Mac.

Formats: Anthropic's Messages API and Claude Code's gateway guide
(code.claude.com/docs/en/llm-gateway-protocol), and what Codex sends and reads
(codex-rs/codex-api/src/sse/responses.rs, Apache-2.0). No code was taken."""
import base64
import json
import time
import uuid

ROUTES = {"/v1/chat/completions": "chat", "/chat/completions": "chat",
          "/v1/messages": "messages", "/messages": "messages",
          "/v1/responses": "responses", "/responses": "responses"}


def route(path):
    """Which of the three a path belongs to, or None. Claude Code adds ?beta=true."""
    return ROUTES.get(path.partition("?")[0].rstrip("/"))


def _parts(content):
    if isinstance(content, str):
        return [dict(type="text", text=content)]
    if content is None:
        return []
    if not isinstance(content, list) or any(not isinstance(p, dict) for p in content):
        raise ValueError("Contenuto non valido")
    return content


def _join(parts):
    """Chat content: one text, or the list when there are images."""
    if any(p["type"] != "text" for p in parts):
        return parts
    return "\n".join(p["text"] for p in parts)


def _effort(body, value):
    if value:
        body["reasoning_effort"] = str(value)


# Anthropic's Messages

def _seen(part):
    """A block of a message as a part of a chat message."""
    kind = part.get("type")
    if kind == "text":
        return dict(type="text", text=part.get("text") or "")
    source = part.get("source") or {}
    if kind == "image":
        url = (f"data:{source.get('media_type')};base64,{source.get('data')}"
               if source.get("type") == "base64" else source.get("url") or "")
        return dict(type="image_url", image_url=dict(url=url))
    if kind == "document" and source.get("type") == "text":
        return dict(type="text", text=source.get("data") or "")
    if kind == "tool_reference":
        return dict(type="text", text=f"Tool {part.get('tool_name')} is available")
    raise ValueError(f"Contenuto non supportato: {kind}")


def from_messages(data):
    """A Messages request as a chat completions one."""
    out = []
    system = [p.get("text") or "" for p in _parts(data.get("system"))]
    # Claude Code signs its system prompt: Anthropic's server takes the line out,
    # and here it would make every new conversation read the whole prompt again.
    if system and system[0].startswith("x-anthropic-billing-header"):
        system = system[1:]
    if system:
        out.append(dict(role="system", content="\n\n".join(system)))
    for m in data.get("messages") or []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system"):
            raise ValueError("Messaggio non valido")
        parts = _parts(m.get("content"))
        if m["role"] == "assistant":
            turn = dict(role="assistant", content="".join(p.get("text") or "" for p in parts if p.get("type") == "text"))
            thought = "".join(p.get("thinking") or "" for p in parts if p.get("type") == "thinking")
            if thought:
                turn["reasoning_content"] = thought
            calls = [dict(id=p.get("id"), type="function", function=dict(
                name=p.get("name"), arguments=json.dumps(p.get("input") or {}, ensure_ascii=False)))
                for p in parts if p.get("type") == "tool_use"]
            if calls:
                turn["tool_calls"] = calls
            out.append(turn)
            continue
        rest = []
        for p in parts:
            if p.get("type") == "tool_result":
                out.append(dict(role="tool", tool_call_id=p.get("tool_use_id"),
                                content=_join([_seen(x) for x in _parts(p.get("content"))])))
            else:
                rest.append(_seen(p))
        # Reminders that the program adds after a result are not the user
        # speaking: as a message of theirs they would hide an agent going round
        # in circles (server.mark_loops).
        if (rest and out and out[-1]["role"] == "tool" and isinstance(out[-1]["content"], str)
                and any(p.get("type") == "tool_result" for p in parts)
                and all(p["type"] == "text" and p["text"].lstrip().startswith("<system-reminder>") for p in rest)):
            out[-1]["content"] += "\n\n" + _join(rest)
        elif rest:
            out.append(dict(role=m["role"], content=_join(rest)))
    body = {k: data[k] for k in ("model", "max_tokens", "temperature", "top_p", "top_k", "stream")
            if data.get(k) is not None}
    body |= dict(messages=out, stop=data.get("stop_sequences") or [])
    # Tools without a schema run on Anthropic's servers.
    tools = [dict(type="function", function=dict(name=t.get("name"), description=t.get("description") or "",
                                                 parameters=t["input_schema"]))
             for t in data.get("tools") or [] if isinstance(t, dict) and t.get("input_schema")]
    if tools:
        body["tools"] = tools
    thinking = data.get("thinking") or {}
    _effort(body, "none" if thinking.get("type") == "disabled" else (data.get("output_config") or {}).get("effort"))
    if thinking.get("budget_tokens"):
        body["thinking_token_budget"] = thinking["budget_tokens"]
    return body, {}


# OpenAI's Responses

def _content(content):
    out = []
    for p in _parts(content):
        kind = p.get("type")
        if kind in ("text", "input_text", "output_text", "refusal"):
            out.append(dict(type="text", text=p.get("text") or p.get("refusal") or ""))
        elif kind == "input_image":
            out.append(dict(type="image_url", image_url=dict(url=p.get("image_url") or "")))
        else:
            raise ValueError(f"Contenuto non supportato: {kind}")
    return _join(out)


def _flat(space, name):
    """Chat completions has no groups of tools: the group goes in the name."""
    return name if not space else f"{space}{name}" if space.endswith("__") else f"{space}__{name}"


def _declare(tools, out, names, space=None):
    for t in tools or []:
        kind, name = t.get("type"), t.get("name")
        if kind == "namespace":
            _declare(t.get("tools"), out, names, name)
        elif kind in ("function", "custom"):
            flat, about = _flat(space, name), t.get("description") or ""
            schema = t.get("parameters") or dict(type="object", properties={})
            if kind == "custom":        # free text, sometimes with its grammar
                rules = (t.get("format") or {}).get("definition")
                about += f"\n\nThe input follows this grammar:\n{rules}" if rules else ""
                schema = dict(type="object", properties=dict(input=dict(type="string")), required=["input"])
            if flat not in names:
                names[flat] = kind, space, name
                out.append(dict(type="function", function=dict(name=flat, description=about, parameters=schema)))


def _hide(text):
    return "orion:" + base64.b64encode(text.encode()).decode()


def _reasoning(item):
    kept = item.get("encrypted_content") or ""
    if kept.startswith("orion:"):
        try:
            return base64.b64decode(kept[6:], validate=True).decode()
        except ValueError:
            return ""
    return "".join(p.get("text") or "" for p in item.get("content") or item.get("summary") or [])


def from_responses(data):
    """A Responses request as a chat completions one, and the tools' own names."""
    if data.get("previous_response_id"):
        raise ValueError("previous_response_id non supportato: invia tutta la conversazione")
    out, tools, names = [], [], {}
    _declare(data.get("tools"), tools, names)
    if data.get("instructions"):
        out.append(dict(role="system", content=data["instructions"]))
    given = data.get("input")
    turn = None         # the assistant's message being put together
    for item in [dict(role="user", content=given)] if isinstance(given, str) else given or []:
        if not isinstance(item, dict):
            raise ValueError("Messaggio non valido")
        kind, role = item.get("type") or "message", item.get("role")
        mine = kind in ("reasoning", "function_call", "custom_tool_call") or kind == "message" and role == "assistant"
        # A new answer starts at a reasoning that follows something already said.
        if mine and (turn is None or kind == "reasoning" and (turn["content"] or turn.get("tool_calls"))):
            turn = dict(role="assistant", content="")
            out.append(turn)
        if kind == "message" and role == "assistant":
            turn["content"] += _content(item.get("content"))
        elif kind == "reasoning":
            turn["reasoning_content"] = turn.get("reasoning_content", "") + _reasoning(item)
        elif kind in ("function_call", "custom_tool_call"):
            arguments = (item.get("arguments") or "{}" if kind == "function_call" else
                         json.dumps(dict(input=item.get("input") or ""), ensure_ascii=False))
            turn.setdefault("tool_calls", []).append(dict(id=item.get("call_id"), type="function", function=dict(
                name=_flat(item.get("namespace"), item.get("name")), arguments=arguments)))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            turn = None
            result = item.get("output")
            out.append(dict(role="tool", tool_call_id=item.get("call_id"), content=_content(result)))
        elif kind == "message" and role in ("user", "system", "developer"):
            turn = None
            out.append(dict(role=role, content=_content(item.get("content"))))
        elif kind == "additional_tools":
            _declare(item.get("tools"), tools, names)
        # Anything else (web searches, compactions) happened on OpenAI's servers.
    body = {k: data[k] for k in ("model", "temperature", "top_p", "stream") if data.get(k) is not None}
    body["messages"] = out
    if data.get("max_output_tokens"):
        body["max_tokens"] = data["max_output_tokens"]
    if tools:
        body["tools"] = tools
    _effort(body, (data.get("reasoning") or {}).get("effort"))
    return body, names


# The answers

class Reply:
    """One answer on its way to the program: text, reasoning and calls as they
    come, then the end. `send` writes bytes, `whole` a complete JSON answer."""
    capped = False      # the format always asks for a limit: it is not a choice

    def __init__(self, send, whole, model, stream, prompt, names=None):
        self.send, self.whole, self.model, self.stream = send, whole, model, stream
        self.prompt, self.names, self.created = prompt, names or {}, int(time.time())

    def event(self, payload, name=None):
        head = f"event: {name}\n" if name else ""
        self.send((head + "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode())

    def ping(self):
        self.send(b": orion\n\n")

    def start(self):
        pass


class Chat(Reply):
    usage = False       # a last event with the numbers, when asked for
    index = 0

    def _chunk(self, delta, reason=None):
        self.event(dict(id=self.id, object="chat.completion.chunk", created=self.created, model=self.model,
                        choices=[dict(index=0, delta=delta, finish_reason=reason)]))

    def start(self):
        self.id = f"chatcmpl-{uuid.uuid4().hex}"
        if self.stream:
            self._chunk(dict(role="assistant", content=""))

    def text(self, text):
        self._chunk(dict(content=text))

    def thought(self, text):
        self._chunk(dict(reasoning_content=text, reasoning=text))

    def call(self, call):
        self._chunk(dict(tool_calls=[dict(call, index=self.index)]))
        self.index += 1

    def end(self, finish, content, reasoning, calls, count, cached, stopped=None):
        usage = dict(prompt_tokens=self.prompt, completion_tokens=count, total_tokens=self.prompt + count,
                     prompt_tokens_details=dict(cached_tokens=cached))
        if self.stream:
            self._chunk({}, finish)
            if self.usage:
                self.event(dict(id=self.id, object="chat.completion.chunk", created=self.created,
                                model=self.model, choices=[], usage=usage))
            return self.send(b"data: [DONE]\n\n")
        message = dict(role="assistant", content=content or None)
        if reasoning:
            message["reasoning_content"] = message["reasoning"] = reasoning
        if calls:
            message["tool_calls"] = calls
        self.whole(200, dict(id=self.id, object="chat.completion", created=self.created, model=self.model,
                             usage=usage, choices=[dict(index=0, message=message, finish_reason=finish)]))

    def broken(self, message, code):
        self.event(dict(error=dict(message=message, type=code, code=code)))
        self.send(b"data: [DONE]\n\n")


class Blocks(Reply):
    """Answers made of blocks one after the other, each opened and closed."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.kind, self.held, self.blocks = None, "", []

    def _to(self, kind):
        if self.kind != kind:
            self._shut()
            self.kind = kind
            self.opened(kind)

    def _shut(self):
        if self.kind:
            self.blocks.append(self.closed(self.kind, self.held))
        self.kind, self.held = None, ""

    def _add(self, kind, text):
        # Line ends between a reasoning and a call are not a text of their own.
        if self.kind != kind and not text.strip():
            return
        self._to(kind)
        self.held += text
        self.more(kind, text)

    def text(self, text):
        self._add("text", text)

    def thought(self, text):
        self._add("thought", text)

    def call(self, call):
        self._shut()
        self.blocks.append(self.called(call))

    def _all(self, reasoning, content, calls):
        """The blocks of an answer given in one piece."""
        if reasoning:
            self.thought(reasoning)
        if content:
            self.text(content)
        for call in calls:
            self.call(call)


class Messages(Blocks):
    capped = True

    def event(self, payload):
        if self.stream:
            super().event(payload, payload["type"])

    def ping(self):
        self.event(dict(type="ping"))

    def start(self):
        self.id = f"msg_{uuid.uuid4().hex[:24]}"
        self.event(dict(type="message_start", message=self._message([], None, None, self._usage(0, 0))))

    def _usage(self, count, cached):
        return dict(input_tokens=self.prompt - cached, cache_creation_input_tokens=0,
                    cache_read_input_tokens=cached, output_tokens=count)

    def _message(self, content, why, stopped, usage):
        return dict(id=self.id, type="message", role="assistant", model=self.model, content=content,
                    stop_reason=why, stop_sequence=stopped, usage=usage)

    def _start(self, block):
        self.event(dict(type="content_block_start", index=len(self.blocks), content_block=block))

    def _delta(self, **delta):
        self.event(dict(type="content_block_delta", index=len(self.blocks), delta=delta))

    def _stop(self):
        self.event(dict(type="content_block_stop", index=len(self.blocks)))

    def opened(self, kind):
        self._start(dict(type="text", text="") if kind == "text" else
                    dict(type="thinking", thinking="", signature=""))

    def more(self, kind, text):
        self._delta(**(dict(type="text_delta", text=text) if kind == "text" else
                       dict(type="thinking_delta", thinking=text)))

    def closed(self, kind, held):
        if kind == "thought":
            self._delta(type="signature_delta", signature="orion")
        self._stop()
        return dict(type="text", text=held) if kind == "text" else dict(type="thinking", thinking=held,
                                                                        signature="orion")

    def called(self, call):
        func, name = call["function"], call["function"]["name"]
        block = dict(type="tool_use", id="toolu_" + call["id"].removeprefix("call_"), name=name, input={})
        self._start(block)
        self._delta(type="input_json_delta", partial_json=func["arguments"])
        self._stop()
        try:
            given = json.loads(func["arguments"] or "{}")
        except ValueError:
            given = {}
        return dict(block, input=given)

    def end(self, finish, content, reasoning, calls, count, cached, stopped=None):
        if not self.stream:
            self._all(reasoning, content, calls)
        self._shut()
        why = dict(tool_calls="tool_use", length="max_tokens").get(finish, "stop_sequence" if stopped else "end_turn")
        usage = self._usage(count, cached)
        if not self.stream:
            return self.whole(200, self._message(self.blocks, why, stopped, usage))
        self.event(dict(type="message_delta", delta=dict(stop_reason=why, stop_sequence=stopped), usage=usage))
        self.event(dict(type="message_stop"))

    def broken(self, message, code):
        self.event(failure("messages", 500, message, code))


class Responses(Blocks):
    number = 0

    def event(self, kind, **rest):
        if self.stream:
            super().event(dict(type=kind, sequence_number=self.number, **rest), kind)
            self.number += 1

    def start(self):
        self.id = f"resp_{uuid.uuid4().hex}"
        self.event("response.created", response=self._response("in_progress"))
        self.event("response.in_progress", response=self._response("in_progress"))

    def _response(self, status, usage=None, finish=None, error=None):
        # The finish comes last: ssd_kv/hub.py reads it from the end of the answer.
        return dict(id=self.id, object="response", created_at=self.created, status=status, model=self.model,
                    error=error, incomplete_details=dict(reason="max_output_tokens") if status == "incomplete" else None,
                    instructions=None, tools=[], tool_choice="auto", parallel_tool_calls=True,
                    output=self.blocks, usage=usage, metadata=dict(finish_reason=finish) if finish else {})

    def _item(self, status, kind, held=""):
        if kind == "text":
            return dict(id=self.item, type="message", role="assistant", status=status, content=[
                dict(type="output_text", text=held, annotations=[])] if status == "completed" else [])
        return dict(id=self.item, type="reasoning", summary=[], status=status, **(
            dict(content=[dict(type="reasoning_text", text=held)], encrypted_content=_hide(held))
            if status == "completed" else {}))

    def _at(self, **more):
        return dict(item_id=self.item, output_index=len(self.blocks), **more)

    def opened(self, kind):
        self.item = ("msg_" if kind == "text" else "rs_") + uuid.uuid4().hex
        self.event("response.output_item.added", output_index=len(self.blocks), item=self._item("in_progress", kind))
        if kind == "text":
            self.event("response.content_part.added",
                       **self._at(content_index=0, part=dict(type="output_text", text="", annotations=[])))

    def more(self, kind, text):
        self.event("response.output_text.delta" if kind == "text" else "response.reasoning_text.delta",
                   **self._at(content_index=0, delta=text))

    def closed(self, kind, held):
        if kind == "text":
            self.event("response.output_text.done", **self._at(content_index=0, text=held))
            self.event("response.content_part.done",
                       **self._at(content_index=0, part=dict(type="output_text", text=held, annotations=[])))
        else:
            self.event("response.reasoning_text.done", **self._at(content_index=0, text=held))
        item = self._item("completed", kind, held)
        self.event("response.output_item.done", output_index=len(self.blocks), item=item)
        return item

    def called(self, call):
        name, given = call["function"]["name"], call["function"]["arguments"]
        kind, space, own = self.names.get(name, ("function", None, name))
        custom = kind == "custom"
        if custom:
            try:
                given = str(json.loads(given)["input"])
            except (ValueError, KeyError, TypeError):
                pass
        self.item = ("ctc_" if custom else "fc_") + uuid.uuid4().hex
        field, stem = ("input", "custom_tool_call_input") if custom else ("arguments", "function_call_arguments")
        item = dict(id=self.item, type="custom_tool_call" if custom else "function_call", status="in_progress",
                    call_id=call["id"], name=own, **(dict(namespace=space) if space else {}), **{field: ""})
        self.event("response.output_item.added", output_index=len(self.blocks), item=item)
        self.event(f"response.{stem}.delta", **self._at(delta=given))
        self.event(f"response.{stem}.done", **self._at(**{field: given}))
        item = item | {"status": "completed", field: given}
        self.event("response.output_item.done", output_index=len(self.blocks), item=item)
        return item

    def end(self, finish, content, reasoning, calls, count, cached, stopped=None):
        if not self.stream:
            self._all(reasoning, content, calls)
        self._shut()
        status = "incomplete" if finish == "length" else "completed"
        answer = self._response(status, dict(
            input_tokens=self.prompt, input_tokens_details=dict(cached_tokens=cached), output_tokens=count,
            output_tokens_details=dict(reasoning_tokens=0), total_tokens=self.prompt + count), finish)
        if not self.stream:
            return self.whole(200, answer)
        self.event(f"response.{status}", response=answer)

    def broken(self, message, code):
        self._shut()
        self.event("response.failed", response=self._response("failed", error=dict(code=code, message=message)))


def reply(dialect):
    return dict(chat=Chat, messages=Messages, responses=Responses)[dialect]


def convert(dialect, data):
    """(chat completions body, names of the tools) of a request."""
    return dict(chat=lambda d: (d, {}), messages=from_messages, responses=from_responses)[dialect](data)


def failure(dialect, status, message, code):
    """The body of an error, before the answer has started."""
    if dialect != "messages":
        return dict(error=dict(message=message, type=code, code=code))
    kind = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error",
            503: "overloaded_error"}.get(status, "api_error")
    if code == "context_length_exceeded":       # the words on which Claude Code compacts
        kind, message = "invalid_request_error", "prompt is too long: " + message
    return dict(type="error", error=dict(type=kind, message=message))

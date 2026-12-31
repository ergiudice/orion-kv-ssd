"""Qwen4's chat format, with the tokens it was trained on.

The rules are those of encoding_qwen4.py, published with Qwen/Qwen4-35B-A3B
(Apache-2.0); this is a shorter version for text and tools. The jinja template
inside the GGUF writes the same text, but that text encoded in one go does not
always give the same tokens: Qwen encodes what people, tools and the model
wrote apart from the signs of the format. In one go the line end after a tool's
result joins the one the result ends with, or the one before an empty result,
and a "<think>" in a message becomes the real one.

The rest of the server works on text, so the pieces travel inside it between
two private characters, which encode() takes out. A piece always gives the
same tokens, so those of a long conversation are kept from one request to the
next: at 480,000 tokens encoding it again took 0.8 s for every message."""
import json
import threading
from array import array
from collections import OrderedDict

from .sight import C, D, MARK

EFFORT = "Reasoning effort is set to "
A, B = "\ue0f0", "\ue0f1"       # around the text that is not format


def data(text):
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    # An empty text still keeps apart the signs before and after it. An image is
    # a sign of the format between two texts.
    pieces = MARK.split(text.replace(A, "").replace(B, ""))
    return "".join(A+p+B if n % 2 == 0 else f"<|vision_start|>{C}{p}{D}<|vision_end|>" for n, p in enumerate(pieces))


def _call(call):
    call = call.get("function") or call
    arguments = call.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    if not isinstance(arguments, dict):
        raise ValueError("Argomenti dello strumento non validi")
    show = lambda v: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    body = "".join(f"<parameter={k}>\n{show(v)}\n</parameter>\n" for k, v in arguments.items())
    return "<tool_call>\n"+data(f"<function={call.get('name', '')}>\n{body}</function>\n")+"</tool_call>"


def _tools(tools):
    out = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
    for tool in tools:
        whole = tool.get("type") == "function" and "function" in tool
        out += data(tool if whole else dict(type="function", function=tool.get("function", tool)))+"\n"
    return (out+"</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n"
            + data("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                   "</parameter>\n</function>\n")+"</tool_call>")


def _in_order(messages):
    """The results of one answer's calls in the order of the calls, when every
    one of them says which call it belongs to."""
    out, places, i = [], {}, 0
    while i < len(messages):
        m = messages[i]
        if m["role"] != "tool":
            if m["role"] == "assistant":
                places = {}
                for n, call in enumerate(m.get("tool_calls") or []):
                    if call.get("id") is not None:
                        places.setdefault(str(call["id"]), n)
            out.append(m)
            i += 1
            continue
        j = i
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        run = messages[i:j]
        where = [places.get(str(t.get("tool_call_id"))) for t in run]
        out += run if None in where else [t for _, t in sorted(zip(where, run), key=lambda x: x[0])]
        i = j
    return out


def render(messages, tools=None, reasoning_effort=None, add_generation_prompt=False, preserve_thinking=True):
    effort = reasoning_effort or "high"
    if effort not in ("off", "low", "high", "xhigh"):
        raise ValueError(f"reasoning_effort non valido: {effort}")
    out = "<|im_start|>system\n"+data(EFFORT+effort+".")+("\n\n"+_tools(tools) if tools else "")+"<|im_end|>\n"
    messages = _in_order(messages)
    asked = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    for i, m in enumerate(messages):
        role, content = "system" if m["role"] == "developer" else m["role"], m.get("content") or ""
        if role in ("system", "user"):
            out += f"<|im_start|>{role}\n"+data(content)+"<|im_end|>\n"
        elif role == "tool":
            out += "<|im_start|>tool\n"+data(content)+"\n<|im_end|>\n"
        elif role == "assistant":
            thought = m.get("reasoning_content") or m.get("reasoning") or ""
            if preserve_thinking is False and i < asked:
                thought = ""
            out += ("<|im_start|>assistant\n<think>"+data(thought.strip())+"</think>"+data(content.strip())
                    + "".join(map(_call, m.get("tool_calls") or []))+"<|im_end|>\n")
        else:
            raise ValueError(f"Ruolo non valido: {role}")
    if add_generation_prompt:
        out += "<|im_start|>assistant\n<think>"+("</think>" if effort == "off" else "")
    return out


class ChatTokenizer:
    """MLX-LM's tokenizer with this format in place of the jinja template."""
    chat_template = EFFORT
    KEEP = 1 << 22      # characters of pieces kept with their tokens

    def __init__(self, tok, path):
        """`path`: tokenizer.json, read again without the signs of the format."""
        from tokenizers import Tokenizer
        whole = json.loads(open(path, encoding="utf-8").read())
        whole["added_tokens"] = []
        whole["post_processor"] = None
        self._tok, self._plain = tok, Tokenizer.from_str(json.dumps(whole))
        self._known, self._size, self._lock = OrderedDict(), 0, threading.Lock()
        self.sight = None       # sight.Sight, which knows the ids of the images

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False,
                            reasoning_effort=None, preserve_thinking=True, **_):
        text = render(messages, tools, reasoning_effort, add_generation_prompt, preserve_thinking)
        return self.encode(text) if tokenize else text

    def _piece(self, text, plain):
        """The tokens of one piece, from the last time if it is still there."""
        with self._lock:
            ids = self._known.get((plain, text))
            if ids is not None:
                self._known.move_to_end((plain, text))
                return ids
        ids = array("i", self._plain.encode(text, add_special_tokens=False).ids if plain
                    else self._tok.encode(text, add_special_tokens=False))
        with self._lock:
            if (plain, text) not in self._known:
                self._known[plain, text] = ids
                self._size += len(text)
            while self._size > self.KEEP:
                self._size -= len(self._known.popitem(last=False)[0][1])
        return ids

    def encode(self, text, add_special_tokens=False):
        ids = []
        for n, piece in enumerate(text.split(A)):
            inside, _, after = piece.partition(B) if n else ("", "", piece)
            if inside:
                ids += self._piece(inside, True)
            for k, part in enumerate(MARK.split(after)):
                if k % 2:
                    ids += self.sight.tokens(part) if self.sight else []
                elif part:
                    ids += self._piece(part, False)
        return ids

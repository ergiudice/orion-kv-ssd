"""Muse-Glimmer in the server and in a terminal chat.

    .venv/bin/python -m ssd_kv.glimmer_chat

GlimmerConversation follows ssd_kv.conversation.Conversation: the prompt is
the whole history and only its new part is read. Saved points are references
to immutable arrays, so they cost no copy.

The model writes its answer as messages with a recipient: " to=self" is
reasoning, " to=user" and " to=commentary" are for the reader, any other name
is a tool call (chat_template.jinja of meta-models/Muse-Glimmer-1.5-30B).
"""
from pathlib import Path

import mlx.core as mx

from .glimmer import ROWS
from .lang import LEAVE, say

STOPS = (200001, 200008)      # <|end_of_text|>, <|eot|>
START, MESSAGE, EOM = 200022, 200023, 200007
SHORT = 64                    # up to here the decode kernels beat a prefill


def find_local():
    """The Q4_K_M model and its Q4_0 draft, already on this Mac."""
    hub, down = Path.home() / ".cache/huggingface/hub", Path.home() / "Downloads"
    def one(name, places):
        for place, pattern in places:
            hits = sorted(place.glob(pattern + name))
            if hits:
                return hits[0]
        raise FileNotFoundError(f"File non trovato: {name}")
    model = one("Muse-Glimmer-1.5*Q4_K_M.gguf", ((hub, "models--*/snapshots/*/"), (down, "")))
    draft = one("dflash-Muse-Glimmer-1.5*Q4_0.gguf", ((hub, "models--*/snapshots/*/"), (down, "")))
    return model, draft


class GlimmerConversation:
    def __init__(self, models, keep=6):
        self.target, self.draft, self.shared = models
        self.keep = keep
        self.points = [self._empty()]
        self.anchor = None      # the point the next request most likely shares
        self.tokens, self.logits = [], None
        self.state = self.points[0]
        self.reused = self.computed = 0

    def _empty(self):
        return dict(ids=(), logits=None, kv=[None] * self.target.layers, position=0,
                    draft=[None] * self.draft.layers, end=0)

    def start(self, state):
        """Go on from a conversation read back from disk (glimmer_archive)."""
        self.state = state
        self.tokens, self.logits = list(state["ids"]), state["logits"]
        self.points.append(self._slim(state))
        self.anchor = self.points[-1]

    def _capture(self):
        t, d = self.target, self.draft
        return dict(ids=tuple(self.tokens), logits=self.logits, kv=list(t.kv), position=t.position,
                    draft=list(d.kv), end=d.kv_end)

    def _slim(self, state):
        """A saved point. Where a layer keeps every position, an earlier state is
        the start of the present one: no second copy, which on a long chat
        would take from the weights 13 KB a token for every point."""
        return dict(state, kv=[kv if sliding else None for kv, sliding in zip(state["kv"], self.target.sliding)])

    def _whole(self, state, now):
        n = state["position"]
        return [kv if kv is not None or not n else tuple(a[:, :, :n] for a in now[i])
                for i, kv in enumerate(state["kv"])]

    def arrays(self, point):
        """The keys and values of a point, the target's layers and the draft's."""
        now = self.target.kv if self.shared.get("owner") is self else self.state["kv"]
        return self._whole(point, now) + point["draft"]

    def _enter(self):
        """Put this conversation's state in the shared models."""
        if self.shared.get("owner") is not self:
            if self.shared.get("owner") is not None:
                self.shared["owner"].state = self.shared["owner"]._capture()
            self._load(self.state)
            self.shared["owner"] = self

    def _load(self, state):
        t, d = self.target, self.draft
        t.kv, t.position, t.pending = self._whole(state, t.kv), state["position"], None
        t.after = None
        d.kv, d.kv_end = list(state["draft"]), state["end"]

    def match(self, ids):
        ids = list(ids)
        n = len(self.tokens)
        if n and ids[:n] == self.tokens and (len(ids) > n or self.logits is not None):
            return n
        return max((len(p["ids"]) for p in self.points if tuple(ids[:len(p["ids"])]) == p["ids"]
                    and (len(p["ids"]) < len(ids) or p["logits"] is not None)), default=-1)

    def _run(self, ids, mark=None, tail=()):
        """Read `ids`. With `mark`, also save a point after that many of them:
        rows of a verify pass equal single steps, so it takes no extra pass.
        `tail`: what the next _run will read, computed in the same pass."""
        t, d = self.target, self.draft
        if t.position and len(ids) <= SHORT:
            for s in range(0, len(ids), ROWS):
                part, start = ids[s:s+ROWS], t.position
                rows = t.verify(part) if t.after is None else t.verify_tail()
                mx.eval(rows)
                cut = mark - s if mark is not None and 0 < mark - s <= len(part) else None
                if cut is not None and cut < len(part):
                    kv, pending, held = list(t.kv), t.pending, (list(d.kv), d.kv_end)
                    t.commit(cut)
                    d.inject(t.features[:cut], start)
                    self.points.append(self._slim(dict(self._capture(), ids=tuple(self.tokens + ids[:s+cut]),
                                                       logits=rows[cut-1])))
                    self.anchor = self.points[-1]
                    t.kv, t.pending, (d.kv, d.kv_end) = kv, pending, held
                t.commit(len(part))
                d.inject(t.features, start)
            y = rows[-1]
        else:
            y = t.forward(ids, tail=tail)
            start = t.position - t.features.shape[0]
            if start != d.kv_end:
                d.reset()     # longer than the draft's window: it needs nothing older
            d.inject(t.features, start)
        self.computed += len(ids)
        self.tokens += ids
        self.logits = y

    def prompt(self, ids, mark=None):
        """Logits after `ids`, the full history (see Conversation.prompt)."""
        ids = list(ids)
        if not ids:
            raise ValueError("Prompt vuoto")
        self._enter()
        n = len(self.tokens)
        if not (ids[:n] == self.tokens and (len(ids) > n or self.logits is not None)):
            at = self.match(ids)
            point = max((p for p in self.points if len(p["ids"]) == at), key=lambda p: at)
            self._load(point)
            self.tokens, self.logits, n = list(point["ids"]), point["logits"], at
            self.points = [p for p in self.points if len(p["ids"]) <= at]
        self.reused += n
        if mark is not None and not n < mark < len(ids):
            mark = None
        if n < len(ids):
            if self.target.position and len(ids) - n <= SHORT:
                self._run(ids[n:], mark and mark - n)
            else:
                if mark:
                    # The opening of the answer, after the mark, in the same pass.
                    tail = ids[mark:] if len(ids) - mark <= SHORT else ()
                    if self.target.position and mark - n <= SHORT:
                        tail = ()
                    self._run(ids[n:mark], tail=tail)
                    self._save()
                    self.anchor = self.points[-1]
                self._run(ids[mark or n:])
            self._save()
        if mark is None:
            self.anchor = self.points[-1]
        return self.logits

    def _save(self):
        self.points.append(self._slim(self._capture()))
        while len(self.points) > self.keep + 1:
            del self.points[1]

    def generate(self, limit, stops=STOPS, drafts=True):
        from .dflash import iter_tokens
        self._enter()
        before, fed = list(self.tokens), []
        try:
            yield from iter_tokens(self.target, self.draft, self.logits, limit, stops, fed=fed,
                                   text=before)
        finally:
            if fed:
                self.tokens, self.logits = before + fed, None

    def step(self, token):
        """One token without drafts, for sampling."""
        self._enter()
        self._run([token])
        return self.logits


class Slot:
    """What the server's Engine calls a session: the models are shared."""
    cache = None

    def __init__(self, models):
        self.models = models

    def close(self):
        shared = self.models[2]
        owner = shared.get("owner")
        if owner is not None and getattr(owner, "slot", None) is self:
            shared["owner"] = None


class GlimmerStream:
    """Token ids -> content, reasoning and tool-call text, by recipient."""

    def __init__(self, tok, reasoning=False):
        self.tok, self.detok = tok, tok.detokenizer
        self.state, self.text = "header", ""

    def _take(self):
        text = self.detok.last_segment
        if not text:
            return []
        if self.state in ("header", "tool"):
            self.text += text
            return []
        return [(self.state, text)]

    def _end(self):
        self.detok.finalize()
        events = self._take()
        if self.state == "tool" and self.text.strip():
            start, end = self.tok.tool_call_start, self.tok.tool_call_end
            body = self.text.strip().removeprefix(start).removesuffix(end)
            events.append(("tool", body))
        self.detok, self.text = self.tok.detokenizer, ""
        return events

    def add(self, token):
        if token == MESSAGE and self.state == "header":
            self.detok.finalize()
            self._take()
            to = self.text.split("to=")[-1].strip() if "to=" in self.text else "user"
            self.detok, self.text = self.tok.detokenizer, ""
            self.state = {"self": "reasoning", "user": "content",
                          "commentary": "content"}.get(to, "tool")
            return []
        if token in (EOM, START):
            events = self._end() if self.state != "header" else []
            self.detok, self.text = self.tok.detokenizer, ""
            self.state = "header"
            return events
        self.detok.add_token(token)
        return self._take()

    def close(self):
        return self._end() if self.state != "header" else []


class GlimmerTokenizer:
    """MLX-LM's tokenizer with the template defaults Orion needs: at the
    template's own "xhigh" effort an answer takes tens of minutes here."""
    has_thinking = True
    think_start = think_end = None     # recipients, not markers

    def __init__(self, tok):
        self._tok = tok
        self.eos_token_ids = set(STOPS)

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def apply_chat_template(self, messages, **kw):
        kw.pop("enable_thinking", None)
        kw.setdefault("reasoning_effort", "low")
        return self._tok.apply_chat_template(messages, **kw)


def load(context=32768, memory_gib="auto", slots=2, chats=None):
    """chats: the folder where conversations wait for the next start."""
    from mlx_lm.utils import load_tokenizer
    from .dflash import Draft
    from .glimmer import Glimmer
    from .server import Engine
    model, draft = find_local()
    tok = GlimmerTokenizer(load_tokenizer(Path(".models/glimmer-tokenizer")))
    models = []

    def build():
        if not models:     # on the MLX worker thread
            target = Glimmer(model, memory_gib)
            models.extend((target, Draft(draft, target), {}))
            target.preload()
        return Slot(tuple(models))

    def converse(slot):
        conv = GlimmerConversation(slot.models)
        conv.slot = slot
        return conv
    archive = None
    if chats:
        from .glimmer_archive import GlimmerArchive
        archive = GlimmerArchive(chats, model)
    return Engine(build, tok, context, "orion-glimmer", stop=STOPS, slots=slots,
                  converse=converse, stream=GlimmerStream, archive=archive)


def main():
    import argparse
    import sys
    p = argparse.ArgumentParser(description="Chat con Muse-Glimmer 1.5 nel Terminale")
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--reasoning", default="low", choices=("low", "medium", "high", "xhigh"))
    a = p.parse_args()
    print(say("Carico Muse-Glimmer…", "Loading Muse-Glimmer…"), file=sys.stderr, flush=True)
    mx.set_cache_limit(256 << 20)     # the rest of the memory is for the weights
    engine = load(a.context, slots=1)
    history = []
    try:
        while True:
            if sys.stdin.isatty():
                print(say("\nDomanda (esci per chiudere) > ", "\nQuestion (exit to close) > "), end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if not line or line.strip().lower() in LEAVE:
                break
            if not line.strip():
                continue
            messages = history + [dict(role="user", content=line.strip())]
            body = dict(messages=messages, chat_template_kwargs=dict(reasoning_effort=a.reasoning))
            answer, thinking = "", False
            try:
                ids, _, mark, cut = engine.render(body)
                stream = GlimmerStream(engine.tok)
                tokens = engine.generate(ids, a.tokens, body, mark, cut)
                for events in map(stream.add, tokens):
                    for kind, text in events:
                        if kind == "reasoning" and not thinking and sys.stderr.isatty():
                            print(say("(sto ragionando…)", "(thinking…)"), file=sys.stderr, flush=True)
                            thinking = True
                        if kind == "content":
                            print(text, end="", flush=True)
                            answer += text
                for kind, text in stream.close():
                    if kind == "content":
                        print(text, end="", flush=True)
                        answer += text
            except ValueError as exc:
                print(exc, file=sys.stderr)
                continue
            print(flush=True)
            if engine.finish == "length":
                print(say("[risposta interrotta al limite di --tokens]", "[answer cut at the --tokens limit]"), file=sys.stderr)
            history = messages + [dict(role="assistant", content=answer)]
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()


if __name__ == "__main__":
    from .budget import give_back_freed_memory
    give_back_freed_memory()
    main()

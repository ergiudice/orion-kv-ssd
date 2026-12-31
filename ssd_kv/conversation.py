"""Multi-turn reuse for one Session or Qwen4: resume from the longest saved
point that is a prefix of the new prompt instead of reading it again.

A chat client (or an agent) sends the whole history every time. The part
already in the session is reused as it is: nothing is recomputed, the KV
pages on file and in RAM stay. When the history was rendered differently
(for example a template that drops the reasoning of earlier answers), the
session goes back to the last saved point that still matches, usually the
end of the previous prompt, and computes only the rest.

Same chunk boundaries give the same bits: a fresh session that processes
the same pieces in the same order produces identical logits. Processing the
whole history in a single prefill uses other boundaries, so it can differ
in the last bits, as for SharedPrefix.
"""
import mlx.core as mx

from .prefix import SharedPrefix
from .speculative import greedy


class Conversation:
    draws = True            # generate() takes a `pick`

    def __init__(self, session, *, start=None, keep=6):
        """start: a SharedPrefix (for example a document restored from disk)
        already loaded in the session. Without it the session must be fresh
        and the empty state becomes the first saved point."""
        if keep < 1:
            raise ValueError("Serve almeno un punto di ripresa")
        self.session = session
        self.qwen = hasattr(session, "sparse")
        self.keep = keep
        if start is None:
            if any(session.cache.positions):
                raise ValueError("Serve una sessione nuova o un prefisso di partenza")
            start = self._point((), None)
        self.base = start
        self.points = [start]
        self.anchor = start     # the point the next request most likely shares
        self.tokens = list(start.ids)
        self.logits = start.logits
        self.reused = self.computed = 0
        self.spec = None        # the speculator at work, for the brake
        self.sources = ()       # more text the next answer may copy (speculative.ExactLookup)

    def _point(self, ids, logits):
        point = SharedPrefix.__new__(SharedPrefix)
        point._capture(self.session, ids, logits)
        point.used = True
        return point

    def _run(self, ids):
        s = self.session
        if self.qwen:
            return s.forward(list(ids))
        if not self.tokens:
            return s.prefill(list(ids))
        return s.prefill(list(ids)) if len(ids) > 1 else s.step(list(ids), decode=True)

    def match(self, ids):
        """How many leading tokens of `ids` prompt() would reuse."""
        ids = list(ids)
        n = len(self.tokens)
        if ids[:n] == self.tokens and (len(ids) > n or self.logits is not None):
            return n
        return max((len(p.ids) for p in self.points if tuple(ids[:len(p.ids)]) == p.ids
                    and (len(p.ids) < len(ids) or p.logits is not None)), default=-1)

    def prompt(self, ids, mark=None):
        """Logits after `ids`, the full history. Saves a resume point there,
        and one at `mark` if given: chat clients re-render the opening of the
        answer (the generation prompt) differently once it is history, so
        the end of the messages is the point the next request still shares."""
        ids = list(ids)
        if not ids:
            raise ValueError("Prompt vuoto")
        n = len(self.tokens)
        if ids[:n] == self.tokens and (len(ids) > n or self.logits is not None):
            start = n  # Continue in place: the state already holds this prefix.
        else:
            match = [p for p in self.points if tuple(ids[:len(p.ids)]) == p.ids
                     and (len(p.ids) < len(ids) or p.logits is not None)]
            if not match:
                raise ValueError("Il prompt non continua la conversazione né il documento")
            point = max(match, key=lambda p: len(p.ids))
            point._rewind()
            self.tokens = list(point.ids)
            self.logits = point.logits
            start = len(point.ids)
            # Later points are gone with the pages the rewind truncated.
            self.points = [p for p in self.points if len(p.ids) <= start]
        # Every request brings new numbers for the same tokens: 13 MiB for each
        # resume point at 480,000. Keep those of the conversation.
        ids[:start] = self.tokens[:start]
        self.reused += start
        marked = False
        if mark is not None and start < mark < len(ids):
            self.logits = self._run(ids[start:mark])
            self.computed += mark - start
            self.tokens = ids[:mark]
            self._save()
            self.anchor = self.points[-1]
            start = mark
            marked = True
        if start < len(ids):
            self.logits = self._run(ids[start:])
            self.computed += len(ids) - start
            self.tokens = ids
        self._save()
        if not marked:
            self.anchor = self.points[-1]
        # The next request starts from the anchor or the last point. The others
        # wait on the disk: at 49,000 tokens each took 100 MiB.
        for point in self.points[:-1]:
            point.share(self.points[-1])
            if point is not self.anchor:
                point.rest()
        return self.logits

    def step(self, token):
        """Feed one generated token and return the next logits."""
        self.logits = self._run([token])
        self.tokens.append(token)
        return self.logits

    def generate(self, limit, stops=(), drafts=True, brake=None, pick=greedy):
        """The tokens of the answer, see _generate. With a `brake` (brake.py) a
        reasoning that would take the whole limit is closed and the answer
        goes on from there; the closing tokens are yielded like the others."""
        if brake is None:
            yield from self._generate(limit, stops, drafts, pick)
            return
        start, out, due = len(self.tokens), [], False
        tokens = self._generate(limit, stops, drafts, pick)
        try:
            for token in tokens:
                out.append(token)
                yield token
                due = brake.add(token)
                # Not in the middle of a pass: the session already holds the
                # tokens verified together with this one.
                if due and len(self.spec.fed if drafts else ()) <= len(out):
                    break
            else:
                return
        finally:
            tokens.close()
        left = limit - len(out) - len(brake.closing)
        if left < 1:
            return
        rest = out[len(self.tokens) - start:] + brake.closing
        self.logits = self._run(rest)
        self.tokens = self.tokens + rest
        yield from brake.closing
        done = limit - left
        yield from self._generate(left, stops, drafts, pick if pick is greedy else lambda y, n: pick(y, n + done))

    def _generate(self, limit, stops=(), drafts=True, pick=greedy):
        """Tokens after prompt(), the best or those drawn by `pick`, drafting from the conversation itself
        and verifying every token (speculative.LookupSpeculator). Closing the
        generator early leaves a valid conversation: tokens the session holds
        beyond the ones taken are simply not part of the next prompt.
        Without `drafts`, one token at a time."""
        if not drafts:
            for i in range(limit):
                token = pick(self.logits, i)
                if token in stops:
                    return
                yield token
                if i + 1 < limit:
                    self.step(token)
            return
        from .speculative import ExactLookup, LookupSpeculator
        spec = (ExactLookup(self.session, self.tokens, sources=self.sources) if self.qwen
                else LookupSpeculator(self.session, self.tokens))
        self.spec, spec.pick = spec, pick
        before, bank = len(self.tokens), getattr(self.session, 'bank', None)
        try:
            if bank is not None:
                bank.hold(True)
            yield from spec.iter_tokens(self.logits, limit, stops)
        finally:
            if bank is not None:
                bank.hold(False)
            if spec.fed:
                self.tokens = self.tokens[:before] + spec.fed
                self.logits = None
            self.speculation = spec.stats

    def _save(self):
        if self.points[-1].ids == tuple(self.tokens):
            return
        self.points.append(self._point(self.tokens, self.logits))
        # The base (document or empty state) always stays: it is the fallback.
        while len(self.points) > self.keep + 1:
            del self.points[1]

    def stats(self):
        return dict(reused_tokens=self.reused, computed_tokens=self.computed,
                    resume_points=len(self.points))

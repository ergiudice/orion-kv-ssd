"""Lossless speculative decode: a selective draft, an exact verifier, one KV file.

The same model and the same paged cache play both roles (self-speculation,
cf. TriForce / MagicDec). Draft steps use page selection, which is fast but can
miss pages. Their K/V are discarded. The exact path then checks every drafted
token in one multi-token pass that reads each cold page once, and keeps only
the tokens exact greedy decoding produces. The text therefore follows exact
decoding; only floating-point rounding of the multi-token pass differs.

Draft and verification stay inside the current partial page, so a rejected
draft never has to undo a page written to the SSD or the page index.
"""
import time

import mlx.core as mx


class Speculator:
    """width: maximum draft length. adaptive=True picks 0..width per cycle from
    measured acceptance and timings (0 = plain exact step); it changes speed
    only, never the produced tokens."""

    def __init__(self, session, draft=None, width=4, adaptive=True):
        cache = session.cache
        if cache.index is None:
            raise ValueError("La bozza selettiva richiede una sessione con indice (fraction != 1)")
        if not 1 <= width < cache.page:
            raise ValueError("Ampiezza della bozza non valida")
        self.s = session
        self.draft = draft          # fraction for drafting: None = auto
        self.width = width
        self.adaptive = adaptive
        # Running estimates: acceptance per drafted token, seconds per draft
        # step, per verification pass and per plain exact step.
        self.rate, self.t_draft, self.t_verify, self.t_plain = 0.8, None, None, None
        self.probe = 0
        self.stats = dict(cycles=0, drafted=0, accepted=0, plain=0,
                          draft_s=0.0, verify_s=0.0, replay=0)

    def _states(self):
        return {i: list(c.cache) for i, c in self.s.recurrent.items()}

    def _restore(self, states):
        for i, state in states.items():
            self.s.recurrent[i].cache = list(state)

    def _rewind(self, position, states):
        self.s.cache.positions[:] = [position] * len(self.s.cache.positions)
        self._restore(states)

    @staticmethod
    def _ema(old, new, k=0.3):
        return new if old is None else (1 - k) * old + k * new

    def _choose(self, room):
        """Draft length with the best expected verified tokens per second."""
        if not self.adaptive or self.t_draft is None or self.t_verify is None:
            return room
        a = min(self.rate, 0.999)
        best, value = 0, 1 / self.t_plain if self.t_plain else 0.0
        for w in range(1, room + 1):
            tokens = (1 - a ** (w + 1)) / (1 - a)
            speed = tokens / (w * self.t_draft + self.t_verify)
            if speed > value:
                best, value = w, speed
        if best == 0:
            # Re-check now and then: acceptance can recover later in the text.
            self.probe += 1
            if self.probe % 16 == 0:
                return min(2, room)
        return best

    def _exact(self, ids, **kw):
        cache = self.s.cache
        old, cache.fraction = cache.fraction, 1.0
        try:
            return self.s.step(ids, **kw)
        finally:
            cache.fraction = old

    def generate(self, logits, limit, stops=()):
        """Greedy tokens from the exact logits of the last prompt token."""
        s, cache, st = self.s, self.s.cache, self.stats
        out = []
        token = mx.argmax(logits).item()
        while len(out) < limit and token not in stops:
            out.append(token)
            if len(out) == limit:
                break
            pos = cache.positions[0]
            # Draft tokens and the verified pass must fit in this partial page.
            room = min(self.width, cache.page - pos % cache.page - 1, limit - len(out))
            width = self._choose(room) if pos % cache.page and room >= 1 else 0
            if width < 1:
                st["plain"] += 1
                tick = time.perf_counter()
                token = mx.argmax(self._exact([token], decode=True)).item()
                self.t_plain = self._ema(self.t_plain, time.perf_counter() - tick)
                continue
            states = self._states()
            tick = time.perf_counter()
            old, cache.fraction = cache.fraction, self.draft
            drafts, t = [], token
            try:
                for _ in range(width):
                    t = mx.argmax(s.step([t], decode=True)).item()
                    drafts.append(t)
                    if t in stops:
                        break
            finally:
                cache.fraction = old
            self._rewind(pos, states)
            spent = time.perf_counter() - tick
            st["draft_s"] += spent
            self.t_draft = self._ema(self.t_draft, spent / len(drafts))
            tick = time.perf_counter()
            ys = self._exact([token, *drafts], readout="all", pipelined=True)
            choice = mx.argmax(ys, axis=-1).tolist()
            accepted = 0
            while accepted < len(drafts) and drafts[accepted] == choice[accepted]:
                accepted += 1
            spent = time.perf_counter() - tick
            st["verify_s"] += spent
            self.t_verify = self._ema(self.t_verify, spent)
            self.rate = self._ema(self.rate, accepted / len(drafts))
            if self.t_plain is None:
                # Until a plain step is timed, a one-token pass costs about one read.
                self.t_plain = self.t_verify
            st["cycles"] += 1
            st["drafted"] += len(drafts)
            st["accepted"] += accepted
            # Keep K/V of the pending token and the accepted drafts only.
            keep = pos + 1 + accepted
            if s.recurrent and accepted < len(drafts):
                # Recurrent states cannot drop tokens: replay the accepted ones.
                self._rewind(pos, states)
                self._exact([token, *drafts[:accepted]], readout=False)
                st["replay"] += 1
            else:
                cache.positions[:] = [keep] * len(cache.positions)
            for d in drafts[:accepted]:
                if len(out) == limit or d in stops:
                    return out
                out.append(d)
            token = choice[accepted]
        return out

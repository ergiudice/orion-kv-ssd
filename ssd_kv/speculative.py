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
    def __init__(self, session, draft=None, width=4):
        cache = session.cache
        if cache.index is None:
            raise ValueError("La bozza selettiva richiede una sessione con indice (fraction != 1)")
        if not 1 <= width < cache.page:
            raise ValueError("Ampiezza della bozza non valida")
        self.s = session
        self.draft = draft          # fraction for drafting: None = auto
        self.width = width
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
            width = min(self.width, cache.page - pos % cache.page - 1, limit - len(out))
            if pos % cache.page == 0 or width < 1:
                st["plain"] += 1
                token = mx.argmax(self._exact([token], decode=True)).item()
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
            st["draft_s"] += time.perf_counter() - tick
            tick = time.perf_counter()
            ys = self._exact([token, *drafts], readout="all", pipelined=True)
            choice = mx.argmax(ys, axis=-1).tolist()
            accepted = 0
            while accepted < len(drafts) and drafts[accepted] == choice[accepted]:
                accepted += 1
            st["verify_s"] += time.perf_counter() - tick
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

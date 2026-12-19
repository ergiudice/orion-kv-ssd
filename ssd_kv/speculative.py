"""Self-speculative greedy generation with selective or in-memory drafts.

Drafts never evict a page. Only the verified prefix enters subsequent steps.
Multi-token MLX kernels can round differently from single-token decoding.
"""
import time

import mlx.core as mx


class Speculator:
    """width: maximum draft length. adaptive=True picks 0..width per cycle from
    measured acceptance and timings. Zero means a single full step."""

    def __init__(self, session, draft=None, width=4, adaptive=True, margin=0.02, history=64,
                 ulps=1.5):
        cache = session.cache
        self.memory = None
        if getattr(cache, "ram_draft", False):
            if draft is not None:
                raise ValueError("Usare la bozza RAM oppure una quota di pagine")
            from .ram_draft import DraftMemory
            self.memory = DraftMemory(cache, session.model.args.num_attention_heads)
        elif cache.index is None:
            raise ValueError("La bozza selettiva richiede una sessione con indice (fraction != 1)")
        if not 1 <= width < cache.page:
            raise ValueError("Ampiezza della bozza non valida")
        if draft is not None and not 0 < draft <= 1:
            raise ValueError("Quota bozza fuori da (0, 1]")
        if not 0 <= margin < float("inf"):
            raise ValueError("Margine di verifica non valido")
        if not 0 <= ulps < float("inf"):
            raise ValueError("Soglia in ulp non valida")
        if history < 0:
            raise ValueError("Storia della guardia non valida")
        self.margin = margin
        # A row is a near tie when its top-2 gap is below max(margin, ulps
        # units in the last place of the top logit in the logits dtype).
        # Measured on Llama 8B and Defiant 9B (float16 logits, top ~14-30):
        # the only divergence had a 1-ulp gap (0.0156); 2- and 3-ulp gaps
        # never changed a token, but each guard cost up to ~60 exact steps.
        self.ulps = ulps
        self.history = history   # max fixed tokens rebuilt by a near-tie guard
        self.s = session
        self.draft = draft          # fraction for drafting: None = auto
        self.width = width
        self.adaptive = adaptive
        # Running estimates: acceptance per drafted token, seconds per draft
        # step, per verification pass and per plain exact step.
        self.rate, self.t_draft, self.t_verify, self.t_plain = 0.8, None, None, None
        self.probe = 0
        self.stats = dict(draft_read_bytes=0, ram_bytes=0, refreshes=0, cycles=0, drafted=0, accepted=0, plain=0,
                          draft_s=0.0, verify_s=0.0, replay=0, guarded=0, guard_prefix_steps=0,
                          guard_s=0.0, guard_margins=[])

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
        # Calibrate against a real serial pass rather than a multi-token
        # verification that may also have included a costly replay.
        if self.t_plain is None:
            return 0
        a = min(self.rate, 0.999)
        best, value = 0, 1 / max(self.t_plain, 1e-9)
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

    def _refresh(self, ids, **kw):
        if self.memory is None:
            return self._exact(ids, **kw)
        scores = self._exact(ids, capture=self.memory, **kw)
        self.stats["refreshes"] += 1
        self.stats["ram_bytes"] = max(self.stats["ram_bytes"], self.memory.nbytes)
        return scores

    def _plain(self, token, *, seed=False):
        self.stats["plain"] += 1
        tick = time.perf_counter()
        step = self._refresh if seed else self._exact
        choice = mx.argmax(step([token], decode=True)).item()
        # Building the first summary is not the cost of a normal serial step.
        if not seed:
            self.t_plain = self._ema(self.t_plain, time.perf_counter()-tick)
        return choice

    def _draft(self, token, width, stops):
        cache = self.s.cache
        old = cache.fraction
        kwargs = {}
        if self.memory is None:
            cache.fraction = self.draft
        else:
            kwargs["draft_memory"] = self.memory
        store = getattr(cache, "store", None)
        before = store.read_bytes if store else 0
        drafts = []
        try:
            for _ in range(width):
                token = mx.argmax(self.s.step([token], decode=True, **kwargs)).item()
                if token in stops:
                    # EOS may be wrong. Leave it for the verifier to predict.
                    break
                drafts.append(token)
        finally:
            cache.fraction = old
        if store:
            delta = store.read_bytes - before
            self.stats["draft_read_bytes"] += delta
            if self.memory is not None and delta:
                raise RuntimeError("Lettura KV inattesa durante la bozza RAM")
        return drafts

    def _close_call(self, scores):
        if not self.margin and not self.ulps:
            return False
        pair = mx.topk(scores, 2, axis=-1).astype(mx.float32)
        gap = mx.abs(pair[..., 0]-pair[..., 1])
        # topk need not be sorted. Pick the winner before taking magnitude.
        # Keep only the fp32 exponent to avoid log2 rounding up near powers
        # of two. Subnormals have the same spacing as the smallest normal.
        top = mx.maximum(pair[..., 0], pair[..., 1])
        scale = (top.view(mx.int32) & 0x7f800000).view(mx.float32)
        info = mx.finfo(scores.dtype)
        ulp = info.eps * mx.maximum(scale, info.smallest_normal)
        limit = mx.maximum(self.margin, self.ulps*ulp)
        close = (gap == 0) | (gap < limit)
        if mx.any(close).item():
            self.stats["guard_margins"].append(round(mx.min(mx.where(close, gap, mx.inf)).item(), 5))
            return True
        return False

    def _verify(self, pos, states, token, drafts, anchor, history):
        inputs = [token, *drafts]
        scores = self._refresh(inputs, readout="all", pipelined=True, native_logits=True)
        choices = mx.argmax(scores, axis=-1).tolist()
        accepted = 0
        while accepted < len(drafts) and choices[accepted] == drafts[accepted]:
            accepted += 1
        # Rows beyond the first disagreement have a hypothetical prefix.
        close = self._close_call(scores[:accepted+1])
        following = choices[accepted]
        if accepted < len(drafts) and not close:
            if self.s.recurrent:
                # Restore both recurrent history and the matching next logits.
                self._rewind(pos, states)
                y = self._exact(inputs[:accepted+1], pipelined=True, native_logits=True)
                self.stats["replay"] += 1
                following = mx.argmax(y).item()
                close = self._close_call(y)
            else:
                self.s.cache.positions[:] = [pos+1+accepted]*len(self.s.cache.positions)
        if close:
            # Earlier batched steps can perturb the state entering this cycle.
            # Rebuild a bounded prefix within the same page using fixed tokens.
            # No previous output is retracted or emitted again.
            tick = time.perf_counter()
            self.stats["guarded"] += 1
            self.stats["guard_prefix_steps"] += len(history)
            self._rewind(*anchor)
            for current in history:
                self._exact([current], decode=True)
            for accepted, current in enumerate(inputs):
                following = mx.argmax(self._exact([current], decode=True)).item()
                if accepted == len(drafts) or following != drafts[accepted]:
                    break
            self.stats["guard_s"] += time.perf_counter()-tick
        return accepted, following, close

    def iter_tokens(self, logits, limit, stops=()):
        """Yield only verified tokens. Keep the final emitted token pending at limit."""
        cache, st = self.s.cache, self.stats
        token = mx.argmax(logits).item()
        if self.memory is not None:
            self.memory.clear()
        remaining = limit
        anchor, history = None, []
        while remaining > 0 and token not in stops:
            yield token
            remaining -= 1
            if remaining == 0:
                return
            pos = cache.positions[0]
            # Reserve one prediction for the verifier and stay in the partial
            # page. The next step at a page boundary must own the eviction.
            room = min(self.width, cache.page-pos % cache.page-1, remaining-1)
            if self.memory is not None and not self.memory.max_groups:
                room = 0  # Insufficient space for even one group. Stay exact.
            width = (self._choose(room) if room and pos % cache.page
                     and cache.cold_count(pos) else 0)
            # Never rewind through an eviction or keep an unbounded replay log.
            if pos % cache.page == 0 or len(history) >= self.history:
                anchor, history = None, []
            # A fresh prompt or a page eviction changes the cold set. Use one
            # ordinary committed step to build it, never a draft-side read.
            seed = bool(width and self.memory is not None
                        and not self.memory.ready(cache.cold_count(pos)))
            if not width or seed:
                if anchor is not None:
                    history.append(token)
                token = self._plain(token, seed=seed)
                continue
            states = self._states()
            if anchor is None:
                anchor = (pos, states)
            tick = time.perf_counter()
            drafts = self._draft(token, width, stops)
            self._rewind(pos, states)
            spent = time.perf_counter()-tick
            st["draft_s"] += spent
            attempts = min(width, len(drafts)+1)
            self.t_draft = self._ema(self.t_draft, spent/attempts)
            if not drafts:
                history.append(token)
                token = self._plain(token)
                continue

            tick = time.perf_counter()
            accepted, following, guarded = self._verify(pos, states, token, drafts, anchor, history)
            if guarded:
                anchor, history = None, []
            else:
                history.extend([token, *drafts[:accepted]])
            token = following
            # Charge verification for recurrent replay and near-tie checks too.
            spent = time.perf_counter()-tick
            st["verify_s"] += spent
            self.t_verify = self._ema(self.t_verify, spent)
            # No observations after the first rejection.
            tested = min(accepted+1, len(drafts))
            self.rate = self._ema(self.rate, accepted/tested)
            st["cycles"] += 1
            st["drafted"] += len(drafts)
            st["accepted"] += accepted
            remaining -= accepted
            yield from drafts[:accepted]

    def generate(self, logits, limit, stops=()):
        return list(self.iter_tokens(logits, limit, stops))

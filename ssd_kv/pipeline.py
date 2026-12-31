"""Decode-only reuse of immutable pages and one speculative read per layer."""
from collections import Counter

import mlx.core as mx
import numpy as np


class DecodePipeline:
    """All policy and MLX work runs on the caller. The worker only reads bytes."""

    def __init__(self, cache, reuse_bytes, lookahead, lookahead_bytes=0, *, packed=False):
        self.cache = cache
        self.store = cache.store
        self.pool = cache.pool if lookahead else None
        if packed and (lookahead or self.store.bits != "mixed"):
            raise ValueError("Il riuso compresso richiede pagine miste senza lookahead")
        self.packed = packed
        self.unit = self.store.payload_bytes if packed else self.store.page_bytes
        self.row = self.unit * self.store.layers
        # "auto": resident pages follow free RAM step by step (see resize),
        # outside the workspace. A number: a fixed share of the workspace.
        self.auto = reuse_bytes == "auto"
        self.slots = 0 if self.auto else min(reuse_bytes // self.row, cache.cold_count(cache.context))
        self.budget = self.slots * self.row
        self.grown = self.shrunk = self.evicted = self.peak = 0
        # Exact decode: read the next layer's pages while this layer computes
        # (layer-wise pipelining as in InfiniGen / HiSparse). Bounded in bytes.
        self.ahead = max(1, lookahead_bytes // self.store.record_bytes) if lookahead else 0
        self.lookahead_bytes = self.ahead * self.store.record_bytes if lookahead_bytes else 0
        self.pending = None
        # Pages predicted for a layer from an approximate query (InfiniGen).
        # Only used to choose reads; the real query alone selects pages.
        self.hints = {}
        self.hinted = 0
        self.requests = self.hits = self.prefetched = self.useful = self.ready = 0
        # One array for each layer with the whole conversation, when RAM has room
        # for it: [keys, values, whole pages held, rows held]. See glued.
        self.whole = [None] * len(cache.positions)
        self.joined = self.room = 0
        self.reset_history()

    @property
    def inside(self):
        """Bytes of retained pages that come out of the workspace."""
        return 0 if self.auto else self.budget

    def held(self):
        pages = sum(len(x) for x in self.resident)
        pages += sum(w[0].shape[1] // self.cache.page for w in self.whole if w)
        return pages * self.unit

    # Hysteresis of resize, in bytes.
    slack = 256 << 20

    def resize(self, headroom, slack=None):
        """Auto reuse: follow `headroom`, the free RAM beyond every other
        reservation, as the context grows and other programs take or release
        memory. Grows only past `slack` and shrinks only below zero, so small
        fluctuations do not evict and re-read pages. Residency only decides
        which pages are read again from the file: values, order and the
        attention path never change, so the output stays bit-identical."""
        if not self.auto:
            return
        slack = self.slack if slack is None else slack
        held = self.held()
        cap = self.cache.cold_count(self.cache.context)
        if headroom < 0:
            slots = max(0, (held + headroom - slack) // self.row)
        elif headroom >= slack + self.row:
            slots = max(self.slots, (held + headroom - slack) // self.row)
        else:
            return
        # Whole pages of the conversation that fit, recent ones included.
        self.room = min(slots, -(-self.cache.context // self.cache.page))
        self.budget = self.room * self.row
        for layer, whole in enumerate(self.whole):
            if whole and whole[0].shape[1] // self.cache.page > slots:
                # Not a part of it: the pages are on the file.
                self.whole[layer] = None
                self.evicted += whole[2]
        slots = min(cap, slots)
        if slots == self.slots:
            return
        if slots > self.slots:
            self.grown += 1
        else:
            self.shrunk += 1
            for layer, pages in enumerate(self.resident):
                if len(pages) > slots:
                    counts = self.counts[layer]
                    keep = sorted(pages, key=lambda p: (p != 0, -counts[p], p))[:slots]
                    self.evicted += len(pages) - len(keep)
                    self.resident[layer] = {p: pages[p] for p in keep}
            # Return the freed buffers to the system, not to MLX's pool.
            mx.clear_cache()
        self.slots = slots

    def reset_history(self, keep=0):
        """Forget access history. Resident pages below `keep` stay: a rewind
        to a shared prefix leaves those file pages unchanged."""
        old = getattr(self, "resident", None) or [{} for _ in self.cache.positions]
        self.resident = [{p: x for p, x in pages.items() if p < keep} for pages in old]
        for whole in filter(None, self.whole):
            whole[2] = min(whole[2], keep)
            whole[3] = min(whole[3], keep * self.cache.page)
        self.counts = [Counter() for _ in self.cache.positions]
        self.previous = [() for _ in self.cache.positions]
        self.stable = [() for _ in self.cache.positions]
        self.cooldown = [0 for _ in self.cache.positions]
        self.hints = {}
        self.age = [0 for _ in self.cache.positions]

    def predict(self, layer):
        if self.pool is None or layer >= self.store.layers:
            return
        cold = self.cache.cold_count(self.cache.positions[layer])
        hinted = self.hints.pop(layer, None)
        if not cold:
            return
        if self.pending is not None:
            raise RuntimeError("Prefetch precedente ancora attivo")
        resident = self.resident[layer]
        if self.whole[layer]:
            resident = {*resident, *range(self.whole[layer][2])}
        if hinted is not None and self.cache.fraction != 1:
            # Predicted from an approximate query: fetch the whole predicted set,
            # within the lookahead budget. A miss only wastes a read.
            pages = [p for p in hinted if p not in resident and p < cold][:self.ahead or 1]
            if pages:
                self.hinted += 1
                self._submit(layer, pages, hinted=True)
            return
        # Page zero is always selected. For full reads any missing page is safe.
        if 0 not in resident:
            page = 0
        elif self.cache.fraction == 1:
            page = next((p for p in range(cold) if p not in resident), None)
        elif self.cooldown[layer]:
            self.cooldown[layer] -= 1
            return
        else:
            # Only speculate after two consecutive selections by this layer.
            page = next((p for p in self.stable[layer] if p not in resident and p < cold), None)
        if page is None:
            return
        if self.cache.fraction == 1 and self.lookahead_bytes:
            # Every page will be needed: fetch as many as the budget allows,
            # as coalesced spans running concurrently with this layer's compute.
            self._submit(layer, [p for p in range(page, cold) if p not in resident][:self.ahead])
        else:
            self._submit(layer, [page])

    def hint(self, layer, pages):
        """Pages a later layer will probably select. Changes reads, never results."""
        if self.pool is not None and layer < self.store.layers:
            self.hints[layer] = sorted(pages)

    def _submit(self, layer, pages, hinted=False):
        spans = list(self.store.spans(pages, merge=True))
        self.pending = (layer, hinted, [(start, self.pool.submit(self.store.read_span, layer, start, count))
                                        for start, count in spans])
        self.prefetched += sum(count for _, count in spans)

    def _receive(self, layer, selected):
        if self.pending is None:
            return {}
        target, hinted, futures = self.pending
        self.pending = None
        if layer != target:
            raise RuntimeError("Prefetch fuori sequenza")
        predicted, missed = {}, False
        # Always join, including wrong predictions. Surface integrity errors and
        # account for all I/O before taking counters or starting another span.
        for start, future in futures:
            ready = future.done()
            for i, payload in enumerate(future.result()):
                if start + i not in selected:
                    missed = True
                    continue
                self.useful += 1
                self.ready += int(ready)
                predicted[start + i] = self.store.unpack(payload)
        if missed and not hinted:
            # Fresh per-token predictions need no back-off after a miss.
            self.cooldown[layer] = 4
        return predicted

    def _rank(self, layer, selected):
        counts = self.counts[layer]
        self.age[layer] += 1
        if self.age[layer] % 8 == 0:
            counts = Counter({p: v // 2 for p, v in counts.items() if v > 1})
        counts.update(selected)
        # Bound metadata even if the session continually selects different pages.
        keep = max(8, 2 * self.slots)
        if len(counts) > 2 * keep:
            counts = Counter(dict(counts.most_common(keep)))
        self.counts[layer] = counts
        self.stable[layer] = sorted((p for p in self.previous[layer] if p in selected),
                                    key=counts.__getitem__, reverse=True)
        self.previous[layer] = tuple(p for p, _ in counts.most_common(keep) if p in selected)
        if not self.slots:
            return set()
        # Retain page zero, then frequently requested pages. Preserve incumbents
        # on ties to avoid replacing the entire cache on every token.
        old = self.resident[layer]
        candidates = set(old).union(selected)
        return set(sorted(candidates, key=lambda p: (p != 0, -counts[p], p not in old, p))
                   [:self.slots])

    def glued(self, layer, k, v):
        """Keys and values of the whole conversation and of the new tokens k, v in
        one piece, or None if the pages do not all fit in RAM.

        Attention wants one array. Joining the pages at every token copied the
        conversation each time, 1.2 GB at 32,768 tokens with Dory. Here the
        rows stay where they are and only the new ones are written after
        them. Same values in the same shape: the same bits."""
        cache, p = self.cache, self.cache.page
        pos = cache.positions[layer]
        end = pos + k.shape[1]
        if not self.auto or self.packed or cache.fraction != 1:
            return None
        whole = self.whole[layer]
        if whole is None or whole[0].shape[1] < min(end + self.SPARE, cache.context):
            # Room for what comes, so that growing is rare.
            pages = -(-(end + self.SPARE) // p)
            pages = min(pages + max(4, pages // 8), -(-cache.context // p))
            if pages > self.room:
                self.whole[layer] = None
                return None
            self.joined += 1
            _, h, _, d = self.store.shape
            new = [mx.zeros((h, pages * p, d), mx.float16) for _ in range(2)]
            have = min(whole[3], pos) if whole else 0
            if have:
                for a, b in zip(new, whole):
                    a[:, :have] = b[:, :have]
            self.whole[layer] = whole = [*new, whole[2] if whole else 0, have]
            mx.eval(whole[:2])
        self._sync(layer)
        for a, x in zip(whole, (k, v)):
            a[:, pos:end] = x
        whole[3] = end
        self.peak = max(self.peak, self.held())
        self.predict(layer + 1)
        return whole[0][:, :end], whole[1][:, :end]

    # Rows kept free after the last token, for the proposals of a draft.
    SPARE = 32

    def _sync(self, layer):
        """Bring the piece of a layer up to the last token of the cache."""
        cache, p, whole = self.cache, self.cache.page, self.whole[layer]
        pos = cache.positions[layer]
        cold = cache.cold_count(pos)
        # Rows from here on were written again, or never seen.
        good = min(whole[3], cache.touched[layer], pos)
        if self.store.codec is None:
            # A page that leaves the hot ring comes back equal from the file.
            whole[2] = good // p
        held = min(whole[2], cold)
        predicted = self._receive(layer, set(range(cold)))
        old = self.resident[layer]
        self.requests += cold
        self.hits += held + sum(1 for i in range(held, cold) if i in old)
        missing = [i for i in range(held, cold) if i not in old and i not in predicted]
        source = cache.blocks(layer, pages=missing, lazy=True) if missing else ()
        source = iter(source)
        for i in range(held, cold):
            kv = old.pop(i, None)
            if kv is None:
                kv = predicted.pop(i, None)
            if kv is None:
                kv = next(source)
            for a, x in zip(whole, mx.array(kv)):
                a[:, i * p:(i + 1) * p] = x
            if i % 16 == 15:
                mx.eval(whole[:2])      # let go of the pages already joined
        old.clear()
        whole[2] = max(whole[2], cold)
        start = max(good, cold * p)
        while start < pos:
            page, first = divmod(start, p)
            stop = min(pos, (page + 1) * p)
            # The hot ring changes later: a copy.
            rows = mx.array(cache.hot[layer, page % cache.slots, :, :, first:first + stop - start])
            for a, x in zip(whole, rows):
                a[:, start:stop] = x
            start = stop
        whole[3] = pos
        cache.touched[layer] = cache.context

    def lend(self, rows):
        """The pieces of all the layers up to the last token, for a draft that
        writes at most `rows` rows after them. None if some are not there."""
        cache = self.cache
        end = cache.positions[0] + rows
        if (self.pending is not None or cache.fraction != 1 or rows > self.SPARE or
                not all(w and w[0].shape[1] >= end for w in self.whole)):
            return None
        for layer in range(len(self.whole)):
            self._sync(layer)
        return self.whole

    def _part(self, layer, page):
        """One page of the joined ones, for who wants only some."""
        whole, p = self.whole[layer], self.cache.page
        if whole and page < whole[2]:
            return mx.stack([a[:, page * p:(page + 1) * p] for a in whole[:2]])
        return None

    def blocks(self, layer, selected, fast):
        """Fill holes from SSD and yield in exactly the selector's original order."""
        selected_set = set(selected)
        predicted = self._receive(layer, selected_set)
        old = self.resident[layer]
        if self.whole[layer]:
            parts = {p: self._part(layer, p) for p in selected if p not in old}
            old = {**old, **{p: x for p, x in parts.items() if x is not None}}
        self.requests += len(selected)
        self.hits += len(selected_set.intersection(old))
        admit = self._rank(layer, selected_set)
        missing = [p for p in selected if p not in old and p not in predicted]
        if self.packed:
            # Only QSA uses this path. Its compact gather concatenates along
            # the token axis, so all cold pages can be decoded in one block.
            pages = dict(old)
            source = self.cache.payloads(layer, missing, merge=True)
            for p, payload in zip(missing, source, strict=True):
                # Never pin the entire merged read behind a single page.
                pages[p] = bytes(payload) if p in admit else payload
            self.resident[layer] = {p: pages[p] for p in admit}
            self.peak = max(self.peak, self.held())
            if selected:
                kv = self.store.codec.decode_pages([pages[p] for p in selected])
                yield kv if fast else np.asarray(kv)
            yield from self.cache.hot_blocks(layer)
            return
        # The underlying iterator appends the hot ring after the requested pages.
        source = self.cache.blocks(layer, pages=missing, lazy=fast)
        new = {p: x for p, x in old.items() if p in admit}
        for p in selected:
            if p in old:
                kv = old[p]
            elif p in predicted:
                kv = predicted.pop(p)
            else:
                kv = next(source)
            if p in admit:
                if isinstance(kv, np.ndarray):
                    kv = mx.array(kv)
                new[p] = kv
            yield kv if fast else np.asarray(kv)
        joined = self.whole[layer][2] if self.whole[layer] else 0
        self.resident[layer] = {p: x for p, x in new.items() if p >= joined}
        self.peak = max(self.peak, self.held())
        yield from source
        # All reads for this layer have finished. The next positional read runs
        # during this layer's fused attention, MLP and the next QKV projection.
        self.predict(layer + 1)

    def stats(self):
        return dict(reuse_budget=self.budget, reuse_packed=self.packed,
                    reuse_bytes=self.held(), reuse_auto=self.auto, reuse_peak=self.peak,
                    reuse_grown=self.grown, reuse_shrunk=self.shrunk, reuse_evicted=self.evicted,
                    requests=self.requests, hits=self.hits,
                    prefetched=self.prefetched, useful=self.useful, ready=self.ready,
                    hinted_layers=self.hinted,
                    wasted_bytes=(self.prefetched-self.useful)*self.store.record_bytes)

    def close(self):
        if self.pending is not None:
            for _, future in self.pending[2]:
                future.cancel()
            self.pending = None
        self.resident.clear()
        self.whole = []

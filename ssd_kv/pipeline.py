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
        self.reset_history()

    @property
    def inside(self):
        """Bytes of retained pages that come out of the workspace."""
        return 0 if self.auto else self.budget

    def held(self):
        return sum(len(x) for x in self.resident) * self.unit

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
        self.budget = slots * self.row

    def reset_history(self, keep=0):
        """Forget access history. Resident pages below `keep` stay: a rewind
        to a shared prefix leaves those file pages unchanged."""
        old = getattr(self, "resident", None) or [{} for _ in self.cache.positions]
        self.resident = [{p: x for p, x in pages.items() if p < keep} for pages in old]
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

    def blocks(self, layer, selected, fast):
        """Fill holes from SSD and yield in exactly the selector's original order."""
        selected_set = set(selected)
        predicted = self._receive(layer, selected_set)
        old = self.resident[layer]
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
        self.resident[layer] = new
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

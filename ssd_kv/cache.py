"""A fixed ring per layer. Positions are independent of storage addresses."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import islice

import numpy as np

from .index import PageIndex
from .store import PageStore


class PagedKV:
    def __init__(self, layers, heads, dim, page_tokens, ram_bytes, disk_bytes,
                 context, directory=None, nocache=True, prefetch=False, fraction=1.0, ssd_bits=16,
                 fine=False, read_depth=4):
        if read_depth < 1:
            raise ValueError("Profondità di lettura non valida")
        if fraction is not None and not 0 < fraction <= 1:
            raise ValueError('Frazione richiesta fuori da (0, 1]')
        self.fraction = fraction
        if min(context, page_tokens, layers, heads, dim) < 1:
            raise ValueError("Dimensioni non valide")
        self.context = context
        self.page = page_tokens
        self.positions = [0] * layers
        # First row written since DecodePipeline.glued last looked, for each layer.
        self.touched = [0] * layers
        self.store = PageStore(layers, heads, self.page, dim, disk_bytes, directory, nocache, ssd_bits)
        try:
            # Small single-page reads need several in flight to use the SSD
            # (100 KiB: 0.67 GB/s alone, 2 GB/s with four). No prefetch, one reader.
            self.depth = read_depth if prefetch else 1
            row = layers * self.store.page_bytes
            pages = (context+self.page-1)//self.page
            capacity = min(pages-1, disk_bytes//(layers*self.store.record_bytes))
            # Keep the hot ring layout stable even as the index grows.
            index_limit = capacity*layers*heads*dim*4 if fraction != 1 else 0
            # Queued records plus the current one, MLX import and incoming FP16
            # chunk. Read window and queued attention pages may only use RAM
            # that no hot slot can use; otherwise they shrink.
            def reserved(depth, queued):
                reserve = (max(2, depth + 1) * self.store.record_bytes
                           + (2 + queued) * self.store.page_bytes)
                if self.store.codec:
                    # The encoded page, its FP16 input and GPU quantization outputs.
                    reserve += 2 * self.store.page_bytes
                return reserve
            def plan(depth, queued):
                reserve = reserved(depth, queued)
                return reserve, min((ram_bytes - reserve - index_limit) // row, pages)
            if ram_bytes == "auto":
                # Deterministic, never from free RAM: with lossy ssd_bits the
                # number of hot pages changes the output. Two hot pages per
                # layer plus the full read window and queue.
                ram_bytes = reserved(self.depth, 2) + index_limit + 2 * row
            self.ram_bytes = ram_bytes
            slots = plan(1, 0)[1]
            self.queued = 2
            while self.queued and plan(1, self.queued)[1] < slots:
                self.queued -= 1
            while self.depth > 1 and plan(self.depth, self.queued)[1] < slots:
                self.depth -= 1
            self.reserve, self.slots = plan(self.depth, self.queued)
            if self.slots < 1:
                raise BufferError(f"Budget KV minimo {row + self.reserve + index_limit} byte")
            self.index = PageIndex(layers, capacity, heads, dim, fine=fine) if fraction != 1 else None
            self.hot = np.empty((layers, self.slots, *self.store.shape), dtype=np.float16)
            self.pool = ThreadPoolExecutor(max_workers=self.depth) if prefetch else None
        except Exception:
            self.store.close()
            raise

    @property
    def index_bytes(self):
        return self.index.bounds.nbytes if self.index is not None else 0

    def cold_count(self, end):
        return max(0, (end+self.page-1)//self.page - self.slots)

    def check_step(self, n, *, initial=False, span=False):
        # span: a multi-page continuation written page by page (Qwen4).
        if (n < 1 or len(set(self.positions)) != 1 or
                (self.positions[0] != 0 if initial else n > self.page and not span)):
            raise ValueError("Chunk non valido o layer disallineati")
        end = self.positions[0] + n
        if end > self.context:
            raise ValueError("Finestra nativa superata")
        if self.cold_count(end) * len(self.positions) * self.store.record_bytes > self.store.limit:
            raise BufferError("Budget SSD insufficiente per il prossimo passo")

    def selected(self, layer, query=None, *, record=True):
        end = self.positions[layer]
        cold = self.cold_count(end)
        pages = range(cold)
        if query is not None and self.fraction != 1 and cold:
            if self.index.count[layer] != cold:
                raise RuntimeError("Indice e pagine disallineati")
            pages = self.index.select(layer, np.asarray(query), self.fraction, record=record)
        return pages

    def blocks(self, layer, query=None, *, pages=None, lazy=False):
        if pages is None:
            pages = self.selected(layer, query)
        for payload in self.payloads(layer, pages, merge=lazy):
            kv = self.store.unpack(payload)
            yield kv if lazy else np.asarray(kv)
            del payload, kv
        yield from self.hot_blocks(layer)

    def payloads(self, layer, pages, *, merge):
        """Verified views into read spans, in page order. Copy before retaining."""
        spans = self.store.spans(pages, merge=merge)
        if self.pool is None:
            for span in spans:
                yield from self.store.read_span(layer, *span)
        else:
            # Keep up to `depth` positional reads in flight, consumed in order.
            window = deque(self.pool.submit(self.store.read_span, layer, *span)
                           for span in islice(spans, self.depth))
            try:
                while window:
                    payloads = window.popleft().result()
                    span = next(spans, None)
                    if span is not None:
                        window.append(self.pool.submit(self.store.read_span, layer, *span))
                    yield from payloads
                    del payloads
            finally:
                # Abandoned or failed iteration: never leave reads running
                # against a buffer budget that the caller considers released.
                for future in window:
                    future.cancel()
                wait(window)

    def hot_blocks(self, layer):
        end = self.positions[layer]
        for p in range(self.cold_count(end), (end+self.page-1)//self.page):
            yield self.hot[layer, p % self.slots, :, :, :min(self.page, end-p*self.page), :]

    def append(self, layer, k, v):
        # Called in layer order after attention, for at most one page of new tokens.
        _, h, p, d = self.store.shape
        n = k.shape[1]
        if not 1 <= n <= p or k.shape != (h, n, d) or v.shape != k.shape:
            raise ValueError("Forma del chunk KV non valida")
        if k.dtype != np.float16 or v.dtype != np.float16:
            raise TypeError("Solo KV FP16")
        pos = self.positions[layer]
        if pos+n > self.context:
            raise ValueError("Finestra nativa superata")
        self.touched[layer] = min(self.touched[layer], pos)
        i = 0
        while i < n:
            page, start = divmod(pos+i, p)
            slot = self.hot[layer, page % self.slots]
            if start == 0 and page >= self.slots:
                self.store.append(layer, page-self.slots, slot)
                if self.index is not None:
                    self.index.add(layer, page-self.slots, slot[0])
            length = min(p-start, n-i)
            slot[0, :, start:start+length] = k[:, i:i+length]
            slot[1, :, start:start+length] = v[:, i:i+length]
            i += length
        self.positions[layer] = pos+n

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.store.close()
        self.hot = self.index = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

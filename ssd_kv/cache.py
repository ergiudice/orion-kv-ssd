"""A fixed ring per layer. Positions are independent of storage addresses."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .index import PageIndex
from .store import PageStore


class PagedKV:
    def __init__(self, layers, heads, dim, page_tokens, ram_bytes, disk_bytes,
                 context, directory=None, nocache=True, prefetch=False, fraction=1.0):
        if fraction is not None and not 0 < fraction <= 1:
            raise ValueError('Frazione richiesta fuori da (0, 1]')
        self.fraction = fraction
        if min(context, page_tokens, layers, heads, dim) < 1:
            raise ValueError("Dimensioni non valide")
        self.context = context
        self.page = page_tokens
        self.positions = [0] * layers
        self.store = PageStore(layers, heads, self.page, dim, disk_bytes, directory, nocache)
        try:
            # One current and one queued record, MLX import and incoming FP16 chunk.
            self.reserve = 2 * self.store.record_bytes + 2 * self.store.page_bytes
            row = layers * self.store.page_bytes
            pages = (context+self.page-1)//self.page
            capacity = min(pages-1, disk_bytes//(layers*self.store.record_bytes))
            self.index_bytes = capacity*layers*heads*dim*4 if fraction != 1 else 0
            self.slots = min((ram_bytes - self.reserve - self.index_bytes) // row, pages)
            if self.slots < 1:
                raise BufferError(f"Budget KV minimo {row + self.reserve + self.index_bytes} byte")
            self.index = PageIndex(layers, capacity, heads, dim) if fraction != 1 else None
            self.hot = np.empty((layers, self.slots, *self.store.shape), dtype=np.float16)
            self.pool = ThreadPoolExecutor(max_workers=1) if prefetch else None
        except Exception:
            self.store.close()
            raise

    def cold_count(self, end):
        return max(0, (end+self.page-1)//self.page - self.slots)

    def check_step(self, n):
        if not 1 <= n <= self.page or len(set(self.positions)) != 1:
            raise ValueError("Chunk non valido o layer disallineati")
        end = self.positions[0] + n
        if end > self.context:
            raise ValueError("Finestra nativa superata")
        if self.cold_count(end) * len(self.positions) * self.store.record_bytes > self.store.limit:
            raise BufferError("Budget SSD insufficiente per il prossimo passo")

    def blocks(self, layer, query=None):
        end = self.positions[layer]
        cold = self.cold_count(end)
        pages = range(cold)
        if query is not None and self.fraction != 1 and cold:
            if self.index.count[layer] != cold:
                raise RuntimeError("Indice e pagine disallineati")
            pages = self.index.select(layer, np.asarray(query), self.fraction)
        pending = None
        for offset, p in enumerate(pages):
            kv = pending.result() if pending else self.store.read(layer, p)
            pending = None
            if self.pool and offset + 1 < len(pages):
                pending = self.pool.submit(self.store.read, layer, pages[offset+1])
            yield kv
            del kv
        for p in range(cold, (end+self.page-1)//self.page):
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

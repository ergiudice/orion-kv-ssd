"""Immutable optional snapshot followed by a private append-only scratch file."""
import fcntl
import os
import struct
import tempfile
import threading
import zlib

import numpy as np


class PageStore:
    # An optional layer-major prefix precedes the usual page-major tail.
    header = struct.Struct("<4sIQQI")

    def __init__(self, layers, heads, tokens, dim, disk_bytes, directory=None, nocache=True, ssd_bits=16):
        if min(layers, heads, tokens, dim) < 1 or disk_bytes < 0:
            raise ValueError("Dimensioni o limite SSD non validi")
        self.layers = layers
        self.shape = (2, heads, tokens, dim)
        self.page_bytes = 4 * heads * tokens * dim
        self.prefix_pages = 0
        self.awaited = None  # offsets still to write, during expect()
        self.mirror = None
        self.bits = ssd_bits
        self.codec = None
        if ssd_bits != 16:
            from .codec import ColdCodec, MixedCodec
            self.codec = MixedCodec(self.shape) if ssd_bits == "mixed" else ColdCodec(self.shape, ssd_bits)
        self.payload_bytes = self.codec.size if self.codec else self.page_bytes
        self.magic = {16: b"SKV1", 8: b"SKV8", 4: b"SKV4", "mixed": b"SKVN"}[ssd_bits]
        if ssd_bits == "mixed" and not self.codec.centered:
            self.magic = b"SKVM"
        self.record_bytes = (self.header.size + self.payload_bytes + 4095) // 4096 * 4096
        self.limit = disk_bytes
        self.written = self.read_bytes = self.read_calls = 0
        # Reads may run on several worker threads at once.
        self.counters = threading.Lock()
        # Large sequential spans read at ~4 GB/s on an M4. Splitting them into
        # 1 MiB pieces halved throughput (scripts/decode_io_bench.py).
        self.merge_bytes = 8 << 20
        self.snapshot = None
        self.parts = []     # read-only files under this one: (start, end, file, offset)
        self.base_bytes = 0
        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)
        self.nocache = False
        try:
            if nocache and hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(self.file, fcntl.F_NOCACHE, 1)
                self.nocache = True
        except Exception:
            self.close()
            raise

    def offset(self, layer, page):
        if not 0 <= layer < self.layers or page < 0:
            raise ValueError("Indirizzo pagina non valido")
        if page < self.prefix_pages:
            return (layer * self.prefix_pages + page) * self.record_bytes
        return (page * self.layers + layer) * self.record_bytes

    def attach(self, source, start, length):
        """Keep verified records in the read-only snapshot, even after replacement.
        Called again, the next file continues where the last one ends."""
        end = self.base_bytes + length
        if self.written != self.base_bytes or length < 0 or end > self.limit:
            raise ValueError("Archivio KV non vuoto o troppo grande")
        if (self.bits == "mixed" and self.codec.centered and length and not self.written
                and os.pread(source.fileno(), 4, start) == b"SKVM"):
            # Saved before the pages were centered. It goes on as it was: the
            # record is as long, and packing it again would add to its error.
            from .codec import MixedCodec
            self.codec, self.magic = MixedCodec(self.shape, centered=False), b"SKVM"
        part = os.fdopen(os.dup(source.fileno()), "rb", buffering=0)
        self.snapshot = self.snapshot or part
        self.parts.append((self.base_bytes, end, part, start))
        self.base_bytes = self.written = end

    def raw_read(self, offset, length):
        end = offset + length
        out = [os.pread(f.fileno(), min(stop, end)-max(start, offset), at+max(start, offset)-start)
               for start, stop, f, at in self.parts if start < end and offset < stop]
        if end > self.base_bytes:
            start = max(offset, self.base_bytes)
            out.append(os.pread(self.file.fileno(), end-start, start-self.base_bytes))
        return out[0] if len(out) == 1 else b"".join(out)

    def rewind(self, end):
        if not self.base_bytes <= end <= self.written:
            raise ValueError("Posizione di ripristino non valida")
        self.file.truncate(end-self.base_bytes)
        self.written = end

    def expect(self, start, stop):
        """Pages start..stop of every layer are about to come layer by layer
        instead of page by page. They go where they always would. Close with
        settled(). Reading one before it is written fails its checksum."""
        offsets = sorted(self.offset(layer, page) for page in range(start, stop) for layer in range(self.layers))
        if self.awaited is not None or offsets != [
                self.written + n*self.record_bytes for n in range(len(offsets))]:
            raise ValueError("Pagine non contigue o sovrascrittura")
        if self.written + len(offsets)*self.record_bytes > self.limit:
            raise BufferError("Budget SSD esaurito")
        self.awaited = set(offsets)
        self.written += len(offsets)*self.record_bytes

    def settled(self):
        if self.awaited:
            raise RuntimeError("Pagine KV mancanti")
        self.awaited = None

    def append(self, layer, page, kv):
        offset = self.offset(layer, page)
        if (offset != self.written if self.awaited is None else offset not in self.awaited):
            raise ValueError("Pagine non contigue o sovrascrittura")
        if offset + self.record_bytes > self.limit:
            raise BufferError("Budget SSD esaurito")
        if kv.shape != self.shape or kv.dtype != np.float16 or not kv.flags.c_contiguous:
            raise ValueError("Pagina FP16 completa e contigua richiesta")
        payload = self.codec.encode(kv) if self.codec else memoryview(kv).cast("B")
        record = bytearray(self.record_bytes)
        self.header.pack_into(record, 0, self.magic, layer, page, self.payload_bytes, zlib.crc32(payload))
        data = memoryview(record)
        data[self.header.size:self.header.size+self.payload_bytes] = payload
        while data:
            count = os.pwrite(self.file.fileno(), data, offset-self.base_bytes)
            if count <= 0:
                raise OSError("Scrittura incompleta")
            offset += count
            data = data[count:]
        if self.awaited is None:
            self.written = offset
        else:
            self.awaited.remove(self.offset(layer, page))
        if self.mirror is not None:
            self.mirror.append(layer, page, payload)

    def spans(self, pages, merge):
        # Only the initial layer-major region can be coalesced. Never fetch
        # gaps in a sparse selection or records belonging to another layer.
        limit = max(1, self.merge_bytes // self.record_bytes) if merge else 1
        start = count = 0
        for p in pages:
            if count and (p != start+count or p >= self.prefix_pages or count >= limit):
                yield start, count
                count = 0
            if count == 0:
                start = p
            count += 1
        if count:
            yield start, count

    def read_span(self, layer, page, count):
        if count < 1 or (count > 1 and page+count > self.prefix_pages):
            raise ValueError("Intervallo non contiguo")
        offset = self.offset(layer, page)
        length = self.record_bytes * count
        if offset + length > self.written:
            raise IndexError("Pagina non ancora archiviata")
        data = memoryview(self.raw_read(offset, length))
        with self.counters:
            self.read_calls += 1
            self.read_bytes += len(data)
        if len(data) != length:
            raise OSError("Pagina troncata")
        return [self._verify(data, i*self.record_bytes, layer, page+i) for i in range(count)]

    def _read_to(self, offset, views):
        """raw_read() into memory that is already there, one view after another."""
        views = [v for v in views if len(v)]
        while views:
            file, at, left = self.file, offset-self.base_bytes, None
            for start, stop, part, begin in self.parts:
                if start <= offset < stop:
                    file, at, left = part, offset-start+begin, stop-offset
            some, size = [], 0
            for v in views[:512]:       # the system takes 1024 at most
                some.append(v if left is None else v[:left-size])
                size += len(some[-1])
                if size == left:
                    break
            count = os.preadv(file.fileno(), some, at)
            if count <= 0:
                raise OSError("Pagina troncata")
            offset += count
            while views and count >= len(views[0]):
                count -= len(views.pop(0))
            if count:
                views[0] = views[0][count:]

    def read_into(self, layer, pages, out, pool=None, gap=8):
        """The records of the ascending `pages` of a layer in the rows of `out`,
        each one checked as in read_span(). Where a prompt wrote them side by
        side, up to `gap` pages nobody asked for are read too and dropped: it
        costs less than another read."""
        pages, count, size = np.asarray(pages, np.int64), len(out), self.record_bytes
        if (out.dtype != np.uint8 or out.shape != (count, size) or not out.flags.c_contiguous
                or len(pages) != count or (np.diff(pages) < 1).any()):
            raise ValueError("Spazio per le pagine non valido")
        if not count:
            return
        if pages[0] < 0 or max(self.offset(layer, int(p)) for p in pages[[0, -1]]) + size > self.written:
            raise IndexError("Pagina non ancora archiviata")
        head = np.dtype([("magic", "S4"), ("layer", "<u4"), ("page", "<u8"), ("size", "<u8"), ("crc", "<u4")])

        def get(a, b):
            some, view = pages[a:b], memoryview(out[a:b]).cast("B")
            apart = (np.diff(some) > gap+1) | (some[1:] >= self.prefix_pages)
            cuts = [0, *(np.flatnonzero(apart)+1).tolist(), b-a]
            unused = memoryview(bytearray(gap*size))
            for first, last in zip(cuts, cuts[1:]):
                views, whole = [], some[first:last].tolist()
                for n, page in enumerate(whole, first):
                    if n > first:
                        views.append(unused[:(page-whole[n-first-1]-1)*size])
                    views.append(view[n*size:(n+1)*size])
                self._read_to(self.offset(layer, whole[0]), views)
                with self.counters:
                    self.read_calls += 1
                    self.read_bytes += (whole[-1]-whole[0]+1)*size
            heads = np.ndarray(b-a, head, view, strides=(size,))
            if ((heads["magic"] != self.magic).any() or (heads["layer"] != layer).any()
                    or (heads["page"] != some).any() or (heads["size"] != self.payload_bytes).any()):
                raise OSError("Intestazione pagina non valida")
            start, end = self.header.size, self.header.size+self.payload_bytes
            sums = [zlib.crc32(view[at+start:at+end]) for at in range(0, (b-a)*size, size)]
            if (heads["crc"] != sums).any():
                raise OSError("Checksum pagina non valido")

        step = min(256, max(8, -(-count // 4)))     # a few pages: still four reads at a time
        jobs = [(a, min(count, a+step)) for a in range(0, count, step)]
        if pool is None:
            for job in jobs:
                get(*job)
        else:
            for job in [pool.submit(get, *job) for job in jobs]:
                job.result()

    def _verify(self, data, offset, layer, page):
        magic, lno, pno, size, crc = self.header.unpack_from(data, offset)
        if (magic, lno, pno, size) != (self.magic, layer, page, self.payload_bytes):
            raise OSError("Intestazione pagina non valida")
        start = offset + self.header.size
        payload = data[start:start+size]
        if zlib.crc32(payload) != crc:
            raise OSError("Checksum pagina non valido")
        return payload

    def unpack(self, payload):
        if self.codec:
            return self.codec.decode(payload)
        return np.frombuffer(payload, dtype=np.float16).reshape(self.shape)

    def read(self, layer, page):
        return np.asarray(self.unpack(self.read_span(layer, page, 1)[0]))

    def close(self):
        if self.mirror is not None:
            self.mirror.close()
            self.mirror = None
        for _, _, part, _ in self.parts:
            part.close()
        self.parts, self.snapshot = [], None
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

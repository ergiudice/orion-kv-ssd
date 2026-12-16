"""Private, append-only scratch file. No prompt or index survives close."""
import fcntl
import os
import struct
import tempfile
import zlib

import numpy as np


class PageStore:
    # Each record is one layer, ordered by absolute page and then layer.
    header = struct.Struct("<4sIQQI")

    def __init__(self, layers, heads, tokens, dim, disk_bytes, directory=None, nocache=True):
        if min(layers, heads, tokens, dim) < 1 or disk_bytes < 0:
            raise ValueError("Dimensioni o limite SSD non validi")
        self.layers = layers
        self.shape = (2, heads, tokens, dim)
        self.page_bytes = 4 * heads * tokens * dim
        self.record_bytes = (self.header.size + self.page_bytes + 4095) // 4096 * 4096
        self.limit = disk_bytes
        self.written = self.read_bytes = 0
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
        return (page * self.layers + layer) * self.record_bytes

    def append(self, layer, page, kv):
        offset = self.offset(layer, page)
        if offset != self.written:
            raise ValueError("Pagine non contigue o sovrascrittura")
        if offset + self.record_bytes > self.limit:
            raise BufferError("Budget SSD esaurito")
        if kv.shape != self.shape or kv.dtype != np.float16 or not kv.flags.c_contiguous:
            raise ValueError("Pagina FP16 completa e contigua richiesta")
        record = bytearray(self.record_bytes)
        self.header.pack_into(record, 0, b"SKV1", layer, page, self.page_bytes, zlib.crc32(kv))
        data = memoryview(record)
        data[self.header.size:self.header.size+self.page_bytes] = memoryview(kv).cast("B")
        while data:
            count = os.pwrite(self.file.fileno(), data, offset)
            if count <= 0:
                raise OSError("Scrittura incompleta")
            offset += count
            data = data[count:]
        self.written = offset

    def read(self, layer, page):
        offset = self.offset(layer, page)
        if offset >= self.written:
            raise IndexError("Pagina non ancora archiviata")
        data = os.pread(self.file.fileno(), self.record_bytes, offset)
        self.read_bytes += len(data)
        if len(data) != self.record_bytes:
            raise OSError("Pagina troncata")
        magic, lno, pno, size, crc = self.header.unpack_from(data)
        if (magic, lno, pno, size) != (b"SKV1", layer, page, self.page_bytes):
            raise OSError("Intestazione pagina non valida")
        payload = memoryview(data)[self.header.size:self.header.size+size]
        if zlib.crc32(payload) != crc:
            raise OSError("Checksum pagina non valido")
        return np.frombuffer(payload, dtype=np.float16).reshape(self.shape)

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

"""Private scratch for layer-first prefill when only one KV layer fits."""
import tempfile
import zlib

import mlx.core as mx
import numpy as np


class HiddenTiles:
    def __init__(self, directory, tile, width):
        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)
        self.stride = tile * width * 2      # the widest; a layer may give less
        self.records = {}
        self.read = self.written = 0

    def put(self, i, hidden):
        data = memoryview(np.ascontiguousarray(hidden)).cast("B")
        if hidden.dtype != mx.float16 or len(data) > self.stride:
            raise ValueError("Blocco di attivazioni non valido")
        self.file.seek(i * self.stride)
        self.records[i] = len(data), zlib.crc32(data), hidden.shape
        while data:
            n = self.file.write(data)
            if not n:
                raise OSError("Scrittura incompleta delle attivazioni")
            self.written += n
            data = data[n:]

    def get(self, i):
        self.file.seek(i * self.stride)
        size, crc, shape = self.records[i]
        data = self.file.read(size)
        self.read += len(data)
        if len(data) != size or zlib.crc32(data) != crc:
            raise OSError("Blocco di attivazioni corrotto")
        return mx.array(np.frombuffer(data, np.float16).reshape(shape))

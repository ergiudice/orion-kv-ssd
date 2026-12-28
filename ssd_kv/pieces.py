"""The exact K/V of a long prompt that is read a piece at a time.

A prompt goes layer by layer, and its activations wait in memory for the next
layer: about 24 KiB a token, 12 GiB at 512K tokens. Read in pieces they take as
much as one piece. The later pieces need the FP16 K/V of the earlier ones as
the prefill computed them, not as the KV file rounds them, or the result would
have other bits: 20 KiB a token over ten layers. They wait here, in a private
file without a name, and come back one layer at a time."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import shutil
import tempfile
import zlib

import mlx.core as mx
import numpy as np

BLOCK = 8 << 20


class Pieces:
    ROW = 2*2*256       # bytes of the K of a token, and of its V

    def __init__(self, layers, total):
        self.layers, self.total = layers, total
        self.rows, self.last = [0]*layers, False    # written so far; the last piece writes nothing
        need, free = 2*layers*total*self.ROW, shutil.disk_usage(tempfile.gettempdir()).free
        if need + (2 << 30) > free:
            raise BufferError(f"Per leggere un testo così lungo servono {need/2**30:.1f} GiB temporanei "
                              f"più 2 GiB di margine, liberi {free/2**30:.1f} GiB")
        self.sums = {}      # (layer, part, first row): (rows, checksum)
        self.file = tempfile.TemporaryFile(buffering=0)
        self.pool = ThreadPoolExecutor(4)
        if hasattr(fcntl, "F_NOCACHE"):     # leave the file cache to the experts
            fcntl.fcntl(self.file, fcntl.F_NOCACHE, 1)

    def _at(self, layer, part, row):
        return ((2*layer + part)*self.total + row)*self.ROW

    def _blocks(self, rows):
        step = BLOCK // self.ROW
        return [(a, min(step, rows-a)) for a in range(0, rows, step)]

    def write(self, layer, k, v):
        """The rows of a layer up to here: those not written yet."""
        start = self.rows[layer]
        self.rows[layer], k, v = len(k), k[start:], v[start:]

        def put(part, x, first, count):
            data = memoryview(x[first:first+count]).cast("B")
            at, crc = self._at(layer, part, start+first), zlib.crc32(data)
            while data:
                n = os.pwrite(self.file.fileno(), data, at)
                if n <= 0:
                    raise OSError("Scrittura incompleta")
                at, data = at+n, data[n:]
            return (layer, part, start+first), (count, crc)

        self.sums.update(self.pool.map(lambda job: put(*job), [
            (part, x, *block) for part, x in enumerate((k, v)) for block in self._blocks(len(x))]))

    def read(self, layer, k, v):
        """The rows written so far, into the first rows of k and v."""
        def get(job):
            (_, part, first), (count, crc) = job
            data = memoryview((k, v)[part][first:first+count]).cast("B")
            if (os.preadv(self.file.fileno(), [data], self._at(layer, part, first)) != len(data)
                    or zlib.crc32(data) != crc):
                raise OSError("Dati intermedi della lettura danneggiati")

        list(self.pool.map(get, [x for x in self.sums.items() if x[0][0] == layer]))

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.file.close()


def room(rows):
    """K and V for so many tokens, in memory the GPU and the disk both use."""
    kv = [mx.zeros((rows, 2, 256), mx.float16) for _ in range(2)]
    mx.eval(kv)
    return kv, [np.asarray(x) for x in kv]

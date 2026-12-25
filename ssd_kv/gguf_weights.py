"""Read selected expert matrices and embedding rows without loading a GGUF."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import mmap
import os
from pathlib import Path
import struct

import gguf
import mlx.core as mx
import numpy as np


SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


def read_header(path, wanted):
    """The metadata whose keys satisfy `wanted`, and every tensor as (shape,
    type, offset, bytes), like gguf.GGUFReader. That one builds a NumPy view of
    each word of the tokenizer: about ten seconds a file, against a tenth."""
    with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        at = 0

        def take(form, count=1):
            nonlocal at
            values = struct.unpack_from(f"<{count}{form}", data, at)
            at += struct.calcsize(f"<{count}{form}")
            return values

        def text():
            nonlocal at
            size, = take("Q")
            at += size
            return data[at-size:at]

        def value(kind, keep):
            nonlocal at
            if kind == STRING:
                raw = text()
                return raw.decode("utf-8") if keep else None
            if kind != ARRAY:
                return take(SCALARS[kind])[0]
            (kind,), (count,) = take("I"), take("Q")
            if kind in SCALARS:
                if keep:
                    return list(take(SCALARS[kind], count))
                at += count * struct.calcsize("<" + SCALARS[kind])
            elif keep:
                return [value(kind, True) for _ in range(count)]
            elif kind == STRING:
                unpack, here = struct.Struct("<Q").unpack_from, at
                for _ in range(count):
                    here += 8 + unpack(data, here)[0]
                at = here
            else:
                for _ in range(count):
                    value(kind, False)
            return None
        if data[:4] != b"GGUF":
            raise ValueError("Non è un file GGUF")
        at = 4
        version, = take("I")
        if version not in (2, 3):
            raise ValueError(f"Versione GGUF non supportata: {version}")
        tensors, fields = take("Q", 2)
        meta, align = {}, 32
        for _ in range(fields):
            key = text().decode("utf-8")
            kind, = take("I")
            keep = wanted(key)
            found = value(kind, keep or key == "general.alignment")
            if key == "general.alignment":
                align = found
            if keep:
                meta[key] = found
        table = []
        for _ in range(tensors):
            name = text().decode("utf-8")
            shape = take("Q", take("I")[0])[::-1]
            (kind,), (offset,) = take("I"), take("Q")
            table.append((name, shape, gguf.GGMLQuantizationType(kind), offset))
        start, out, size = -(-at // align) * align, {}, len(data)
        for name, shape, kind, offset in table:
            block, width = gguf.GGML_QUANT_SIZES[kind]
            length = int(np.prod(shape, dtype=np.int64)) // block * width
            if start + offset + length > size:
                raise ValueError(f"GGUF troncato in {name}")
            out[name] = shape, kind, start + offset, length
        return meta, out


class Weights:
    """GGUF metadata is mapped read-only. Model data travels through pread."""

    def __init__(self, path):
        self.meta, tensors = read_header(path, lambda k: k.startswith("qwen4exp.") or
                                         k in ("general.architecture", "general.file_type"))
        self.tensors = {k.removesuffix(".weight"): v for k, v in tensors.items()}
        self.file = Path(path).open("rb", buffering=0)
        self.readers = ThreadPoolExecutor(max_workers=4)
        self.scatter = ThreadPoolExecutor(max_workers=16)
        # One background reader that warms the page cache with the next
        # layer's experts during prefill. Bytes are discarded; nothing in MLX.
        self.warmer = ThreadPoolExecutor(max_workers=1)
        self.warming = None
        self.bytes = Counter()
        self.calls = Counter()
        self.pack_dense = False
        self.pending = {}
        self.compressed = {}
        self.resident = {}
        self.resident_bytes = 0

    def close(self):
        self.readers.shutdown(wait=True, cancel_futures=True)
        self.scatter.shutdown(wait=True, cancel_futures=True)
        self.warmer.shutdown(wait=True, cancel_futures=True)
        self.resident.clear()
        self.pending.clear()
        self.compressed.clear()
        self.resident_bytes = 0
        self.file.close()

    def warm_experts(self, number):
        """Read layer `number`'s expert tensors ahead into the page cache."""
        keys = [f"blk.{number}.ffn_{part}_exps" for part in ("gate", "up", "down")]
        if self.warming is not None and not self.warming.done():
            return
        spans = [self.tensors[k][2:4] for k in keys if k in self.tensors]
        def run():
            fd = self.file.fileno()
            for offset, length in spans:
                for at in range(offset, offset+length, 8 << 20):
                    os.pread(fd, min(8 << 20, offset+length-at), at)
        self.warming = self.warmer.submit(run)

    def _read(self, key, at, size, category):
        data = os.pread(self.file.fileno(), size, at)
        if len(data) != size:
            raise OSError(f"GGUF troncato in {key}")
        self.bytes[category] += size
        self.calls[category] += 1
        return data

    def _gather(self, key, runs, offset, stride, category):
        """The rows of `runs`, one after the other, read in parallel into one
        buffer. Returns at once: the call it gives back waits for them.
        Workers never touch MLX."""
        total = sum(n for _, n in runs)
        out = np.empty(total*stride, np.uint8)
        view, fd = memoryview(out), self.file.fileno()
        chunk = max(1, (4 << 20) // stride)
        parts, at = [], 0
        for start, count in runs:
            for i in range(0, count, chunk):
                n = min(chunk, count-i)
                parts.append((at*stride, n*stride, offset+(start+i)*stride))
                at += n
        def read(some):
            for to, size, where in some:
                if os.preadv(fd, [view[to:to+size]], where) != size:
                    raise OSError(f"GGUF troncato in {key}")
        jobs = []
        if len(parts) > 1 or category == "experts":
            # Large blocks fill the SSD with four readers; scattered rows, a
            # few KiB each, wait for it instead and gain from many more.
            large = total*stride >= len(parts) * (256 << 10)
            pool, share = ((self.readers, 1) if large else
                           (self.scatter, max(16, -(-len(parts)//64))))
            jobs = [pool.submit(read, parts[i:i+share]) for i in range(0, len(parts), share)]
        def wait():
            if not jobs:
                read(parts)
            for job in jobs:
                job.result()
            self.bytes[category] += total*stride
            self.calls[category] += len(parts)
            return out
        return wait

    def _matrix(self, key, rows=None, category="dense", retain=None, *, decode_only=False):
        return self._start(key, rows, category, retain, decode_only)()

    def _start(self, key, rows=None, category="dense", retain=None, decode_only=False):
        """Begin reading a matrix. The call it gives back finishes the work."""
        shape, kind, offset, length = self.tensors[key]
        block, size = gguf.GGML_QUANT_SIZES[kind]
        if shape[-1] % block or length != int(np.prod(shape)) // block * size:
            raise ValueError(f"Layout non valido per {key}")
        stride = length // shape[0]
        if rows is None:
            runs = [(0, shape[0])]
        else:
            rows = np.asarray(rows, dtype=np.int64)
            if (rows.ndim != 1 or not rows.size or rows[0] < 0 or rows[-1] >= shape[0]
                    or np.any(np.diff(rows) <= 0)):
                raise ValueError("Indici non ordinati o fuori intervallo")
            groups = np.split(rows, np.flatnonzero(np.diff(rows) > 1)+1)
            runs = [(int(g[0]), len(g)) for g in groups]
            shape = (len(rows), *shape[1:])
        if kind == gguf.GGMLQuantizationType.F32:
            raw = b"".join(self._read(key, offset+r*stride, n*stride, category) for r, n in runs)
            value = mx.array(np.frombuffer(raw, np.float32).reshape(shape))
            return lambda: value
        wait = self._gather(key, runs, offset, stride, category)
        return lambda: self._finish(key, wait(), rows, shape, kind, stride, category, retain, decode_only)

    def _finish(self, key, raw, rows, shape, kind, stride, category, retain, decode_only):
        block, size = gguf.GGML_QUANT_SIZES[kind]
        if kind.name in ("Q4_K", "Q6_K") and mx.metal.is_available():
            from .gguf_metal import expand
            if retain:
                for j, e in enumerate(range(shape[0]) if rows is None else rows.tolist()):
                    if e in retain:
                        retain[e].append(raw[j*stride:(j+1)*stride].copy())
            packed = mx.array(raw)
            if (self.pack_dense and category == "dense" and len(shape) == 2 and
                    (key.endswith((".attn_qkv_gate", ".ssm_out", ".attn_q", ".attn_output")) or key == "output")):
                self.pending[key] = packed
                if key == 'output' or decode_only:
                    self.compressed[key] = self.pending.pop(key)
                    self.resident_bytes += packed.nbytes
                    return None
            return expand(packed, kind.name, shape)
        result = np.empty(shape, np.float16)
        # Bound intermediate dequantization buffers independently of model size.
        chunk = max(1, (4 << 20) // stride)
        for i in range(0, shape[0], chunk):
            part = raw[i*stride:(i+chunk)*stride].reshape(-1, shape[-1]//block*size)
            result[i:i+chunk] = gguf.dequantize(part, kind).reshape(-1, *shape[1:])
        return mx.array(result)

    def finish_dense(self):
        for key, packed in self.pending.items():
            w = self.resident.pop(key)
            self.resident_bytes += packed.nbytes - w.nbytes
            self.compressed[key] = packed
        self.pending.clear()

    def matvec(self, key, x):
        from .qmv import qmv
        # A restored prefix has never loaded the dense prefill matrices.
        # Use the same packed kernels on the first new token as in a live session.
        if self.pack_dense and key not in self.compressed and key not in self.resident:
            expanded = self._matrix(key, decode_only=True)
            if expanded is not None:
                self.resident[key] = expanded
                self.resident_bytes += expanded.nbytes
        if key in self.compressed:
            shape, kind, _, _ = self.tensors[key]
            return qmv(x, (self.compressed[key],), kind.name, *shape)
        return x @ self.dense(key).T

    def matvecs(self, key, xs):
        """matvec for several one-row inputs, bit for bit. A packed matrix is
        read once for all of them; FP16 products stay separate, because MLX
        rounds a grouped one differently."""
        first = self.matvec(key, xs[0]) if key not in self.compressed else None
        if key not in self.compressed:
            return [first] + [self.matvec(key, x) for x in xs[1:]]
        from .qmv import qmm
        shape, kind, _, _ = self.tensors[key]
        out = []
        for s in range(0, len(xs), 32):
            y = qmm(mx.concatenate(xs[s:s+32]), self.compressed[key], kind.name, *shape)
            out += [y[r:r+1] for r in range(y.shape[0])]
        return out

    def dense(self, key):
        if key.endswith("_exps") or key in ("token_embd", "per_layer_token_embd"):
            raise ValueError("I pesi selettivi richiedono indici espliciti")
        if key not in self.resident:
            w = self._matrix(key)
            self.resident[key] = w
            self.resident_bytes += w.nbytes
        return self.resident[key]

    def embedding(self, key, ids):
        rows, inverse = np.unique(ids, return_inverse=True)
        weights = self._matrix(key, rows, category=key)
        return weights[mx.array(inverse.reshape(ids.shape).astype(np.int32))]

    def experts(self, number, ids, retain=None):
        # Local expert indices are a dense remapping of the router's choices.
        rows = np.unique(ids)
        if not len(rows) or rows[0] < 0 or rows[-1] >= 256:
            raise ValueError("Esperto fuori intervallo")
        remap = np.full(256, -1, np.int32)
        remap[rows] = np.arange(len(rows))
        # All three are read at once: the GPU expands one while the next arrives.
        started = [self._start(f"blk.{number}.ffn_{part}_exps", rows, "experts", retain)
                   for part in ("gate", "up", "down")]
        return mx.array(remap), [finish() for finish in started]

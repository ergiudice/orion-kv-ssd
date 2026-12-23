"""Read selected expert matrices and embedding rows without loading a GGUF."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import gguf
import mlx.core as mx
import numpy as np


class Weights:
    """GGUF metadata is mapped read-only. Model data travels through pread."""

    def __init__(self, path):
        reader = gguf.GGUFReader(str(path), mode="r")
        self.meta = {k: v.contents() for k, v in reader.fields.items()
                     if k.startswith("qwen4exp.") or k in ("general.architecture", "general.file_type")}
        self.tensors = {t.name.removesuffix(".weight"):
                        (tuple(map(int, t.shape[::-1])), t.tensor_type, int(t.data_offset),
                         int(t.n_bytes)) for t in reader.tensors}
        self.file = Path(path).open("rb", buffering=0)
        self.readers = ThreadPoolExecutor(max_workers=4)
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

    def _expert_runs(self, key, runs, offset, stride):
        # Bound outstanding I/O to four chunks. Workers never touch MLX.
        chunk = max(1, (4 << 20) // stride)
        queue = deque()
        def receive():
            start, n, job = queue.popleft()
            buf = job.result()
            if len(buf) != n * stride:
                raise OSError(f"GGUF troncato in {key}")
            self.bytes["experts"] += len(buf)
            self.calls["experts"] += 1
            return start, n, buf
        for start, count in runs:
            for i in range(start, start+count, chunk):
                n = min(chunk, start+count-i)
                job = self.readers.submit(os.pread, self.file.fileno(), n*stride, offset+i*stride)
                queue.append((i, n, job))
                if len(queue) == 4:
                    yield receive()
        while queue:
            yield receive()

    def _matrix(self, key, rows=None, category="dense", retain=None, *, decode_only=False):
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
            return mx.array(np.frombuffer(raw, np.float32).reshape(shape))
        if kind.name in ("Q4_K", "Q6_K") and mx.metal.is_available():
            from .gguf_metal import expand
            packed = []
            if category == "experts" and len(rows) > 8:
                buffers = self._expert_runs(key, runs, offset, stride)
            else:
                buffers = ((r, n, self._read(key, offset+r*stride, n*stride, category))
                           for r, n in runs)
            for r, n, buf in buffers:
                packed.append(mx.array(np.frombuffer(buf,np.uint8)))
                if retain:
                    for e in range(r,r+n):
                        if e in retain:
                            retain[e].append(buf[(e-r)*stride:(e-r+1)*stride])
            packed = mx.concatenate(packed)
            if (self.pack_dense and category == "dense" and len(shape) == 2 and
                    (key.endswith((".attn_qkv_gate", ".ssm_out", ".attn_q", ".attn_output")) or key == "output")):
                self.pending[key] = packed
                if key == 'output' or decode_only:
                    self.compressed[key] = self.pending.pop(key)
                    self.resident_bytes += packed.nbytes
                    return None
            return expand(packed, kind.name, shape)
        result = np.empty(shape, np.float16)
        n = 0
        # Bound intermediate dequantization buffers independently of model size.
        chunk = max(1, (4 << 20) // stride)
        for start, count in runs:
            for i in range(start, start+count, chunk):
                take = min(start+count-i, chunk)
                buf = self._read(key, offset+i*stride, take*stride, category)
                raw = np.frombuffer(buf, np.uint8).reshape(-1, shape[-1]//block*size)
                result[n:n+take] = gguf.dequantize(raw, kind).reshape(take, *shape[1:])
                n += take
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
        matrices = [self._matrix(f"blk.{number}.ffn_{part}_exps", rows, "experts", retain)
                    for part in ("gate", "up", "down")]
        return mx.array(remap), matrices

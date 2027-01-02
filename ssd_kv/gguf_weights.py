"""Read selected expert matrices and embedding rows without loading a GGUF."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import mmap
import os
from pathlib import Path
import struct

import gguf
import mlx.core as mx
import numpy as np

from .fuse import bytes8, expand8, pack8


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
            shape = take("Q", take("I")[0])
            if len(shape) == 4:     # some writers fill every shape with ones
                while len(shape) > 1 and shape[-1] == 1:
                    shape = shape[:-1]
            shape = shape[::-1]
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

    other, replaced = None, frozenset()     # the file of a variant, and its matrices

    def __init__(self, path, variant=None):
        """`variant`: a small GGUF with the matrices in which another model of
        the same family differs from this one. They take the place of those in
        `path`; the experts, nearly the whole file, stay shared on the SSD."""
        self.meta, tensors = read_header(path, lambda k: k.startswith("qwen4exp.") or
                                         k in ("general.architecture", "general.file_type"))
        # The layers after the last one are a draft (MTP) Orion does not use.
        # Some files declare it without its tensors.
        extra = self.meta.get("qwen4exp.nextn_predict_layers", 0)
        layers = self.meta.get("qwen4exp.block_count", 0) - extra
        self.tensors = {k.removesuffix(".weight"): v for k, v in tensors.items()
                        if not (extra and k.startswith("blk.") and int(k.split(".")[1]) >= layers)}
        self.file = Path(path).open("rb", buffering=0)
        if variant is not None:
            try:
                self._vary(variant)
            except BaseException:
                self.file.close()
                raise
        self.readers = ThreadPoolExecutor(max_workers=4)
        self.scatter = ThreadPoolExecutor(max_workers=16)
        # Background readers that warm the page cache with the next layers'
        # experts during prefill. Bytes are discarded; nothing in MLX.
        self.warmer = ThreadPoolExecutor(max_workers=4)
        self.warming = set()
        self.bytes = Counter()
        self.calls = Counter()
        self.pack_dense = False
        self.pending = {}
        self.compressed = {}
        self.resident = {}
        self.resident_bytes = 0
        self.dense_total = None
        self.staging = None

    def _vary(self, path):
        new = {k.removesuffix(".weight"): v for k, v in read_header(path, lambda k: False)[1].items()}
        for key, (shape, *_) in new.items():
            old = self.tensors.get(key)
            # The experts are read by the cache and ahead of time, from one file.
            if old is None or old[0] != shape or key.endswith("_exps"):
                raise ValueError(f"Variante non adatta a questo modello: {key}")
        if not new:
            raise ValueError("Variante senza matrici")
        self.tensors |= new
        self.replaced = frozenset(new)
        self.other = Path(path).open("rb", buffering=0)

    def _fd(self, key):
        return (self.other if key in self.replaced else self.file).fileno()

    def close(self):
        self.readers.shutdown(wait=True, cancel_futures=True)
        self.scatter.shutdown(wait=True, cancel_futures=True)
        self.warmer.shutdown(wait=True, cancel_futures=True)
        self.resident.clear()
        self.pending.clear()
        self.compressed.clear()
        self.resident_bytes = 0
        self.staging = None
        self.file.close()
        if self.other:
            self.other.close()

    def warm_experts(self, number, ids):
        """Read these experts of layer `number` ahead into the page cache, in
        turn after the layers asked before, until cool() says to stop."""
        if number in self.warming or not len(ids):
            return
        self.warming.add(number)
        fd, spans = self.file.fileno(), []
        for part in ("gate", "up", "down"):
            _, _, offset, length = self.tensors[f"blk.{number}.ffn_{part}_exps"]
            stride = length//256
            most = max(1, (8 << 20)//stride)
            for first, count in self._runs(ids, 256):
                spans += [(offset+at*stride, min(most, first+count-at)*stride)
                          for at in range(first, first+count, most)]
        def run(at, size):
            if number in self.warming:
                os.pread(fd, size, at)
        for span in spans:
            self.warmer.submit(run, *span)

    def cool(self, number=None):
        """The experts of a layer (or of all) are known now: whatever is still
        to be warmed is no longer worth reading ahead."""
        if number is None:
            self.warming.clear()
        else:
            self.warming.discard(number)

    def _read(self, key, at, size, category):
        data = os.pread(self._fd(key), size, at)
        if len(data) != size:
            raise OSError(f"GGUF troncato in {key}")
        self.bytes[category] += size
        self.calls[category] += 1
        return data

    def _gather(self, key, runs, offset, stride, category, have=(), out=None):
        """The rows of `runs`, one after the other, read in parallel into one
        buffer (`out`, or a new one). Returns at once: the call it gives back
        waits for them. `have`: rows already in memory, copied instead of
        read. Workers never touch MLX."""
        total = sum(n for _, n in runs)
        out = np.empty(total*stride, np.uint8) if out is None else out[:total*stride]
        view, fd = memoryview(out), self._fd(key)
        chunk = max(1, (4 << 20) // stride)
        parts, at, copied = [], 0, 0
        for start, count in runs:
            i = 0
            while i < count:
                if start+i in have:
                    parts.append((at*stride, stride, have[start+i]))
                    n, copied = 1, copied+1
                else:
                    n = 1
                    while n < min(chunk, count-i) and start+i+n not in have:
                        n += 1
                    parts.append((at*stride, n*stride, offset+(start+i)*stride))
                at += n
                i += n
        def read(some):
            for to, size, where in some:
                if isinstance(where, np.ndarray):
                    out[to:to+size] = where
                elif os.preadv(fd, [view[to:to+size]], where) != size:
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
            self.bytes[category] += (total-copied)*stride
            self.calls[category] += len(parts)-copied
            return out
        return wait

    @staticmethod
    def _runs(rows, count):
        """Sorted distinct rows as (first, how many) runs of neighbours."""
        rows = np.asarray(rows, dtype=np.int64)
        if (rows.ndim != 1 or not rows.size or rows[0] < 0 or rows[-1] >= count
                or np.any(np.diff(rows) <= 0)):
            raise ValueError("Indici non ordinati o fuori intervallo")
        return [(int(g[0]), len(g)) for g in np.split(rows, np.flatnonzero(np.diff(rows) > 1)+1)]

    def _layout(self, key):
        """Shape, type, offset of a tensor and the bytes of one of its rows."""
        shape, kind, offset, length = self.tensors[key]
        block, size = gguf.GGML_QUANT_SIZES[kind]
        if shape[-1] % block or length != int(np.prod(shape, dtype=np.int64)) // block * size:
            raise ValueError(f"Layout non valido per {key}")
        return shape, kind, offset, length // shape[0]

    def _stays_packed(self, key):
        shape, kind, _, _ = self.tensors[key]
        return (self.pack_dense and len(shape) == 2 and kind.name in ("Q4_K", "Q6_K") and
                (key.endswith((".attn_qkv_gate", ".ssm_out", ".attn_q", ".attn_output", "_shexp")) or key == "output"))

    def _eighth(self, key):
        """The matrices that mix the four streams: FP16 in the file, 8 bits here."""
        return (self.pack_dense and mx.metal.is_available() and key.startswith("blk.") and
                key.endswith((".hc_attn_down_inject", ".hc_attn_up", ".hc_ffn_down_inject", ".hc_ffn_up")))

    def to_come(self):
        """Bytes of the matrices that stay in memory and are not there yet:
        a restored conversation has read none of them."""
        if self.dense_total is None:
            self.dense_total = sum(
                length if kind == gguf.GGMLQuantizationType.F32 or self._stays_packed(key) else
                bytes8(shape) if self._eighth(key) else 2*int(np.prod(shape))
                for key, (shape, kind, _, length) in self.tensors.items()
                if not key.endswith("_exps") and key not in ("token_embd", "per_layer_token_embd"))
        return max(0, self.dense_total - self.resident_bytes)

    def _matrix(self, key, *, decode_only=False):
        shape, kind, offset, stride = self._layout(key)
        if kind == gguf.GGMLQuantizationType.F32:
            raw = self._read(key, offset, shape[0]*stride, "dense")
            return mx.array(np.frombuffer(raw, np.float32).reshape(shape))
        whole = [(0, shape[0])]
        if kind.name in ("Q4_K", "Q6_K") and mx.metal.is_available():
            from .gguf_metal import expand
            # Read in place: the output matrix alone is 397 MiB, never held twice.
            packed = mx.zeros((shape[0]*stride,), mx.uint8)
            mx.eval(packed)
            self._gather(key, whole, offset, stride, "dense", out=np.asarray(packed))()
            if self._stays_packed(key):
                self.pending[key] = packed
                if key == 'output' or decode_only:
                    self.compressed[key] = self.pending.pop(key)
                    self.resident_bytes += packed.nbytes
                    return None
            return expand(packed, kind.name, shape)
        matrix = self._dequantize(self._gather(key, whole, offset, stride, "dense")(), kind, shape, stride)
        if self._eighth(key):
            packed = pack8(matrix)
            if decode_only:
                self.compressed[key] = packed
                self.resident_bytes += packed.nbytes
                return None
            self.pending[key] = packed
            return expand8(packed, shape)       # a prompt uses the same numbers
        return matrix

    @staticmethod
    def _dequantize(raw, kind, shape, stride):
        block, size = gguf.GGML_QUANT_SIZES[kind]
        result = np.empty(shape, np.float16)
        # Bound intermediate dequantization buffers independently of model size.
        chunk = max(1, (4 << 20) // stride)
        for i in range(0, shape[0], chunk):
            part = raw[i*stride:(i+chunk)*stride].reshape(-1, shape[-1]//block*size)
            result[i:i+chunk] = gguf.dequantize(part, kind).reshape(-1, *shape[1:])
        return mx.array(result)

    @contextmanager
    def prefill(self):
        """Room in MLX's cache for the buffers of three groups of experts, only
        while a prompt is read."""
        before = mx.set_cache_limit(0)
        mx.set_cache_limit(max(before, 512 << 20))
        try:
            yield
        finally:
            self.staging = None
            self.cool()
            mx.set_cache_limit(before)
            if mx.get_cache_memory() > before:
                mx.clear_cache()

    def finish_dense(self):
        """Keep only the packed bytes of the matrices this layer expanded."""
        for key, packed in self.pending.items():
            w = self.resident.pop(key)
            self.resident_bytes -= w.nbytes
            if key not in self.compressed:
                self.compressed[key] = packed
                self.resident_bytes += packed.nbytes
        self.pending.clear()

    def packed(self, key):
        """The bytes of a matrix that stays packed, for the kernels of fuse.py."""
        if key not in self.compressed:
            if key in self.pending:
                return self.pending[key]
            self._matrix(key, decode_only=True)
        return self.compressed[key]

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
        y = self.matrows(key, mx.concatenate(xs) if len(xs) > 1 else xs[0])
        return [y[r:r+1] for r in range(y.shape[0])]

    def matrows(self, key, x):
        """matvec for every row of x, bit for bit, as one matrix."""
        if len(x) == 1 or key not in self.compressed:
            return mx.concatenate([self.matvec(key, x[r:r+1]) for r in range(len(x))])
        from .qmv import qmm
        shape, kind, _, _ = self.tensors[key]
        return qmm(x, self.compressed[key], kind.name, *shape)

    def dense(self, key):
        if key.endswith("_exps") or key in ("token_embd", "per_layer_token_embd"):
            raise ValueError("I pesi selettivi richiedono indici espliciti")
        if key not in self.resident:
            packed = self.compressed.get(key)
            if packed is None:
                w = self._matrix(key)
            else:   # read once already, for an earlier prompt or by decode
                from .gguf_metal import expand
                shape, kind, _, _ = self.tensors[key]
                w = expand8(packed, shape) if self._eighth(key) else expand(packed, kind.name, shape)
                self.pending[key] = packed
            self.resident[key] = w
            self.resident_bytes += w.nbytes
        return self.resident[key]

    def embedding(self, key, ids):
        return next(self.embeddings(key, [ids]))

    def embeddings(self, key, tiles, ahead=16):
        """embedding() for each of `tiles`, in order. The reads of the first
        `ahead` start at once, the others as these are used."""
        shape, kind, offset, stride = self._layout(key)
        def begin(ids):
            rows, inverse = np.unique(ids, return_inverse=True)
            return (self._gather(key, self._runs(rows, shape[0]), offset, stride, key),
                    len(rows), inverse.reshape(ids.shape).astype(np.int32))
        def values(wait, count, inverse):
            some, raw = (count, *shape[1:]), wait()
            if kind.name in ("Q4_K", "Q6_K") and mx.metal.is_available():
                from .gguf_metal import expand
                return expand(mx.array(raw), kind.name, some)[mx.array(inverse)]
            return self._dequantize(raw, kind, some, stride)[mx.array(inverse)]
        started = deque(begin(ids) for ids in tiles[:ahead])
        def arrive():
            for n in range(len(tiles)):
                if n+ahead < len(tiles):
                    started.append(begin(tiles[n+ahead]))
                yield values(*started.popleft())
        return arrive()

    # Experts expanded together, and the buffers their packed rows rotate through.
    GROUP, SLOTS = 16, 3

    def through_experts(self, number, ids, work, retain=None, held=()):
        """[work(a, b, times), ...] over ids[a:b], the sorted experts of a
        layer, GROUP at a time: while the GPU works on some, the next ones
        arrive. times(part, x, local) is x[r] @ the matrix `part` (0 gate, 1 up,
        2 down) of ids[a+local[r]], for sorted `local`. Expanded matrices always
        have GROUP rows, so their buffers are used again and again instead of
        filling 1.5 GiB of new memory per layer.
        `held`: packed (gate, up, down) of the experts already in memory.
        `retain`: a list for each expert whose packed rows are to be kept."""
        self._runs(ids, 256)
        if retain is None:
            retain = {}
        specs = [(key, *self._layout(key)) for key in
                 (f"blk.{number}.ffn_{part}_exps" for part in ("gate", "up", "down"))]
        strides = [spec[-1] for spec in specs]
        if self.staging is None or any(p.size < self.GROUP*n for p, n in zip(self.staging[0], strides)):
            most = [max(self.tensors[k][3]//256 for k in self.tensors if k.endswith(f"ffn_{part}_exps"))
                    for part in ("gate", "up", "down")]
            self.staging = [[mx.array(np.empty(self.GROUP*n, np.uint8)) for n in most]
                            for _ in range(self.SLOTS)]
        groups = [ids[at:at+self.GROUP] for at in range(0, len(ids), self.GROUP)]

        def begin(c):
            runs, there = self._runs(groups[c], 256), [e for e in groups[c].tolist() if e in held]
            return [self._gather(key, runs, offset, stride, "experts",
                                 {e: np.asarray(held[e][p]) for e in there},
                                 np.asarray(self.staging[c % self.SLOTS][p]))
                    for p, (key, _, _, offset, stride) in enumerate(specs)]

        def times(c, raws, part, x, local):
            _, shape, kind, _, stride = specs[part]
            count = len(groups[c])
            if kind.name in ("Q4_K", "Q6_K") and mx.metal.is_available():
                from .gguf_metal import gather_product
                return gather_product(x, self.staging[c % self.SLOTS][part], kind.name,
                                      (self.GROUP, *shape[1:]), count, local)
            weight = self._dequantize(raws[part], kind, (count, *shape[1:]), stride)
            return (x[:, None] @ weight[mx.array(local)].swapaxes(-1, -2))[:, 0]

        reads, out = [begin(c) for c in range(min(self.SLOTS, len(groups)))], []
        for c, group in enumerate(groups):
            raws = [wait() for wait in reads[c]]
            for j, e in enumerate(group.tolist()):
                if e in retain and not retain[e]:
                    retain[e] += [mx.array(raw[j*n:(j+1)*n]) for raw, n in zip(raws, strides)]
            out.append(work(c*self.GROUP, c*self.GROUP+len(group), partial(times, c, raws)))
            mx.async_eval(out[c])
            if len(reads) < len(groups) and c >= self.SLOTS-2:
                # The GPU has read the slot that the next group is written to.
                mx.eval(out[len(reads)-self.SLOTS])
                reads.append(begin(len(reads)))
        return out

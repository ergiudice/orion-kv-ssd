"""Experts of MLX-LM MoE models read from the model's safetensors on demand.

Any MLX-LM model whose experts live in a ``SwitchGLU`` (Qwen3-MoE, Qwen3.5-MoE,
Mixtral, OLMoE, ...) keeps attention, router and shared experts in memory; the
stacked expert tensors stay on the SSD. Each call reads only the experts its
tokens route to, through a least-recently-used RAM cache with an explicit
byte budget, and runs the module's own ``gather_mm``/``gather_qmm`` on the
compact stack with remapped indices. Per row the arithmetic is unchanged, so
outputs are bit-identical to the model fully in memory (tests/test_moe.py).
Layer-first prefill calls a layer once per tile; when the cache budget holds
one layer's experts, each expert is read from the SSD once per layer.
"""
import json
import os
import struct
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.switch_layers import SwitchGLU

_DTYPES = {"U32": (np.uint32, None), "U8": (np.uint8, None), "I8": (np.int8, None),
           "F16": (np.float16, None), "F32": (np.float32, None),
           "BF16": (np.uint16, mx.bfloat16)}
_PARAMS = ("weight", "scales", "biases", "bias")
_PROJ = ("gate_proj", "up_proj", "down_proj")


def safetensors_index(directory):
    """name -> (path, absolute offset, numpy dtype, mlx view dtype, shape)."""
    index = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        with path.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            if spec["dtype"] not in _DTYPES:
                continue
            start, end = spec["data_offsets"]
            np_dtype, view = _DTYPES[spec["dtype"]]
            shape = tuple(spec["shape"])
            if end - start != int(np.prod(shape)) * np.dtype(np_dtype).itemsize:
                raise ValueError(f"Tensore incoerente {name}")
            index[name] = (path, 8 + size + start, np_dtype, view, shape)
    return index


class ExpertStore:
    """Rows of stacked expert tensors, read with pread, cached up to `budget` bytes."""

    def __init__(self, directory, budget, cast=None):
        if budget < 0:
            raise ValueError("Budget esperti negativo")
        self.index = safetensors_index(directory)
        self.budget = budget
        self.cast = cast
        self.files = {}
        self.cache = OrderedDict()
        self.cached = 0
        self.read_bytes = self.read_calls = self.hits = self.misses = self.resized = 0
        self.lock = threading.Lock()
        # pread releases the GIL: missing experts are read concurrently, which
        # the SSD serves several times faster than one read after another.
        self.readers = ThreadPoolExecutor(8)
        self.warmer = ThreadPoolExecutor(1)
        self.groups = []
        self.warming = None

    def _fd(self, path):
        if path not in self.files:
            self.files[path] = os.open(path, os.O_RDONLY)
        return self.files[path]

    def _convert(self, raw, np_dtype, view, shape):
        a = mx.array(np.frombuffer(raw, np_dtype).reshape(shape))
        if view is not None:
            a = a.view(view)
        if self.cast is not None and mx.issubdtype(a.dtype, mx.floating):
            # Same element-wise cast that model.set_dtype applies to resident weights.
            a = a.astype(self.cast)
        return a

    def rows(self, name, experts):
        """Stack of `experts` (sorted, unique) rows of tensor `name`."""
        return self.fetch([name], experts)[name]

    def fetch(self, names, experts):
        """name -> stack of `experts` (sorted, unique) rows, for every name."""
        out = {name: {} for name in names}
        reads = []
        for name in names:
            path, offset, np_dtype, view, shape = self.index[name]
            row = int(np.prod(shape[1:])) * np.dtype(np_dtype).itemsize
            missing = []
            for e in experts:
                hit = self.cache.get((name, e))
                if hit is None:
                    missing.append(e)
                else:
                    self.cache.move_to_end((name, e))
                    out[name][e] = hit
            self.hits += len(experts) - len(missing)
            self.misses += len(missing)
            # Contiguous runs of missing experts in one read each.
            runs = []
            for e in missing:
                if runs and runs[-1][0] + runs[-1][1] == e:
                    runs[-1][1] += 1
                else:
                    runs.append([e, 1])
            fd = self._fd(path)
            for start, n in runs:
                reads.append((name, start, n, row, self.readers.submit(
                    os.pread, fd, n * row, offset + start * row)))
        for name, start, n, row, future in reads:
            raw = future.result()
            if len(raw) != n * row:
                raise OSError(f"File troncato in {name}")
            self.read_bytes += len(raw)
            self.read_calls += 1
            _, _, np_dtype, view, shape = self.index[name]
            for j in range(n):
                a = self._convert(raw[j*row:(j+1)*row], np_dtype, view, shape[1:])
                out[name][start + j] = a
                self._admit((name, start + j), a)
        return {name: mx.stack([out[name][e] for e in experts]) for name in names}

    def warm(self, group):
        """Read the tensors of expert group `group` into the OS page cache, in
        the background. Only timing changes: the bytes are discarded."""
        if not 0 <= group < len(self.groups) or self.warming == group:
            return
        self.warming = group

        def read(names):
            for name in names:
                path, offset, np_dtype, _, shape = self.index[name]
                size = int(np.prod(shape)) * np.dtype(np_dtype).itemsize
                fd = self._fd(path)
                for at in range(0, size, 8 << 20):
                    os.pread(fd, min(8 << 20, size - at), offset + at)

        self.warmer.submit(read, self.groups[group])

    def _admit(self, key, a):
        if a.nbytes > self.budget:
            return
        self.cache[key] = a
        self.cached += a.nbytes
        while self.cached > self.budget:
            _, old = self.cache.popitem(last=False)
            self.cached -= old.nbytes

    def resize(self, budget):
        """Change the byte budget; shrinking evicts least recently used rows.
        Only which experts are read again changes, never the outputs."""
        budget = max(0, int(budget))
        if budget == self.budget:
            return
        shrink = budget < self.cached
        self.budget = budget
        while self.cached > self.budget:
            _, old = self.cache.popitem(last=False)
            self.cached -= old.nbytes
        self.resized += 1
        if shrink:
            mx.clear_cache()

    def stats(self):
        return dict(expert_read_bytes=self.read_bytes, expert_resized=self.resized, expert_read_calls=self.read_calls,
                    expert_hits=self.hits, expert_misses=self.misses,
                    expert_cache_bytes=self.cached, expert_budget=self.budget)

    def close(self):
        self.warmer.shutdown(wait=True)
        self.readers.shutdown(wait=True)
        for fd in self.files.values():
            os.close(fd)
        self.files.clear()
        self.cache.clear()
        self.cached = 0


class StreamedSwitchGLU(SwitchGLU):
    """A SwitchGLU whose stacked expert tensors are fetched per call."""

    def __call__(self, x, indices):
        store, names = self._orion_store, self._orion_names
        rows = np.unique(np.asarray(indices)).astype(np.int64)
        mapping = np.zeros(self._orion_experts, np.uint32)
        mapping[rows] = np.arange(len(rows), dtype=np.uint32)
        if len(rows) >= self._orion_experts // 4:
            # Prefill: the next layer will need most of its experts too.
            store.warm(self._orion_group + 1)
        stacks = store.fetch([n for p in names.values() for n in p.values()], rows.tolist())
        for proj, params in names.items():
            module = getattr(self, proj)
            for param, name in params.items():
                setattr(module, param, stacks[name])
        try:
            # The remapping keeps the order, so the module sorts tokens the same way.
            return SwitchGLU.__call__(self, x, mx.array(mapping)[indices].astype(indices.dtype))
        finally:
            for proj, params in names.items():
                module = getattr(self, proj)
                for param in params:
                    setattr(module, param, _EMPTY)


_EMPTY = mx.zeros((0,), mx.uint32)


def stream_experts(model, directory, budget, cast=None):
    """Swap every SwitchGLU of a lazily loaded model for a streamed one.

    Call before evaluating the parameters, so the expert stacks are never
    read into memory. Returns the shared ExpertStore."""
    store = ExpertStore(directory, budget, cast)
    found = 0
    for path, module in model.named_modules():
        if not isinstance(module, SwitchGLU) or isinstance(module, StreamedSwitchGLU):
            continue
        names = {}
        experts = None
        for proj in _PROJ:
            sub = getattr(module, proj)
            names[proj] = {}
            for param in _PARAMS:
                if param not in sub:
                    continue
                suffix = f"{path}.{proj}.{param}"
                keys = [k for k in store.index if k == suffix or k.endswith("." + suffix)]
                if len(keys) != 1:
                    store.close()
                    raise ValueError(f"Tensore esperti non trovato o ambiguo: {suffix}")
                names[proj][param] = keys[0]
                count = store.index[keys[0]][4][0]
                if experts not in (None, count):
                    store.close()
                    raise ValueError(f"Numero di esperti incoerente in {path}")
                experts = count
                setattr(sub, param, _EMPTY)
        module.__class__ = StreamedSwitchGLU
        module._orion_store = store
        module._orion_names = names
        module._orion_experts = experts
        module._orion_group = len(store.groups)
        store.groups.append([n for p in names.values() for n in p.values()])
        found += 1
    if not found:
        store.close()
        raise ValueError("Nessun SwitchGLU nel modello")
    return store

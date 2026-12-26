"""Muse-Glimmer 1.5 (dense, 52 layers) read directly from a Q4_K_M GGUF.

Reference: llama.cpp src/models/muse-glimmer.cpp (b1b770d90) and MLX-LM
muse_glimmer.py. In the GGUF the "+1" of the centered norms and Q's
qk_scale_factor are already folded into the norm weights.

Block: x -> rms(attn_norm) -> q,k,v,gate -> q/k rms over head_dim -> RoPE on
sliding layers only (global layers are NoPE) -> SDPA (sliding window 2048 on
3 layers of 4) -> * sigmoid(gate) -> o -> rms(post, eps 1e-8) -> + x, then
the same sandwich around a SwiGLU FFN. Logits: rms(output_norm) -> output *
logit_scale -> tanh softcap 20.

Only the 13 global layers keep a KV that grows with the context (2 heads x
128, about 1 KB per token per layer); the 39 sliding layers keep at most
2,048 tokens.
"""
import ctypes
import fcntl
import mmap
import os
import queue
import threading
import time

import mlx.core as mx
import numpy as np
import psutil

from .budget import GIB, pressure_level

from .gguf_weights import Weights, read_header

POST_EPS = 1e-8
TILE = 512
ROWS = 128   # tokens verified by one read of the weights
PAGE = 16384
CHUNK = 8 << 20


def _memory(size):
    """Bytes the GPU can read and a file can be read into. From NumPy there
    would be a second copy, that the process gives back only much later."""
    out = mx.zeros((size,), mx.uint8)
    mx.eval(out)
    return out


class Layer(dict):
    """{part: (bytes, kind, shape)}, views of `block`."""
    block = None


class Glimmer:
    MARGIN = 8.             # GiB of free memory left to everything else
    CACHE = True            # leave some streamed layers to macOS's file cache

    def __init__(self, path, memory_gib="auto"):
        """memory_gib: packed weights kept in RAM for decode; the remaining
        layers are read from the GGUF at each step, the next layer while the
        current one computes. "auto" takes what is available now, less a
        margin. Residency never changes results: the same bytes go through
        the same kernel either way."""
        meta, _ = read_header(path, lambda k: k.startswith("muse-glimmer.") or k == "general.architecture")
        if meta.get("general.architecture") != "muse-glimmer":
            raise ValueError("Serve un GGUF muse-glimmer")
        g = lambda k: meta["muse-glimmer." + k]
        self.layers = int(g("block_count"))
        self.dim = int(g("embedding_length"))
        self.heads = int(g("attention.head_count"))
        self.kv_heads = int(g("attention.head_count_kv"))
        self.head_dim = int(g("attention.key_length"))
        self.window = int(g("attention.sliding_window"))
        self.sliding = [bool(s) for s in g("attention.sliding_window_pattern")]
        self.eps = float(g("attention.layer_norm_rms_epsilon"))
        self.base = float(g("rope.freq_base"))
        self.logit_scale = float(g("logit_scale"))
        self.softcap = float(g("final_logit_softcapping"))
        self.context = int(g("context_length"))
        self.weights = Weights(path)
        self.size = os.path.getsize(path)
        # Layers come back in a circle, so a file cache that keeps the latest
        # ones drops each just before its turn. Reads do not enter it, except
        # those of the layers in `kept`: always the same, they stay there, in
        # memory macOS can take back at any time without swapping.
        self.kept, self.cached = frozenset(), None
        self.early = None               # preload(): its thread and how to stop it
        self.reading = 1.               # seconds the reader needs for a pass
        self.lent = 0                   # bytes of streamed layers in the file cache
        if hasattr(fcntl, "F_NOCACHE"):
            self.cached = open(path, "rb", buffering=0)
            # Mapped only to ask mincore what is in the cache: never read here.
            self.mapped = np.memmap(path, np.uint8, "r")
            libc = ctypes.CDLL(None)
            # Pages an earlier run left there count as used memory, and would
            # shrink the budget to a third: start without them.
            libc.msync.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
            libc.msync(self.mapped.ctypes.data, self.mapped.nbytes, 2)   # MS_INVALIDATE
            self.mincore = libc.mincore
            self.mincore.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
            fcntl.fcntl(self.weights.file.fileno(), fcntl.F_NOCACHE, 1)
        # gguf pads shapes to four dimensions: drop the leading ones.
        def squeeze(shape):
            while len(shape) > 1 and shape[0] == 1:
                shape = shape[1:]
            return shape
        self.weights.tensors = {k: (squeeze(v[0]), *v[1:]) for k, v in self.weights.tensors.items()}
        # llama.cpp ropes this architecture with the interleaved (GPT-J) layout.
        self.traditional = True
        if memory_gib == "auto":
            vm = psutil.virtual_memory()
            # A third of the memory for the system, the KV, the work buffers
            # and the layers left to the file cache; the output matrix is ours.
            self.budget = max(0, int(vm.available - self.MARGIN * GIB
                                     - self.weights.tensors["output"][3]))
        else:
            self.budget = int(memory_gib * GIB)
        self.stream = None
        self.read_bytes = 0
        self.calm, self.patience = 0, 2 # quiet passes, and how many to regrow
        self.ceiling = self.layers      # resident layers macOS has not objected to
        self.packed, self.packed_bytes = {}, 0
        self.vectors = {}
        self.capture = ()   # layers whose input a DFlash draft reads
        self.reset()

    def reset(self):
        self.position = 0
        self.kv = [None] * self.layers  # (k, v), each (1, kv_heads, n, head_dim) float16
        self.pending = None
        self.after = None               # rows of forward()'s tail, for verify_tail()
        self.features = None

    def close(self):
        self._stop_early()
        self._stop_stream()
        if mx.metal.is_available():
            mx.set_wired_limit(0)
        if self.cached:
            self.cached.close()
        self.weights.close()

    # -- weights -----------------------------------------------------------
    def _packed(self, key):
        """A matrix as the file holds it."""
        shape, kind, offset, length = self.weights.tensors[key]
        out = _memory(length)
        got = os.preadv(self.weights.file.fileno(), [memoryview(np.asarray(out))], offset)
        if got != length:
            raise OSError(f"GGUF troncato in {key}")
        return out, kind.name, shape

    def _head(self, x):
        """Output projection on the packed Q6_K bytes: 1.1 GB instead of 2.7 GB in FP16."""
        from .qmv import qmv
        if not hasattr(self, "head"):
            self.head = self._packed("output")
        packed, kind, (height, width) = self.head
        return qmv(x, (packed,), kind, height, width)[0].astype(mx.float32)

    def _vector(self, key):
        if key not in self.vectors:
            self.vectors[key] = self.weights._matrix(key).astype(mx.float32)
        return self.vectors[key]

    def _span(self, i):
        """Where layer i is in the file, in whole pages: its matrices follow
        one another. (first byte, bytes)"""
        spans = [self.weights.tensors[f"blk.{i}.{part}"][2:] for part in self.PARTS]
        first = min(offset for offset, _ in spans) // PAGE * PAGE
        last = max(offset + length for offset, length in spans)
        return first, min(-(-last // PAGE) * PAGE, self.size) - first

    def _entries(self, i, spare=None):
        """The packed matrices of layer i, views of one block of memory: that
        of a layer nobody is using any more when there is one in `spare`. One
        read of whole pages into whole pages: matrix by matrix, each in its
        own memory, the SSD gave a quarter less (results/glimmer-26dec)."""
        try:
            block = spare.get_nowait().block if spare else None
        except queue.Empty:
            block = None
        first, size = self._span(i)
        if block is None:
            # A block that will be used again must hold the largest layer.
            block = _memory(max(self._span(n)[1] for n in range(self.layers)) if spare else size)
        view = memoryview(np.asarray(block))[:size]
        fd = (self.cached if i in self.kept else self.weights.file).fileno()
        got = sum(self.weights.readers.map(
            lambda at: os.preadv(fd, [view[at:at + CHUNK]], first + at), range(0, size, CHUNK)))
        if got != size:
            raise OSError(f"GGUF troncato nello strato {i}")
        out = Layer()
        out.block = block
        with mx.stream(self.lane):      # views for the thread that computes, not for this one
            for part in self.PARTS:
                shape, kind, offset, length = self.weights.tensors[f"blk.{i}.{part}"]
                out[part] = block[offset - first:offset - first + length], kind.name, shape
                self.read_bytes += length
        return out

    def _plan(self):
        """Resident layers spread evenly, so the reader always has a streamed
        layer to fetch while resident ones compute."""
        size = sum(self.weights.tensors[f"blk.0.{p}"][3] for p in self.PARTS)
        fit = min(self.layers, self.budget // size)
        resident = {int(j * self.layers / fit) for j in range(fit)} if fit else set()
        return resident

    def preload(self):
        """Read the output matrix and the resident layers in the background,
        while the user writes the first question. A pass that starts earlier
        takes over from the layer being read."""
        self._stop_early()
        self._resident = self._plan()
        self.lane = mx.default_stream(mx.default_device())
        stop = threading.Event()

        def run():
            try:
                if not hasattr(self, "head"):
                    self.head = self._packed("output")
                for i in sorted(self._resident):
                    if stop.is_set() or pressure_level() > 1:
                        return
                    if f"blk.{i}.attn_q" not in self.packed:
                        self._hold(i, self._entries(i))
            except OSError:
                pass     # the pass reads it again, and reports the error
        self.early = threading.Thread(target=run, name="glimmer-preload", daemon=True), stop
        self.early[0].start()

    def _stop_early(self):
        if self.early:
            thread, stop = self.early
            stop.set()
            thread.join()
            self.early = None

    def _hold(self, i, entries):
        for part, entry in entries.items():
            self.packed_bytes += entry[0].nbytes
            self.packed[f"blk.{i}.{part}"] = entry

    def _stop_stream(self):
        if self.stream is not None:
            self.stream["stop"].set()
            while True:
                try:
                    self.stream["queue"].get_nowait()
                except queue.Empty:
                    if not self.stream["thread"].is_alive():
                        break
                    self.stream["thread"].join(0.05)
            self.stream = None

    def _start_stream(self, order, depth=2):
        """One thread reads the streamed layers in pass order, cyclically, up to
        `depth` layers ahead: it keeps the SSD busy across passes and drafts.
        The first time round it also brings the resident layers not loaded yet."""
        self.lane = mx.default_stream(mx.default_device())
        wanted = [i for i in range(self.layers) if i in order or f"blk.{i}.attn_q" not in self.packed]
        stop, q, spare = threading.Event(), queue.Queue(depth), queue.Queue()

        def run():
            turn = wanted
            while turn and not stop.is_set():
                spent = 0.
                try:
                    self.kept = self._keep(order)
                except Exception as error:
                    q.put((error, None))
                    return
                for i in turn:
                    try:
                        at = time.perf_counter()
                        entries = self._entries(i, spare)
                        spent += time.perf_counter() - at
                    except Exception as error:   # else the pass would wait for ever
                        i, entries = error, None
                    while not stop.is_set():
                        try:
                            q.put((i, entries), timeout=0.05)
                            break
                        except queue.Full:
                            pass
                    if stop.is_set() or entries is None:
                        return
                if turn is order:
                    self.reading = spent
                turn = order
        thread = threading.Thread(target=run, name="glimmer-read", daemon=True)
        self.stream = dict(stop=stop, queue=q, spare=spare, busy=[], thread=thread, order=tuple(order))
        thread.start()

    def _layers(self):
        """Packed matrices of every layer in order, for one pass."""
        self._stop_early()
        if self.stream is None or getattr(self, "_resident", None) is None:
            self._resident = self._plan()
        self._shrink()
        order = [i for i in range(self.layers) if i not in self._resident]
        if self.stream is None or self.stream["order"] != tuple(order):
            self._stop_stream()
            self._wire()
            self._start_stream(order)
        complete = False
        try:
            self._recycle(0)
            for i in range(self.layers):
                complete = i == self.layers - 1
                if f"blk.{i}.attn_q" in self.packed:
                    yield {part: self.packed[f"blk.{i}.{part}"] for part in self.PARTS}
                else:
                    got, entries = self.stream["queue"].get()
                    if isinstance(got, Exception):
                        self._stop_stream()
                        raise got
                    if got != i:
                        raise RuntimeError("Lettura dei pesi fuori ordine")
                    if i in self._resident:
                        self._hold(i, entries)
                        yield entries
                        continue
                    yield entries
                    self.stream["busy"].append((entries, self.output))
                    del entries
                    self._recycle(1)
        finally:
            if not complete:   # a failed pass leaves the reader out of step
                self._stop_stream()

    def _wire(self):
        """Keep macOS from compressing the resident weights. Idle between two
        passes, they look unused; but quantized weights do not compress, so it
        would spend the time and free nothing (results/glimmer-24dec)."""
        if not mx.metal.is_available():
            return
        size = sum(self.weights.tensors[f"blk.0.{p}"][3] for p in self.PARTS)
        rest = max(0, mx.get_active_memory() - self.packed_bytes)   # output matrix, draft, KV
        most = mx.device_info()["max_recommended_working_set_size"]
        mx.set_wired_limit(int(min(most, len(self._resident) * size + rest + GIB)))

    def _held(self, i, points=64):
        """The share of layer i that macOS has in its file cache, from a few
        pages of it: asking about all of them takes longer than reading."""
        flag, have = ctypes.c_ubyte(), 0
        spans = [self.weights.tensors[f"blk.{i}.{part}"][2:] for part in self.PARTS]
        total = sum(length for _, length in spans)
        for offset, length in spans:
            n = max(1, points * length // total)
            for j in range(n):
                page = (offset + (2 * j + 1) * length // (2 * n)) // mmap.PAGESIZE * mmap.PAGESIZE
                if self.mincore(self.mapped.ctypes.data + page, 1, ctypes.byref(flag)) == 0:
                    have += (flag.value & 1) * length / n
        return have / total

    def _keep(self, order):
        """The streamed layers left to the file cache, chosen again at every
        pass: those macOS has managed to hold, and one more. Asking for more
        than fits would make them push each other out. The first time, before
        the resident layers are loaded, what the free memory promises."""
        if not self.cached or not self.CACHE:
            return frozenset()
        size = sum(self.weights.tensors[f"blk.0.{p}"][3] for p in self.PARTS)
        missing = sum(f"blk.{i}.attn_q" not in self.packed for i in list(self._resident))
        held = {i: self._held(i) for i in order}
        self.lent = int(size * sum(held.values()))
        if missing:
            fit = int((psutil.virtual_memory().available - 2.5 * GIB) // size) - missing
        else:
            fit = int(sum(held.values())) + 1
        fit = max(0, min(len(order), fit))
        best = sorted(order, key=lambda i: (-round(held[i], 1), i not in self.kept, i))
        there = [i for i in best if held[i] > .5][:fit]
        rest = sorted(set(order) - set(there))
        fit -= len(there)
        return frozenset(there) | {rest[int(j * len(rest) / fit)] for j in range(fit)}

    def _recycle(self, spare):
        """Give the reader back the memory of the streamed layers the GPU has
        finished with; `spare` of them, the latest, may still be in use."""
        busy = self.stream["busy"] if self.stream else []
        while len(busy) > spare:
            entries, output = busy.pop(0)
            mx.eval(output)     # whatever read these weights leads to it
            self.stream["spare"].put(entries)

    @property
    def streaming(self):
        return len(getattr(self, "_resident", ())) < self.layers

    @property
    def rows(self):
        """How many rows a pass should verify: more while the SSD takes longer
        than the GPU, which has nothing else to do; few when the weights are in
        memory (results/glimmer-26dec/righe.py)."""
        if not self.streaming:
            return 8
        # Seconds the last pass spent reading; unknown at first.
        return next((n for most, n in ((.3, 8), (.8, 12), (1.2, 16), (2.2, 32)) if self.reading < most), 48)

    def _shrink(self):
        """Under kernel memory pressure give back resident layers, a quarter at
        a warning and three quarters when critical, pass after pass until it is
        over; take them again a few at a time once it has been quiet."""
        level = pressure_level()  # 1 normal, 2 warning, 4 critical
        if level < 2:
            self.calm += 1
            if self.calm >= self.patience:
                self._regrow()
            return
        held = len(self._resident)
        if self.calm and held:
            # The first warning after a quiet time: stay below this from now on.
            self.ceiling, self.patience = max(1, held - 3), min(64, 2 * self.patience)
        self.calm = 0
        if not held:
            return
        keep = held * 3 // 4 if level == 2 else held // 4
        for i in sorted(self._resident)[::-1][:held - keep]:
            self._resident.discard(i)
            for part in self.PARTS:
                entry = self.packed.pop(f"blk.{i}.{part}", None)
                if entry is not None:
                    self.packed_bytes -= entry[0].nbytes
        self.budget = min(self.budget, self.packed_bytes)
        mx.clear_cache()

    def _regrow(self, step=4):
        """Up to `step` more resident layers if free memory allows, each in the
        middle of the longest run of streamed ones."""
        vm = psutil.virtual_memory()
        size = sum(self.weights.tensors[f"blk.0.{p}"][3] for p in self.PARTS)
        # The layers in the file cache are ours to move: a resident one costs
        # no copy. The margin is wider because part of them is counted twice.
        room = int(vm.available + self.lent - (self.MARGIN + 1.5) * GIB) // size
        for _ in range(min(step, room, self.ceiling - len(self._resident))):
            edges = [-1, *sorted(self._resident), self.layers]
            a, b = max(zip(edges, edges[1:]), key=lambda gap: gap[1] - gap[0])
            self._resident.add((a + b) // 2)
        self.budget = max(self.budget, len(self._resident) * size)

    # -- one layer over a tile of positions ----------------------------------
    def _attention(self, i, x, mm, start):
        """x: (T, dim) float32, normalized. Returns (T, heads*head_dim) float32."""
        T = x.shape[0]
        b = f"blk.{i}."
        xh = x.astype(mx.float16)
        q = mm("attn_q", xh).reshape(T, self.heads, self.head_dim)
        k = mm("attn_k", xh).reshape(T, self.kv_heads, self.head_dim)
        v = mm("attn_v", xh).reshape(T, self.kv_heads, self.head_dim)
        gate = mm("attn_gate", xh)
        q = mx.fast.rms_norm(q.astype(mx.float32), self._vector(b + "attn_q_norm"), self.eps)
        k = mx.fast.rms_norm(k.astype(mx.float32), self._vector(b + "attn_k_norm"), self.eps)
        q = q.transpose(1, 0, 2)[None]
        k = k.transpose(1, 0, 2)[None]
        v = v.astype(mx.float32).transpose(1, 0, 2)[None]
        if self.sliding[i]:
            q = mx.fast.rope(q, self.head_dim, traditional=self.traditional, base=self.base, scale=1.0,
                             offset=start)
            k = mx.fast.rope(k, self.head_dim, traditional=self.traditional, base=self.base, scale=1.0,
                             offset=start)
        q, k, v = q.astype(mx.float16), k.astype(mx.float16), v.astype(mx.float16)
        if self.kv[i] is None:
            keys, values = k, v
        else:
            keys = mx.concatenate([self.kv[i][0], k], axis=2)
            values = mx.concatenate([self.kv[i][1], v], axis=2)
        first = start + T - keys.shape[2]  # absolute position of keys[0]
        if self.sliding[i]:
            # Keep what the next tile can still see: the last window-1 positions.
            keep = min(keys.shape[2], self.window - 1)
            self.kv[i] = (keys[:, :, -keep:], values[:, :, -keep:])
        else:
            self.kv[i] = (keys, values)
        qpos = mx.arange(start, start + T)[:, None]
        kpos = mx.arange(first, first + keys.shape[2])[None]
        allowed = kpos <= qpos
        if self.sliding[i]:
            allowed = allowed & (qpos - kpos < self.window)
        mask = mx.where(allowed, 0.0, -mx.inf).astype(mx.float16)
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.head_dim ** -0.5,
                                                   mask=mask)
        out = out[0].transpose(1, 0, 2).reshape(T, -1).astype(mx.float32)
        return out * mx.sigmoid(gate.astype(mx.float32))

    def _layer(self, i, h, mm, start):
        b = f"blk.{i}."
        x = mx.fast.rms_norm(h, self._vector(b + "attn_norm"), self.eps)
        a = self._attention(i, x, mm, start)
        a = mm("attn_output", a.astype(mx.float16)).astype(mx.float32)
        h = h + mx.fast.rms_norm(a, self._vector(b + "post_attention_norm"), POST_EPS)
        x = mx.fast.rms_norm(h, self._vector(b + "ffn_norm"), self.eps).astype(mx.float16)
        gate = mm("ffn_gate", x).astype(mx.float32)
        up = mm("ffn_up", x).astype(mx.float32)
        f = (gate * mx.sigmoid(gate) * up).astype(mx.float16)
        f = mm("ffn_down", f).astype(mx.float32)
        return h + mx.fast.rms_norm(f, self._vector(b + "post_ffw_norm"), POST_EPS)

    PARTS = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
             "ffn_gate", "ffn_up", "ffn_down")

    @staticmethod
    def _expanded(entries):
        """Prefill: the layer's matrices expanded to FP16, dropped after the layer."""
        from .gguf_metal import expand
        w = {part: expand(*entry) for part, entry in entries.items()}
        return lambda part, x: x @ w[part].T

    @staticmethod
    def _compressed(entries):
        """Decode: matrix-vector products on the packed GGUF bytes."""
        from .qmv import qmv

        def mm(part, x):
            packed, kind, (height, width) = entries[part]
            return qmv(x[0], (packed,), kind, height, width)
        return mm

    # -- several decode steps in one pass -----------------------------------
    def _rope_rows(self, t, offsets):
        """RoPE one position at a time, with the shape and offset of a decode step."""
        rows = [mx.fast.rope(t[:, :, r:r + 1], self.head_dim, traditional=self.traditional,
                             base=self.base, scale=1.0, offset=o) for r, o in enumerate(offsets)]
        return mx.concatenate(rows, axis=2)

    def _verify_layer(self, i, h, entries, start):
        """Rows of h as consecutive decode steps: same kernels, shapes and keys
        per row as forward() with one token, so every row is bit-identical."""
        from .qmv import qmm

        def mm(part, x):
            packed, kind, (height, width) = entries[part]
            # Matrices this large: 32 rows take a third less in groups of 8
            # than of 16 (results/glimmer-26dec/gruppi.py).
            return qmm(x, packed, kind, height, width, group=8)
        T = h.shape[0]
        b = f"blk.{i}."
        x = mx.fast.rms_norm(h, self._vector(b + "attn_norm"), self.eps).astype(mx.float16)
        q = mm("attn_q", x).reshape(T, self.heads, self.head_dim)
        k = mm("attn_k", x).reshape(T, self.kv_heads, self.head_dim)
        v = mm("attn_v", x).reshape(T, self.kv_heads, self.head_dim)
        gate = mm("attn_gate", x)
        q = mx.fast.rms_norm(q.astype(mx.float32), self._vector(b + "attn_q_norm"), self.eps)
        k = mx.fast.rms_norm(k.astype(mx.float32), self._vector(b + "attn_k_norm"), self.eps)
        q = q.transpose(1, 0, 2)[None]
        k = k.transpose(1, 0, 2)[None]
        v = v.astype(mx.float32).transpose(1, 0, 2)[None]
        paths = self.paths
        if self.sliding[i]:
            offsets = [start + len(path) - 1 for path in paths]
            q, k = self._rope_rows(q, offsets), self._rope_rows(k, offsets)
        q, k, v = q.astype(mx.float16), k.astype(mx.float16), v.astype(mx.float16)
        before = self.kv[i]
        outs = []
        for r in range(T):
            # the keys a decode step along this row's branch would hold
            path = mx.array(paths[r])
            keys, values = mx.take(k, path, axis=2), mx.take(v, path, axis=2)
            if before is not None:
                keys = mx.concatenate([before[0], keys], axis=2)
                values = mx.concatenate([before[1], values], axis=2)
            if self.sliding[i]:
                # what the decode step would hold: window-1 kept positions plus the new one
                keep = min(keys.shape[2], self.window)
                keys, values = keys[:, :, -keep:], values[:, :, -keep:]
            n = keys.shape[2]
            depth = len(paths[r]) - 1
            first = start + depth + 1 - n
            qpos = mx.arange(start + depth, start + depth + 1)[:, None]
            kpos = mx.arange(first, first + n)[None]
            allowed = kpos <= qpos
            if self.sliding[i]:
                allowed = allowed & (qpos - kpos < self.window)
            mask = mx.where(allowed, 0.0, -mx.inf).astype(mx.float16)
            o = mx.fast.scaled_dot_product_attention(q[:, :, r:r + 1], keys, values,
                                                     scale=self.head_dim ** -0.5, mask=mask)
            outs.append(o[0].transpose(1, 0, 2).reshape(1, -1))
        self.pending[i] = (k, v)
        a = mx.concatenate(outs).astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
        a = mm("attn_output", a.astype(mx.float16)).astype(mx.float32)
        h = h + mx.fast.rms_norm(a, self._vector(b + "post_attention_norm"), POST_EPS)
        x = mx.fast.rms_norm(h, self._vector(b + "ffn_norm"), self.eps).astype(mx.float16)
        gate = mm("ffn_gate", x).astype(mx.float32)
        up = mm("ffn_up", x).astype(mx.float32)
        f = (gate * mx.sigmoid(gate) * up).astype(mx.float16)
        f = mm("ffn_down", f).astype(mx.float32)
        return h + mx.fast.rms_norm(f, self._vector(b + "post_ffw_norm"), POST_EPS)

    def _rows(self, tokens, parents=None):
        """The first hidden state of a verify pass, and the branch of every row."""
        ids = np.asarray(tokens, dtype=np.int64)
        if not 1 <= len(ids) <= ROWS:
            raise ValueError(f"verify: da 1 a {ROWS} token")
        parents = list(range(-1, len(ids) - 1)) if parents is None else list(parents)
        self.paths = []
        for r, up in enumerate(parents):
            if not -1 <= up < r:
                raise ValueError("verify: genitori non validi")
            self.paths.append((self.paths[up] if up >= 0 else []) + [r])
        self.pending = [None] * self.layers
        h = self.weights.embedding("token_embd", ids).astype(mx.float32)
        return mx.fast.rms_norm(h, None, self.eps)

    def verify(self, tokens, parents=None):
        """Logits of every token of `tokens`, each equal bit for bit to the
        logits forward() would return feeding, one at a time, the token and
        its ancestors. parents[r] is the row before row r (-1: the committed
        text); by default a chain. The weights are read once for all rows.
        Nothing is committed: call commit(rows) with the kept path."""
        start = self.position
        if start == 0:
            raise ValueError("verify: prima serve il prompt")
        h = self._rows(tokens, parents)
        feats = []
        for i, entries in enumerate(self._layers()):
            if i in self.capture:
                feats.append(h.astype(mx.float16))
            h = self.output = self._verify_layer(i, h, entries, start)
            mx.async_eval(h)
        self.features = mx.concatenate(feats, axis=1) if feats else None
        self.pending_start = start
        return self._logits(h)

    def commit(self, rows):
        """Keep verified rows (a count for the first rows of a chain, or the
        path from the root), as if decoded one by one."""
        rows = list(range(rows)) if isinstance(rows, int) else list(rows)
        m = len(rows)
        index = mx.array(rows)
        for i in range(self.layers):
            k, v = self.pending[i]
            k, v = mx.take(k, index, axis=2), mx.take(v, index, axis=2)
            before = self.kv[i]
            keys = k if before is None else mx.concatenate([before[0], k], axis=2)
            values = v if before is None else mx.concatenate([before[1], v], axis=2)
            if self.sliding[i]:
                keep = min(keys.shape[2], self.window - 1)
                keys, values = keys[:, :, -keep:], values[:, :, -keep:]
            self.kv[i] = (keys, values)
        self.pending = None
        self.position = self.pending_start + m

    def _logits(self, rows):
        from .qmv import qmm
        if not hasattr(self, "head"):
            self.head = self._packed("output")
        packed, kind, (height, width) = self.head
        rows = mx.fast.rms_norm(rows, self._vector("output_norm"), self.eps).astype(mx.float16)
        logits = qmm(rows, packed, kind, height, width).astype(mx.float32) * self.logit_scale
        return mx.tanh(logits / self.softcap) * self.softcap

    def _pass(self, h, start, decode, tail=None):
        """h through every layer: one decode step, or a prefill in tiles. `tail`
        holds the rows of a verify pass that follows the prefill: each layer
        computes them right after its own tiles, on the weights already here."""
        feats, after = [], []
        for i, entries in enumerate(self._layers()):
            if decode:
                h = self.output = self._layer(i, h, self._compressed(entries), start)
                mx.async_eval(h)
                continue
            if i in self.capture:
                feats.append(h[-self.window:].astype(mx.float16))
            mm = self._expanded(entries)
            tiles = []
            for s in range(0, len(h), TILE):
                t = self._layer(i, h[s:s + TILE], mm, start + s)
                (mx.async_eval if len(h) <= TILE else mx.eval)(t, *self.kv[i])
                tiles.append(t)
            h = self.output = mx.concatenate(tiles) if len(tiles) > 1 else tiles[0]
            del mm
            mx.async_eval(h)
            if tail is not None:
                if i in self.capture:
                    after.append(tail.astype(mx.float16))
                tail = self._verify_layer(i, tail, entries, start + len(h))
                mx.async_eval(tail)
                self.output = h, tail
        if not decode:
            mx.eval(h)
        if tail is not None:
            mx.eval(tail)
            self.after = tail, mx.concatenate(after, axis=1) if after else None
        return h, feats

    # -- public --------------------------------------------------------------
    def verify_tail(self):
        """What verify(tail) returns after forward(tokens, tail=tail), which has
        already computed it: same kernels and shapes, no second read of the weights."""
        h, self.features = self.after
        self.after, self.pending_start = None, self.position
        return self._logits(h)

    def forward(self, tokens, every=False, tail=()):
        """Process `tokens` after the current position, layer by layer.
        Returns float32 logits of the last token (all rows with `every`).
        `tail`: the few tokens to verify next, see verify_tail()."""
        ids = np.asarray(tokens, dtype=np.int64)
        start = self.position
        h = self.weights.embedding("token_embd", ids).astype(mx.float32)
        h = mx.fast.rms_norm(h, None, self.eps)
        mx.eval(h)
        decode = len(ids) == 1 and start > 0
        if decode and tail:
            raise ValueError("forward: tail solo dopo un prefill")
        if not decode:   # room to use the memory of an expanded layer again for the next
            limit = mx.set_cache_limit(0)
            mx.set_cache_limit(max(limit, 3 * GIB // 2))
        try:
            h, feats = self._pass(h, start, decode, self._rows(tail) if tail else None)
        finally:
            if not decode:
                mx.set_cache_limit(limit)
                mx.clear_cache()
        self.position += len(ids)
        self.features = mx.concatenate(feats, axis=1) if feats else None
        rows = h if every else h[-1:]
        rows = mx.fast.rms_norm(rows, self._vector("output_norm"), self.eps).astype(mx.float16)
        out = []
        for r in range(rows.shape[0]):
            logits = self._head(rows[r]) * self.logit_scale
            out.append(mx.tanh(logits / self.softcap) * self.softcap)
        return mx.stack(out) if every else out[0]

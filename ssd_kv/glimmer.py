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
import queue
import threading

import gguf
import mlx.core as mx
import numpy as np
import psutil

from .budget import GIB, pressure_level

from .gguf_weights import Weights

POST_EPS = 1e-8
TILE = 512
ROWS = 32   # tokens verified by one read of the weights


class Glimmer:
    def __init__(self, path, memory_gib="auto"):
        """memory_gib: packed weights kept in RAM for decode; the remaining
        layers are read from the GGUF at each step, the next layer while the
        current one computes. "auto" takes what is available now, less a
        margin. Residency never changes results: the same bytes go through
        the same kernel either way."""
        reader = gguf.GGUFReader(str(path), mode="r")
        meta = {k: v.contents() for k, v in reader.fields.items()
                if k.startswith("muse-glimmer.") or k == "general.architecture"}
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
        del reader
        self.weights = Weights(path)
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
            margin = max(1.5 * GIB, vm.total / 8) + 1 * GIB  # system, KV and work buffers
            self.budget = max(0, int(vm.available - margin))
        else:
            self.budget = int(memory_gib * GIB)
        self.stream = None
        self.read_bytes = 0
        self.packed, self.packed_bytes = {}, 0
        self.vectors = {}
        self.capture = ()   # layers whose input a DFlash draft reads
        self.reset()

    def reset(self):
        self.position = 0
        self.kv = [None] * self.layers  # (k, v), each (1, kv_heads, n, head_dim) float16
        self.pending = None
        self.features = None

    def close(self):
        self._stop_stream()
        self.weights.close()

    # -- weights -----------------------------------------------------------
    def _dense(self, key):
        return self.weights._matrix(key)

    def _packed(self, key):
        shape, kind, offset, length = self.weights.tensors[key]
        raw = self.weights._read(key, offset, length, "dense")
        return mx.array(np.frombuffer(raw, np.uint8)), kind.name, shape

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

    def _entries(self, i):
        out = {}
        for part in self.PARTS:
            entry = self._packed(f"blk.{i}.{part}")
            self.read_bytes += entry[0].nbytes
            out[part] = entry
        return out

    def _plan(self):
        """Resident layers spread evenly, so the reader always has a streamed
        layer to fetch while resident ones compute."""
        size = sum(self.weights.tensors[f"blk.0.{p}"][3] for p in self.PARTS)
        fit = min(self.layers, self.budget // size)
        resident = {int(j * self.layers / fit) for j in range(fit)} if fit else set()
        return resident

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
        `depth` layers ahead: it keeps the SSD busy across passes and drafts."""
        stop, q = threading.Event(), queue.Queue(depth)

        def run():
            while not stop.is_set():
                for i in order:
                    entries = self._entries(i)
                    while not stop.is_set():
                        try:
                            q.put((i, entries), timeout=0.05)
                            break
                        except queue.Full:
                            pass
                    if stop.is_set():
                        return
        thread = threading.Thread(target=run, name="glimmer-read", daemon=True)
        self.stream = dict(stop=stop, queue=q, thread=thread, order=tuple(order))
        thread.start()

    def _layers(self):
        """Packed matrices of every layer in order, for one decode or verify pass."""
        if self.stream is None or getattr(self, "_resident", None) is None:
            self._resident = self._plan()
        self._shrink()
        order = [i for i in range(self.layers) if i not in self._resident]
        if self.stream is None or self.stream["order"] != tuple(order):
            self._stop_stream()
            if order:
                self._start_stream(order)
        complete = False
        try:
            for i in range(self.layers):
                complete = i == self.layers - 1
                if i in self._resident:
                    if f"blk.{i}.attn_q" not in self.packed:
                        for part, entry in self._entries(i).items():
                            self.packed[f"blk.{i}.{part}"] = entry
                            self.packed_bytes += entry[0].nbytes
                    yield {part: self.packed[f"blk.{i}.{part}"] for part in self.PARTS}
                else:
                    got, entries = self.stream["queue"].get()
                    if got != i:
                        raise RuntimeError("Lettura dei pesi fuori ordine")
                    yield entries
        finally:
            if not complete:   # a failed pass leaves the reader out of step
                self._stop_stream()

    def _shrink(self):
        """Under kernel memory pressure give back resident layers, last first."""
        level = pressure_level()  # 1 normal, 2 warning, 4 critical
        if level < 2 or not self._resident:
            return
        keep = sorted(self._resident)[:len(self._resident) // (2 if level == 2 else 4)]
        for i in set(self._resident) - set(keep):
            for part in self.PARTS:
                entry = self.packed.pop(f"blk.{i}.{part}", None)
                if entry is not None:
                    self.packed_bytes -= entry[0].nbytes
        self._resident = set(keep)
        self.budget = min(self.budget, self.packed_bytes)
        mx.clear_cache()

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

    def _expanded(self, i):
        """Prefill: the layer's matrices expanded to FP16, dropped after the layer."""
        w = {part: self._dense(f"blk.{i}.{part}") for part in self.PARTS}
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
            return qmm(x, packed, kind, height, width)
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

    def verify(self, tokens, parents=None):
        """Logits of every token of `tokens`, each equal bit for bit to the
        logits forward() would return feeding, one at a time, the token and
        its ancestors. parents[r] is the row before row r (-1: the committed
        text); by default a chain. The weights are read once for all rows.
        Nothing is committed: call commit(rows) with the kept path."""
        ids = np.asarray(tokens, dtype=np.int64)
        start = self.position
        if start == 0 or not 1 <= len(ids) <= ROWS:
            raise ValueError(f"verify: da 1 a {ROWS} token dopo il prompt")
        parents = list(range(-1, len(ids) - 1)) if parents is None else list(parents)
        self.paths = []
        for r, up in enumerate(parents):
            if not -1 <= up < r:
                raise ValueError("verify: genitori non validi")
            self.paths.append((self.paths[up] if up >= 0 else []) + [r])
        h = self.weights.embedding("token_embd", ids).astype(mx.float32)
        h = mx.fast.rms_norm(h, None, self.eps)
        self.pending = [None] * self.layers
        feats = []
        for i, entries in enumerate(self._layers()):
            if i in self.capture:
                feats.append(h.astype(mx.float16))
            h = self._verify_layer(i, h, entries, start)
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

    # -- public --------------------------------------------------------------
    def forward(self, tokens, every=False):
        """Process `tokens` after the current position, layer by layer.
        Returns float32 logits of the last token (all rows with `every`)."""
        ids = np.asarray(tokens, dtype=np.int64)
        start = self.position
        h = self.weights.embedding("token_embd", ids).astype(mx.float32)
        h = mx.fast.rms_norm(h, None, self.eps)
        mx.eval(h)
        decode = len(ids) == 1 and start > 0
        feats = []
        layers = self._layers() if decode else iter(())
        for i in range(self.layers):
            if decode:
                entries = next(layers)
                h = self._layer(i, h, self._compressed(entries), start)
                mx.async_eval(h)
                continue
            if i in self.capture:
                feats.append(h[-self.window:].astype(mx.float16))
            mm = self._expanded(i)
            tiles = []
            for s in range(0, len(ids), TILE):
                t = self._layer(i, h[s:s + TILE], mm, start + s)
                mx.eval(t, *self.kv[i])
                tiles.append(t)
            h = mx.concatenate(tiles) if len(tiles) > 1 else tiles[0]
            del mm
            mx.eval(h)
        self.position += len(ids)
        self.features = mx.concatenate(feats, axis=1) if feats else None
        rows = h if every else h[-1:]
        rows = mx.fast.rms_norm(rows, self._vector("output_norm"), self.eps).astype(mx.float16)
        out = []
        for r in range(rows.shape[0]):
            logits = self._head(rows[r]) * self.logit_scale
            out.append(mx.tanh(logits / self.softcap) * self.softcap)
        return mx.stack(out) if every else out[0]

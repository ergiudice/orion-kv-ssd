"""DFlash-2 block drafts for Muse-Glimmer, verified exactly by the target.

Reference: llama.cpp b1b770d90, src/models/dflash.cpp (graph) and
common/speculative.cpp (common_speculative_impl_draft_dflash).

The draft (2.8B, 5 non-causal layers, Q4_0, about 1.6 GB kept in RAM) reads
the inputs of five target layers. Every committed position injects
fc([h_2, h_14, h_26, h_38, h_50]) -> rms -> K/V into each draft layer's
sliding cache (2,048 positions). A draft step denoises the block
[last token, MASK x 15] in one pass. DFlash-2 adds a grouped dynamic
convolution of kernel 2 around attention and FFN, and a selector: for each
block position the 16 best draft tokens, scored pairwise with the previous
position's candidates (low-rank predecessor/successor tables gated by the
hidden state). A greedy walk of that lattice gives the 15 proposed tokens.

The target then checks all of them with Glimmer.verify, which reads the
weights once and gives for every row the logits a one-token decode step
would give, bit for bit. The output is the target's greedy text exactly:
the draft only decides how many tokens one pass of weight reads yields.
"""
import heapq
import os
import time

import gguf
import mlx.core as mx
import numpy as np

from .gguf_weights import Weights, read_header
from .glimmer import ROWS, _memory


def q4_0_to_mlx(raw, rows, cols):
    """GGUF Q4_0 (blocks of 32: fp16 d, 16 bytes of nibbles, x = d*(q-8)) as
    an MLX affine 4-bit matrix with group 32: scale d, bias -8d. `raw` is an
    MLX uint8 array, and so is every step: NumPy would leave as much memory
    again charged to the process, which macOS never gets back."""
    blocks = raw.reshape(rows, cols // 32, 18)
    d = mx.contiguous(blocks[:, :, :2]).view(mx.float16)[:, :, 0]
    qs = blocks[:, :, 2:]
    q = mx.concatenate([qs & 15, qs >> 4], axis=2)
    q = mx.contiguous(q[:, :, ::2] | (q[:, :, 1::2] << 4)).view(mx.uint32).reshape(rows, cols // 8)
    out = q, d, (-8 * d.astype(mx.float32)).astype(mx.float16)
    mx.eval(out)
    return out


class Draft:
    causal = False   # whether a block position sees only those before it

    def __init__(self, path, target):
        meta, _ = read_header(path, lambda k: k.startswith("dflash.") or
                              k in ("general.architecture", "tokenizer.ggml.mask_token_id"))
        if meta.get("general.architecture") != "dflash":
            raise ValueError("Serve un GGUF dflash")
        g = lambda k: meta["dflash." + k]
        self.layers = int(g("block_count"))
        self.dim = int(g("embedding_length"))
        self.heads = int(g("attention.head_count"))
        self.kv_heads = int(g("attention.head_count_kv"))
        self.head_dim = int(g("attention.key_length"))
        self.eps = float(g("attention.layer_norm_rms_epsilon"))
        self.base = float(g("rope.freq_base"))
        self.block = int(g("block_size"))
        self.kernel = int(g("conv_kernel_size"))
        self.group = int(g("conv_group_size"))
        self.top_k = int(g("selector_top_k"))
        self.window = int(g("attention.sliding_window"))
        self.targets = [int(x) for x in g("target_layers")]
        self.mask_token = int(meta["tokenizer.ggml.mask_token_id"])
        if self.dim != target.dim or bool(g("attention.causal")):
            raise ValueError("Bozza DFlash non compatibile con il modello")
        # llama.cpp ropes the DFlash backbone with the NeoX (half split) layout.
        self.traditional = False
        self.target = target
        target.capture = frozenset(self.targets)
        w = Weights(path)
        try:
            self.q = {}
            self.vec = {}
            for name, (shape, kind, offset, length) in w.tensors.items():
                while len(shape) > 1 and shape[0] == 1:
                    shape = shape[1:]
                raw = _memory(length)
                if os.preadv(w.file.fileno(), [memoryview(np.asarray(raw))], offset) != length:
                    raise OSError(f"GGUF troncato in {name}")
                if kind == gguf.GGMLQuantizationType.F32:
                    self.vec[name] = raw.view(mx.float32).reshape(shape)
                elif name.startswith("selector_p") or name.startswith("selector_s"):
                    # rows are gathered by token id: plain FP16 tables (2 x 103 MB)
                    if kind == gguf.GGMLQuantizationType.Q4_0:
                        # in MLX: NumPy would keep 0.4 GiB of the process
                        q, s, b = q4_0_to_mlx(raw, *shape)
                        self.vec[name] = mx.dequantize(q, s.astype(mx.float32), b.astype(mx.float32),
                                                       group_size=32, bits=4).astype(mx.float16)
                        mx.eval(self.vec[name])
                        continue
                    rows = np.frombuffer(raw, np.uint8).reshape(shape[0], -1)
                    self.vec[name] = mx.array(gguf.dequantize(rows, kind).astype(np.float16))
                elif kind == gguf.GGMLQuantizationType.Q4_0:
                    self.q[name] = q4_0_to_mlx(raw, *shape)
                else:
                    raise ValueError(f"Tipo non supportato nella bozza: {name} {kind.name}")
        finally:
            w.close()
        mx.eval(list(self.vec.values()), [t for v in self.q.values() for t in v])
        del raw
        mx.clear_cache()
        # the draft lives in RAM: take it out of the target's resident weights
        self.nbytes = sum(v.nbytes for v in self.vec.values()) + sum(t.nbytes for v in self.q.values() for t in v)
        target.budget = max(0, target.budget - self.nbytes)
        self.reset()
        self.stats = dict(cycles=0, drafted=0, accepted=0, draft_s=0.0, verify_s=0.0)

    def reset(self):
        self.kv = [None] * self.layers   # (k, v) (1, kv_heads, n, head_dim) fp16
        self.kv_end = 0                  # absolute position after the last cached key

    def _mm(self, name, x):
        w, s, b = self.q[name]
        return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=32, bits=4)

    def _embed(self, tokens):
        return self.target.weights.embedding("token_embd", tokens)

    def _rope(self, t, start):
        return mx.fast.rope(t, self.head_dim, traditional=self.traditional, base=self.base,
                            scale=1.0, offset=start)

    # -- context: target features -> draft K/V ------------------------------
    def inject(self, features, start, *, wait=True):
        """features: (T, 5*dim) fp16, the target layer inputs at positions start..start+T-1.
        With wait=False, the next MLX operation on the KV waits for the projections."""
        T = features.shape[0]
        if self.kv_end and start != self.kv_end:
            raise ValueError("Posizioni della bozza non contigue")
        x = mx.fast.rms_norm(self._mm("fc", features), self.vec["enc.output_norm"], self.eps)
        for i in range(self.layers):
            b = f"blk.{i}."
            k = self._mm(b + "attn_k", x).reshape(T, self.kv_heads, self.head_dim)
            v = self._mm(b + "attn_v", x).reshape(T, self.kv_heads, self.head_dim)
            k = mx.fast.rms_norm(k, self.vec[b + "attn_k_norm"], self.eps)
            k = self._rope(k.transpose(1, 0, 2)[None], start).astype(mx.float16)
            v = v.transpose(1, 0, 2)[None].astype(mx.float16)
            if self.kv[i] is not None:
                k = mx.concatenate([self.kv[i][0], k], axis=2)
                v = mx.concatenate([self.kv[i][1], v], axis=2)
            self.kv[i] = (k[:, :, -self.window:], v[:, :, -self.window:])
        self.kv_end = start + T
        (mx.eval if wait else mx.async_eval)([t for kv in self.kv for t in kv])

    # -- one denoising pass over the block ----------------------------------
    def _conv(self, x, dynamic, base, side):
        """Per-token grouped causal convolution inside the block (kernel 2)."""
        T = x.shape[0]
        groups = self.dim // self.group
        coeff = dynamic.reshape(T, 2, self.kernel, groups)[:, side]          # (T, kernel, groups)
        coeff = mx.repeat(coeff, self.group, axis=2)                        # (T, kernel, dim)
        weight = coeff + base[side][None]                                   # base: (2, kernel, dim)
        out = weight[:, 0] * x
        for tap in range(1, min(self.kernel, T)):
            shifted = mx.concatenate([mx.zeros((tap, self.dim), x.dtype), x[:-tap]])
            out = out + weight[:, tap] * shifted
        return out

    def _forward(self, tokens, start):
        T = len(tokens)
        h = self._embed(np.asarray(tokens, np.int64)).astype(mx.float32)
        qpos = mx.arange(start, start + T)[:, None]
        for i in range(self.layers):
            b = f"blk.{i}."
            x = mx.fast.rms_norm(h, self.vec[b + "attn_norm"], self.eps)
            dyn = self._mm(b + "attn_conv_proj", x)
            x = self._conv(x, dyn, self.vec[b + "attn_conv_base"], 0)
            q = self._mm(b + "attn_q", x).reshape(T, self.heads, self.head_dim)
            k = self._mm(b + "attn_k", x).reshape(T, self.kv_heads, self.head_dim)
            v = self._mm(b + "attn_v", x).reshape(T, self.kv_heads, self.head_dim)
            q = mx.fast.rms_norm(q, self.vec[b + "attn_q_norm"], self.eps)
            k = mx.fast.rms_norm(k, self.vec[b + "attn_k_norm"], self.eps)
            q = self._rope(q.transpose(1, 0, 2)[None], start).astype(mx.float16)
            k = self._rope(k.transpose(1, 0, 2)[None], start).astype(mx.float16)
            v = v.transpose(1, 0, 2)[None].astype(mx.float16)
            ctx = self.kv[i]
            n = 0 if ctx is None else ctx[0].shape[2]
            if n:
                k = mx.concatenate([ctx[0], k], axis=2)
                v = mx.concatenate([ctx[1], v], axis=2)
            # Every layer sees the same positions. Reuse the mask while
            # the context lengths match, including after a rewind.
            if i == 0 or n != masked:
                masked = n
                # the block sees the context inside the window and itself
                kpos = mx.concatenate([mx.arange(self.kv_end - n, self.kv_end), mx.arange(start, start + T)])[None]
                seen = qpos - kpos < self.window
                if self.causal:
                    seen = seen & (kpos <= qpos)
                mask = mx.where(seen, 0.0, -mx.inf).astype(mx.float16)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=mask)
            o = o[0].transpose(1, 0, 2).reshape(T, -1)
            o = self._mm(b + "attn_output", o).astype(mx.float32)
            h = h + self._conv(o, dyn, self.vec[b + "attn_conv_base"], 1)
            x = mx.fast.rms_norm(h, self.vec[b + "ffn_norm"], self.eps)
            dyn = self._mm(b + "ffn_conv_proj", x)
            x = self._conv(x, dyn, self.vec[b + "ffn_conv_base"], 0)
            gate = self._mm(b + "ffn_gate", x)
            f = self._mm(b + "ffn_down", (gate * mx.sigmoid(gate)) * self._mm(b + "ffn_up", x))
            h = h + self._conv(f.astype(mx.float32), dyn, self.vec[b + "ffn_conv_base"], 1)
        return mx.fast.rms_norm(h, self.vec["output_norm"], self.eps)

    def _logits(self, hidden):
        from .qmv import qmm
        if not hasattr(self.target, "head"):
            self.target.head = self.target._packed("output")
        packed, kind, (height, width) = self.target.head
        return qmm(hidden.astype(mx.float16), packed, kind, height, width).astype(mx.float32)

    def _lattice(self, anchor, start, n):
        """Candidates (n, K) for the n positions after `anchor`, and the score
        of each one after each candidate of the previous position (n, K, K)."""
        hidden = self._forward([anchor] + [self.mask_token] * n, start)[1:]
        return self._choices(hidden, mx.array([anchor] * self.top_k))

    def _candidates(self, logits):
        return mx.argpartition(-logits, self.top_k - 1, axis=1)[:, :self.top_k]

    def _choices(self, hidden, before):
        """_lattice for some consecutive positions; `before`: the candidates
        of the position that precedes them."""
        logits = self._logits(hidden)
        cand = self._candidates(logits)
        unary = mx.take_along_axis(logits, cand, axis=1)
        gate = self._mm("selector_hidden", hidden)                                     # (n, rank)
        succ = self.vec["selector_successor"][cand].astype(mx.float32)                 # (n, K, rank)
        prev_ids = mx.concatenate([before[None].astype(cand.dtype), cand[:-1]])         # (n, K)
        pred = self.vec["selector_predecessor"][prev_ids].astype(mx.float32)           # (n, K, rank)
        scores = (pred * gate[:, None]) @ succ.transpose(0, 2, 1) + unary[:, None]     # (n, Kprev, K)
        mx.eval(cand, scores)
        return np.array(cand), np.array(scores)

    def propose(self, anchor, start, n=None, rows=None):
        """The `rows` most probable continuations of `anchor` (at `start`) as
        one tree: tokens and parents for Glimmer.verify, row 0 the anchor. By
        default as many as the GPU checks while the SSD reads (Glimmer.rows)."""
        n = self.block - 1 if n is None else min(n, self.block - 1)
        if n < 1:
            return [anchor], [-1]
        cand, scores = self._lattice(anchor, start, n)
        return grow(anchor, cand, scores, rows or self.target.rows)


def grow(anchor, cand, scores, rows, temperature=1.5):
    """Best-first tree over the lattice (Draft._lattice): always the leaf with
    the highest probability next. The selector is overconfident, hence the
    temperature (results/glimmer-24dec/alberi.py)."""
    logp = scores.astype(np.float64) / temperature
    logp -= logp.max(axis=2, keepdims=True)
    logp -= np.log(np.exp(logp).sum(axis=2, keepdims=True))
    tokens, parents, heap = [anchor], [-1], []

    def reach(row, at, pick, sofar):
        if at < len(cand):
            for j, p in enumerate(logp[at, pick].tolist()):
                heapq.heappush(heap, (-(sofar + p), at, row, j))
    reach(0, 0, 0, 0.0)
    while heap and len(tokens) < rows:
        cost, at, row, j = heapq.heappop(heap)
        tokens.append(int(cand[at, j])), parents.append(row)
        reach(len(tokens) - 1, at + 1, j, -cost)
    return tokens, parents


def merge(anchor, copied, tokens, parents, rows=32):
    """One tree from a copied continuation and the draft's tree, sharing equal
    prefixes; the copied text comes first, then what still fits."""
    out, ups, index = [anchor], [-1], {}

    def put(up, token):
        if (up, token) not in index:
            if len(out) == rows:
                return None
            index[up, token] = len(out)
            out.append(token), ups.append(up)
        return index[up, token]
    row = 0
    for t in copied:
        row = put(row, t)
        if row is None:
            break
    place = {0: 0}
    for r in range(1, len(tokens)):
        up = place.get(parents[r])
        place[r] = None if up is None else put(up, tokens[r])
    return out, ups


def iter_tokens(target, draft, logits, limit, stops=(), rows=None, fed=None, text=()):
    """Greedy tokens after the state `logits` come from, drafted in blocks and
    verified: identical to target.forward one token at a time. Stops before a
    token of `stops`. `fed` collects the tokens the model holds, which can be
    more than those taken when the caller leaves early. `text`, the tokens
    before the answer, lets passages already written be proposed again."""
    from .speculative import Repeats
    fed = [] if fed is None else fed
    token = int(mx.argmax(logits))
    left, st, repeats = limit, draft.stats, Repeats(text)
    while left > 0 and token not in stops:
        yield token
        left -= 1
        if left == 0:
            return
        start = target.position
        t0 = time.perf_counter()
        at, size = repeats.find(fed, token)
        # A long repeat fills the pass by itself; a short one is a hint.
        copied = [] if at is None else repeats.text[at:at + min(ROWS-1 if size >= 32 else 31 if size >= 8 else 5, left)]
        if len(copied) >= 15:
            tokens, parents = merge(token, copied, [], [], ROWS)
        else:
            tokens, parents = draft.propose(token, start, left, rows)
            if copied:
                tokens, parents = merge(token, copied, tokens, parents, 32)
        st["copied"] = st.get("copied", 0) + len(copied)
        t1 = time.perf_counter()
        logits = target.verify(tokens, parents)
        best = np.array(mx.argmax(logits, axis=1)).tolist()
        children = {}
        for r, up in enumerate(parents):
            children.setdefault(up, []).append(r)
        row, path, new = 0, [0], []
        while True:
            t = int(best[row])
            new.append(t)
            nxt = [c for c in children.get(row, ()) if tokens[c] == t]
            if t in stops or not nxt:
                break
            row = nxt[0]
            path.append(row)
        target.commit(path)
        draft.inject(mx.take(target.features, mx.array(path), axis=0), start)
        fed += [tokens[r] for r in path]
        t2 = time.perf_counter()
        st["cycles"] += 1
        st["drafted"] += len(tokens) - 1
        st["accepted"] += len(path) - 1
        st["draft_s"] += t1 - t0
        st["verify_s"] += t2 - t1
        for t in new[:-1]:
            yield t
            left -= 1
            if left == 0:
                return
        token = new[-1]


def generate(target, draft, prompt, max_tokens, stops=(), on_token=None, rows=None):
    """The answer to `prompt` from an empty state, stop token included."""
    target.reset()
    draft.reset()
    logits = target.forward(prompt)
    draft.inject(target.features, len(prompt) - target.features.shape[0])
    out = []
    last = [None]

    class Stops(tuple):
        def __contains__(self, t):   # remember the stop token that ended the text
            last[0] = t if tuple.__contains__(self, t) else None
            return last[0] is not None
    for t in iter_tokens(target, draft, logits, max_tokens, Stops(stops), rows, text=prompt):
        out.append(t)
        if on_token:
            on_token(t)
    if last[0] is not None and len(out) < max_tokens:
        out.append(last[0])
    return out


def main(argv=None):
    import argparse
    from pathlib import Path
    from mlx_lm.utils import load_tokenizer
    from .glimmer import Glimmer
    p = argparse.ArgumentParser(description="Muse-Glimmer 1.5 GGUF con bozze DFlash verificate (testo identico al greedy)")
    p.add_argument("model"), p.add_argument("draft"), p.add_argument("prompt")
    p.add_argument("--tokenizer", default=".models/glimmer-tokenizer")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--reasoning", default="low", choices=("low", "medium", "high", "xhigh"))
    p.add_argument("--memory-gib", default="auto")
    a = p.parse_args(argv)
    tok = load_tokenizer(Path(a.tokenizer))
    ids = tok.encode(tok.apply_chat_template([dict(role="user", content=a.prompt)], tokenize=False,
                                             add_generation_prompt=True, reasoning_effort=a.reasoning),
                     add_special_tokens=False)
    target = Glimmer(a.model, "auto" if a.memory_gib == "auto" else float(a.memory_gib))
    draft = Draft(a.draft, target)
    mx.set_cache_limit(256 << 20)
    t = time.perf_counter()
    out = generate(target, draft, ids, a.tokens, stops=(200001, 200008))
    dt = time.perf_counter() - t
    print(tok.decode(out))
    s = draft.stats
    print(f"\n[{len(ids)} token di prompt, {len(out)} generati in {dt:.1f} s, "
          f"{(len(out) - 1) / max(1, s['cycles']):.2f} token per lettura dei pesi]")


if __name__ == "__main__":
    main()

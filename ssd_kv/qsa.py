"""Causal group selection and compact KV gathers for the Qwen4 text path."""
import mlx.core as mx
import numpy as np


def norm(x, weight):
    if weight.ndim == 2:
        return mx.fast.rms_norm(x, None, 1e-6) * weight.astype(x.dtype)
    return mx.fast.rms_norm(x, weight.astype(x.dtype), 1e-6)


def rope(x, offset):
    # Input is token-major. Text uses one position for all M-RoPE axes.
    return mx.fast.rope(x.swapaxes(0, 1), 64, traditional=False, base=1e7,
                        scale=1., offset=offset).swapaxes(0, 1)


def _top_groups(scores, take):
    """The `take` best groups per row, ascending. Ties at the cutoff keep the
    highest indices, as omlx's QSA kernel does. argpartition leaves them
    unspecified (58 of 307,200 prefill rows tie at 32K), and the chosen set
    changes the attention output."""
    kth = -mx.partition(-scores, take-1, axis=-1)[:, take-1:take]
    above = scores > kth
    equal = scores == kth
    need = take - above.sum(axis=-1, keepdims=True)
    # Equal entries counted from the right: keep the `need` most recent.
    rank = mx.cumsum(equal[:, ::-1].astype(mx.int32), axis=-1)[:, ::-1]
    chosen = above | (equal & (rank <= need))
    # Exactly `take` chosen per row: write each chosen index at its rank,
    # which is already the ascending order (faster than argpartition + sort).
    slot = mx.where(chosen, mx.cumsum(chosen.astype(mx.int32), axis=-1) - 1, take)
    index = mx.broadcast_to(mx.arange(scores.shape[-1], dtype=mx.int32), scores.shape)
    out = mx.put_along_axis(mx.zeros((scores.shape[0], take + 1), mx.int32), slot, index, axis=-1)
    return out[:, :take]


def each(x, m):
    """x[n:n+1] @ m for every row, bit for bit, in one GPU dispatch. MLX turns
    a plain batch of rows into a matrix product, which rounds differently; with
    a gap between the rows it runs its one-row kernel on each of them
    (results/migliorie-24dec/mix2.py, tests/test_experts.py). x may also be a
    batch of small matrices, (n, rows, columns)."""
    if len(x) == 1:
        return x @ m
    flat, x = x.ndim == 2, mx.contiguous(x)
    x = x[:, None, None] if flat else x[:, None]
    apart = mx.concatenate([x, x], axis=1)[:, :1]
    y = apart @ mx.broadcast_to(m[None, None], (len(x), 1, *m.shape))
    return y[:, 0, 0] if flat else y[:, 0]


def top_tokens(query, bank, offset, budget=2048, apart=False):
    """Expand selected four-token groups and append only the visible partial
    tail. `apart`: the scores of each row as if it were alone."""
    n = query.shape[0]
    count = mx.arange(offset+1, offset+n+1)[:, None]
    complete = count // 4
    query, keys = query.astype(mx.float32), bank.astype(mx.float32).T
    scores = mx.maximum(each(query, keys) if apart else query @ keys, 0).sum(axis=1)
    scores = mx.where(mx.arange(bank.shape[0])[None] < complete, scores, -mx.inf)
    take = min(bank.shape[0], budget // 4)
    groups = _top_groups(scores, take)
    groups = mx.where(groups < complete, groups, -1)
    ids = (groups[..., None]*4 + mx.arange(4)).reshape(n, -1)
    tail = complete*4 + mx.arange(3)
    return mx.concatenate([ids, mx.where(tail < count, tail, -1)], axis=1)


# MLX's one-pass sdpa_vector (mlx/backend/metal/kernels/sdpa_vector.h, MLX
# 0.32.5), unchanged except that each row reads its keys through `ids` instead
# of from a gathered copy. Same simdgroup layout, operation order and final
# reduction, so the output is bit-identical to SDPA on the gathered keys
# (results/qsa-attend-19dec), without the copy of 64 x 2051 keys per chunk.
# Each threadgroup serves two query heads of one KV head: every key is loaded
# once for both and each head runs the same sequence of operations (20%
# faster; four heads spill registers). Loads and updates go four values at a
# time, 9% faster (results/lunghi-26dec/attend.py); the sums keep their order.
_INDEXED_SOURCE = """
    constexpr int D = 256;
    constexpr int G = GROUP;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = D / BD;
    typedef float U;
    float4 qr[G][2], o[G][2];
    thread U max_score[G];
    thread U sum_exp_score[G];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    const int heads = 16, kvh = 2;
    const int bg = threadgroup_position_in_grid.x;
    const int groups = heads / G;
    const int b = bg / groups, hg = bg % groups, g = (hg * G) / 8;
    const int simd_gid = simdgroup_index_in_threadgroup;
    const int simd_lid = thread_index_in_simdgroup;
    const int N = ids_shape[1];
    for (int h = 0; h < G; h++) {
        auto qp = (const device half4*)(q + (b * heads + hg * G + h) * D + simd_lid * qk_per_thread);
        for (int i = 0; i < 2; i++) {
            qr[h][i] = scale[0] * float4(qp[i]);
            o[h][i] = 0;
        }
        max_score[h] = -metal::numeric_limits<U>::max();
        sum_exp_score[h] = 0;
    }
    const device int* row = ids + b * N;
    for (int i = simd_gid; i < N; i += BN) {
        int tok = row[i];
        if (tok >= 0) {
            auto kp = (const device half4*)(keys + (tok * kvh + g) * D + simd_lid * qk_per_thread);
            auto vp = (const device half4*)(values + (tok * kvh + g) * D + simd_lid * v_per_thread);
            float4 k0 = float4(kp[0]), k1 = float4(kp[1]), v0 = float4(vp[0]), v1 = float4(vp[1]);
            for (int h = 0; h < G; h++) {
                U score = 0;
                score += qr[h][0].x * k0.x; score += qr[h][0].y * k0.y;
                score += qr[h][0].z * k0.z; score += qr[h][0].w * k0.w;
                score += qr[h][1].x * k1.x; score += qr[h][1].y * k1.y;
                score += qr[h][1].z * k1.z; score += qr[h][1].w * k1.w;
                score = simd_sum(score);
                // One of the two exponentials is always exp(0) = 1.
                U diff = max_score[h] - score, other = fast::exp(-abs(diff));
                U factor = diff < 0 ? other : 1, exp_score = diff < 0 ? 1 : other;
                max_score[h] = max(max_score[h], score);
                sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                o[h][0] = o[h][0] * factor + exp_score * v0;
                o[h][1] = o[h][1] * factor + exp_score * v1;
            }
        }
    }
    for (int h = 0; h < G; h++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0) {
            max_scores[simd_gid] = max_score[h];
            sum_exp_scores[simd_gid] = sum_exp_score[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        U m = max_scores[simd_lid];
        U new_max = simd_max(m);
        U factor = fast::exp(m - new_max);
        U total = simd_sum(sum_exp_scores[simd_lid] * factor);
        U res[v_per_thread];
        for (int i = 0; i < v_per_thread; i++) {
            outputs[simd_lid * BD + simd_gid] = o[h][i/4][i%4];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            res[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
            res[i] = total == 0 ? res[i] : (res[i] / total);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (simd_lid == 0) {
            device half* op = out + (b * heads + hg * G + h) * D + simd_gid * v_per_thread;
            for (int i = 0; i < v_per_thread; i++) op[i] = static_cast<half>(res[i]);
        }
    }
"""
_indexed = None


def _indexed_attend(q, k, v, indices):
    global _indexed
    if _indexed is None:
        _indexed = mx.fast.metal_kernel(
            name="qsa_indexed_sdpa_vector", input_names=["q", "keys", "values", "ids", "scale"],
            output_names=["out"], header="constant constexpr int BN = 32;\nconstant constexpr int BD = 32;\nconstant constexpr int GROUP = 2;\n",
            source=_INDEXED_SOURCE)
    return _indexed(inputs=[mx.contiguous(q), mx.contiguous(k), mx.contiguous(v),
                            mx.contiguous(indices.astype(mx.int32)), mx.array([1/16], dtype=mx.float32)],
                    grid=(q.shape[0] * 8 * 1024, 1, 1), threadgroup=(1024, 1, 1),
                    output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def attend(q, k, v, indices):
    """One different set of keys per query. Never expand a full square mask."""
    # MLX passes fewer than eight IDs in Metal's constant address space.
    # The indexed kernel expects a device pointer. Use SDPA for tiny prefixes.
    if (indices.size >= 8 and q.dtype == k.dtype == v.dtype == mx.float16 and q.shape[1:] == (16, 256)
            and k.shape[1:] == v.shape[1:] == (2, 256) and mx.metal.is_available()):
        return _indexed_attend(q, k, v, indices)
    return gathered_attend(q, k, v, indices)


def gathered_attend(q, k, v, indices):
    """Reference: gather each row's keys, then MLX SDPA."""
    valid = indices >= 0
    selected = mx.maximum(indices, 0)
    out = mx.fast.scaled_dot_product_attention(
        q[:, :, None, :], k[selected].swapaxes(1, 2), v[selected].swapaxes(1, 2),
        scale=1/16, mask=valid[:, None, None, :])
    return out[:, :, 0]


def compact(cache, pipeline, layer, k, v, indices):
    """Fetch exactly the distinct cold pages touched by the learned indexer."""
    page = cache.page
    cold = cache.cold_count(cache.positions[layer])
    ids = np.asarray(indices)
    chosen = np.unique(ids[(ids >= 0) & (ids < cold*page)] // page).tolist()
    blocks = list(pipeline.blocks(layer, chosen, True))
    if blocks:
        pages = [b if isinstance(b, mx.array) else mx.array(b) for b in blocks]
        kv = mx.concatenate(pages, axis=2)
        k = mx.concatenate([kv[0].swapaxes(0, 1), k])
        v = mx.concatenate([kv[1].swapaxes(0, 1), v])
    # Hot ring follows the chosen pages. The new token is last, even at a spill.
    mapping = np.arange(cache.positions[layer]//page+1, dtype=np.int32)
    mapping[cold:] -= cold-len(chosen)
    mapping[chosen] = np.arange(len(chosen))
    local = np.where(ids < 0, -1, mapping[np.maximum(ids, 0)//page]*page + ids%page)
    return k, v, mx.array(local.astype(np.int32))


def write_held(cache, layers):
    """Write the rows a continuation held back, page by page across layers,
    in the order the KV file interleaves them past the prefix."""
    rows = [tuple(np.concatenate(z) for z in zip(*layer.held)) for layer in layers]
    for layer in layers:
        layer.held = None
    page = cache.page
    for j in range(0, len(rows[0][0]), page):
        for number, (k, v) in enumerate(rows):
            cache.append(number, k[j:j+page].swapaxes(0, 1), v[j:j+page].swapaxes(0, 1))


class SparseLayer:
    def __init__(self, number, weight, cache, pipeline):
        self.w = weight
        self.layer = number//4
        self.cache = cache
        self.pipeline = pipeline
        self.tail = None
        self.bank = None
        self.pending = None
        self.held = None
        # K/V as a prefill had them, before the file rounds them: what
        # Qwen4.extend goes on from. None at any other time.
        self.exact = None
        self.key_observer = None
        self.query_observer = None

    def _pool(self, raw, offset):
        """Index entries of whole groups of four tokens; the first has token `offset`."""
        pooled = raw.reshape(-1, 4, 128).astype(mx.float32).mean(1).astype(raw.dtype)
        pooled = norm(pooled, self.w("indexer.k_norm"))
        return mx.fast.rope(pooled[None], 64, traditional=False, base=1e7,
                            scale=4., offset=offset//4)[0]

    def index(self, x, offset):
        raw = x @ self.w("indexer.k_proj").T
        if self.tail is not None:
            raw = mx.concatenate([self.tail, raw])
        groups = len(raw)//4
        if groups:
            pooled = self._pool(raw[:groups*4], offset)
            self.bank = pooled if self.bank is None else mx.concatenate([self.bank, pooled])
            if self.cache is None or self.cache.store.mirror is None:
                mx.eval(self.bank)
        self.tail = mx.contiguous(raw[groups*4:]) if len(raw)%4 else None
        if self.tail is not None and (self.cache is None or self.cache.store.mirror is None):
            mx.eval(self.tail)
        if offset+len(x) <= 2048:
            return None
        query = (x @ self.w("indexer.q_proj").T).reshape(-1, 4, 128)
        return rope(norm(query, self.w("indexer.q_norm")), offset)

    def commit(self):
        if self.pending is not None:
            k,v = self.pending
            self.pending = None
            self.cache.append(self.layer, np.asarray(k.swapaxes(0,1)),np.asarray(v.swapaxes(0,1)))

    def _kv(self, x, offset, times=mx.matmul):
        k = times(x, self.w("attn_k").T).reshape(-1, 2, 256)
        k = norm(k, self.w("attn_k_norm"))
        if self.key_observer is not None:
            self.key_observer(k, offset)
        k = rope(k, offset)
        v = times(x, self.w("attn_v").T).reshape(-1, 2, 256)
        return k, v

    def _query(self, projected, pos):
        q, gate = mx.split(projected.reshape(-1, 16, 512), 2, axis=-1)
        q = norm(q, self.w("attn_q_norm"))
        if self.query_observer is not None:
            self.query_observer(q)
        return rope(q, pos), gate

    def _attend_one(self, q, k, v, ids, pos):
        """One new token over the cached history, at the cache's current position."""
        mirror = self.cache.store.mirror
        if mirror is not None and 0 < self.cache.cold_count(pos) <= mirror.n:
            keys, values = mirror.gather(self.layer,k,v,ids)
            return mx.fast.scaled_dot_product_attention(
                q[:, :, None, :], keys.swapaxes(0, 1)[None],
                values.swapaxes(0, 1)[None], scale=1/16,
                mask=(ids >= 0)[:,None,None,:])[:, :, 0]
        keys, values, ids = compact(self.cache, self.pipeline, self.layer, k, v, ids)
        return attend(q, keys, values, ids)

    def verify(self, rows, project):
        """Consecutive decode steps of this layer: for every row the operations,
        shapes and cached keys of __call__(decode=True), so the same bits. What
        no row needs from another's attention (K, V and the selection) is
        evaluated together. Returns the outputs and the index after each row."""
        pos = self.cache.positions[self.layer]
        if len(rows) > 1 and pos >= 2048:
            parts, after = self._prepare(mx.concatenate(rows), mx.concatenate(project("attn_q", rows)), pos)
        else:
            parts, after = [], []
            for r, (x, z) in enumerate(zip(rows, project("attn_q", rows))):
                query = self.index(x, pos+r)
                after.append((self.bank, self.tail))
                q, gate = self._query(z, pos+r)
                k, v = self._kv(x, pos+r)
                ids = (top_tokens(query, self.bank, pos+r) if query is not None else
                       mx.arange(pos+r+1)[None])
                parts.append((q, gate, k, v, ids))
        mx.eval([p[2:] for p in parts])
        out, mirror = [], self.cache.store.mirror
        while parts:
            # The first token of a page sends the oldest page in the hot ring to
            # the file, rounded: only the others see the same history.
            pos, some = self.cache.positions[self.layer], parts[:1]
            copied = mirror is not None and 0 < self.cache.cold_count(pos) <= mirror.n
            if pos % self.cache.page and copied:
                some = parts[:self.cache.page - pos % self.cache.page]
            del parts[:len(some)]
            if len(some) == 1:
                q, gate, k, v, ids = some[0]
                h = self._attend_one(q, k, v, ids, pos)
                if not copied:
                    # The pages it reads, up to 64 MiB, live until it is computed.
                    mx.async_eval(h)
            # The rows after read these from the hot ring.
            for _, _, k, v, _ in some:
                self.cache.append(self.layer, np.asarray(k).swapaxes(0, 1), np.asarray(v).swapaxes(0, 1))
            if len(some) > 1:
                h = self._attend_rows(some)
                gate = mx.concatenate([p[1] for p in some])
            h = (h * mx.sigmoid(gate)).reshape(-1, 4096)
            out += [h[r:r+1] for r in range(len(some))]
        return project("attn_output", out), after

    def _prepare(self, x, z, pos):
        """What verify() needs for each row of x, computed for all of them
        together with the bits of one at a time (results/righe-26dec/)."""
        n, tail = len(x), pos % 4
        raw = each(x, self.w("indexer.k_proj").T)
        if self.tail is not None:
            raw = mx.concatenate([self.tail, raw])
        groups = len(raw)//4
        if groups:
            self.bank = mx.concatenate([self.bank, self._pool(raw[:groups*4], pos)])
        after = []
        for end in range(tail+1, tail+n+1):
            rest = mx.contiguous(raw[end//4*4:end]) if end % 4 else None
            after.append((self.bank[:(pos-tail+end)//4], rest))
        self.bank, self.tail = after[-1]
        query = each(x, self.w("indexer.q_proj").T).reshape(-1, 4, 128)
        query = rope(norm(query, self.w("indexer.q_norm")), pos)
        ids = top_tokens(query, self.bank, pos, apart=True)
        q, gate = self._query(z, pos)
        k, v = self._kv(x, pos, each)
        return [tuple(y[r:r+1] for y in (q, gate, k, v, ids)) for r in range(n)], after

    def _attend_rows(self, rows):
        """_attend_one for the last tokens of the cache, all in the same page,
        bit for bit: every key they read is unpacked once, and one dispatch
        serves them all (results/righe-26dec/)."""
        ids = [np.asarray(p[4])[0] for p in rows]
        table = np.full((len(rows), max(map(len, ids))), -1, np.int32)
        for row, some in zip(table, ids):
            row[:len(some)] = some
        used = np.zeros(self.cache.positions[self.layer], bool)
        used[table[table >= 0]] = True
        place = np.cumsum(used, dtype=np.int32) - 1
        keys, values = self.cache.store.mirror.gather(
            self.layer, *rows[-1][2:4], mx.array(np.flatnonzero(used).astype(np.int32))[None])
        return attend(mx.concatenate([p[0] for p in rows]), keys, values,
                      mx.array(np.where(table < 0, -1, place[table])))

    def __call__(self, tiles, decode, project=None, keep=False):
        def linear(key,x):
            return project(key,x) if project else x @ self.w(key).T

        pos = self.cache.positions[self.layer]
        kv = self._kv

        if not decode:
            # Build the layer once. Each tile sees only its causal prefix.
            parts = []
            offset = pos
            self.held = [] if pos else None
            if self.exact is not None:
                parts.append(tuple(mx.array(x) for x in self.exact))
                self.exact = None
            elif pos:
                # A continuation: the history comes back from the cache exactly
                # as the decode path reads it (cold pages, then the hot ring).
                history = [b if isinstance(b, mx.array) else mx.array(b) for b in
                           self.cache.blocks(self.layer, pages=list(range(self.cache.cold_count(pos))),
                                             lazy=True)]
                history = mx.concatenate(history, axis=2)
                parts.append((history[0].swapaxes(0, 1), history[1].swapaxes(0, 1)))
                mx.eval(*parts[-1])
                del history
            for x in tiles:
                parts.append(kv(x, offset))
                mx.eval(*parts[-1])
                offset += len(x)
            all_k, all_v = (mx.concatenate(seq) for seq in zip(*parts))
            mx.eval(all_k, all_v)
            if keep:
                self.exact = np.array(all_k), np.array(all_v)
            del parts
        out = []
        for x in tiles:
            query = self.index(x, pos)
            q, gate = self._query(linear("attn_q",x), pos)
            if decode:
                k, v = kv(x, pos)
                ids = (top_tokens(query, self.bank, pos) if query is not None else
                       mx.arange(pos+1)[None])
                h = self._attend_one(q, k, v, ids, pos)
            else:
                end = pos + len(x)
                keys, values = all_k[:end], all_v[:end]
                k, v = keys[pos:end], values[pos:end]
                if query is None:
                    h = mx.fast.scaled_dot_product_attention(
                        q.swapaxes(0, 1)[None], keys.swapaxes(0, 1)[None],
                        values.swapaxes(0, 1)[None], scale=1/16, mask="causal")[0].swapaxes(0, 1)
                else:
                    # Selection in chunks of 64 rows (the GEMM shape fixes the
                    # scores), attention for the whole tile: rows are independent.
                    parts = []
                    for j in range(0, len(x), 64):
                        parts.append(top_tokens(query[j:j+64], self.bank, pos+j))
                        mx.eval(parts[-1])
                    h = attend(q, keys, values, mx.concatenate(parts))
            y = linear("attn_output",(h * mx.sigmoid(gate)).reshape(-1, 4096))
            out.append(y)
            if decode and self.cache.store.mirror is not None:
                self.pending = k,v
                continue
            mx.eval(y, k, v)
            page = self.cache.page
            host_k, host_v = np.asarray(k), np.asarray(v)
            if self.held is not None:
                # Continuation: past the prefix the file interleaves layers page
                # by page, so Qwen4.forward writes every layer's rows at the end.
                self.held.append((host_k, host_v))
                pos += len(x)
                continue
            for j in range(0, len(x), page):
                self.cache.append(self.layer, host_k[j:j+page].swapaxes(0, 1),
                                  host_v[j:j+page].swapaxes(0, 1))
            pos += len(x)
        return out

"""Causal group selection and compact KV gathers for the Qwen4 text path."""
from collections import deque

import mlx.core as mx
import numpy as np

from .pieces import room
from .qsa_mirror import whole_pages
from .sight import turn


def norm(x, weight):
    if weight.ndim == 2:
        return mx.fast.rms_norm(x, None, 1e-6) * weight.astype(x.dtype)
    return mx.fast.rms_norm(x, weight.astype(x.dtype), 1e-6)


def rope(x, offset):
    # Input is token-major. Text uses one position for all M-RoPE axes; where
    # there is an image `offset` is a table of three (sight.Places).
    if isinstance(offset, np.ndarray):
        return turn(x, offset)
    return mx.fast.rope(x.swapaxes(0, 1), 64, traditional=False, base=1e7,
                        scale=1., offset=offset).swapaxes(0, 1)


# The best groups of one row, without sorting the row: at 512K tokens a row has
# 131,072 scores for 512 places, and sorting them took 23 ms every 64 tokens.
# Each thread looks at one stretch of the row. The k-th largest of the 1,024
# maxima is a floor that nearly every other score stays under; what is left is
# counted byte by byte from the top, as a radix selection does (RadiK, arXiv
# 2501.14336), until only the k-th score remains. Scores are never negative, so
# their bits are in the same order as their values.
_SELECT_SOURCE = """
    constexpr uint T = 1024;
    threadgroup uint most[T], above[T], equal[T];
    threadgroup atomic_uint bins[256];
    threadgroup uint found[2];
    const uint t = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x;
    const uint width = scores_shape[1], n = min(uint(valid[row]), width), take = TAKE;
    const uint k = min(n, take);
    device const uint* score = reinterpret_cast<device const uint*>(scores) + row*width;
    device int* place = out + row*take;
    const uint first = uint(ulong(n)*t/T), last = uint(ulong(n)*(t+1)/T);
    uint top = 0;
    for (uint i = first; i < last; i++) top = max(top, score[i]);
    most[t] = top;
    uint low = 0;
    // Round 0 selects among the maxima, round 1 among the scores from there up.
    for (int round = n >= T ? 0 : 1; round < 2; round++) {
        uint prefix = 0, need = k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < 256) atomic_store_explicit(&bins[t], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint high = shift == 24 ? 0 : prefix >> (shift+8);
            if (round == 0) {
                if (shift == 24 || most[t] >> (shift+8) == high)
                    atomic_fetch_add_explicit(&bins[(most[t] >> shift) & 255], 1, memory_order_relaxed);
            } else if (top >= low) {
                for (uint i = first; i < last; i++) {
                    const uint s = score[i];
                    if (s >= low && (shift == 24 || s >> (shift+8) == high))
                        atomic_fetch_add_explicit(&bins[(s >> shift) & 255], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                uint left = need;
                int b = 255;
                for (; b > 0; b--) {
                    const uint c = atomic_load_explicit(&bins[b], memory_order_relaxed);
                    if (c >= left) break;
                    left -= c;
                }
                found[0] = uint(b); found[1] = left;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= found[0] << shift; need = found[1];
        }
        // `need` of the scores equal to the k-th are still wanted.
        low = prefix;
        found[1] = need;
    }
    uint more = 0, same = 0;
    if (top >= low) for (uint i = first; i < last; i++) { more += score[i] > low; same += score[i] == low; }
    above[t] = more; equal[t] = same;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        // Ties go to the highest positions: hand them out from the end, then
        // turn the counts into where each thread writes.
        uint left = k ? found[1] : 0;
        for (int i = T-1; i >= 0; i--) { const uint c = min(left, equal[i]); equal[i] = c; left -= c; }
        uint at = 0;
        for (uint i = 0; i < T; i++) { const uint c = above[i]+equal[i]; above[i] = at; at += c; }
        for (uint i = k; i < take; i++) place[i] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = above[t], skip = same-equal[t];
    if (top >= low) for (uint i = first; i < last; i++) {
        const uint s = score[i];
        if (s > low) place[at++] = int(i);
        else if (s == low) { if (skip) skip--; else place[at++] = int(i); }
    }
"""
_select = None


def _top_groups(scores, take, valid):
    """The `take` best of the first valid[row] groups of each row, ascending,
    then -1 where there are fewer. Ties at the cutoff keep the highest
    indices, as omlx's QSA kernel does: argpartition leaves them unspecified
    (58 of 307,200 prefill rows tie at 32K), and the chosen set changes the
    attention output. Scores are zero or more."""
    global _select
    if not mx.metal.is_available():
        return _sorted_groups(scores, take, valid)
    if _select is None:
        _select = mx.fast.metal_kernel(name="qsa_top_groups", input_names=["scores", "valid"],
                                       output_names=["out"], source=_SELECT_SOURCE)
    return _select(inputs=[mx.contiguous(scores), mx.contiguous(mx.concatenate([valid]*8).astype(mx.int32))],
                   template=[("TAKE", take)],
                   grid=(len(scores)*1024, 1, 1), threadgroup=(1024, 1, 1),
                   output_shapes=[(len(scores), take)], output_dtypes=[mx.int32])[0]


def _sorted_groups(scores, take, valid):
    """Reference for _top_groups."""
    scores = mx.where(mx.arange(scores.shape[-1])[None] < valid[:, None], scores, -mx.inf)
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
    return mx.where(out[:, :take] < valid[:, None], out[:, :take], -1)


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


class Grown:
    """The index of a long conversation: `old` parts that nobody touches any
    more and a short `new` one. One array would be copied whole for every group
    added, and a pass holds the index before and after it: 320 MiB more at
    512K tokens, taken from the experts. Read like the array it stands for."""

    START = 16384       # groups up to which one array is kept, 4 MiB a layer
    STEP = 2048         # groups in the part that grows
    MOST = 16           # old parts, then they become one

    def __init__(self, old, new):
        self.old, self.new = tuple(old), new

    def __len__(self):
        return sum(len(x) for x in self.parts())

    def parts(self):
        return (*self.old, self.new) if len(self.new) else self.old

    @property
    def shape(self):
        return len(self), self.new.shape[1]

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.parts())

    def whole(self):
        return mx.concatenate(self.parts())

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.whole(), dtype=dtype)

    def __getitem__(self, cut):
        """Slices, sharing what they can: a rewind keeps the first groups."""
        start, end, step = cut.indices(len(self))
        if step != 1:
            raise IndexError("Solo gruppi consecutivi")
        got, at = [], 0
        for x in self.parts():
            a, b = max(start-at, 0), min(end-at, len(x))
            if a < b:
                got.append(x if b-a == len(x) else x[a:b])
            at += len(x)
        if start or end < self.START:
            return mx.concatenate(got) if got else self.new[:0]
        return Grown(got[:-1], got[-1]) if len(got[-1]) <= self.STEP else Grown(got, self.new[:0])

    def scored(self):
        """The parts as the scores want them: never fewer than STEP columns,
        or MLX could pick another kernel and round otherwise. The zeros past
        the end are never chosen."""
        got = self.parts()
        room = self.STEP-len(got[-1])
        if room > 0:
            got = *got[:-1], mx.concatenate([got[-1], mx.zeros((room, got[-1].shape[1]), got[-1].dtype)])
        return got


def grow(bank, rows):
    """The index with `rows` added. The one before stays as it was."""
    if bank is None:
        return rows
    if isinstance(bank, mx.array):
        if len(bank) < Grown.START:
            return mx.concatenate([bank, rows])
        bank = Grown([bank], rows[:0])
    old, new = bank.old, mx.concatenate([bank.new, rows]) if len(bank.new) else rows
    while len(new) > Grown.STEP:
        # Copied out: a slice would keep the longer array alive.
        old, new = (*old, mx.contiguous(new[:Grown.STEP])), mx.contiguous(new[Grown.STEP:])
    if len(old) > Grown.MOST:
        old = mx.concatenate(old),
    return Grown(old, new)


def arrays(bank):
    """The arrays an index is made of."""
    return bank.parts() if isinstance(bank, Grown) else () if bank is None else (bank,)


def copied(bank):
    """Bytes of the index that adding a group writes again."""
    return bank.new.nbytes if isinstance(bank, Grown) else 0 if bank is None else bank.nbytes


# The last step of the scores: of the four heads only what is above zero, added
# up. MLX does it in two passes that write and read the product again, 134 MB
# for 64 rows at 512K tokens: 8.8 ms there instead of 6.7, 21.4 instead of 16.6
# at a million (results/milione-1gen/punteggi.txt). Same order, same bits.
_ADD_SOURCE = """
    const uint g = thread_position_in_grid.x, row = thread_position_in_grid.y, width = raw_shape[2];
    device const float* head = raw + row*4*width + g;
    float sum = 0;
    for (int h = 0; h < 4; h++) sum += max(head[h*width], 0.0f);
    out[row*width + g] = sum;
"""
_add = None


def _above_zero(raw):
    """maximum(raw, 0).sum(axis=1) for the four heads of each row."""
    global _add
    if not mx.metal.is_available():
        return mx.maximum(raw, 0).sum(axis=1)
    if _add is None:
        _add = mx.fast.metal_kernel(name="qsa_above_zero", input_names=["raw"], output_names=["out"],
                                    source=_ADD_SOURCE)
    rows, _, width = raw.shape
    return _add(inputs=[mx.contiguous(raw)], grid=(width, rows, 1), threadgroup=(64, 1, 1),
                output_shapes=[(rows, width)], output_dtypes=[mx.float32])[0]


def top_tokens(query, bank, offset, budget=2048, apart=False):
    """Expand selected four-token groups and append only the visible partial
    tail. `apart`: the scores of each row as if it were alone."""
    n = query.shape[0]
    count = mx.arange(offset+1, offset+n+1)[:, None]
    complete = count // 4
    query, scores = query.astype(mx.float32), []
    for part in bank.scored() if isinstance(bank, Grown) else (bank,):
        keys = part.astype(mx.float32).T
        scores.append(_above_zero(each(query, keys) if apart else query @ keys))
    scores = mx.concatenate(scores, axis=1) if len(scores) > 1 else scores[0]
    groups = _top_groups(scores, min(bank.shape[0], budget // 4), mx.minimum(complete[:, 0], bank.shape[0]))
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


MESSAGE = 2048      # tokens; their choices, 8 KiB each, wait in memory for the pages


LONGEST = 1 << 19       # tokens up to which a prompt fits the budget with the usual reserve


def prompt_room(end):
    """Bytes the attention of a prompt needs up to token `end`, past what the
    budget always keeps free for it: K and V of everything before (_history)
    and the scores of 64 rows."""
    return (2048 + 320) * max(0, end - LONGEST)


class SparseLayer:
    def __init__(self, number, weight, cache, pipeline):
        self.w = weight
        self.layer = number//4
        self.cache = cache
        self.pipeline = pipeline
        self.tail = None
        self.bank = None
        self.pending = None
        self.pieces = None      # pieces.Pieces, while a prompt is read in pieces
        # K/V as a prefill had them, before the file rounds them: what
        # Qwen4.extend goes on from. None at any other time.
        self.exact = None
        self.key_observer = None
        self.query_observer = None
        self.places = lambda start, n, step=1: start    # sight.Places of the session

    def _pool(self, raw, offset):
        """Index entries of whole groups of four tokens; the first has token `offset`."""
        pooled = raw.reshape(-1, 4, 128).astype(mx.float32).mean(1).astype(raw.dtype)
        pooled = norm(pooled, self.w("indexer.k_norm"))
        first, n = offset//4*4, len(pooled)
        at = self.places(first, n, 4)
        if not isinstance(at, np.ndarray) and at == first:
            return mx.fast.rope(pooled[None], 64, traditional=False, base=1e7,
                                scale=4., offset=offset//4)[0]
        # A group stands where its first token does.
        at = at if isinstance(at, np.ndarray) else np.tile(at + 4*np.arange(n), (3, 1))
        return turn(pooled[:, None], at)[:, 0]

    def index(self, x, offset, whole=False):
        """Adds the groups of x and gives its queries. `whole`: as one array, for
        a message read a layer at a time, whose rows all look at it."""
        raw = x @ self.w("indexer.k_proj").T
        if self.tail is not None:
            raw = mx.concatenate([self.tail, raw])
        groups = len(raw)//4
        if groups:
            pooled = self._pool(raw[:groups*4], offset)
            if whole:
                self.bank = mx.concatenate([*arrays(self.bank), pooled])
            else:
                self.bank = grow(self.bank, pooled)
            if self.cache is None or self.cache.store.mirror is None:
                mx.eval(arrays(self.bank))
        elif whole and isinstance(self.bank, Grown):
            self.bank = self.bank.whole()
        self.tail = mx.contiguous(raw[groups*4:]) if len(raw)%4 else None
        if self.tail is not None and (self.cache is None or self.cache.store.mirror is None):
            mx.eval(self.tail)
        if offset+len(x) <= 2048:
            return None
        query = (x @ self.w("indexer.q_proj").T).reshape(-1, 4, 128)
        return rope(norm(query, self.w("indexer.q_norm")), self.places(offset, len(x)))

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
        k = rope(k, self.places(offset, len(x)))
        v = times(x, self.w("attn_v").T).reshape(-1, 2, 256)
        return k, v

    def _query(self, projected, pos):
        q, gate = mx.split(projected.reshape(-1, 16, 512), 2, axis=-1)
        q = norm(q, self.w("attn_q_norm"))
        if self.query_observer is not None:
            self.query_observer(q)
        return rope(q, self.places(pos, len(q))), gate

    def _attend_one(self, q, k, v, ids, pos):
        """One new token over the cached history, at the cache's current position."""
        mirror = self.cache.store.mirror
        if mirror is not None and mirror.serves(pos):
            keys, values = mirror.gather(self.layer,k,v,ids)
            h = mx.fast.scaled_dot_product_attention(
                q[:, :, None, :], keys.swapaxes(0, 1)[None],
                values.swapaxes(0, 1)[None], scale=1/16,
                mask=(ids >= 0)[:,None,None,:])[:, :, 0]
            mirror.reader[self.layer] = h
            return h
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
            copied = mirror is not None and mirror.serves(pos)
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
            self.bank = grow(self.bank, self._pool(raw[:groups*4], pos))
        after = []
        for end in range(tail+1, tail+n+1):
            rest = mx.contiguous(raw[end//4*4:end]) if end % 4 else None
            after.append((self.bank[:(pos-tail+end)//4], rest))
        self.bank, self.tail = after[-1]
        query = each(x, self.w("indexer.q_proj").T).reshape(-1, 4, 128)
        query = rope(norm(query, self.w("indexer.q_norm")), self.places(pos, n))
        ids = top_tokens(query, self.bank, pos, apart=True)
        q, gate = self._query(z, pos)
        k, v = self._kv(x, pos, each)
        return [tuple(y[r:r+1] for y in (q, gate, k, v, ids)) for r in range(n)], after

    def _attend_rows(self, rows, newest=None):
        """_attend_one for the last tokens of the cache, all in the same page,
        bit for bit: every key they read is unpacked once, and one dispatch
        serves them all (results/righe-26dec/)."""
        mirror, newest = self.cache.store.mirror, newest or rows[-1][2:4]
        ids = [np.asarray(p[4])[0] for p in rows]
        table = np.full((len(rows), max(map(len, ids))), -1, np.int32)
        for row, some in zip(table, ids):
            row[:len(some)] = some
        used = np.zeros(self.cache.positions[self.layer], bool)
        used[table[table >= 0]] = True
        if len(rows) > 1 and len(np.unique(np.flatnonzero(used) // self.cache.page)) > mirror.n:
            half = len(rows) // 2       # together they ask for more pages than it holds
            return mx.concatenate([self._attend_rows(rows[:half], newest), self._attend_rows(rows[half:], newest)])
        place = np.cumsum(used, dtype=np.int32) - 1
        keys, values = mirror.gather(
            self.layer, *newest, mx.array(np.flatnonzero(used).astype(np.int32))[None])
        h = attend(mx.concatenate([p[0] for p in rows]), keys, values,
                   mx.array(np.where(table < 0, -1, place[table])))
        mirror.reader[self.layer] = h
        return h

    def _history(self, pos, out, kv):
        """The K and V of the `pos` tokens before a prompt, for its attention,
        in `out`: the arrays `kv` as numpy sees them."""
        if self.exact is not None:
            for z, x in zip(out, self.exact):
                z[:pos] = x
            self.exact = None
        elif self.pieces is not None and self.pieces.rows[self.layer]:
            self.pieces.read(self.layer, *out)
        elif pos:
            # A continuation: the history comes back from the cache exactly
            # as the decode path reads it (cold pages, then the hot ring).
            at, some, cold = 0, [], self.cache.cold_count(pos)
            if self.cache.store.bits == "mixed":
                whole_pages(self.cache, self.layer, np.arange(cold), *kv)
                at, blocks = cold*self.cache.page, self.cache.hot_blocks(self.layer)
            else:
                blocks = self.cache.blocks(self.layer, pages=list(range(cold)), lazy=True)
            while True:
                b = next(blocks, None)
                if b is not None:
                    some.append(b if isinstance(b, mx.array) else mx.array(b))
                if some and (b is None or len(some) == 256):
                    read = mx.concatenate(some, axis=2).swapaxes(1, 2)
                    mx.eval(read)
                    read, some = np.asarray(read), []
                    for z, x in zip(out, read):
                        z[at:at+len(x)] = x
                    at += len(read[0])
                if b is None:
                    break
            if at != pos:
                raise RuntimeError("Storia KV incompleta")

    def _message(self, tiles, linear):
        """__call__ for a message after a long history: the selection comes
        first, and only the pages it asks for leave the disk, about a third.
        Each row reads the same keys in the same order, so the same bits."""
        pos, page = self.cache.positions[self.layer], self.cache.page
        cold, end, chosen = self.cache.cold_count(pos), pos, []
        for x in tiles:
            query, parts = self.index(x, end, whole=True), []
            bank = self.bank.astype(mx.float32)
            for j in range(0, len(x), 64):      # see __call__
                parts.append(top_tokens(query[j:j+64], bank, end+j))
                mx.eval(parts[-1])
            chosen.append(np.concatenate([np.asarray(p) for p in parts]))
            end += len(x)
        del bank
        asked = np.zeros(cold, bool)
        for ids in chosen:
            asked[ids[(ids >= 0) & (ids < cold*page)] // page] = True
        pages, place = np.flatnonzero(asked), np.cumsum(asked, dtype=np.int32) - 1
        gone = (cold - len(pages))*page
        kv, host = room(end-gone)
        whole_pages(self.cache, self.layer, pages, *kv)
        at = len(pages)*page
        for block in self.cache.hot_blocks(self.layer):
            n = block.shape[2]
            for z, y in zip(host, block):
                z[at:at+n] = y.swapaxes(0, 1)
            at += n
        if at != pos-gone:
            raise RuntimeError("Storia KV incompleta")
        out = []
        for x, ids in zip(tiles, chosen):
            q, gate = self._query(linear("attn_q", x), pos)
            k, v = self._kv(x, pos)
            mx.async_eval(q, gate, k, v)
            local = np.where(ids < cold*page, place[np.clip(ids//page, 0, cold-1)]*page + ids % page, ids-gone)
            rows = [np.asarray(k), np.asarray(v)]
            for z, y in zip(host, rows):
                z[at:at+len(x)] = y
            at += len(x)
            h = attend(q, kv[0][:at], kv[1][:at], mx.array(np.where(ids < 0, -1, local).astype(np.int32)))
            out.append(linear("attn_output", (h * mx.sigmoid(gate)).reshape(-1, 4096)))
            mx.eval(out[-1])
            for j in range(0, len(x), page):
                self.cache.append(self.layer, *(y[j:j+page].swapaxes(0, 1) for y in rows))
            pos += len(x)
        return out

    def __call__(self, tiles, decode, project=None, keep=False):
        def linear(key,x):
            return project(key,x) if project else x @ self.w(key).T

        pos = self.cache.positions[self.layer]
        kv = self._kv

        if (not decode and pos > 2048 and self.cache.cold_count(pos) and sum(map(len, tiles)) <= MESSAGE
                and self.exact is None and self.pieces is None and not keep and self.cache.store.bits == "mixed"):
            return self._message(tiles, linear)
        if not decode:
            # Build the layer once. Each tile sees only its causal prefix.
            offset, end = pos, pos + sum(map(len, tiles))
            (all_k, all_v), host = room(end)
            self._history(pos, host, (all_k, all_v))
            for x in tiles:
                rows = kv(x, offset)
                mx.eval(rows)
                for z, y in zip(host, rows):
                    z[offset:offset+len(x)] = np.asarray(y)
                offset += len(x)
            if self.pieces is not None and not self.pieces.last:
                self.pieces.write(self.layer, *host)
            if keep:
                self.exact = np.array(all_k), np.array(all_v)
            del host
        out = []
        for x in tiles:
            query = self.index(x, pos, whole=not decode)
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
                    parts, running, bank = [], deque(), self.bank.astype(mx.float32)
                    for j in range(0, len(x), 64):
                        parts.append(top_tokens(query[j:j+64], bank, pos+j))
                        mx.async_eval(parts[-1])
                        running.append(parts[-1])
                        # Their scores take 150 MiB each at 512K tokens, and twice that at a million.
                        if len(running) > 1 or end > LONGEST:
                            mx.eval(running.popleft())
                    h = attend(q, keys, values, mx.concatenate(parts))
            y = linear("attn_output",(h * mx.sigmoid(gate)).reshape(-1, 4096))
            out.append(y)
            if decode and self.cache.store.mirror is not None:
                self.pending = k,v
                continue
            mx.eval(y, k, v)
            page = self.cache.page
            host_k, host_v = np.asarray(k), np.asarray(v)
            for j in range(0, len(x), page):
                self.cache.append(self.layer, host_k[j:j+page].swapaxes(0, 1),
                                  host_v[j:j+page].swapaxes(0, 1))
            pos += len(x)
        return out

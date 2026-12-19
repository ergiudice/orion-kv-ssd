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
    unspecified (2 of 307,200 prefill rows tie at 32K), and the chosen set
    changes the attention output."""
    kth = -mx.partition(-scores, take-1, axis=-1)[:, take-1:take]
    above = scores > kth
    equal = scores == kth
    need = take - above.sum(axis=-1, keepdims=True)
    # Equal entries counted from the right: keep the `need` most recent.
    rank = mx.cumsum(equal[:, ::-1].astype(mx.int32), axis=-1)[:, ::-1]
    chosen = above | (equal & (rank <= need))
    order = mx.argpartition(-chosen.astype(mx.int32), take-1, axis=-1)[:, :take]
    return mx.sort(order.astype(mx.int32), axis=-1)


def top_tokens(query, bank, offset, budget=2048):
    """Expand selected four-token groups and append only the visible partial tail."""
    n = query.shape[0]
    count = mx.arange(offset+1, offset+n+1)[:, None]
    complete = count // 4
    scores = mx.maximum(query.astype(mx.float32) @ bank.astype(mx.float32).T, 0).sum(axis=1)
    scores = mx.where(mx.arange(bank.shape[0])[None] < complete, scores, -mx.inf)
    take = min(bank.shape[0], budget // 4)
    groups = _top_groups(scores, take)
    groups = mx.where(groups < complete, groups, -1)
    ids = (groups[..., None]*4 + mx.arange(4)).reshape(n, -1)
    tail = complete*4 + mx.arange(3)
    return mx.concatenate([ids, mx.where(tail < count, tail, -1)], axis=1)


def attend(q, k, v, indices):
    """One different set of keys per query. Never expand a full square mask."""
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


class SparseLayer:
    def __init__(self, number, weight, cache, pipeline):
        self.w = weight
        self.layer = number//4
        self.cache = cache
        self.pipeline = pipeline
        self.tail = None
        self.bank = None
        self.pending = None

    def index(self, x, offset):
        raw = x @ self.w("indexer.k_proj").T
        if self.tail is not None:
            raw = mx.concatenate([self.tail, raw])
        groups = len(raw)//4
        if groups:
            pooled = raw[:groups*4].reshape(-1, 4, 128).astype(mx.float32).mean(1).astype(x.dtype)
            pooled = norm(pooled, self.w("indexer.k_norm"))
            start = offset - offset%4
            pooled = mx.fast.rope(pooled[None], 64, traditional=False, base=1e7,
                                  scale=4., offset=start//4)[0]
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

    def __call__(self, tiles, decode, project=None):
        def linear(key,x):
            return project(key,x) if project else x @ self.w(key).T

        pos = self.cache.positions[self.layer]
        def kv(x, offset):
            k = (x @ self.w("attn_k").T).reshape(-1, 2, 256)
            k = rope(norm(k, self.w("attn_k_norm")), offset)
            v = (x @ self.w("attn_v").T).reshape(-1, 2, 256)
            return k, v

        if not decode:
            # Build the layer once. Each tile sees only its causal prefix.
            parts = []
            offset = 0
            for x in tiles:
                parts.append(kv(x, offset))
                mx.eval(*parts[-1])
                offset += len(x)
            all_k, all_v = (mx.concatenate(seq) for seq in zip(*parts))
            mx.eval(all_k, all_v)
            del parts
        out = []
        for x in tiles:
            query = self.index(x, pos)
            q, gate = mx.split(linear("attn_q",x).reshape(-1, 16, 512), 2, axis=-1)
            q = rope(norm(q, self.w("attn_q_norm")), pos)
            if decode:
                k, v = kv(x, pos)
                ids = (top_tokens(query, self.bank, pos) if query is not None else
                       mx.arange(pos+1)[None])
                mirror = self.cache.store.mirror
                if mirror is not None and self.cache.cold_count(pos):
                    keys, values = mirror.gather(self.layer,k,v,ids)
                    h = mx.fast.scaled_dot_product_attention(
                        q[:, :, None, :], keys.swapaxes(0, 1)[None],
                        values.swapaxes(0, 1)[None], scale=1/16,
                        mask=(ids >= 0)[:,None,None,:])[:, :, 0]
                else:
                    keys, values, ids = compact(self.cache, self.pipeline, self.layer, k, v, ids)
                    h = attend(q, keys, values, ids)
            else:
                end = pos + len(x)
                keys, values = all_k[:end], all_v[:end]
                k, v = keys[pos:end], values[pos:end]
                if query is None:
                    h = mx.fast.scaled_dot_product_attention(
                        q.swapaxes(0, 1)[None], keys.swapaxes(0, 1)[None],
                        values.swapaxes(0, 1)[None], scale=1/16, mask="causal")[0].swapaxes(0, 1)
                else:
                    parts = []
                    for j in range(0, len(x), 64):
                        ids = top_tokens(query[j:j+64], self.bank, pos+j)
                        parts.append(attend(q[j:j+64], keys, values, ids))
                        mx.eval(parts[-1])
                    h = mx.concatenate(parts)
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

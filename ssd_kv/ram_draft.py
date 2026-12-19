"""Query-conditioned, disposable RAM summaries for speculative proposals only."""
from math import ceil

import mlx.core as mx


def _compress(q, pages, groups, scale):
    """Two representatives per group and query head, sharing GQA source data.

    At q the peak and the residual reproduce both softmax numerator and
    denominator (up to storage rounding). The residual key also matches
    the log-partition gradient. A different query is an approximation.
    """
    heads, _, dim = q.shape
    kv = pages[0].shape[1]
    # [KV head, group, tokens, dim]. Never expand the cold KV to query heads.
    data = mx.concatenate(pages, axis=2)
    keys, values = (part.reshape(kv, groups, -1, dim).astype(mx.float32)
                    for part in (data[0], data[1]))
    rows = q.astype(mx.float32).reshape(kv, 1, heads // kv, dim) * scale
    scores = rows @ keys.swapaxes(-1, -2)
    peak = mx.argmax(scores, axis=-1, keepdims=True)
    mask = mx.arange(scores.shape[-1]) == peak
    rest = mx.where(mask, -mx.inf, scores)
    weights = mx.concatenate([mask.astype(mx.float32), mx.softmax(rest, axis=-1)], axis=2)
    mass = mx.concatenate([mx.max(scores, axis=-1), mx.logsumexp(rest, axis=-1)], axis=2)

    def layout(x):
        # [kv, groups, 2 * heads_per_kv, dim] -> [heads, 2 * groups, dim]
        return x.reshape(kv, groups, 2, heads // kv, -1).transpose(0, 3, 1, 2, 4).reshape(
            heads, 2 * groups, -1)

    k = layout(weights @ keys).astype(mx.float16)
    v = layout(weights @ values).astype(mx.float16)
    # Calibrate with the rounded stored key, not the pre-rounding centroid.
    bias = layout(mass[..., None])[..., 0] - mx.sum(k * q.astype(mx.float32), axis=-1) * scale
    mx.eval(k, v, bias)
    return k, v, bias


def _merge(q, left, right, scale):
    """Fold two tiles at the same pivot without retaining their source KV."""
    k, v, bias = (mx.concatenate([a, b], axis=1) for a, b in zip(left, right))
    query = q.astype(mx.float32) * scale
    scores = mx.sum(k * query, axis=-1) + bias
    # Only individual peaks may win. Each aggregate represents many tokens.
    winner = mx.where(scores[:, 0] >= scores[:, 2], 0, 2)
    mask = mx.arange(4)[None, :] == winner[:, None]
    rest = mx.where(mask, -mx.inf, scores)
    weights = mx.stack([mask.astype(mx.float32), mx.softmax(rest, axis=-1)], axis=1)
    masses = mx.stack([mx.sum(mask * scores, axis=-1), mx.logsumexp(rest, axis=-1)], axis=1)
    k = (weights @ k.astype(mx.float32)).astype(mx.float16)
    v = (weights @ v.astype(mx.float32)).astype(mx.float16)
    bias = masses - mx.sum(k * query, axis=-1)
    mx.eval(k, v, bias)
    return k, v, bias


class DraftMemory:
    """One bounded summary of immutable cold pages per full-attention layer."""

    def __init__(self, cache, heads):
        self.cache = cache
        _, kv, page, dim = cache.store.shape
        self.layers = len(cache.positions)
        group_bytes = self.layers * heads * 2 * (4 * dim + 4)
        self.max_groups = cache.draft_budget // group_bytes if page >= 2 else 0
        # Scale the tile down too on small machines. Keep one page as the
        # minimum processing unit. MLX kernel temporaries are not retained KV.
        page_bytes = 4 * kv * page * dim
        self.tile_pages = max(1, min(2048 // page, cache.draft_budget // (8 * page_bytes)))
        self.clear()

    def clear(self):
        self.cold = None
        self.entries = {}

    def ready(self, cold):
        return self.cold == cold and len(self.entries) == self.layers

    @property
    def nbytes(self):
        return sum(x.nbytes for entry in self.entries.values() for x in entry)

    def capture(self, layer, q, scale, pages, *, fused=False):
        """Tap the verifier's existing iterator. Never request another read."""
        cold = self.cache.cold_count(self.cache.positions[layer])
        if layer == 0:
            self.clear()
            self.cold = cold
        if not cold or self.cold != cold or layer != len(self.entries):
            raise RuntimeError("Prefisso della bozza disallineato")
        stride = ceil(cold / self.max_groups)
        chunks = []
        # Only the first input in a verification pass is known to be real.
        pivot = q[:, :1]
        consumed = 0
        while consumed < cold:
            # Pack whole groups in a tile when possible. A group can also
            # span arbitrarily many tiles, keeping only a running summary.
            packed = max(1, self.tile_pages // stride)
            length = min(packed * stride, cold - consumed)
            if length > stride:
                length -= length % stride
            summary = None
            for offset in range(0, length, self.tile_pages):
                tile = []
                for _ in range(min(self.tile_pages, length - offset)):
                    page = next(pages)
                    tile.append(page if isinstance(page, mx.array) else mx.array(page))
                    yield tile[-1] if fused else page
                part = _compress(pivot, tile, max(1, length // stride), scale)
                summary = part if summary is None else _merge(pivot, summary, part, scale)
                del tile
            chunks.append(summary)
            consumed += length
        entry = tuple(mx.concatenate(list(parts), axis=1) for parts in zip(*chunks))
        mx.eval(*entry)
        self.entries[layer] = entry
        yield from pages  # hot ring passes through unchanged

    def attend(self, layer, q, k, v, scale):
        """Draft a single token, renormalizing hot and compressed cold jointly."""
        cache = self.cache
        if not self.ready(cache.cold_count(cache.positions[layer])):
            raise RuntimeError("Bozza RAM non aggiornata")
        ck, cv, bias = self.entries[layer]
        # An empty cold selection yields just the ring, without prefetch or I/O.
        hot = [mx.array(page) for page in cache.blocks(layer, pages=())]
        hk = mx.concatenate([p[0] for p in hot] + [k], axis=1)
        hv = mx.concatenate([p[1] for p in hot] + [v], axis=1)
        heads, _, dim = q.shape
        kv = k.shape[0]
        query = q.astype(mx.float32) * scale
        cold_scores = (query @ ck.astype(mx.float32).swapaxes(-1, -2)) + bias[:, None, :]
        hot_scores = query.reshape(kv, -1, dim) @ hk.astype(mx.float32).swapaxes(-1, -2)
        scores = mx.concatenate([cold_scores, hot_scores.reshape(heads, 1, -1)], axis=-1)
        wc, wh = mx.split(mx.softmax(scores, axis=-1), [ck.shape[1]], axis=-1)
        warm = wh.reshape(kv, -1, hk.shape[1]) @ hv.astype(mx.float32)
        out = (wc @ cv.astype(mx.float32) + warm.reshape(q.shape)).astype(q.dtype)
        mx.eval(out)
        return out

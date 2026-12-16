"""Causal GQA, batch one. All tensors have shape [heads, tokens, dim]."""
import mlx.core as mx


def exact(q, k, v, history, scale):
    heads, length, dim = q.shape
    groups = k.shape[0]
    if (not length or not groups or heads % groups or
            k.shape != (groups, length, dim) or v.shape != k.shape):
        raise ValueError("GQA o chunk non valido")
    # Fold query heads per KV head into rows, without replicating K/V.
    query = q.astype(mx.float32).reshape(groups, -1, dim) * scale
    state = None

    def accumulate(keys, values, previous, causal=False):
        scores = query @ keys.astype(mx.float32).swapaxes(-1, -2)
        if causal and length > 1:
            t = mx.arange(length)
            mask = t[:, None] >= t[None, :]
            scores = mx.where(mask, scores.reshape(heads, length, length), -mx.inf)
            scores = scores.reshape(groups, -1, length)
        # Every historical token precedes every query. The final block
        # contains each query's own key, so no row is fully masked.
        top = mx.max(scores, axis=-1, keepdims=True)
        if previous is not None:
            old_top, denom, acc = previous
            top = mx.maximum(top, old_top)
            correction = mx.exp(old_top - top)
        weights = mx.exp(scores - top)
        total = mx.sum(weights, axis=-1, keepdims=True)
        weighted = weights @ values.astype(mx.float32)
        if previous is not None:
            total = total + correction * denom
            weighted = weighted + correction * acc
        mx.eval(top, total, weighted)  # Bound lazy graphs before requesting another page.
        return top, total, weighted

    for page in history:
        state = accumulate(mx.array(page[0]), mx.array(page[1]), state)
        del page
    _, denom, acc = accumulate(k, v, state, causal=True)
    out = (acc / denom).reshape(q.shape).astype(q.dtype)
    mx.eval(out)
    return out

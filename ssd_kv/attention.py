"""Causal GQA, batch one. All tensors have shape [heads, tokens, dim]."""
import mlx.core as mx
import numpy as np


def exact(q, k, v, history, scale, queued=2):
    heads, length, dim = q.shape
    groups = k.shape[0]
    if (not length or not groups or heads % groups or
            k.shape != (groups, length, dim) or v.shape != k.shape):
        raise ValueError("GQA o chunk non valido")
    if length == 1:
        return _decode(q, k, v, history, scale)
    # Fold query heads per KV head into rows, without replicating K/V.
    query = q.astype(mx.float32).reshape(groups, -1, dim) * scale
    state = None
    # Up to `queued` page updates wait on the GPU while the next is built.
    # Waiting on every page cost ~380 us/page, two queued ~90 us, same bits (M4).
    inflight = []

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
        return top, total, weighted

    for page in history:
        state = accumulate(mx.array(page[0]), mx.array(page[1]), state)
        del page
        # Bound lazy graphs: at most queued+1 imported pages are ever alive.
        mx.async_eval(*state)
        inflight.append(state)
        if len(inflight) > queued:
            mx.eval(*inflight.pop(0))
    _, denom, acc = accumulate(k, v, state, causal=True)
    out = (acc / denom).reshape(q.shape).astype(q.dtype)
    mx.eval(out)
    return out


def _decode(q, k, v, history, scale):
    """One query token on the CPU, page by page, still in float32.

    A decode page is a few small matrix products. Launching and waiting for
    the GPU on each page cost ~270 us against ~40 us in NumPy (M4, SmolLM2),
    and NumPy releases the GIL, so the reader thread keeps loading pages.
    """
    heads, _, dim = q.shape
    groups = k.shape[0]
    query = np.asarray(q.astype(mx.float32)).reshape(groups, -1, dim) * np.float32(scale)
    top = denom = acc = None
    pages = iter(history)
    while True:
        page = next(pages, None)
        keys, values = (page[0], page[1]) if page is not None else (np.asarray(k), np.asarray(v))
        scores = query @ np.asarray(keys, np.float32).swapaxes(-1, -2)
        block_top = scores.max(-1, keepdims=True)
        if top is not None:
            block_top = np.maximum(block_top, top)
            correction = np.exp(top - block_top)
        weights = np.exp(scores - block_top)
        total = weights.sum(-1, keepdims=True)
        weighted = weights @ np.asarray(values, np.float32)
        if top is not None:
            total += correction * denom
            weighted += correction * acc
        top, denom, acc = block_top, total, weighted
        if page is None:
            break
        del page, keys, values
    return mx.array((acc / denom).reshape(q.shape)).astype(q.dtype)

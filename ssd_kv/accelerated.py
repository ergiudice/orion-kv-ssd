"""Bounded layer-first prompt evaluation and fused attention on selected pages."""
import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from .model import logits


def layer_prefill(session, ids, *, readout=True):
    """Sweep a fresh prompt through one transformer layer at a time.

    Hold only that layer's K/V. Replace hidden chunks in place, so the MLP
    and recurrent kernels never see an entire long context at once.
    """
    model, cache = session.model, session.cache
    length = len(ids)
    cache.store.prefix_pages = cache.cold_count(length)
    if session.scratch:
        from .budget import prefill_tile
        session.tile = prefill_tile(session.scratch, model.args.hidden_size)
    chunk = session.tile
    chunks = [model.model.embed_tokens(mx.array([ids[i:i+chunk]]))
              for i in range(0, length, chunk)]
    index = 0
    for number, layer in enumerate(model.layers):
        recurrent = number in session.recurrent
        if recurrent:
            state = session.recurrent[number]
        else:
            state = KVCache()
            # Allocate once, without repeated growth or rounding up the tail.
            state.step = length
        for j, hidden in enumerate(chunks):
            mask = None if recurrent or hidden.shape[1] == 1 else "causal"
            chunks[j] = layer(hidden, mask=mask, cache=state)
            mx.eval(chunks[j])
        if not recurrent:
            _spill(cache, index, state)
            index += 1
        del state
    if not readout:
        if not mx.all(mx.isfinite(chunks[-1])).item():
            raise FloatingPointError("Stato non finito")
        return None
    y = logits(model, model.model.norm(chunks[-1][:, -1:]))
    if not mx.all(mx.isfinite(y)).item():
        raise FloatingPointError("Logits non finiti")
    return y


def _spill(cache, index, state):
    keys, values = (np.asarray(x[0]) for x in state.keys_and_values())
    for i in range(0, state.offset, cache.page):
        cache.append(index, keys[:, i:i+cache.page], values[:, i:i+cache.page])


def fused(q, k, v, history, scale):
    keys, values = [], []
    for page in history:
        if isinstance(page, np.ndarray):
            page = mx.array(page)
        keys.append(page[0])
        values.append(page[1])
    if keys:
        k = mx.concatenate([*keys, k], axis=1)
        v = mx.concatenate([*values, v], axis=1)
    out = mx.fast.scaled_dot_product_attention(
        q[None], k[None], v[None], scale=scale,
        mask="causal" if q.shape[1] > 1 else None)
    # Complete imports and consume the hot ring before its next mutation.
    mx.eval(out)
    return out[0]

"""Bounded layer-first prompt evaluation and fused attention on selected pages."""
import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from .model import logits


def layer_prefill(session, ids, *, readout=True, spill=False):
    """Sweep a fresh prompt through one transformer layer at a time.

    Hold only that layer's K/V. Replace hidden chunks in place, so the MLP
    and recurrent kernels never see an entire long context at once.
    """
    model, cache = session.model, session.cache
    length = len(ids)
    cache.store.prefix_pages = cache.cold_count(length)
    if session.scratch:
        from .budget import prefill_tile
        session.tile = min(session.tile, prefill_tile(session.scratch, model.args.hidden_size))
    if not spill:
        return _sweep(session, ids, readout, None)
    from .hidden import HiddenTiles
    scratch = HiddenTiles(session.directory, session.tile, model.args.hidden_size)
    try:
        return _sweep(session, ids, readout, scratch)
    finally:
        scratch.file.close()
        session.hidden_reads, session.hidden_writes = scratch.read, scratch.written


def _sweep(session, ids, readout, scratch):
    model, cache = session.model, session.cache
    length, chunk = len(ids), session.tile
    chunks = [None] * ((length+chunk-1)//chunk)
    index = 0
    for number, layer in enumerate(model.layers):
        recurrent = number in session.recurrent
        if recurrent:
            state = session.recurrent[number]
        else:
            state = KVCache()
            # Allocate once, without repeated growth or rounding up the tail.
            state.step = length
        for j in range(len(chunks)):
            if number == 0:
                hidden = model.model.embed_tokens(mx.array([ids[j*chunk:(j+1)*chunk]]))
            else:
                hidden = scratch.get(j) if scratch else chunks[j]
            mask = None if recurrent or hidden.shape[1] == 1 else "causal"
            result = layer(hidden, mask=mask, cache=state)
            mx.eval(result)
            del hidden
            if number == len(model.layers)-1:
                if j == len(chunks)-1:
                    chunks[j] = result
            elif scratch:
                scratch.put(j, result)
            else:
                chunks[j] = result
            del result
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


def fused(q, k, v, history, scale, *, wait=True, extra=()):
    """wait=False starts the GPU work and returns: the caller overlaps the next
    layer's reads and must not mutate the hot ring before evaluating `extra`.
    Imported pages are copies (mx.array), so only the evaluation order changes."""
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
    if wait:
        mx.eval(out, *extra)
    else:
        mx.async_eval(out, *extra)
    return out[0]

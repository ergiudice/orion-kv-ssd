"""Experimental, batch-one Qwen4-35B-A3B text inference from local GGUF."""
from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
import numpy as np

from . import fuse
from .budget import prefill_tile
from .cache import PagedKV
from .gguf_weights import Weights
from .experts import ExpertCache
from .flow import AHEAD, Lost, ROWS
from .pieces import Pieces
from .pipeline import DecodePipeline
from .qsa import MESSAGE, SparseLayer, copied, each, norm, prompt_room
from .sight import IMAGE, PAD, Places

MiB = 1 << 20


def ngrams(tokens, meta):
    """Hash bigrams and trigrams independently, stopping at document boundaries."""
    eos = meta['ple.eos_token_id']
    ids = np.asarray(tokens, np.int64)
    ids = np.where(ids >= IMAGE, PAD, ids)
    prev = np.r_[eos, ids[:-1]]
    older = np.where(prev == eos, eos, np.r_[eos, prev[:-1]])
    a, b, c = meta['ple.layer_multipliers']
    pairs = (ids*a) ^ (prev*b)
    hashes = np.repeat(np.stack([pairs, pairs ^ (older*c)], axis=1), 8, axis=1)
    return hashes % meta['ple.head_vocab_sizes'] + meta['ple.head_offsets']


# mx.compile fuses only the element-wise chains; every op keeps its dtype, and
# matmuls run as before. Outputs are bit-identical to the uncompiled code
# (results/experts-19dec/compile_check.py, compile_mix.py, e2e check).
def _mix(x, scale, down, up, last, times=mx.matmul):
    normalized = norm(x, scale).reshape(-1, 8192)
    proj = times(normalized, down.T)
    gate = mx.sigmoid(times(nn.silu(proj[:, :256] * .25), up.T))
    merged = (gate * normalized).reshape(-1, 4, 2048).mean(1)
    if last:
        return merged
    return merged, 2 * mx.sigmoid(proj[:, 256:] * .25)[..., None]


_mix_compiled = {last: mx.compile(partial(_mix, last=last)) for last in (False, True)}
_mix_rows = {last: mx.compile(partial(_mix, last=last, times=each)) for last in (False, True)}


# x + y[:, None, :] * scale for the four streams, in one pass over them.
_join = mx.compile(lambda x, y, scale: x + y[:, None, :] * scale)


def mix_rows(x, w, branch):
    """mix for each token of x, (n, 4, 2048), with the bits of mix(x[n:n+1])."""
    if len(x) == 1:
        return mix(x, w, branch)
    last = branch == 'output_hc'
    return _mix_rows[last](x, w(branch+"_norm").reshape(4, 2048),
                           w(branch+("_down" if last else "_down_inject")), w(branch+"_up"))


def mix(x, w, branch):
    last = branch == 'output_hc'
    return _mix_compiled[last](x, w(branch+"_norm").reshape(4, 2048),
                               w(branch+("_down" if last else "_down_inject")), w(branch+"_up"))


def _conv(joined, kernel, n, dilation):
    return nn.silu(sum(joined[j*dilation:j*dilation+n] * kernel[:, j].astype(joined.dtype)
                       for j in range(4)))


_conv_compiled = {}


def conv(x, kernel, history=None, dilation=1):
    keep = 3*dilation
    if history is None:
        history = mx.zeros((keep, x.shape[-1]), dtype=x.dtype)
    joined = mx.concatenate([history, x])
    key = (len(x), dilation)
    if key not in _conv_compiled:
        _conv_compiled[key] = mx.compile(partial(_conv, n=len(x), dilation=dilation))
    return _conv_compiled[key](joined, kernel), mx.contiguous(joined[-keep:])


def delta(x, w, prev, *, project=None):
    z = project('attn_qkv_gate', x) if project else x @ w('attn_qkv_gate').T
    y, state = delta_state(x, z, w, prev)
    out = project('ssm_out', y) if project else y @ w('ssm_out').T
    if not project:
        mx.eval(out, state)
    return out, state


def delta_state(x, z, w, prev, times=None):
    """`times` multiplies x by a matrix: `each` for consecutive decode steps in
    one call, with their bits. The recurrence runs token by token either way."""
    y, tail, state = _delta_compiled[times is None](
        x, z, *prev, *map(w, ('ssm_conv1d', 'ssm_beta_alpha', 'ssm_a', 'ssm_dt.bias', 'ssm_norm'))) \
        if prev[1] is not None and len(x) <= 32 else \
        _delta(x, z, *prev, *map(w, ('ssm_conv1d', 'ssm_beta_alpha', 'ssm_a', 'ssm_dt.bias', 'ssm_norm')),
               times=times or mx.matmul)
    return y, (tail, state)


def _delta(x, z, before, state, kernel, beta_alpha, decay, bias, scale, times):
    qkv, gate = mx.split(z, [8192], axis=-1)
    history = mx.zeros((3, 8192), dtype=qkv.dtype) if before is None else before
    joined = mx.concatenate([history, qkv])
    qkv, tail = _conv(joined, kernel, len(x), 1), mx.contiguous(joined[-3:])
    q, k, v = mx.split(qkv, [2048, 4096], axis=-1)
    q, k = normalize_qk(q.reshape(1, -1, 16, 128), k.reshape(1, -1, 16, 128),
                        inv_scale=128**-.5, eps=1e-6)
    # GGUF tiles the 16 key heads twice instead of interleaving value heads.
    q, k = (mx.tile(y, (1, 1, 2, 1)) for y in (q, k))
    b, a = mx.split(times(x, beta_alpha.T)[None], 2, axis=-1)
    y, state = gated_delta_update(q, k, v.reshape(1, -1, 32, 128), a, b, mx.log(-decay), bias, state)
    y = norm(y, scale).reshape(-1, 4096)
    return y * mx.sigmoid(gate), tail, state


_delta_compiled = {alone: mx.compile(partial(_delta, times=mx.matmul if alone else each)) for alone in (False, True)}


def _choose(x, router, down, gate, up, one):
    """route() and shared_rows() of the rows of x."""
    logits = each(x.astype(mx.float32), router.T)
    ids = mx.argpartition(-logits, 7, axis=1)[:, :8]
    prob = mx.softmax(mx.take_along_axis(logits, ids, axis=1), axis=1)
    shared = nn.silu(each(x, gate.T)) * each(x, up.T)
    weight = mx.concatenate([x[n:n+1] @ one.astype(x.dtype) for n in range(len(x))])
    return ids, prob, each(shared, down.T), mx.sigmoid(weight)


_choose_compiled = mx.compile(_choose)
_end = mx.compile(lambda whole, inject, routed, shared, weight:
                  whole + inject*(routed + shared*weight[:, None]).astype(shared.dtype)[:, None, :])


def route(x, w, wait=True):
    logits = (x.astype(mx.float32) @ w('ffn_gate_inp').T if wait else
              each(x.astype(mx.float32), w('ffn_gate_inp').T))
    ids = mx.argpartition(-logits, 7, axis=1)[:, :8]
    prob = mx.softmax(mx.take_along_axis(logits, ids, axis=1), axis=1)
    if wait:
        mx.eval(ids, prob)
    return ids, prob


# Tokens that share one pass over a layer's experts: their outputs, 32 KiB a
# token, wait in memory for the last expert. Fewer when the budget is tight.
EXPERT_BATCH, EXPERT_OUTPUT = 32768, 8*2048*2
# A longer prompt is read in pieces of this many tokens (pieces.py): its
# activations take about 24 KiB a token until its last layer. As many tokens as
# may share a pass over the experts, which each piece reads again.
PIECE = EXPERT_BATCH
ACTIVATIONS = 24 << 10       # bytes a token of a prompt keeps from a layer to the next
# A continuation shorter than this decodes token by token: the prefill path
# expands nearly every expert of every layer, about 40 s at any length
# (results/qwen4-chunk-21dec/sizes.log), against about 0.2 s per decode step.
CHUNK_MIN = 192
COPY_MAX = 51200
# After a very long history a step is slow enough for large copies to pay again:
# 14.1 -> 17.6 tokens a second at 524,288, by 80 so that the text never stops
# for 5 s (96: 5.1 s). At 131,072 only +10% (results/medi-31dec/copie3.txt).
COPY_AGAIN, COPY_LATE = 393216, 80


def short(history):
    """Messages below this many tokens are read like an answer, row by row.
    After a very long history every row asks for pages of its own, and reading
    the message as a prompt pays earlier: 5.1 -> 4.2 s for 130 tokens after
    524,288, nothing yet after 131,072 (results/medi-31dec/soglia.txt)."""
    return CHUNK_MIN if history < 131072 else 160 if history < 393216 else 128


# From here a prompt uses enough of a layer's 256 experts for reading them all
# ahead to pay, when no prompt before tells which ones; below, that would read
# about twice what is needed (results/brevi-25dec/anticipo.py).
WARM_MIN = 512


# From here verify() and read() go through the layers in two groups of tokens:
# with fewer the second one costs what it saves (results/scrivi-26dec/pari.py).
SPLIT_MIN = 4


def routed_experts(xs, choices, probs, weights, number, retain=None, held=()):
    """Yields the weighted sum of the routed experts for each tile, (n, 2048).

    Each expert's weights are read once for the whole batch instead of once
    per tile. gather_mm gives every row the same bits whatever the batch, of
    tokens or of experts (results/experts-19dec/batch_check.py,
    results/file-26dec/flusso.py), unlike the dense shared-expert and router
    GEMMs, which stay per tile."""
    from .gguf_metal import weigh
    x = xs[0] if len(xs) == 1 else mx.concatenate(xs)
    flat = np.concatenate(choices).ravel()
    order = np.argsort(flat, kind='stable')
    ids, local = np.unique(flat[order], return_inverse=True)
    first, size = np.searchsorted(local, np.arange(len(ids)+1)), weights.GROUP

    def work(a, b, times):
        span = slice(first[a], first[b])
        rows, mine = x[mx.array(order[span]//8)], local[span]-a
        return times(2, nn.silu(times(0, rows, mine)) * times(1, rows, mine), mine)

    routed = weights.through_experts(number, ids, work, retain, held)
    place = np.empty((len(order), 2), np.int32)     # group and row of each choice of each token
    place[order, 0] = local // size
    place[order, 1] = np.arange(len(order)) - first[local//size*size]
    place, at = place.reshape(-1, 8, 2), 0
    for prob in probs:
        yield weigh(routed, place[at:at+len(prob)], prob)
        at += len(prob)


def finish_ffn(x, w, routed):
    return add_shared(x, routed, *shared_expert(x, w))


def shared_rows(x, w):
    """shared_expert for each row of x, with the bits of shared_expert(x[n:n+1])."""
    shared = nn.silu(each(x, w('ffn_gate_shexp').T)) * each(x, w('ffn_up_shexp').T)
    weight = mx.concatenate([x[n:n+1] @ w('ffn_gate_inp_shexp').astype(x.dtype) for n in range(len(x))])
    return each(shared, w('ffn_down_shexp').T), mx.sigmoid(weight)


def shared_expert(x, w):
    shared = nn.silu(x @ w('ffn_gate_shexp').T) * (x @ w('ffn_up_shexp').T)
    shared = shared @ w('ffn_down_shexp').T
    return shared, mx.sigmoid(x @ w('ffn_gate_inp_shexp').astype(x.dtype))


def add_shared(x, routed, shared, weight):
    return (routed + shared * weight[:, None]).astype(x.dtype)


class Qwen4:
    def __init__(self, path, context, *, page=32, bits="mixed", scratch=512,
                 reuse=32, ram=8, disk="auto", progress=None, memory_gib=0, predictive=True,
                 packed_reuse=False, global_experts=False, variant=None):
        if global_experts and not memory_gib:
            raise ValueError("La cache globale richiede un budget di memoria per Qwen4")
        self.weights = Weights(path, variant)
        self.cache = None
        self.progress = progress
        self.bank = None
        # Weights and the expert cache, shared with sibling conversations, and
        # how often the last prompt used each expert of a layer.
        self.shared = dict(users=1, owner=None, routes={}, loaded=False, sight=None)
        self.prediction = None
        self.draft = None       # qwen4_dflash.Draft, fed with the inputs of its layers
        self.taps = {}
        self.options = (page, bits, scratch, reuse, ram, disk, memory_gib)
        self.packed_reuse = packed_reuse
        try:
            self._setup(context, page, bits, scratch, reuse, ram, disk)
            self._mirror(context, page, bits, memory_gib)
            if memory_gib:
                self.weights.pack_dense = True
                self.bank = ExpertCache(self.weights, memory_gib, predictive=predictive,
                                        global_lru=global_experts, banks=True)
        except BaseException:
            self.close()
            raise

    def _mirror(self, context, page, bits, memory_gib):
        if memory_gib:
            if page == 32 and bits == "mixed" and self.cache.cold_count(self.cache.context):
                from .qsa_mirror import MixedMirror
                self.cache.store.mirror = MixedMirror(self.cache)

    def sibling(self, context):
        """Another conversation on the same weights and expert cache, with its
        own KV, recurrent states and expert prediction history. Experts come
        from the same file bytes either way, so outputs do not depend on which
        conversation loaded them."""
        if not self.cache:
            raise RuntimeError("Sessione chiusa")
        other = Qwen4.__new__(Qwen4)
        other.weights, other.bank, other.shared = self.weights, self.bank, self.shared
        other.cache, other.progress, other.prediction = None, None, None
        other.draft, other.taps = self.draft and self.draft.sibling(), {}
        other.options = self.options
        other.packed_reuse = self.packed_reuse
        page, bits, scratch, reuse, ram, disk, memory_gib = self.options
        self.shared["users"] += 1
        try:
            other._setup(context, page, bits, scratch, reuse, ram, disk)
            other._mirror(context, page, bits, memory_gib)
        except BaseException:
            other.close()
            raise
        return other

    def _claim(self):
        # The expert cache predicts from one conversation's history at a time.
        owner = self.shared["owner"]
        if self.bank and owner is not self:
            saved = self.bank.prediction(self.prediction)
            if owner is not None:
                owner.prediction = saved
            self.prediction = None
            self.shared["owner"] = self

    def _setup(self, context, page, bits, scratch, reuse, ram, disk):
        self.meta = {k.removeprefix('qwen4exp.'): v for k, v in self.weights.meta.items()}
        extra = self.meta.pop('nextn_predict_layers', 0)
        if extra:       # declared draft layers, left out by Weights
            self.meta['block_count'] -= extra
            for k in ('attention.recurrent_layers', 'attention.compress_ratios'):
                self.meta[k] = self.meta[k][:self.meta['block_count']]
        expected = {'general.architecture': 'qwen4exp', 'general.file_type': 15,
                    'block_count': 40, 'expert_feed_forward_length': 512,
                    'expert_shared_feed_forward_length': 512, 'ssm.conv_kernel': 4,
                    'ssm.group_count': 16, 'ssm.inner_size': 4096,
                    'attention.indexer.head_count': 4, 'attention.indexer.key_length': 128,
                    'rope.freq_base': 10000000., 'ple.heads_per_ngram': 8,
                    'embedding_length': 2048, 'expert_count': 256, 'expert_used_count': 8,
                    'attention.head_count': 16, 'attention.head_count_kv': 2,
                    'attention.key_length': 256, 'attention.value_length': 256,
                    'full_attention_interval': 4, 'attention.indexer.top_k': 2048,
                    'hyper_connection.count': 4, 'hyper_connection.low_rank': 256,
                    'ple.layers': [1], 'ple.ngram_size': 3, 'rope.dimension_count': 64}
        if (any(self.meta.get(k) != v for k, v in expected.items()) or
                self.meta.get('attention.recurrent_layers') != [True, True, True, False]*10 or
                self.meta.get('attention.compress_ratios') != [0, 0, 0, 4]*10):
            raise ValueError("Richiesto Qwen4-35B-A3B GGUF Q4_K_M con QSA 4:1")
        elastic = context is None
        if elastic:
            context = self.meta['context_length']
        if not 0 < context <= self.meta['context_length'] or min(scratch, page) < 1 or reuse < 0:
            raise ValueError("Contesto o budget non valido")
        self.scratch = scratch*MiB
        cache = PagedKV(10, 2, 256, page, ram*MiB, 1 << 62 if disk == "auto" else disk*MiB,
                        context, prefetch=True, ssd_bits=bits)
        try:
            if disk == "auto":
                # The KV file sized to the context, refused if the SSD lacks room.
                import shutil
                import tempfile
                from .budget import auto_disk
                cache.store.limit = auto_disk(context, cache.page, 10, cache.store.record_bytes, 0,
                                              free=shutil.disk_usage(tempfile.gettempdir()).free,
                                              elastic=elastic)
            self.pipeline = DecodePipeline(cache, reuse*MiB, False, packed=self.packed_reuse)
        except BaseException:
            cache.close()
            raise
        self.tokens = []
        self.ple_state = None
        self.states = {}
        self.sparse = {}
        self.cache = cache
        self.sparse = {i: SparseLayer(i, partial(self.layer_weight, i), self.cache, self.pipeline)
                       for i in range(3, 40, 4)}
        self.places = Places()
        for layer in self.sparse.values():
            layer.places = self.places
        self.expert_counts = []

    def layer_weight(self, layer, key):
        return self.weights.dense(f"blk.{layer}.{key}")

    def _mixed(self, i, x, branch):
        """mix() for each token of an answer, with the packed matrices."""
        if not (self.weights.pack_dense and mx.metal.is_available()):
            return mix_rows(x, partial(self.layer_weight, i), branch)
        at = f"blk.{i}.{branch}"
        return fuse.mix(x, self.weights.dense(at+"_norm"), self.weights.packed(at+"_down_inject"),
                        self.weights.packed(at+"_up"))

    def _kinds(self, i):
        return tuple(self.weights.tensors[f"blk.{i}.ffn_{part}_shexp"][1].name for part in ("gate", "up", "down"))

    def _chosen(self, i, h):
        """The experts each row chose, their weights, and the common expert."""
        w = partial(self.layer_weight, i)
        if not (self.weights.pack_dense and mx.metal.is_available()):
            return _choose_compiled(h, *map(w, ('ffn_gate_inp', 'ffn_down_shexp', 'ffn_gate_shexp',
                                                'ffn_up_shexp', 'ffn_gate_inp_shexp')))
        parts = [self.weights.packed(f"blk.{i}.ffn_{part}_shexp") for part in ("gate", "up", "down")]
        return (*fuse.best(fuse.router(h, w('ffn_gate_inp'))),
                *fuse.shared(h, parts, self._kinds(i), w('ffn_gate_inp_shexp')))

    def ple(self, x, tables, w, times=mx.matmul, trial=None):
        """`tables`: what ngram_rows() gave for these tokens, read meanwhile."""
        emb = next(tables).reshape(-1, 2048)
        key = times(emb, w('ple_key').T).reshape(-1, 4, 2048)
        key = norm(key, w('ple_norm_key').reshape(4, -1))
        q = norm(x, w('ple_norm_query').reshape(4, -1))
        s = mx.sum(key.astype(mx.float32)*q, axis=-1, keepdims=True) * 2048**-.5
        gate = mx.sigmoid(mx.sign(s)*mx.sqrt(mx.maximum(mx.abs(s), 1e-6)))
        v = (gate * times(emb, w('ple_value').T)[:, None]).astype(x.dtype)
        inputs = norm(v, w('ple_norm_conv').reshape(4, -1)).reshape(-1, 8192)
        before = self.ple_state
        y, self.ple_state = conv(inputs, w('ple_conv1d'), before, dilation=3)
        if trial is not None:   # for commit(): rows m to m+9 are the state after m tokens
            trial["ple"] = mx.concatenate([before, inputs])
        return x + (v + y.reshape(x.shape))

    def ngram_rows(self, tokens, count, cuts):
        """Start reading the n-gram rows of the last `count` tokens, which
        layer 1 takes in pieces that start at `cuts`: sixteen small reads per
        token."""
        gram = ngrams(tokens[-count-2:], self.meta)[-count:]
        return self.weights.embeddings('per_layer_token_embd',
                                       [gram[a:b] for a, b in zip(cuts, [*cuts[1:], count])])

    def embed(self, tokens, start):
        """The input rows of `tokens`, the first of which is token `start`. The
        pieces of an image take the vectors that its encoder gave."""
        ids = np.asarray(tokens)
        if ids.max() < IMAGE:
            return self.weights.embedding('token_embd', ids)
        x, rows, at, end = self.weights.embedding('token_embd', np.where(ids >= IMAGE, PAD, ids)), [], start, start+len(ids)
        for a, b, *_ in self.places.spans:
            if b <= start or a >= end:
                continue
            seen = self.shared['sight'].vectors(self.tokens[a:a+4])
            if a > at:
                rows.append(x[at-start:a-start])
            rows.append(seen[max(at-a, 0):min(b, end)-a].astype(x.dtype))
            at = min(b, end)
        return mx.concatenate([*rows, x[at-start:]])

    def expert_stats(self):
        return self.bank.metrics() if self.bank else {}

    def decode_layer(self, i, x, tables):
        w = partial(self.layer_weight, i)
        if i == 1:
            x = self.ple(x, tables, w)
        h, inject = self._mixed(i, x, 'hc_attn')
        if self.draft and i in self.draft.layers_read:
            self.taps[i] = h
        def project(key, values):
            return self.weights.matvec(f'blk.{i}.{key}', values)
        if i in self.sparse:
            y = self.sparse[i]([h], True, project=project)[0]
        else:
            y, self.states[i] = delta(h, w, self.states[i], project=project)
        x = x + y[:,None,:]*inject
        h, inject = self._mixed(i, x, 'hc_ffn')
        ids, prob, *common = self._chosen(i, h)
        mx.eval(ids, prob)
        choices = ids, prob
        if i in self.sparse:
            self.sparse[i].commit()
        routed = self.bank.compute(i,h,choices)
        self.expert_counts.append(8)
        return x + inject*add_shared(h, routed, *common)[:,None,:]

    def _front(self, i, whole, tables, trial, before=lambda: None):
        """Layer i for consecutive tokens, up to the choice of the experts, with
        the bits of one token at a time. `before` comes ahead of anything that
        waits for the GPU or the SSD."""
        w = partial(self.layer_weight, i)
        apart = lambda x: [x[r:r+1] for r in range(len(x))]
        if i == 1:
            before()
            whole = self.ple(whole, tables, w, each, trial if trial["rows"] else None)
        def project(key, values):
            return self.weights.matvecs(f'blk.{i}.{key}', values)
        h, inject = self._mixed(i, whole, 'hc_attn')
        hs = apart(h)
        if self.draft and i in self.draft.layers_read:
            trial["taps"][i] = h
        if i in self.sparse:
            before()
            # Page by page: the rows of a page share what they read of the KV.
            layer, outs, after = self.sparse[i], [], []
            while len(outs) < len(hs):
                room = self.cache.page - self.cache.positions[layer.layer] % self.cache.page
                more, index = layer.verify(hs[len(outs):len(outs)+room], project)
                outs += more
                after = after + index if trial["rows"] else index[-1:]
                if len(outs) < len(hs):
                    mx.eval(more)
            trial["index"][i] = after
        else:
            z = self.weights.matrows(f'blk.{i}.attn_qkv_gate', h)
            if trial["rows"]:
                trial["states"][i] = h, z, self.states[i]   # for commit() after a rejection
            y, self.states[i] = delta_state(h, z, w, self.states[i], each)
            outs = [self.weights.matrows(f'blk.{i}.ssm_out', y)]
        whole = _join(whole, mx.concatenate(outs), inject)
        h, inject = self._mixed(i, whole, 'hc_ffn')
        ids, prob, *common = self._chosen(i, h)
        return whole, inject, h, ids, prob, common

    def verify_layer(self, i, whole, tables, trial, near=(), group=0):
        """decode_layer for consecutive tokens, with one wait for the router
        instead of one per token. Same operations and shapes for each row.
        Stops when the missing experts are being read: gives back the call that
        finishes, and the experts in use."""
        whole, inject, h, ids, prob, common = self._front(i, whole, tables, trial)
        mx.eval(ids, prob, whole)
        arrive, used = self.bank.begin_rows(i, h, ids, prob, common, near, group)
        return lambda: _end(whole, inject, arrive(), *common), used

    def _flows(self, tokens):
        """Whether the GPU may take these tokens without stops (flow.py). Not the
        first token of a page: it sends a page to the file, which a pass made
        again would send twice. Not a conversation just restored: loading its
        matrices waits for the GPU."""
        bank = self.bank
        return (len(tokens) <= ROWS and bank.flow is not None and self.cache.positions[0] % self.cache.page
                and min(bank.capacity) >= 8*len(tokens) and self.shared["loaded"])

    def _flowing(self, rows, tables, trial):
        """verify_layer over all the layers, without a stop at each."""
        flow = self.bank.flow
        for kinds in {self._kinds(i) for i in range(40)}:
            fuse.warm(len(rows), kinds)
        flow.begin(len(rows))
        try:
            for i in range(40):
                whole, inject, h, ids, prob, common = self._front(i, rows, tables, trial, flow.serve)
                flow.poll()
                scores = None
                if i < 39:      # the next router on what is known by now
                    w = partial(self.layer_weight, i+1)
                    seen, _ = self._mixed(i+1, whole, 'hc_ffn')
                    scores = fuse.router(seen, w('ffn_gate_inp'))
                rows = _end(whole, inject, flow.ask(i, h, ids, prob, scores), *common)
                flow.poll()
                # Once per layer: MLX stops at ten pieces of work not done yet.
                mx.async_eval(rows)
                flow.poll()
                flow.serve(AHEAD)
            flow.serve()
        except BaseException:
            flow.release()
            raise
        return rows

    def verify_room(self):
        """How many tokens one verify may take: a rejected token must not have
        moved a KV page to the file, so the rows after the first stay in its page."""
        if (not self.bank or not self.tokens or self.shared is None
                or any(s.key_observer or s.query_observer for s in self.sparse.values())):
            return 0
        pos, page = self.cache.positions[0], self.cache.page
        return min(page - pos % page, self.cache.context - pos)

    def verify(self, tokens):
        """Logits after each of `tokens`, bit for bit those of forward([t]) one
        at a time. Call commit(m) to keep the first m: the rest never happened."""
        if not self.cache or not 1 <= len(tokens) <= self.verify_room():
            raise ValueError("Verifica non possibile in questo punto")
        return self._rows(tokens, len(tokens))

    def read(self, tokens):
        """forward([t]) for each of `tokens`, bit for bit, one layer at a time
        for the whole message: every missing expert is read once, or once per
        group of tokens when it does not stay. Returns the
        logits after the last token."""
        pos, cache = self.cache.positions[0], self.cache
        self.bank.lend(True)
        try:
            y = self._rows(tokens, 1, (cache.cold_count(pos), cache.cold_count(pos+len(tokens))))[-1]
        finally:
            if self.bank:
                self.bank.lend(False)
        self.commit(len(tokens))
        return y

    def copy_room(self):
        """How many tokens one copy() may take: none in a long conversation,
        where a pass stops the text for seconds and gives little, and fewer in
        a very long one."""
        pos = self.cache.positions[0] if self.cache else 0
        most = CHUNK_MIN if pos <= COPY_MAX else COPY_LATE if pos >= COPY_AGAIN else 0
        return min(most, self.cache.context - pos) if most and self.verify_room() else 0

    def copy(self, tokens):
        """The best token after each of `tokens`, those of verify(), for a long
        text that is probably right: across the pages of the KV, one layer at
        a time as in read(). Call keep(m) to keep the first m."""
        if not self.cache or not 1 <= len(tokens) <= self.copy_room():
            raise ValueError("Copia non possibile in questo punto")
        from .prefix import SharedPrefix
        pos, cache = self.cache.positions[0], self.cache
        self.point = SharedPrefix.__new__(SharedPrefix)
        self.point._capture(self, self.tokens, None)
        self.bank.lend(True)
        try:
            return self._rows(tokens, len(tokens),
                              (cache.cold_count(pos), cache.cold_count(pos+len(tokens))), best=True)
        finally:
            if self.bank:
                self.bank.lend(False)

    def keep(self, count):
        """Keep the first `count` tokens of the last copy. Pages and states
        already hold the others: go back, and read the ones kept again."""
        point, self.point = self.point, None
        tokens = self.trial["tokens"]
        if not 1 <= count <= len(tokens):
            raise ValueError("Numero di token da tenere non valido")
        if count == len(tokens):
            return self.commit(count)
        self.trial, bank = None, self.bank
        guess = bank.step, bank.resume_at, bank.trials, bank.successes
        point._rewind()
        bank.step, bank.resume_at, bank.trials, bank.successes = guess
        self.read(tokens[:count])

    def _rows(self, tokens, wanted, pages=None, best=False):
        """Logits after the last `wanted` of `tokens`, kept by commit(), or
        with `best` only the best token of each. `pages`: the KV pages that
        leave the RAM meanwhile, only without rejections."""
        self._claim()
        self.cache.check_step(len(tokens), span=pages is not None)
        try:
            if pages:
                self.cache.store.expect(*pages)
            self.bank.index = sum(copied(s.bank) for s in self.sparse.values())
            self.bank.resize(message=len(tokens) if pages else 0)
            if pages or not self._flows(tokens):
                out, self.trial = self._through(tokens, wanted, pages, best=best)
                return out
            before = (self.states.copy(), self.ple_state, list(self.cache.positions),
                      {i: (s.bank, s.tail) for i, s in self.sparse.items()})
            try:
                out, self.trial = self._through(tokens, wanted, pages, self._flowing)
            except Lost:
                # The disk was too slow, or the GPU was not let through: as if
                # it had never started, one layer at a time.
                self.states, self.ple_state, self.cache.positions[:], sparse = before
                for i, kept in sparse.items():
                    self.sparse[i].bank, self.sparse[i].tail = kept
                self.bank.failed()
                out, self.trial = self._through(tokens, wanted, pages)
            return out
        except BaseException:
            self.close()
            raise

    def _through(self, tokens, wanted, pages, flowing=None, best=False):
        """The logits of _rows, and what commit() needs."""
        n = len(self.tokens)
        # Four rows fit in one mailbox. Even without Flow, doing the sparse
        # attention once avoids a second wait at each sparse layer.
        single = len(tokens) < SPLIT_MIN or (pages is None and len(tokens) <= ROWS)
        cuts = [0] if single else [0, (len(tokens)+1)//2]
        tables = self.ngram_rows(self.tokens[-2:]+list(tokens), len(tokens), cuts)
        rows = mx.tile(self.weights.embedding('token_embd', np.asarray(tokens))[:, None], (1, 4, 1))
        trials = [dict(start=n, tokens=list(tokens), ple=None, states={}, index={}, taps={},
                       rows=pages is None)  # without rejections only the last state counts
                  for _ in cuts]
        if flowing:
            rows = flowing(rows, tables, trials[0])
        elif len(cuts) == 1:
            for i in range(40):
                rows = self.verify_layer(i, rows, tables, trials[0])[0]()
        else:
            rows = self._staggered([rows[a:b] for a, b in zip(cuts, [*cuts[1:], len(tokens)])], tables, trials)
        trial = self._joined(trials)
        if pages:
            self.cache.store.settled()
            mx.eval(rows)   # the buffers of the last experts are free now
        last = mix_rows(rows[-wanted:], self.weights.dense, 'output_hc')
        out, right = [], True
        for a in range(0, len(last), 32 if best else len(last)):    # a row of logits is 1 MB
            some = [y[0].astype(mx.float32) for y in self.weights.matvecs(
                'output', [last[r:r+1] for r in range(a, min(len(last), a+(32 if best else len(last))))])]
            fine = mx.all(mx.stack([mx.all(mx.isfinite(y)) for y in some]))
            some = mx.stack([mx.argmax(y) for y in some]) if best else some
            mx.eval(some, fine)
            out, right = out + (some.tolist() if best else some), right and fine.item()
        if flowing:
            self.bank.flow.check()
        self.shared["loaded"] = True     # every matrix has been used
        self.taps.update(trial["taps"])
        if not right:
            raise FloatingPointError("Logits non finiti")
        return out, trial

    def _staggered(self, groups, tables, trials):
        """verify_layer over all layers for two groups of consecutive tokens,
        the second one layer behind the first: while the SSD reads the experts
        that one misses, the GPU works on the other. Each finds the KV and the
        recurrent states as if the first had gone through before it."""
        first, second = (lambda x=x: x for x in groups)
        used = {}
        for i in range(41):
            x = first()
            if i < 40:
                first, used[i] = self.verify_layer(i, x, tables, trials[0])
            else:
                mx.eval(x)      # its last experts may leave the memory now
            if i:
                second, _ = self.verify_layer(i-1, second(), tables, trials[1], used.pop(i-1), 1)
        return mx.concatenate([x, second()])

    def _joined(self, trials):
        """The trials of consecutive groups as one, for commit()."""
        whole = trials[0]
        for more in trials[1:]:
            if whole["rows"]:
                whole["ple"] = mx.concatenate([whole["ple"], more["ple"][9:]])
            for i, (h, z, _) in more["states"].items():
                a, b, before = whole["states"][i]
                whole["states"][i] = mx.concatenate([a, h]), mx.concatenate([b, z]), before
            for i, after in more["index"].items():
                whole["index"][i] = whole["index"][i] + after
            for i, h in more["taps"].items():
                whole["taps"][i] = mx.concatenate([whole["taps"][i], h])
        return whole

    def commit(self, count):
        """Keep the first `count` tokens of the last verify."""
        trial, self.trial = self.trial, None
        if not 1 <= count <= len(trial["tokens"]):
            raise ValueError("Numero di token da tenere non valido")
        self.tokens += trial["tokens"][:count]
        self.cache.positions[:] = [trial["start"]+count]*len(self.cache.positions)
        last = count-1 if trial["rows"] else -1
        if count < len(trial["tokens"]):
            # The recurrent states hold the rejected tokens too: run them again
            # over the ones kept, lazily, inside the next pass.
            self.ple_state = mx.contiguous(trial["ple"][count:count+9])
            for i, (h, z, before) in trial["states"].items():
                self.states[i] = delta_state(h[:count], z[:count], partial(self.layer_weight, i),
                                             before, each)[1]
        for i, after in trial["index"].items():
            self.sparse[i].bank, self.sparse[i].tail = after[last]
        self.expert_counts += [8]*(40*count)
        self.bank.advance(count)
        if self.draft:
            self.draft.note(trial["start"], [self.taps[i][:count] for i in self.draft.targets])

    def warm(self, i, count):
        """Read ahead the experts of layer i that a prompt of `count` tokens is
        likely to use: those the last prompt used often enough, or all of them
        without one. It only fills the file cache: same bits."""
        if i >= 40:
            return
        last = self.shared["routes"].get(i)
        if last is not None:
            ids = np.flatnonzero(last*(8*count) >= last.sum())
        elif count >= WARM_MIN:
            ids = np.arange(256)
        else:
            return
        if self.bank:
            ids = ids[[e not in self.bank.rows[i] for e in ids.tolist()]]
        self.weights.warm_experts(i, ids)

    def layer(self, i, tiles, tables, decode, keep=False):
        w = partial(self.layer_weight, i)
        if i == 1:
            for j, x in enumerate(tiles):
                tiles[j] = self.ple(x, tables, w)
                mx.eval(tiles[j], self.ple_state)
        mixed = [mix(x, w, 'hc_attn') for x in tiles]
        if self.draft and i in self.draft.layers_read:
            self.taps[i] = self.draft.last([m[0] for m in mixed])
        if i in self.sparse:
            outputs = self.sparse[i]([m[0] for m in mixed], decode, keep=keep)
        else:
            outputs = []
            for x, _ in mixed:
                y, self.states[i] = delta(x, w, self.states.get(i, (None, None)))
                outputs.append(y)
        routed = []
        for j, (y, (_, scale)) in enumerate(zip(outputs, mixed)):
            tiles[j] = _join(tiles[j], y, scale)
            x, inject = mix(tiles[j], w, 'hc_ffn')
            choices = route(x, w)
            mx.eval(tiles[j], x, inject)
            routed.append((x, inject, choices))
        del mixed, outputs
        chosen = [np.asarray(r[2][0]) for r in routed]
        choices_all = np.concatenate(chosen)
        self.weights.cool(i)
        self.shared["routes"][i] = np.bincount(choices_all.ravel(), minlength=256)
        ids = np.unique(choices_all)
        size, batch, retain = len(choices_all), EXPERT_BATCH, None
        if self.bank:
            batch = self.bank.resize(prefill=True, waiting=EXPERT_OUTPUT*min(size, EXPERT_BATCH)) // EXPERT_OUTPUT
            selected = self.bank.observe(i,choices_all)
            retain = {e:[] for e in selected if e not in self.bank.rows[i]}
        self.expert_counts.append(len(ids))
        # Batches of tiles up to `batch` tokens share one pass over the experts.
        start = 0
        while start < len(routed):
            end, size = start, 0
            while end < len(routed) and (end == start or size + len(routed[end][0]) <= batch):
                size += len(routed[end][0])
                end += 1
            group = routed[start:end]
            outs = routed_experts([r[0] for r in group], chosen[start:end], [r[2][1] for r in group],
                                  self.weights, i, retain, self.bank.rows[i] if self.bank else ())
            for j, (x, inject, _), out in zip(range(start, end), group, outs):
                y = finish_ffn(x, w, out)
                tiles[j] = _join(tiles[j], y, inject)
                mx.eval(tiles[j])
            del outs
            start = end
        if self.bank:
            for e in sorted(selected,key=self.bank.frequencies[i].get):
                if e in self.bank.rows[i]:
                    self.bank._touch(i,e)
                elif len(retain.get(e, ())) == 3:
                    self.bank.insert(i,e,retain.pop(e))

    def forward(self, tokens):
        for layer in self.sparse.values():
            layer.exact = None
        return self._forward(tokens)

    # Tokens to which a prompt may be cut and continued by extend(): the
    # largest tile _forward uses.
    grid = 512

    def can_extend(self, last):
        return True

    def extend(self, tokens, *, keep=False):
        """Go on with the prefill of the tokens before, as if it had never
        stopped: same bits. They must be whole tiles, read with `keep`."""
        if self.tokens and (len(self.tokens) % self.tile
                            or any(layer.exact is None for layer in self.sparse.values())):
            raise RuntimeError("Il prefill non può continuare da qui")
        return self._forward(tokens, prefill=True, keep=keep)

    def _forward(self, tokens, *, stop_after=None, prefill=False, keep=False):
        """Only an isolated retrieval session may discard the later layers."""
        if not self.cache:
            raise RuntimeError("Sessione chiusa")
        self._claim()
        drawn = [t for t in tokens if t >= IMAGE]
        if drawn and not self.shared['sight']:
            raise ValueError("Manca il file per le immagini di Qwen4")
        if self.tokens and 1 < len(tokens) < short(len(self.tokens)) and not prefill and not drawn:
            if self.verify_room():
                return self.read(tokens)
            for token in tokens:
                y = self.forward([token])
            return y
        # After the prefix, one token decodes; several tokens (a new message,
        # a tool result) run the prefill path on top of the cached history.
        decode = len(tokens) == 1 and bool(self.tokens) and not prefill
        if not tokens or min(tokens) < 0 or max((t for t in tokens if t < IMAGE), default=0) >= 248320:
            raise ValueError("Richiesto un prefisso iniziale o un token successivo")
        if decode and self.verify_room():
            # Same bits as decode_layer, about 15% faster: the GPU works while
            # the missing experts arrive (results/migliorie-24dec/singolo.py).
            y = self.verify(tokens)[0]
            self.commit(1)
            return y
        self.cache.check_step(len(tokens), initial=not self.tokens, span=True)
        if decode:
            return self._pass(tokens, True, stop_after, keep)
        cache, start = self.cache, len(self.tokens)
        whole = len(tokens) <= PIECE or stop_after is not None
        pieces = None if whole else Pieces(len(self.sparse), start+len(tokens))
        try:
            if not start:
                cache.store.prefix_pages = cache.cold_count(len(tokens))
                self.tile = prefill_tile(self.scratch, 2048, streams=4)
            cache.store.expect(cache.cold_count(start), cache.cold_count(start+len(tokens)))
            with self.weights.prefill():
                y = (self._pass(tokens, False, stop_after, keep) if whole else
                     self._in_pieces(tokens, keep, pieces))
            if stop_after is None:
                cache.store.settled()
            return y
        except BaseException:
            self.close()
            raise
        finally:
            if pieces:
                pieces.close()

    def _in_pieces(self, tokens, keep, pieces):
        """A long prompt with the memory of a short one, and the bits of one pass."""
        try:
            for layer in self.sparse.values():
                layer.pieces = pieces
            for at in range(0, len(tokens), PIECE):
                pieces.last = at+PIECE >= len(tokens)
                y = self._pass(tokens[at:at+PIECE], False, None, keep and pieces.last, pieces.last)
            return y
        finally:
            for layer in self.sparse.values():
                layer.pieces = None

    def _pass(self, tokens, decode, stop_after, keep, last=True):
        """One decode step, or a prompt layer by layer. Without `last` more of
        the prompt follows, and nobody asks for the logits."""
        try:
            if self.bank and not decode:
                # After an answer the experts fill the budget. They make room
                # before the prompt takes it: a long text read after a short
                # chat took the process to 8.4 GiB out of 8. Past half a million
                # tokens the attention of each layer needs more room as well.
                self.bank.ahead = prompt_room(len(self.tokens)+len(tokens)) if len(tokens) > MESSAGE else 0
                self.bank.resize(prefill=True, coming=ACTIVATIONS*len(tokens))
                mx.clear_cache()
            self.places.extend(len(self.tokens), tokens)
            self.tokens.extend(tokens)
            if self.places.spans and not decode:
                # The encoder comes and goes before the text takes its memory.
                room = self.bank and (lambda size: (self.bank.resize(prefill=True, coming=size), mx.clear_cache()))
                for a, b, *_ in self.places.spans:
                    if b > len(self.tokens)-len(tokens):
                        self.shared['sight'].vectors(self.tokens[a:a+4], room)
            tiles = []
            for start in range(0, len(tokens), self.tile):
                x = self.embed(tokens[start:start+self.tile], len(self.tokens)-len(tokens)+start)
                tiles.append(mx.tile(x[:, None], (1, 4, 1)))
                mx.eval(tiles[-1])
            tables = self.ngram_rows(self.tokens, len(tokens), range(0, len(tokens), self.tile))
            if decode and self.bank:
                self.bank.begin(self.tokens)
            if not decode:
                self.warm(0, len(tokens))
                self.warm(1, len(tokens))
            for i in range(40):
                if decode and self.bank:
                    tiles[0] = self.decode_layer(i,tiles[0],tables)
                else:
                    if not decode:
                        self.warm(i+2, len(tokens))
                    self.layer(i, tiles, tables, decode, keep)
                if self.bank and not decode:
                    self.weights.finish_dense()
                if i == stop_after:
                    return
                if self.progress and not decode:
                    self.progress(i, self)
            if not last:
                return
            h = mix(tiles[-1][-1:], self.weights.dense, 'output_hc')
            y = self.weights.matvec('output',h)[0].astype(mx.float32)
            if not mx.all(mx.isfinite(y)).item():
                raise FloatingPointError("Logits non finiti")
            if self.bank and not decode:
                self.weights.finish_dense()
            self.shared["loaded"] = True
            if self.draft:
                taps = [self.taps[i] for i in self.draft.targets]
                self.draft.note(len(self.tokens)-len(taps[0]), taps)
            return y
        except BaseException:
            self.close()
            raise
        finally:
            if self.bank:
                self.bank.ahead = 0

    def close(self):
        if self.cache is not None:
            self.pipeline.close()
            self.cache.close()
            self.cache = None
            self.sparse.clear()
            self.states.clear()
            self.ple_state = None
        shared, self.shared = getattr(self, "shared", None), None
        if shared is None:
            return
        if shared["owner"] is self:
            shared["owner"] = None
        shared["users"] -= 1
        if shared["users"] == 0:
            if self.bank:
                self.bank.close()
            self.weights.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

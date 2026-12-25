"""Experimental, batch-one Qwen4-35B-A3B text inference from local GGUF."""
from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
import numpy as np

from .budget import prefill_tile
from .cache import PagedKV
from .gguf_weights import Weights
from .experts import ExpertCache
from .pipeline import DecodePipeline
from .qsa import SparseLayer, norm, write_held

MiB = 1 << 20


def ngrams(tokens, meta):
    """Hash bigrams and trigrams independently, stopping at document boundaries."""
    eos = meta['ple.eos_token_id']
    ids = np.asarray(tokens, np.int64)
    prev = np.r_[eos, ids[:-1]]
    older = np.where(prev == eos, eos, np.r_[eos, prev[:-1]])
    a, b, c = meta['ple.layer_multipliers']
    pairs = (ids*a) ^ (prev*b)
    hashes = np.repeat(np.stack([pairs, pairs ^ (older*c)], axis=1), 8, axis=1)
    return hashes % meta['ple.head_vocab_sizes'] + meta['ple.head_offsets']


def each(x, m):
    """x[n:n+1] @ m for every row, bit for bit, in one GPU dispatch. MLX turns
    a plain batch of rows into a matrix product, which rounds differently; with
    a gap between the rows it runs its one-row kernel on each of them
    (results/migliorie-24dec/mix2.py, tests/test_experts.py)."""
    if len(x) == 1:
        return x @ m
    x = mx.contiguous(x)[:, None]
    apart = mx.concatenate([x, x], axis=1)[:, :1]
    return (apart @ mx.broadcast_to(m[None], (len(x), *m.shape)))[:, 0]


# mx.compile fuses only the element-wise chains; every op keeps its dtype, and
# matmuls run as before. Outputs are bit-identical to the uncompiled code
# (results/experts-19dec/compile_check.py, compile_mix.py, e2e check).
def _mix(x, scale, down, up, last):
    normalized = norm(x, scale).reshape(-1, 8192)
    proj = normalized @ down.T
    gate = mx.sigmoid(nn.silu(proj[:, :256] * .25) @ up.T)
    merged = (gate * normalized).reshape(-1, 4, 2048).mean(1)
    if last:
        return merged
    return merged, 2 * mx.sigmoid(proj[:, 256:] * .25)[..., None]


_mix_compiled = {last: mx.compile(partial(_mix, last=last)) for last in (False, True)}


def mix_rows(x, w, branch):
    """mix for each token of x, (n, 4, 2048), with the bits of mix(x[n:n+1])."""
    if len(x) == 1:
        return mix(x, w, branch)
    last = branch == 'output_hc'
    normalized = norm(x, w(branch+"_norm").reshape(4, 2048)).reshape(-1, 8192)
    proj = each(normalized, w(branch+("_down" if last else "_down_inject")).T)
    gate = mx.sigmoid(each(nn.silu(proj[:, :256] * .25), w(branch+"_up").T))
    merged = (gate * normalized).reshape(-1, 4, 2048).mean(1)
    return merged if last else (merged, 2 * mx.sigmoid(proj[:, 256:] * .25)[..., None])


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


def delta_state(x, z, w, prev):
    qkv, gate = mx.split(z, [8192], axis=-1)
    qkv, tail = conv(qkv, w('ssm_conv1d'), prev[0])
    q, k, v = mx.split(qkv, [2048, 4096], axis=-1)
    q, k = normalize_qk(q.reshape(1, -1, 16, 128), k.reshape(1, -1, 16, 128),
                        inv_scale=128**-.5, eps=1e-6)
    # GGUF tiles the 16 key heads twice instead of interleaving value heads.
    q, k = (mx.tile(y, (1, 1, 2, 1)) for y in (q, k))
    b, a = mx.split((x @ w("ssm_beta_alpha").T)[None], 2, axis=-1)
    y, state = gated_delta_update(q, k, v.reshape(1, -1, 32, 128), a, b,
                                  mx.log(-w('ssm_a')), w('ssm_dt.bias'), prev[1])
    y = norm(y, w('ssm_norm')).reshape(-1, 4096)
    return y * mx.sigmoid(gate), (tail, state)


def route(x, w, wait=True):
    logits = (x.astype(mx.float32) @ w('ffn_gate_inp').T if wait else
              each(x.astype(mx.float32), w('ffn_gate_inp').T))
    ids = mx.argpartition(-logits, 7, axis=1)[:, :8]
    prob = mx.softmax(mx.take_along_axis(logits, ids, axis=1), axis=1)
    if wait:
        mx.eval(ids, prob)
    return ids, prob


# About 1 GiB of transient rows and activations per batch.
EXPERT_BATCH = 8192
# A continuation shorter than this decodes token by token: the prefill path
# expands nearly every expert of every layer, about 40 s at any length
# (results/qwen4-chunk-21dec/sizes.log), against about 0.2 s per decode step.
CHUNK_MIN = 192


def routed_experts(xs, ids_list, experts):
    """Routed expert outputs, (n, 8, 2048) per tile, for several tiles at once.

    Each expert's weights are read once for the whole batch instead of once
    per tile. gather_mm gives every row the same bits whatever the batch
    (results/experts-19dec/batch_check.py and e2e check), unlike the dense
    shared-expert and router GEMMs, which stay per tile."""
    mapping, (gate, up, down) = experts
    x = xs[0] if len(xs) == 1 else mx.concatenate(xs)
    ids = mapping[ids_list[0] if len(ids_list) == 1 else mx.concatenate(ids_list)].reshape(-1)
    order = mx.argsort(ids)
    idx = ids[order]
    rows = x[order//8, None, :]

    def project(a, weight):
        return mx.gather_mm(a, weight.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True)

    routed = project(nn.silu(project(rows, gate)) * project(rows, up), down)
    routed = routed[mx.argsort(order)].reshape(-1, 8, 2048)
    bounds = np.cumsum([0] + [len(t) for t in xs])
    return [routed[a:b] for a, b in zip(bounds[:-1], bounds[1:])]


def feed_forward(x, w, choices, experts, routed=None):
    ids, prob = choices
    if routed is None:
        routed = routed_experts([x], [ids], experts)[0]
    routed = mx.sum(routed * prob[:, :, None], axis=1)
    return finish_ffn(x, w, routed)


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
                 packed_reuse=False, global_experts=False):
        if global_experts and not memory_gib:
            raise ValueError("La cache globale richiede un budget di memoria per Qwen4")
        self.weights = Weights(path)
        self.cache = None
        self.progress = progress
        self.bank = None
        # Weights and the expert cache, shared with sibling conversations.
        self.shared = dict(users=1, owner=None)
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
                                        global_lru=global_experts)
        except BaseException:
            self.close()
            raise

    def _mirror(self, context, page, bits, memory_gib):
        if memory_gib:
            cold = self.cache.cold_count(self.cache.context)
            if (page == 32 and bits == "mixed" and cold
                    and (context is None or cold*10*15488 <= 384*MiB)):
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
        self.expert_counts = []

    def layer_weight(self, layer, key):
        return self.weights.dense(f"blk.{layer}.{key}")

    def ple(self, x, ids, w):
        emb = self.weights.embedding('per_layer_token_embd', ids).reshape(-1, 2048)
        key = (emb @ w('ple_key').T).reshape(-1, 4, 2048)
        key = norm(key, w('ple_norm_key').reshape(4, -1))
        q = norm(x, w('ple_norm_query').reshape(4, -1))
        s = mx.sum(key.astype(mx.float32)*q, axis=-1, keepdims=True) * 2048**-.5
        gate = mx.sigmoid(mx.sign(s)*mx.sqrt(mx.maximum(mx.abs(s), 1e-6)))
        v = (gate * (emb @ w('ple_value').T)[:, None]).astype(x.dtype)
        inputs = norm(v, w('ple_norm_conv').reshape(4, -1)).reshape(-1, 8192)
        y, self.ple_state = conv(inputs, w('ple_conv1d'), self.ple_state, dilation=3)
        return x + (v + y.reshape(x.shape))

    def expert_stats(self):
        return self.bank.metrics() if self.bank else {}

    def decode_layer(self, i, x, hashes):
        w = partial(self.layer_weight, i)
        if i == 1:
            x = self.ple(x, hashes, w)
        h, inject = mix(x, w, 'hc_attn')
        if self.draft and i in self.draft.layers_read:
            self.taps[i] = h
        def project(key, values):
            return self.weights.matvec(f'blk.{i}.{key}', values)
        if i in self.sparse:
            y = self.sparse[i]([h], True, project=project)[0]
        else:
            y, self.states[i] = delta(h, w, self.states[i], project=project)
        x = x + y[:,None,:]*inject
        h, inject = mix(x,w,'hc_ffn')
        choices = route(h,w)
        if i in self.sparse:
            self.sparse[i].commit()
        routed = self.bank.compute(i,h,choices)
        self.expert_counts.append(8)
        return x + inject*finish_ffn(h,w,routed)[:,None,:]

    def verify_layer(self, i, rows, hashes, trial):
        """decode_layer for consecutive tokens, with one wait for the router
        instead of one per token. Same operations and shapes for each row."""
        w = partial(self.layer_weight, i)
        if i == 1:
            for r, x in enumerate(rows):
                rows[r] = self.ple(x, hashes[r:r+1], w)
                trial["ple"].append(self.ple_state)
                if not trial["rows"]:
                    del trial["ple"][:-1]
        def project(key, values):
            return self.weights.matvecs(f'blk.{i}.{key}', values)
        apart = lambda x: [x[r:r+1] for r in range(len(x))]
        whole = mx.concatenate(rows) if len(rows) > 1 else rows[0]
        h, inject = mix_rows(whole, w, 'hc_attn')
        hs = apart(h)
        if self.draft and i in self.draft.layers_read:
            self.taps[i] = hs
        if i in self.sparse:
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
            ys, states = [], []
            for h, z in zip(hs, project('attn_qkv_gate', hs)):
                y, self.states[i] = delta_state(h, z, w, self.states[i])
                ys.append(y)
                states.append(self.states[i])
                if not trial["rows"]:
                    del states[:-1]
            outs = project('ssm_out', ys)
            trial["states"][i] = states
        whole = whole + mx.concatenate(outs)[:, None, :]*inject
        h, inject = mix_rows(whole, w, 'hc_ffn')
        ids, prob = route(h, w, wait=False)
        mx.eval(ids, prob, whole)
        common = shared_rows(h, w)
        routed = self.bank.compute_rows(i, apart(h), list(zip(apart(ids), apart(prob))), common)
        whole = whole + inject*add_shared(h, mx.concatenate(routed), *common)[:, None, :]
        return apart(whole)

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
        for the whole message: every missing expert is read once. Returns the
        logits after the last token."""
        pos, cache = self.cache.positions[0], self.cache
        y = self._rows(tokens, 1, (cache.cold_count(pos), cache.cold_count(pos+len(tokens))))[-1]
        self.commit(len(tokens))
        return y

    def _rows(self, tokens, wanted, pages=None):
        """Logits after the last `wanted` of `tokens`, kept by commit(). `pages`:
        the KV pages that leave the RAM meanwhile, only without rejections."""
        self._claim()
        self.cache.check_step(len(tokens), span=pages is not None)
        n = len(self.tokens)
        try:
            if pages:
                self.cache.store.expect(*pages)
            gram = ngrams((self.tokens+list(tokens))[-len(tokens)-2:], self.meta)[-len(tokens):]
            rows = [mx.tile(self.weights.embedding('token_embd', np.asarray([t]))[:, None], (1, 4, 1))
                    for t in tokens]
            trial = dict(start=n, tokens=list(tokens), ple=[], states={}, index={},
                         rows=pages is None)  # without rejections only the last state counts
            self.bank.resize()
            for i in range(40):
                rows = self.verify_layer(i, rows, gram, trial)
            if pages:
                self.cache.store.settled()
            last = mix_rows(mx.concatenate(rows[-wanted:]), self.weights.dense, 'output_hc')
            out = [y[0].astype(mx.float32) for y in self.weights.matvecs(
                'output', [last[r:r+1] for r in range(len(last))])]
            mx.eval(out)
            if not all(mx.all(mx.isfinite(y)).item() for y in out):
                raise FloatingPointError("Logits non finiti")
            self.trial = trial
            return out
        except BaseException:
            self.close()
            raise

    def commit(self, count):
        """Keep the first `count` tokens of the last verify."""
        trial, self.trial = self.trial, None
        if not 1 <= count <= len(trial["tokens"]):
            raise ValueError("Numero di token da tenere non valido")
        self.tokens += trial["tokens"][:count]
        self.cache.positions[:] = [trial["start"]+count]*len(self.cache.positions)
        last = count-1 if trial["rows"] else -1
        self.ple_state = trial["ple"][last]
        for i, states in trial["states"].items():
            self.states[i] = states[last]
        for i, after in trial["index"].items():
            self.sparse[i].bank, self.sparse[i].tail = after[last]
        self.expert_counts += [8]*(40*count)
        self.bank.advance(count)
        if self.draft:
            self.draft.note(trial["start"], [mx.concatenate(self.taps[i][:count])
                                             for i in self.draft.targets])

    def layer(self, i, tiles, hashes, decode, keep=False):
        w = partial(self.layer_weight, i)
        if i == 1:
            for j, x in enumerate(tiles):
                tiles[j] = self.ple(x, hashes[j], w)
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
            tiles[j] = tiles[j] + y[:, None, :] * scale
            x, inject = mix(tiles[j], w, 'hc_ffn')
            choices = route(x, w)
            mx.eval(tiles[j], x, inject)
            routed.append((x, inject, choices))
        del mixed, outputs
        choices_all = np.concatenate([np.asarray(r[2][0]) for r in routed])
        ids = np.unique(choices_all)
        retain = None
        if self.bank:
            self.bank.resize(prefill=True)
            selected = self.bank.observe(i,choices_all)
            retain = {e:[] for e in selected}
        self.expert_counts.append(len(ids))
        experts = self.weights.experts(i, ids, retain)
        # Batches of tiles up to EXPERT_BATCH tokens share one pass over the experts.
        start = 0
        while start < len(routed):
            end, size = start, 0
            while end < len(routed) and (end == start or size + len(routed[end][0]) <= EXPERT_BATCH):
                size += len(routed[end][0])
                end += 1
            group = routed[start:end]
            outs = routed_experts([r[0] for r in group], [r[2][0] for r in group], experts)
            for j, (x, inject, choices), out in zip(range(start, end), group, outs):
                y = feed_forward(x, w, choices, experts, out)
                tiles[j] = tiles[j] + inject * y[:, None, :]
                mx.eval(tiles[j])
            del outs
            start = end
        if retain:
            del experts
            for e in sorted(retain,key=self.bank.frequencies[i].get):
                if len(retain[e]) == 3:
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
        if self.tokens and 1 < len(tokens) < CHUNK_MIN and not prefill:
            if self.verify_room():
                return self.read(tokens)
            for token in tokens:
                y = self.forward([token])
            return y
        # After the prefix, one token decodes; several tokens (a new message,
        # a tool result) run the prefill path on top of the cached history.
        decode = len(tokens) == 1 and bool(self.tokens) and not prefill
        if not tokens or min(tokens) < 0 or max(tokens) >= 248320:
            raise ValueError("Richiesto un prefisso iniziale o un token successivo")
        if decode and self.verify_room():
            # Same bits as decode_layer, about 15% faster: the GPU works while
            # the missing experts arrive (results/migliorie-24dec/singolo.py).
            y = self.verify(tokens)[0]
            self.commit(1)
            return y
        self.cache.check_step(len(tokens), initial=not self.tokens, span=True)
        try:
            if not self.tokens:
                self.cache.store.prefix_pages = self.cache.cold_count(len(tokens))
                self.tile = prefill_tile(self.scratch, 2048, streams=4)
            self.tokens.extend(tokens)
            gram = ngrams(self.tokens[-len(tokens)-2:], self.meta)[-len(tokens):]
            tiles, hashes = [], []
            for start in range(0, len(tokens), self.tile):
                ids = np.asarray(tokens[start:start+self.tile])
                x = self.weights.embedding('token_embd', ids)
                tiles.append(mx.tile(x[:, None], (1, 4, 1)))
                hashes.append(gram[start:start+self.tile])
                mx.eval(tiles[-1])
            if decode and self.bank:
                self.bank.begin(self.tokens)
            for i in range(40):
                if decode and self.bank:
                    tiles[0] = self.decode_layer(i,tiles[0],hashes[0])
                else:
                    if not decode and i+1 < 40 and len(tokens) >= CHUNK_MIN:
                        # Prompts this long use nearly all 256 experts of every layer.
                        self.weights.warm_experts(i+1)
                    self.layer(i, tiles, hashes, decode, keep)
                if self.bank and not decode:
                    self.weights.finish_dense()
                if i == stop_after:
                    return
                if self.progress and not decode:
                    self.progress(i, self)
            layers = [self.sparse[i] for i in sorted(self.sparse)]
            if not decode and layers[0].held is not None:
                write_held(self.cache, layers)
            h = mix(tiles[-1][-1:], self.weights.dense, 'output_hc')
            y = self.weights.matvec('output',h)[0].astype(mx.float32)
            if not mx.all(mx.isfinite(y)).item():
                raise FloatingPointError("Logits non finiti")
            if self.bank and not decode:
                self.weights.finish_dense()
            if self.draft:
                taps = [self.taps[i] for i in self.draft.targets]
                self.draft.note(len(self.tokens)-len(taps[0]), taps)
            return y
        except BaseException:
            self.close()
            raise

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

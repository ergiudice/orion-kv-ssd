"""NVIDIA Nemotron-Labs-Dory2.0 4B, a small model that runs its middle layers
one to four times for every token: more loops, better answers, more time.

Every loop is unrolled into layers of its own, sharing the weights. To the rest
of the engine this is a longer hybrid model: attention layers whose keys and
values go to the SSD, recurrent ones that keep a small state. Each loop has its
own of both ("per_loop" in NVIDIA's code), which is the most faithful choice
and costs memory only where the KV lives, on the SSD: 36 KB for a token with
two loops, 60 KB with four.

Between its layers a loop carries, next to the activations, the state it
started from and the output of the opening layers: Loop joins and splits them.

Written after NVIDIA's reference (vLLM pull request 69214 and llama.cpp pull
request 32766) and NetProjects' MLX port (docs/licenze/dory2.txt).

    python -m ssd_kv.dory .models/dory-bf16 --dest .models/dory --bits 8
"""
import argparse
import json
import math
import re
from pathlib import Path
import shutil
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import gated_delta_kernel, normalize_qk

KIND = "orion_dory2"
LOOPS = 2               # NVIDIA's advice: most of the gain comes with the second
EOS = (2, 11)
EPS = 1e-5
SIZE = 3072
HEADS, KV_HEADS, HEAD = 24, 8, 128
# The gated delta product: three updates of the state for each token.
STEPS, VALUES, KEYS, VALUE, KEY, CONV = 3, 96, 8, 32, 64, 4
CLOSING = 256           # size of the vector that tells a layer which loop it is in


class Weights:
    """Tensors by name; a quantized one is weight, scales and biases. What the
    loops add is kept at 8 bits whatever the rest has."""

    def __init__(self, tensors, bits):
        self.t, self.bits = tensors, bits
        self.trace = None       # what the recurrent layers read, for Dory.cut

    def linear(self, name, x):
        w, scales = self.t[name + ".weight"], self.t.get(name + ".scales")
        if scales is None:
            y = x @ w.T
        else:
            bits = 8 if "loop_" in name or "state_update" in name else self.bits
            y = mx.quantized_matmul(x, w, scales, self.t[name + ".biases"], transpose=True,
                                    group_size=64, bits=bits)
        bias = self.t.get(name + ".bias")
        return y if bias is None else y + bias

    def embed(self, ids):
        name = "model.embed_tokens"
        w, scales = self.t[name + ".weight"], self.t.get(name + ".scales")
        if scales is None:
            return w[ids]
        return mx.dequantize(w[ids], scales[ids], self.t[name + ".biases"][ids],
                             group_size=64, bits=self.bits)


class Part:
    """One sublayer in one loop: norm, the loop's own adjustments, the mixer."""

    def __init__(self, w, index, vectors, width):
        self.w, self.at, self.vectors, self.width = w, f"model.layers.{index}.", vectors, width

    def enter(self, hidden):
        x = mx.fast.rms_norm(hidden[..., :SIZE], self.w.t[self.at + "norm.weight"], EPS)
        if self.vectors:
            scale, shift, inner, _ = self.vectors
            x = scale * x + shift
            c = self.at + "loop_conditioning."
            x = x + self.w.linear(c + "up_proj", inner * self.w.linear(c + "down_proj", x))
        return x

    def leave(self, y):
        """What the mixer changes in the activations, and nothing in what else
        a loop carries."""
        if self.vectors:
            y = y * self.vectors[3]
        more = self.width - SIZE
        return mx.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, more)]) if more else y

    def __call__(self, hidden, state):
        x = self.enter(hidden)
        return hidden + self.leave(self.recur(x, state) if self.w.kinds[self.at] == "linear_attention" else self.mlp(x))

    def mlp(self, x):
        y = nn.relu(self.w.linear(self.at + "mixer.up_proj", x))
        # A square leaves float16 above 255: the two halves of the product do not.
        return self.w.linear(self.at + "mixer.down_proj", y * (y / 64)) * 64

    def recur(self, x, state):
        """`state`: [last inputs of the convolution, matrix], replaced in place."""
        w, m, at = self.w, STEPS, self.at + "mixer."
        n = x.shape[1]
        vd, kd = VALUES * VALUE, KEYS * KEY
        mixed = mx.concatenate([w.linear(at + p, x) for p in ("v_proj", "k_proj", "q_proj")], axis=-1)
        before = state[0]
        if before is None:
            before = mx.zeros((1, CONV - 1, mixed.shape[-1]), mixed.dtype)
        mixed = mx.concatenate([before, mixed], axis=1)
        inputs, state[0] = mixed, mx.contiguous(mixed[:, -(CONV - 1):])
        mixed = nn.silu(mx.conv1d(mixed, w.t[at + "conv1d.weight"], groups=mixed.shape[-1]))
        v, k, q = mx.split(mixed, [m * vd, m * (vd + kd)], axis=-1)
        q, k = normalize_qk(q.reshape(1, n, 1, KEYS, KEY), k.reshape(1, n * m, KEYS, KEY),
                            inv_scale=KEY ** -.5, eps=1e-6)
        # Three steps for a token: it forgets at the first, reads after the last.
        q = mx.concatenate([mx.zeros((1, n, m - 1, KEYS, KEY), q.dtype), q], axis=2)
        a = w.linear(at + "a_proj", x).astype(mx.float32) + w.t[at + "dt_bias"]
        keep = mx.exp(-mx.exp(w.t[at + "A_log"]) * nn.softplus(a))
        keep = mx.concatenate([keep[:, :, None], mx.ones((1, n, m - 1, VALUES))], axis=2)
        beta = mx.sigmoid(w.linear(at + "b_proj", x)).reshape(1, n * m, VALUES)
        matrix = state[1]
        if matrix is None:
            matrix = mx.zeros((1, VALUES, VALUE, KEY))
        read = (q.reshape(1, n * m, KEYS, KEY), k, v.reshape(1, n * m, VALUES, VALUE),
                keep.reshape(1, n * m, VALUES), beta)
        if w.trace is not None:
            w.trace.append((state, inputs, read, matrix))
        out, state[1] = gated_delta_kernel(*read, matrix)
        out = out.reshape(1, n, m, vd)[:, :, -1].astype(mx.float32)
        out = out * nn.silu(w.linear(at + "z_proj", x).astype(mx.float32))
        out = mx.fast.rms_norm(out.reshape(1, n, KEYS, -1), None, EPS).reshape(1, n, vd)
        return w.linear(at + "out_proj", (out * w.t[at + "norm.weight"]).astype(x.dtype))


class Attention:
    """What Session asks of an attention layer. This model has no positions:
    its recurrent layers know the order."""
    gated = False

    def __init__(self, part):
        self.scale = HEAD ** -.5
        self.n_heads, self.n_kv_heads, self.head_dim = HEADS, KV_HEADS, HEAD
        project = lambda name: lambda x: part.w.linear(f"{part.at}mixer.{name}", x)
        self.q_proj, self.k_proj, self.v_proj = map(project, ("q_proj", "k_proj", "v_proj"))
        self.o_proj = lambda y, out=project("o_proj"): part.leave(out(y))
        self.rope = lambda x, offset=0: x


class AttentionLayer:
    """An attention sublayer and the feed-forward after it."""
    is_linear = False

    def __init__(self, part, after):
        self.self_attn = Attention(part)
        self.input_layernorm, self.post_attention_layernorm = part.enter, after.enter
        self.mlp = lambda x: after.leave(after.mlp(x))

    def __call__(self, hidden, mask=None, cache=None):
        a, n = self.self_attn, hidden.shape[1]
        x = self.input_layernorm(hidden)
        q, k, v = (p(x).reshape(1, n, h, HEAD).transpose(0, 2, 1, 3)
                   for p, h in ((a.q_proj, HEADS), (a.k_proj, KV_HEADS), (a.v_proj, KV_HEADS)))
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale, mask=mask)
        hidden = hidden + a.o_proj(y.transpose(0, 2, 1, 3).reshape(1, n, -1))
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class RecurrentLayer:
    """A recurrent sublayer with what stands around it: the start of the loops
    before, a feed-forward or the end of a loop after."""
    is_linear = True

    def __init__(self, parts):
        self.parts = parts

    def __call__(self, hidden, mask=None, cache=None):
        state = [None, None] if cache is None else cache
        for part in self.parts:
            hidden = part(hidden, state)
        return hidden


class Seams:
    """Where the loops start, join and end. Inside a loop the activations travel
    with the state the loop started from and the output of the opening layers."""

    def __init__(self, w, conditions):
        self.w, s = w, "model.loop_seam."
        head = lambda name, c: w.linear(s + name, c).astype(mx.float16)
        self.vectors = [(1 + head("entry_gamma", c), head("entry_beta", c), head("input_mix", c),
                         (1. if n == 0 else 0.) + head("exit_gate", c)) for n, c in enumerate(conditions)]
        self.alpha = nn.softplus(w.t["model.state_update.base_alpha_raw"].astype(mx.float32)).astype(mx.float16)
        mx.eval(self.vectors, self.alpha)

    def open(self, h, _):
        return mx.concatenate([h + h, h, h], axis=-1)

    def _state(self, hidden, loop):
        x, state, first = mx.split(hidden, 3, axis=-1)
        beta = mx.sigmoid(self.w.linear("model.state_update.proj", state + first)) * self.alpha
        return state + self.vectors[loop][3] * (beta * (x - state)), first

    def turn(self, loop):
        def join(hidden, _):
            state, first = self._state(hidden, loop)
            scale, shift, mix, _ = self.vectors[loop + 1]
            x = mx.fast.rms_norm(state + first, self.w.t["model.loop_seam.entry_norm.weight"], EPS)
            return mx.concatenate([scale * x + shift + mix * first, state, first], axis=-1)
        return join

    def close(self, loop):
        return lambda hidden, _: self._state(hidden, loop)[0]


class Dory:
    """The interface of an MLX-LM model that Session uses, with the loops
    unrolled in `layers`."""
    draft = None            # a Draft, if its weights are there

    def __init__(self, tensors, spec, loops=LOOPS):
        if not 1 <= loops <= 4:
            raise ValueError("Dory fa da 1 a 4 giri")
        self.w = w = Weights(tensors, spec["bits"])
        self.loops, kinds = loops, spec["kinds"]
        w.kinds = {f"model.layers.{i}.": kind for i, kind in enumerate(kinds)}
        conditions = [self._condition((n + 1) / loops, loops / 4) for n in range(loops)]
        seams = Seams(w, conditions)
        first, last = spec["loop"]
        order = [(i, None) for i in range(first)] + [(seams.open, None)]
        for n in range(loops):
            order += [(i, n) for i in range(first, last)]
            order += [(seams.turn(n) if n + 1 < loops else seams.close(n), None)]
        order += [(i, loops - 1) for i in range(last, len(kinds))]
        self.layers, parts, vectors = [], [], {}
        for i, n in order:
            # A mixer, or the start of the loops, begins a layer.
            if parts and (i == seams.open or not callable(i) and kinds[i] != "mlp" and parts != [seams.open]):
                self._layer(parts)
                parts = []
            if i == seams.open:
                self.opening = len(self.layers)     # layers before the loops
            if callable(i):
                parts.append(i)
                continue
            if n is not None and (i, n) not in vectors:
                vectors[i, n] = self._vectors(i, conditions[n])
            parts.append(Part(w, i, vectors.get((i, n)), SIZE * (3 if first <= i < last else 1)))
        self._layer(parts)
        mx.eval(vectors)
        # The heads that made the vectors have done their work.
        spent = re.compile(r"loop_conditioner\.|loop_conditioning\.(\w+_head|adapter_gate)\.|"
                           r"loop_seam\.(entry_gamma|entry_beta|exit_gate|input_mix)\.")
        for name in [k for k in w.t if spent.search(k)]:
            del w.t[name]
        self.args = SimpleNamespace(
            hidden_size=3 * SIZE, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD,
            vocab_size=w.t["model.embed_tokens.weight"].shape[0], num_hidden_layers=len(self.layers),
            max_position_embeddings=spec["context"], tie_word_embeddings=False)
        self.model = SimpleNamespace(
            embed_tokens=w.embed, layers=self.layers,
            norm=lambda h: mx.fast.rms_norm(h, w.t["model.norm_f.weight"], EPS))

    def lm_head(self, hidden):
        return self.w.linear("lm_head", hidden)

    def watch(self):
        """From now on remember what the recurrent layers read, for cut()."""
        self.w.trace = []

    def cut(self, rows=None):
        """Put the recurrent states where they were after the first `rows` tokens
        of the pass being watched: only the states are computed again, not the
        layers. None: all the tokens were right."""
        trace, self.w.trace = self.w.trace, None
        if rows is None:
            return
        for state, inputs, read, matrix in trace:
            state[0] = mx.contiguous(inputs[:, rows:rows + CONV - 1])
            state[1] = gated_delta_kernel(*(x[:, :rows * STEPS] for x in read), matrix)[1]
        mx.eval([s for state, *_ in trace for s in (state[0], state[1])])

    def _layer(self, parts):
        """One layer of the unrolled model: a mixer and what goes with it."""
        kinds = [self.w.kinds[p.at] for p in parts if isinstance(p, Part)]
        if kinds == ["full_attention", "mlp"] and len(parts) == 2:
            self.layers.append(AttentionLayer(*parts))
        elif kinds in (["linear_attention"], ["linear_attention", "mlp"]):
            self.layers.append(RecurrentLayer(parts))
        else:
            raise ValueError("Disposizione degli strati di Dory non prevista")

    def _condition(self, progress, budget):
        half = CLOSING // 2
        turns = mx.exp(-math.log(100.) * mx.arange(half) / half) * 100
        wave = lambda x: mx.concatenate([mx.cos(x * turns), mx.sin(x * turns)])
        x = mx.concatenate([wave(progress), wave(budget)])
        x = nn.silu(self.w.linear("model.loop_conditioner.mlp.0", x))
        return self.w.linear("model.loop_conditioner.mlp.2", x)

    def _vectors(self, i, condition):
        head = lambda name: self.w.linear(f"model.layers.{i}.loop_conditioning.{name}", condition).astype(mx.float16)
        return 1 + head("gamma_head"), head("beta_head"), head("adapter_gate"), 1 + head("gate_head")


class _Row:
    """Keys and values of one layer of the session, with the draft's own rows
    written after them. The session overwrites those rows at its next pass."""

    def __init__(self, whole, at):
        self.whole, self.at = whole, at

    def update_and_fetch(self, k, v):
        end = self.at + k.shape[2]
        for a, x in zip(self.whole, (k[0], v[0])):
            a[:, self.at:end] = x
        self.at = end
        return tuple(a[None, :, :end] for a in self.whole[:2])


class Draft:
    """One loop with coarser weights proposes the next tokens, the whole model
    checks them all in one pass. The idea is SelfDraft's (jayyun98 on Hugging
    Face, docs/licenze/dory2.txt).

    Here the draft has no memory of its own: at every proposal it starts from the
    states and from the keys and values of the last loop of the whole model. It
    never reads the prompt, takes no RAM for the conversation, and is right
    more often than with states of its own (results/dory-31dec/sincrona.py)."""
    ENOUGH = .5             # stop when all the proposals together are less likely

    def __init__(self, path):
        self.model = _build(Path(path), 1)[0]

    def propose(self, session, token, width, stops=(), pick=None, place=0):
        """`pick`, `place`: as in speculative.py. A draw uses for each token the
        noise the check will use, so that the two agree far more often."""
        whole = session.pipeline.lend(width) if session.pipeline and width else None
        if whole is None:
            return []
        model, layers = self.model, session.model.layers
        skip, row, caches = len(layers) - len(model.layers), 0, []
        number = {n: i for i, n in enumerate(n for n in range(len(layers)) if n not in session.recurrent)}
        for i in range(len(model.layers)):
            n = i if i < model.opening else i + skip
            caches.append(list(session.recurrent[n].cache) if n in session.recurrent
                          else _Row(whole[number[n]], session.cache.positions[0]))
        out, sure = [], 1.
        while len(out) < width:
            hidden = model.model.embed_tokens(mx.array([[token]]))
            for layer, cache in zip(model.layers, caches):
                hidden = layer(hidden, cache=cache)
            y = model.lm_head(model.model.norm(hidden))[0, 0].astype(mx.float32)
            best, p = mx.argmax(y), mx.softmax(y)
            chosen, chance = mx.stack([best.astype(mx.float32), p[best]]).tolist()
            token = pick(y, place + len(out)) if pick else int(chosen)
            sure *= chance
            if token in stops:
                break
            out.append(token)
            if sure < self.ENOUGH:
                break
        return out


def convert(source, dest, bits=8):
    """NVIDIA's checkpoint, or one with its names, as this module reads it."""
    source, dest = Path(source), Path(dest)
    spec = json.loads((source / "config.json").read_text())
    kinds = spec.get("layer_types") or spec.get("block_types")
    want = dict(hidden_size=SIZE, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD,
                linear_num_householder=STEPS, linear_num_value_heads=VALUES, linear_num_key_heads=KEYS,
                linear_value_head_dim=VALUE, linear_key_head_dim=KEY, linear_conv_kernel_dim=CONV, loop_input_mixing=True,
                loop_conditioning_max_loops=4, loop_conditioning_hidden_size=CLOSING, hidden_act="relu2")
    wrong = [k for k, v in want.items() if spec.get(k) != v]
    if spec.get("model_type") != "dory2" or not kinds or wrong:
        raise ValueError(f"Non è un Dory2.0 4B: {wrong}")
    dest.mkdir(mode=0o700)
    shard, held = 0, {}
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    for file in sorted(set(index.values())):
        tensors = mx.load(str(source / file))
        for name in sorted(tensors):
            x = tensors.pop(name)
            if name.endswith("conv1d.weight"):
                x = x.swapaxes(1, 2)
            exact = name.endswith(("A_log", "dt_bias"))
            # What tells the loops apart is small and delicate: left as it is.
            small = x.ndim != 2 or x.shape[-1] == CLOSING and "up_proj" not in name or "loop_conditioner" in name
            if bits < 16 and not small:
                w, scales, biases = mx.quantize(x.astype(mx.float32), group_size=64,
                                                bits=8 if "loop_" in name or "state_update" in name else bits)
                base = name.removesuffix(".weight")
                new = {name: w, base + ".scales": scales.astype(mx.float16), base + ".biases": biases.astype(mx.float16)}
            else:
                new = {name: x.astype(mx.float32 if exact else mx.float16)}
            mx.eval(list(new.values()))
            held.update(new)
            if sum(v.nbytes for v in held.values()) > 1 << 29:
                mx.save_safetensors(str(dest / f"weights-{shard:03}.safetensors"), held)
                shard, held = shard + 1, {}
    mx.save_safetensors(str(dest / f"weights-{shard:03}.safetensors"), held)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "origine.txt"):
        if (source / name).is_file():
            shutil.copyfile(source / name, dest / name)
    first = spec["n_input_layers"]
    (dest / "config.json").write_text(json.dumps(dict(
        model_type=KIND, bits=bits, kinds=kinds, loop=[first, first + spec["n_recurrent_layers"]],
        context=spec["max_position_embeddings"]), indent=2))


def load(path, loops=LOOPS):
    """With the weights at 4 bits next to `path`, in a folder with the same name
    and "-4bit", the model gets its Draft."""
    from mlx_lm.utils import load_tokenizer
    path = Path(path)
    model = _build(path, loops)[0]
    beside = path.with_name(path.name + "-4bit")
    if loops > 1 and (beside / "config.json").is_file():
        model.draft = Draft(beside)
    tok = load_tokenizer(path, tokenizer_config_extra={"trust_remote_code": False}, eos_token_ids=list(EOS))
    return model, tok


def _build(path, loops):
    spec = json.loads((path / "config.json").read_text())
    if spec.get("model_type") != KIND:
        raise ValueError("Serve un Dory convertito con python -m ssd_kv.dory")
    tensors = {}
    for shard in sorted(path.glob("weights-*.safetensors")):
        tensors.update(mx.load(str(shard)))
    model = Dory(tensors, spec, loops)
    mx.eval(list(model.w.t.values()))
    return model, spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara i pesi di Dory2.0 4B per Orion")
    parser.add_argument("source", type=Path)
    parser.add_argument("--dest", type=Path, default=Path(".models/dory"))
    parser.add_argument("--bits", type=int, default=8, choices=(4, 6, 8, 16))
    args = parser.parse_args()
    mx.set_cache_limit(128 << 20)
    convert(args.source, args.dest, args.bits)

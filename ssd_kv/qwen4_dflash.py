"""DFlash-2 drafts for Qwen4-35B-A3B (RadixArk, Apache-2.0), checked by Qwen4.verify.

Same network as dflash.Draft with three differences: BF16 Safetensors instead
of GGUF, a causal block (a shorter block gives the same first proposals), and
target features taken after the hyper-connection mix that feeds attention, in
the layer after each one listed by the checkpoint. References: the model card
and config.json, and llama.cpp fork 92dac8bff (LLAMA_LAYER_INPUT_ATTN_MIX).

The draft only proposes. A missing or stale context lowers the number of
accepted tokens and never changes the text.
"""
from functools import partial
import copy
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from .dflash import Draft as Block

NAMES = {
    "candidate_selector.hidden_projection": "selector_hidden",
    "candidate_selector.predecessor_codebook": "selector_predecessor",
    "candidate_selector.successor_codebook": "selector_successor",
    "fc": "fc", "hidden_norm": "enc.output_norm", "norm": "output_norm",
    "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection": "attn_conv_proj",
    "mlp_conv.base_kernel": "ffn_conv_base", "mlp_conv.kernel_projection": "ffn_conv_proj",
    "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
}


def rename(key):
    key = key.removesuffix(".weight")
    if key.startswith("layers."):
        _, layer, rest = key.split(".", 2)
        return f"blk.{layer}.{NAMES[rest]}"
    return NAMES[key]


def _pair(x, dynamic, base, *, side):
    """Causal two-tap convolution. Broadcast the group weights in the
    addition instead of copying each one across the group first."""
    n, width = x.shape
    groups = dynamic.shape[1] // 4
    coeff = dynamic.reshape(n, 2, 2, groups)[:, side]
    w = (coeff[..., None] + base[side].reshape(2, groups, -1)).reshape(n, 2, width)
    shifted = mx.concatenate([mx.zeros_like(x[:1]), x[:-1]])
    return w[:, 0] * x + w[:, 1] * shifted


_pairs = tuple(mx.compile(partial(_pair, side=i)) for i in (0, 1))


class Draft(Block):
    causal = True
    LOOK = 3        # most passes verify two or three proposals
    traditional = False
    bits = 8

    def __init__(self, folder, target):
        folder = Path(folder)
        c = json.loads((folder / "config.json").read_text())
        d = c["dflash_config"]
        if (c.get("architectures") != ["DFlash2DraftModel"] or not c.get("is_causal")
                or c["hidden_size"] != 2048 or c["vocab_size"] != 248320
                or c["rope_theta"] != c["rope_parameters"]["rope_theta"]
                or d["output_multiplier"] != 1.0 or d["final_logit_softcapping"] is not None):
            raise ValueError("Bozza DFlash-2 non compatibile con Qwen4-35B-A3B")
        self.layers, self.dim = c["num_hidden_layers"], c["hidden_size"]
        self.heads, self.kv_heads = c["num_attention_heads"], c["num_key_value_heads"]
        self.head_dim, self.eps = c["head_dim"], c["rms_norm_eps"]
        self.base, self.window = float(c["rope_theta"]), c["sliding_window"]
        self.block, self.mask_token = d["block_size"], d["mask_token_id"]
        self.kernel, self.group = d["conv_kernel_size"], d["conv_group_size"]
        self.top_k = d["selector_top_k"]
        # The checkpoint lists the blocks whose output it reads.
        self.targets = [i + 1 for i in d["target_layer_ids"]]
        self.layers_read = frozenset(self.targets)
        self.weights = target.weights
        self.q, self.vec = {}, {}
        for key, w in mx.load(str(folder / "model.safetensors")).items():
            name = rename(key)
            if w.ndim == 2 and "selector_p" not in name and "selector_s" not in name:
                self.q[name] = mx.quantize(w.astype(mx.float16), group_size=64, bits=self.bits)
                mx.eval(self.q[name])
            else:
                self.vec[name] = w if w.ndim == 2 else w.astype(mx.float32)
                mx.eval(self.vec[name])
            del w
        self.nbytes = (sum(v.nbytes for v in self.vec.values())
                       + sum(t.nbytes for v in self.q.values() for t in v))
        self.reset()

    def sibling(self):
        """The same weights for another conversation, with its own context."""
        other = copy.copy(self)
        other.reset()
        return other

    def reset(self):
        super().reset()
        self.pending, self.pending_end = [], 0

    def _conv(self, x, dynamic, base, side):
        if self.kernel == 2 and len(x) > 1:
            return _pairs[side](x, dynamic, base)
        return super()._conv(x, dynamic, base, side)

    def _mm(self, name, x):
        w, s, b = self.q[name]
        return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=self.bits)

    def _embed(self, tokens):
        return self.weights.embedding("token_embd", tokens)

    def _logits(self, hidden):
        # Keep the rows together from the network to the packed output head.
        return self.weights.matrows("output", hidden.astype(mx.float16)).astype(mx.float32)

    def _candidates(self, logits):
        # A token in the top k belongs to one of the k blocks with highest
        # maxima. Keep vocabulary order for tied scores on Metal.
        n, vocab = logits.shape
        k, width = self.top_k, 128
        if vocab % width or vocab <= k * width:
            return super()._candidates(logits)
        blocks = logits.reshape(n, -1, width)
        groups = mx.sort(super()._candidates(mx.max(blocks, axis=2)), axis=1)
        subset = mx.take_along_axis(blocks, groups[:, :, None], axis=1)
        local = super()._candidates(subset.reshape(n, -1))
        base = mx.take_along_axis(groups, local // width, axis=1)
        return base * width + local % width

    # -- context -------------------------------------------------------------
    def last(self, tiles):
        """The rows of a long prompt that the sliding window can still see."""
        kept, size = [], 0
        for x in reversed(tiles):
            kept.insert(0, x[-(self.window - size):])
            size += len(kept[0])
            if size == self.window:
                break
        out = mx.contiguous(mx.concatenate(kept).astype(mx.float16))
        mx.eval(out)
        return out

    def note(self, start, taps):
        """Features of the tokens kept at `start`. They enter the draft's
        context when it is next needed."""
        rows = mx.concatenate(taps, axis=1).astype(mx.float16)
        end = self.pending_end if self.pending else self.kv_end
        if start != end:
            self.flush()
            self._keep(start)
        self.pending.append((start, rows))
        self.pending_end = start + len(rows)
        if sum(len(r) for _, r in self.pending) >= 64:
            self.flush()

    def _keep(self, end):
        """Forget what follows `end` (a rewound conversation) or, if the
        context would have a hole, all of it."""
        drop = self.kv_end - end
        n = 0 if self.kv[0] is None else self.kv[0][0].shape[2]
        if 0 <= drop < n:
            self.kv = [(k[:, :, :n-drop], v[:, :, :n-drop]) for k, v in self.kv]
            self.kv_end = end
        else:
            self.kv, self.kv_end = [None] * self.layers, 0

    def flush(self):
        if self.pending:
            start = self.pending[0][0]
            rows = mx.concatenate([r for _, r in self.pending])
            self.pending = []
            # The next forward pass depends on these arrays. Let its CPU
            # setup and embedding read overlap the GPU projections.
            self.inject(rows, start, wait=False)

    # -- proposals -----------------------------------------------------------
    def chain(self, anchor, start, n, worth=None):
        """Up to n tokens after `anchor`, and how sure the selector is of each.
        The output matrix costs more than the network: with `worth` it reads
        the first LOOK positions, and the others only if worth(sure) says so."""
        self.flush()
        n = min(n, self.block - 1)
        if n < 1 or self.kv_end != start:
            return [], []
        before, tokens, sure, j = mx.array([anchor] * self.top_k), [], [], 0
        # The convolutions and attention are causal. Pay for the rest of the
        # block only when the first positions justify a second projection.
        first = min(n, self.LOOK) if worth else n
        for end in (first, n):
            if tokens and (first == n or not worth(sure)):
                break
            part = self._forward([anchor] + [self.mask_token] * end, start)[1 + len(tokens):]
            cand, scores = self._choices(part, before)
            for ids, table in zip(cand, scores):
                row = table[j]
                j = int(np.argmax(row))
                tokens.append(int(ids[j]))
                sure.append(float(1 / np.exp(row - row[j]).sum()))
            before = mx.array(cand[-1])
        return tokens, sure


def attach(session, folder=Path(".models/qwen4-dflash2")):
    """Give a Qwen4 session the draft if it was downloaded. Its memory comes
    out of the same budget: the expert cache measures the whole process."""
    folder = Path(folder)
    if session.bank and all((folder / f).is_file() for f in ("config.json", "model.safetensors")):
        session.draft = Draft(folder, session)
    return session

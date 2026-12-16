"""Independent session, no mutation or global monkey-patching of MLX-LM."""
import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import ArraysCache

from .attention import exact
from .cache import PagedKV
from .model import full_layers, logits, validate


class Session:
    def __init__(self, model, context_limit=None, **options):
        validate(model)
        self.model = model
        layers = full_layers(model)
        self.recurrent = {i: ArraysCache(size=2) for i, layer in enumerate(model.layers)
                          if getattr(layer, "is_linear", False)}
        a = layers[0].self_attn
        context = model.args.max_position_embeddings
        if context_limit is not None:
            if not 0 < context_limit <= context:
                raise ValueError("Limite di contesto fuori finestra")
            context = context_limit
        self.cache = PagedKV(len(layers), model.args.num_key_value_heads, a.head_dim,
                             context=context, **options)
        self.closed = False

    def prefill(self, ids):
        """Read out the vocabulary only once, after the last prompt chunk."""
        if not ids:
            raise ValueError("Prefisso vuoto")
        last = len(ids)
        p = self.cache.page
        for start in range(0, last, p):
            y = self.step(ids[start:start+p], readout=start+p >= last)
        return y

    def step(self, ids, *, decode=False, readout=True):
        if self.closed:
            raise RuntimeError("Sessione chiusa")
        n = len(ids)
        if decode and n != 1:
            raise ValueError("Decode accetta un solo token")
        self.cache.check_step(n)
        pos = self.cache.positions[0]
        if min(ids) < 0 or max(ids) >= self.model.args.vocab_size:
            raise ValueError("ID token non valido")
        try:
            hidden = self.model.model.embed_tokens(mx.array([ids]))
            i = 0
            for number, layer in enumerate(self.model.layers):
                if number in self.recurrent:
                    hidden = layer(hidden, cache=self.recurrent[number])
                    continue
                a = layer.self_attn
                x = layer.input_layernorm(hidden)

                h = self.model.args.num_attention_heads
                kv = self.model.args.num_key_value_heads
                q = a.q_proj(x).reshape(1, n, h, -1)
                k = a.k_proj(x).reshape(1, n, kv, -1)
                v = a.v_proj(x).reshape(1, n, kv, -1).transpose(0, 2, 1, 3)[0]
                gate = None
                if self.recurrent:
                    q, gate = mx.split(q, 2, axis=-1)
                    q, k = a.q_norm(q), a.k_norm(k)
                q = a.rope(q.transpose(0, 2, 1, 3), offset=pos)[0]
                k = a.rope(k.transpose(0, 2, 1, 3), offset=pos)[0]
                mx.eval(q, k, v)
                pages = self.cache.blocks(i, query=q if decode else None)
                out = exact(q, k, v, pages, a.scale)
                self.cache.append(i, np.asarray(k), np.asarray(v))
                i += 1
                out = out.transpose(1, 0, 2).reshape(1, n, -1)
                if gate is not None:
                    out = out * mx.sigmoid(gate.reshape(1, n, -1))
                hidden = hidden + a.o_proj(out)
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
                mx.eval(hidden)
                del k, v, q, out
            if not readout:
                if not mx.all(mx.isfinite(hidden)).item():
                    raise FloatingPointError("Stato non finito")
                return None
            y = logits(self.model, self.model.model.norm(hidden))
            mx.eval(y)
            if not mx.all(mx.isfinite(y)).item():
                raise FloatingPointError("Logits non finiti")
            return y
        except BaseException:
            # A partial step cannot be resumed with a different layer offset.
            self.close()
            raise

    def close(self):
        if not self.closed:
            self.closed = True
            self.recurrent.clear()
            self.cache.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

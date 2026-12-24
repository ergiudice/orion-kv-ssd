"""Setaccio (ModernBERT cross-encoder, 135M, Italian) in MLX: rotary, every third layer global,
the others on a 128-token window, GeGLU, no biases, mean pooling over the real tokens."""
import glob, json
from pathlib import Path
import mlx.core as mx, mlx.nn as nn, numpy as np
SET = Path(glob.glob(".models/context/hf/hub/models--enricollen--setaccio*/snapshots/*")[0])

class Layer(nn.Module):
    def __init__(s, c, i):
        super().__init__(); d, s.h = c["hidden_size"], c["num_attention_heads"]
        s.first = i == 0        # the first layer has no attention norm: the embeddings are already normalised
        s.window = None if c["layer_types"][i] == "full_attention" else c["local_attention"] // 2
        s.theta = c["rope_parameters"][c["layer_types"][i]]["rope_theta"]
        if not s.first: s.attn_norm = nn.LayerNorm(d, eps=c["norm_eps"], bias=False)
        s.Wqkv, s.Wo = nn.Linear(d, 3*d, bias=False), nn.Linear(d, d, bias=False)
        s.mlp_norm = nn.LayerNorm(d, eps=c["norm_eps"], bias=False)
        s.Wi, s.mlp_Wo = nn.Linear(d, 2*c["intermediate_size"], bias=False), nn.Linear(c["intermediate_size"], d, bias=False)
        s.rope = nn.RoPE(d // s.h, traditional=False, base=s.theta)
    def __call__(s, x, pad):
        B, L, d = x.shape
        q, k, v = mx.split(s.Wqkv(x if s.first else s.attn_norm(x)), 3, axis=-1)
        f = lambda y: y.reshape(B, L, s.h, -1).transpose(0, 2, 1, 3)
        q, k, v = s.rope(f(q)), s.rope(f(k)), f(v)
        m = pad
        if s.window is not None:
            i = mx.arange(L); m = m & (mx.abs(i[:, None] - i[None]) <= s.window)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d//s.h)**-.5,
                                                 mask=mx.where(m, 0.0, -1e9).astype(x.dtype))
        x = x + s.Wo(a.transpose(0, 2, 1, 3).reshape(B, L, d))
        up, gate = mx.split(s.Wi(s.mlp_norm(x)), 2, axis=-1)
        return x + s.mlp_Wo(nn.gelu(up) * gate)

class Setaccio(nn.Module):
    def __init__(s, c):
        super().__init__(); d = c["hidden_size"]
        s.tok = nn.Embedding(c["vocab_size"], d); s.norm = nn.LayerNorm(d, eps=c["norm_eps"], bias=False)
        s.layers = [Layer(c, i) for i in range(c["num_hidden_layers"])]
        s.final_norm = nn.LayerNorm(d, eps=c["norm_eps"], bias=False)
        s.head_dense = nn.Linear(d, d, bias=False); s.head_norm = nn.LayerNorm(d, eps=c["norm_eps"], bias=False)
        s.classifier = nn.Linear(d, 1)
    def __call__(s, ids, mask):
        x = s.norm(s.tok(ids)); pad = mask[:, None, None, :]
        for l in s.layers: x = l(x, pad)
        x = s.final_norm(x)
        w = mask[..., None].astype(x.dtype)             # mean over the real tokens
        x = (x * w).sum(1) / w.sum(1)
        return s.classifier(s.head_norm(nn.gelu(s.head_dense(x))))[:, 0]

def load(dtype=mx.float32):
    c = json.loads((SET/"config.json").read_text()); m = Setaccio(c)
    W = {}
    for k, v in mx.load(str(SET/"model.safetensors")).items():
        k = (k.replace("model.embeddings.tok_embeddings", "tok").replace("model.embeddings.norm", "norm")
              .replace("model.final_norm", "final_norm").replace("model.layers.", "layers.")
              .replace("head.dense", "head_dense").replace("head.norm", "head_norm")
              .replace("mlp.Wo", "mlp_Wo").replace("mlp.Wi", "Wi").replace("attn.", ""))
        W[k] = v
    m.load_weights(list(W.items())); m.set_dtype(dtype); m.eval(); mx.eval(m.parameters()); return m

def tokenizer(limit=512):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(SET/"tokenizer.json")); t.enable_truncation(limit, strategy="only_second"); t.no_padding(); return t

def batch(tok, pairs):
    e = [x.ids for x in tok.encode_batch([(q[:800], t) for q, t in pairs])]; n = min(512, -(-max(map(len, e))//32)*32)
    ids = np.zeros((len(e), n), np.int32); ids[:] = 1          # [PAD] = 1
    for i, x in enumerate(e): ids[i, :len(x)] = x[:n]
    return mx.array(ids), mx.array(ids != 1)

def score(m, tok, pairs, size=16):
    out = [0.0]*len(pairs); order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
    for a in range(0, len(order), size):
        k = order[a:a+size]
        for i, v in zip(k, m(*batch(tok, [pairs[i] for i in k])).astype(mx.float32).tolist()): out[i] = v
    return out

if __name__ == "__main__":
    # the three pairs of the model card, expected 0.93, 0.33, 0.14 after the sigmoid
    q = "Entro quanti giorni si può recedere da un contratto concluso online?"
    D = ["Il consumatore dispone di un periodo di quattordici giorni per recedere da un contratto a distanza o negoziato fuori dei locali commerciali senza dover fornire alcuna motivazione.",
         "Il contratto è l'accordo di due o più parti per costituire, regolare o estinguere tra loro un rapporto giuridico patrimoniale.",
         "La Torre di Pisa è il campanile della cattedrale di Santa Maria Assunta, nella piazza del Duomo di Pisa."]
    s = score(load(), tokenizer(), [(q, d) for d in D])
    print("logits", [round(x, 3) for x in s], "| sigmoid", [round(1/(1+np.exp(-x)), 2) for x in s])

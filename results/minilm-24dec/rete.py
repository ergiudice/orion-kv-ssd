"""XLM-RoBERTa cross-encoder in MLX: MiniLM (from its ONNX file) and bge-reranker-v2-m3."""
import glob, math
from pathlib import Path
import mlx.core as mx, mlx.nn as nn, numpy as np
MINI = Path(glob.glob(".models/context/hf/hub/models--cross-encoder*/snapshots/*")[0])
MEM = Path(".models/context/memoria/model.onnx")
BGE = Path(glob.glob(str(Path.home()/".cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3/snapshots/*"))[0])

class Layer(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4)); s.n1 = nn.LayerNorm(d, eps=1e-5)
        s.up, s.down = nn.Linear(d, 4*d), nn.Linear(4*d, d); s.n2 = nn.LayerNorm(d, eps=1e-5)
    def __call__(s, x, m, drop):
        B, L, d = x.shape; f = lambda y: y.reshape(B, L, s.h, -1).transpose(0, 2, 1, 3)
        a = mx.fast.scaled_dot_product_attention(f(s.q(x)), f(s.k(x)), f(s.v(x)), scale=(d//s.h)**-.5, mask=m)
        x = s.n1(x + drop(s.o(a.transpose(0, 2, 1, 3).reshape(B, L, d))))
        return s.n2(x + drop(s.down(nn.gelu(s.up(x)))))

class Cross(nn.Module):
    def __init__(s, vocab, d, h, n, pos=514):
        super().__init__()
        s.words, s.pos, s.kind = nn.Embedding(vocab, d), nn.Embedding(pos, d), mx.zeros((1, d))
        s.norm = nn.LayerNorm(d, eps=1e-5); s.layers = [Layer(d, h) for _ in range(n)]
        s.dense, s.out = nn.Linear(d, d), nn.Linear(d, 1); s.drop = nn.Dropout(0.1)
    def __call__(s, ids, mask):
        # padding on the right, token 1; positions start from 2
        x = s.drop(s.norm(s.words(ids) + s.pos(mx.arange(2, ids.shape[1]+2))[None] + s.kind))
        m = mx.where(mask[:, None, None, :], 0.0, -1e9).astype(x.dtype)
        for l in s.layers: x = l(x, m, s.drop)
        return s.out(s.drop(mx.tanh(s.dense(s.drop(x[:, 0])))))[:, 0]

NAMES = {"attention.self.query": "q", "attention.self.key": "k", "attention.self.value": "v", "attention.output.dense": "o",
         "attention.output.LayerNorm": "n1", "intermediate.dense": "up", "output.dense": "down", "output.LayerNorm": "n2"}
def rename(k):
    k = k.replace("roberta.", "")
    if k.startswith("encoder.layer."):
        _, _, i, rest = k.split(".", 3); a, b = rest.rsplit(".", 1); return f"layers.{i}.{NAMES[a]}.{b}"
    return {"embeddings.word_embeddings.weight": "words.weight", "embeddings.position_embeddings.weight": "pos.weight",
            "embeddings.token_type_embeddings.weight": "kind"}.get(k, k.replace("embeddings.LayerNorm", "norm").replace("classifier.dense", "dense").replace("classifier.out_proj", "out"))

def onnx_weights(path, provenance=False):
    b = open(path, "rb").read()
    def var(i):
        r = s = 0
        while True:
            c = b[i]; i += 1; r |= (c & 127) << s; s += 7
            if c < 128: return r, i
    def fields(i, e):
        while i < e:
            k, i = var(i); t = k & 7
            if t == 0: v, i = var(i); yield k >> 3, v
            else:
                n, i = var(i) if t == 2 else ({5: 4, 1: 8}[t], i); yield k >> 3, (i, i+n); i += n
    T, nodes, where = {}, [], {}
    graph = next(v for k, v in fields(0, len(b)) if k == 7)
    for k, v in fields(*graph):
        if k == 1:
            f = list(fields(*v)); nodes.append(([b[slice(*x)].decode() for q, x in f if q == 1], [b[slice(*x)].decode() for q, x in f if q == 2], next((b[slice(*x)].decode() for q, x in f if q == 3), "")))
        if k == 5:
            dims, name, raw, typ = [], "", None, 0
            for q, x in fields(*v):
                if q == 1:
                    if isinstance(x, tuple):
                        i, e = x
                        while i < e: d, i = var(i); dims.append(d)
                    else: dims.append(x)
                if q == 2: typ = x
                if q == 8: name = b[slice(*x)].decode()
                if q == 9: raw = x
            if typ == 1:
                T[name] = np.frombuffer(b, np.float32, (raw[1]-raw[0])//4, raw[0]).reshape(dims)
                where[name] = raw
    # MatMul weights lost their names: the bias added next tells which they are.
    out = {k: v for k, v in T.items() if "::" not in k and not k.startswith(("onnx", "/"))}
    From = {k: (k, False) for k in out}
    made = {o: ins for ins, o_, _ in nodes for o in o_}
    for ins, _, _ in nodes:
        for bias in ins:
            if bias.endswith(".bias") and bias in T:
                w = bias[:-4]+"weight"
                if w in out: continue
                for other in ins:
                    if other in made:
                        cand = [x for x in made[other] if x in T and T[x].ndim == 2]
                        if cand: out[w] = T[cand[0]].T; From[w] = (cand[0], True)
    return (out, From, where, b) if provenance else out

def write_onnx(path, source, weights):
    """Same graph, trained values: every initializer keeps its place, dtype and shape."""
    _, From, where, b = onnx_weights(source, provenance=True)
    data = bytearray(b)
    for name, (origin, moved) in From.items():
        v = weights.get(rename(name))
        if v is None: continue
        v = np.asarray(v, np.float32)
        v = v.T if moved else v
        start, end = where[origin]
        assert v.nbytes == end - start, (name, v.shape)
        data[start:end] = np.ascontiguousarray(v).tobytes()
    Path(path).write_bytes(bytes(data))

def load(which, dtype=mx.float32):
    if which == "mini" or which == "memoria":
        W = onnx_weights(MINI/"onnx/model.onnx" if which == "mini" else MEM); m = Cross(250002, 384, 12, 12)
        W = {rename(k): mx.array(v) for k, v in W.items()}
    else:
        W = {rename(k): v for k, v in mx.load(str(BGE/"model.safetensors")).items() if "position_ids" not in k}; m = Cross(250002, 1024, 16, 24, 8194)
    m.load_weights(list(W.items())); m.set_dtype(dtype); m.eval(); mx.eval(m.parameters()); return m

def tokenizer(which="mini", limit=512):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str((MINI if which == "mini" else BGE)/"tokenizer.json")); t.enable_truncation(limit, strategy="only_second"); t.no_padding(); return t

def batch(tok, pairs):
    e = [x.ids for x in tok.encode_batch([(q[:800], t) for q, t in pairs])]; n = max(map(len, e)); n = min(512, -(-n//32)*32)
    ids = np.ones((len(e), n), np.int32)
    for i, x in enumerate(e): ids[i, :len(x)] = x[:n]
    return mx.array(ids), mx.array(ids != 1)

def score(m, tok, pairs, size=32):
    out = [0.0]*len(pairs); order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
    for a in range(0, len(order), size):
        k = order[a:a+size]; y = m(*batch(tok, [pairs[i] for i in k])); 
        for i, v in zip(k, y.astype(mx.float32).tolist()): out[i] = v
    return out

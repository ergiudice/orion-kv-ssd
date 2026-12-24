"""The MLX network must give the scores of the ONNX one."""
import sys, time; sys.path[:0] = ["results/minilm-24dec", "ssd_kv"]
from rete import *; from verifica import B, Q
import recall_worker as w
W = w.Models(); m, t = load("mini"), tokenizer()
P = [(Q[i][0], B[i % len(B)][0]+"\n"+B[i % len(B)][1]*(1+i % 9)) for i in range(40)]
a = [W.rank(q, [x])[0] for q, x in P]; b = score(m, t, P); print("max diff", max(abs(x-y) for x, y in zip(a, b)), a[:4])
m = load("bge", mx.float16); t0 = time.time(); print("bge", [round(x, 2) for x in score(m, tokenizer("bge"), P)[:6]], round(time.time()-t0, 2), "s per 40"); print(mx.get_active_memory()>>20, "MB")

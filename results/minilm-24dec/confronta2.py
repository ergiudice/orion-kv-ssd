import json, sys, time
from pathlib import Path
sys.path[:0] = [".", "results/minilm-24dec"]
import mlx.core as mx
import setaccio as S
from prova import report
R = Path("results/minilm-24dec"); D = json.load(open(R/"candidati.json")); out = json.load(open(R/"punteggi.json"))
name = sys.argv[1] if sys.argv[1:] else "setaccio"
m, tok = S.load(), S.tokenizer()
if name != "setaccio": m.load_weights(str(R/f"{name}.safetensors")); m.eval()
t0 = time.time(); out[name] = {k: [S.score(m, tok, [(e["q"], x) for x in e["texts"]]) for e in D[k]] for k in D}
print(name, "ms per domanda", round((time.time()-t0)*1000/sum(map(len, D.values()))))
report(name, out[name], D=D); json.dump(out, open(R/"punteggi.json", "w"))

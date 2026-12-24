"""Each candidate against the one in use, on the old questions (dev) and only at the end on the new ones."""
import json, sys, time
from pathlib import Path
sys.path[:0] = [".", "results/minilm-24dec"]
import mlx.core as mx
from rete import load, tokenizer, score
from prova import report
R = Path("results/minilm-24dec"); D = json.load(open(R/"candidati.json")); tok = tokenizer()
out = json.load(open(R/"punteggi.json"))
for f in sorted(R.glob("minilm-epoca*.safetensors")) + [None]:
    name = "attuale" if f is None else f.stem
    if name in out and name != "attuale":
        report(name, out[name], D=D); continue
    m = load("mini")
    if f: m.load_weights(str(f)); m.eval()
    t0 = time.time(); S = {k: [score(m, tok, [(e["q"], x) for x in e["texts"]]) for e in D[k]] for k in D}
    out[name] = S; report(name, S, D=D); del m
json.dump(out, open(R/"punteggi.json", "w"))

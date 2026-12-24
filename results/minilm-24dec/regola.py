"""Full pipeline with the real cap (at most 3 passages): which combination, and which threshold."""
import json, sys
from pathlib import Path
R = Path("results/minilm-24dec"); D = json.load(open(R/"candidati.json")); P = json.load(open(R/"punteggi.json")); J = json.load(open(R/"jev.json"))
def run(name, rule, model, show=("dev", "test")):
    line = [f"{name:38}"]
    for k in show:
        h = q = u = 0; pos = sum(bool(e["need"]) for e in D[k])
        for e, s, js in zip(D[k], P[model][k], J[k]):
            top = sorted(range(len(s)), key=lambda i: -s[i])[:4]
            keep = [i for i in top if rule(s[i], js.get(str(i), 0.0))][:3]
            h += any(i in e["good"] for i in keep); q += not e["need"] and not keep; u += sum(i not in e["good"] for i in keep)
        line.append(f"{k}: fonti {h}/{pos} silenzio {q}/{len(D[k])-pos} inutili {u}")
    print(*line, sep="  | ", flush=True)
run("attuale: MiniLM + JevStyle", lambda s, j: j >= (.15 if s >= -4 else .6), "attuale")
run("proposta severa, MiniLM vecchio", lambda s, j: s >= 0 or j >= .6, "attuale")
print()
for t in (2.0, 2.5, 3.0, 3.27, 3.5, 4.0):
    run(f"nuovo MiniLM da solo, soglia {t}", lambda s, j, t=t: s >= t, "minilm-epoca1", show=("dev",))
print()
for t in (2.0, 3.0, 3.27):
    for y in (.5, .6):
        run(f"nuovo MiniLM soglia {t} o JevStyle {y}", lambda s, j, t=t, y=y: s >= t or j >= y, "minilm-epoca1", show=("dev",))

import json, sys; sys.path[:0] = [".", "ssd_kv", "results/minilm-24dec"]
import recall_worker as w
D = json.load(open("results/minilm-24dec/candidati.json")); P = json.load(open("results/minilm-24dec/punteggi.json"))["mini"]
M = w.Models.__new__(w.Models); M.jev = None; out = {}
for k in D:
    out[k] = []
    for e, s in zip(D[k], P[k]):
        top = sorted(range(len(s)), key=lambda i: -s[i])[:4]
        out[k].append({i: M.judge(w.ASK, {"messaggio": e["q"][:2000], "passaggio": e["texts"][i]}) for i in top})
json.dump(out, open("results/minilm-24dec/jev.json", "w"))
for name, rule in {"attuale": lambda s, j: j >= (.15 if s >= -4 else .6), "severa": lambda s, j: s >= 0 or j >= .6}.items():
    for k in D:
        h = q = u = 0
        for e, s, js in zip(D[k], P[k], out[k]):
            keep = sorted((i for i in js if rule(s[i], js[i])), key=lambda i: -js[i])[:3]
            h += any(i in e["good"] for i in keep); q += not e["need"] and not keep; u += sum(i not in e["good"] for i in keep)
        pos = sum(bool(e["need"]) for e in D[k]); print(name, k, f"fonti {h}/{pos} silenzio {q}/{len(D[k])-pos} inutili {u}", flush=True)

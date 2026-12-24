"""Rank the index's candidates with each model. `dev` = the 70 old questions, `test` = the held-out ones."""
import contextlib, io, json, re, runpy, sys, tempfile, time
from pathlib import Path
sys.path[:0] = [".", "results/minilm-24dec", "results/memoria-24dec"]
from ssd_kv.memory import Memory, instruction
R = Path("results/minilm-24dec"); C = R/"candidati.json"
def build():
    from dati import PAST
    docs = [p for f in sorted(Path("docs").glob("*.md")) for p in re.split(r"\n\s*\n", f.read_text()) if len(p) > 200][:400]
    def collect(past, qs):
        m = Memory(tempfile.mkdtemp()+"/m", judge=lambda *a, **k: [])
        for i, p in enumerate(docs): m.add([dict(role="user", content="Rileggi questo paragrafo.\n"+p)], "Fatto.", at=1.69e9+i)
        for i, (q, a) in enumerate(past): m.add([dict(role="user", content=q)], a, at=1.7e9+86400*i)
        out = []
        for q, need in qs:
            c = [r[4] for r in m.search(q)]; good = [i for i, t in enumerate(c) if any(past[n][0][:60] in t for n in need)]
            out.append(dict(q=instruction(q), texts=c, good=good, need=len(need)))
        return out
    src = lambda f: open(f"results/memoria-24dec/{f}").read()
    import dati
    dev = []
    for extra in ([], ["3"]):
        ns = {}; s = src("nuove.py"); sys.argv = ["x", *extra]; exec(s[:s.index("docs = [")], ns); dev += collect(ns["ALL"], ns["Q"])
    for f in ("quarto.py", "quinto.py"):
        s = src(f); ns = {}; exec("from dati import PAST\n"+s[s.index("B = ["):s.index("m = Memory" if f == "quarto.py" else "src = Path")], ns)
        dev += collect(PAST+ns["B"], [(q, [] if n is None else [len(PAST)+n]) for q, n in ns["Q"]])
    import verifica
    json.dump(dict(dev=dev, test=collect(PAST+verifica.B, [(q, [len(PAST)+i for i in n]) for q, n in verifica.Q])), open(C, "w"), ensure_ascii=False)
def report(name, S, sets=("dev", "test"), D=None):
    """The threshold comes from dev only: the most right answers there."""
    D = D or json.load(open(C)); at = None; line = [f"{name:26}"]
    def count(d, s, t):
        hit = sum(any(x[i] >= t for i in e["good"]) for e, x in zip(d, s)); quiet = sum(not e["need"] and all(v < t for v in x) for e, x in zip(d, s))
        return hit, quiet, sum(v >= t and i not in e["good"] for e, x in zip(d, s) for i, v in enumerate(x))
    for k in sets:
        d, s = D[k], S[k]; pos = sum(bool(e["need"]) for e in d); found = sum(bool(e["good"]) for e in d)
        first = sum(bool(e["good"]) and max(range(len(x)), key=x.__getitem__) in e["good"] for e, x in zip(d, s))
        if at is None: at = max((v for x in s for v in x), key=lambda t: (sum(count(d, s, t)[:2]) - .01*count(d, s, t)[2]))
        p = [max((x[i] for i in e["good"]), default=-99) for e, x in zip(d, s) if e["need"]]; n = [max(x, default=-99) for e, x in zip(d, s) if not e["need"]]
        auc = sum((a > b)+.5*(a == b) for a in p for b in n)/len(p)/len(n); h, q, w = count(d, s, at)
        line.append(f"{k}: indice {found}/{pos} primo {first} area {auc:.3f} | soglia {at:.2f}: fonti {h}/{pos} silenzio {q}/{len(n)} inutili {w}")
    print(*line, sep="\n   ", flush=True)
if __name__ == "__main__":
    if sys.argv[1:] == ["build"]: build(); D = json.load(open(C)); print({k: len(v) for k, v in D.items()}); sys.exit()
    import mlx.core as mx
    from rete import load, tokenizer, score
    D = json.load(open(C)); out = {}
    for name, dt in (("mini", mx.float32), ("bge", mx.float16)):
        m, t = load(name, dt), tokenizer(name); t0 = time.time(); S = {}
        for k in D: S[k] = [score(m, t, [(e["q"], x) for x in e["texts"]]) for e in D[k]]
        print(name, "ms per domanda", round((time.time()-t0)*1000/sum(map(len, D.values())))); out[name] = S; report(name, S, D=D); del m
    json.dump(out, open(R/"punteggi.json", "w"))

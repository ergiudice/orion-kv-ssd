"""Speculative decode against exact and auto on one real document.

Usage: speculative_bench.py MODEL CONTEXT TOKENS RAM_MIB CONFIGS
CONFIGS: comma separated, e.g. exact,auto,spec-10-8,spec-auto-8
(spec-<draft % or auto>-<width>). REUSE_MIB sets the page reuse cache.
Reports tok/s and how many tokens match exact greedy decoding.
"""
import sys, time, importlib.util
sys.path.insert(0, ".")
import mlx.core as mx
from ssd_kv.adapter import Session
from ssd_kv.model import load_local
from ssd_kv.prefix import SharedPrefix
from ssd_kv.speculative import Speculator
spec = importlib.util.spec_from_file_location("qe", "scripts/quality_eval.py"); qe = importlib.util.module_from_spec(spec); spec.loader.exec_module(qe)
model_path, ctx, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ram = int(sys.argv[4]) if len(sys.argv) > 4 else 48
model, tok = load_local(model_path)
body, _ = qe.build(tok, ctx)
doc = tok.encode(body + "\n\nSummary of the facts listed in this document:", add_special_tokens=False)
stops = set(tok.eos_token_ids)
with Session(model, page_tokens=128, ram_bytes=ram << 20, disk_bytes=8 << 30, context_limit=len(doc) + n + 8,
             directory=".", workspace_bytes=768 << 20, lookahead=True, fraction=None,
             reuse_bytes=int(__import__("os").environ.get("REUSE_MIB", "0")) << 20) as s:
    shared = SharedPrefix(s, doc)
    results = {}
    for name in sys.argv[5].split(","):
        y = shared.start(doc)
        t = time.perf_counter()
        if name.startswith("spec"):
            _, frac, width = name.split("-")
            draft = None if frac == "auto" else float(frac) / 100
            sp = Speculator(s, draft=draft, width=int(width))
            out = sp.generate(y, n, stops)
            extra = dict(sp.stats, accept=round(sp.stats["accepted"] / max(1, sp.stats["drafted"]), 3))
        else:
            s.cache.fraction = 1.0 if name == "exact" else None
            out = []
            tok_id = mx.argmax(y).item()
            while len(out) < n and tok_id not in stops:
                out.append(tok_id)
                if len(out) == n: break
                tok_id = mx.argmax(s.step([tok_id], decode=True)).item()
            s.cache.fraction = None
            extra = {}
        dt = time.perf_counter() - t
        results[name] = out
        same = sum(a == b for a, b in zip(out, results["exact"]))
        print(name, f"{len(out)/dt:.2f} tok/s", f"same-as-exact prefix: {next((i for i,(a,b) in enumerate(zip(out, results['exact'])) if a!=b), min(len(out), len(results['exact'])))}/{len(results['exact'])}", extra, flush=True)
    print(repr(tok.decode(results["exact"])[:300]))

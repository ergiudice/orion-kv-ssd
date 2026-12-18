"""What does selective decode actually lose? Oracle attention mass per layer.

For every teacher-forced decode step and full-attention layer, compute the true
softmax over every cached token (all cold pages read back plus the hot ring) and
report the attention mass that falls on the cold pages the selector skipped.
Also report the certified bound obtainable from the page index alone:
U = sum over skipped pages of T * exp(upper score), bound = U / (Z_selected + U).
"""
import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from ssd_kv.adapter import Session
from ssd_kv.model import load_local
from ssd_kv.prefix import SharedPrefix

spec = importlib.util.spec_from_file_location("qe", Path(__file__).with_name("quality_eval.py"))
qe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qe)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=".models/llama8")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--fraction", type=float, default=None)
    p.add_argument("--ram-mib", type=int, default=48)
    args = p.parse_args()
    model, tok = load_local(args.model)
    body, tail = qe.build(tok, args.context)
    doc = tok.encode(body, add_special_tokens=False)
    stats = defaultdict(list)
    with Session(model, page_tokens=128, ram_bytes=args.ram_mib << 20, disk_bytes=8 << 30,
                 context_limit=len(doc) + args.steps + 2, directory=".",
                 workspace_bytes=768 << 20, fraction=args.fraction, predictive=False) as s:
        cache, store = s.cache, s.cache.store
        original = cache.selected

        def observe(layer, query=None, *, record=True):
            pages = original(layer, query, record=record)
            if query is None or not record:
                return pages
            end = cache.positions[layer]
            cold = cache.cold_count(end)
            if not cold:
                return pages
            q = np.asarray(query, np.float64)[:, 0]          # (heads, dim)
            heads, dim = q.shape
            g = store.shape[1]
            keys = [store.read(layer, p)[0] for p in range(cold)]
            for p in range(cold, (end + cache.page - 1) // cache.page):
                keys.append(cache.hot[layer, p % cache.slots, 0, :, :min(cache.page, end - p*cache.page)])
            k = np.concatenate(keys, axis=1).astype(np.float64)  # (g, tokens, dim)
            k = np.repeat(k, heads // g, axis=0)
            scores = np.einsum("hd,htd->ht", q, k) / np.sqrt(dim)
            top = scores.max(-1, keepdims=True)
            w = np.exp(scores - top)
            prob = w / w.sum(-1, keepdims=True)
            chosen = set(pages)
            skipped = [p for p in range(cold) if p not in chosen]
            T = cache.page
            mask = np.zeros(prob.shape[1], bool)
            for p in skipped:
                mask[p*T:(p+1)*T] = True
            lost = prob[:, mask].sum(-1)                         # per query head
            # Certified bound from the page index only (no skipped page read).
            upper = cache.index.scores(layer, np.asarray(query))[:, :, :]  # (n, g, rep)
            upper = upper.reshape(upper.shape[0], -1)            # (pages, heads)
            z_sel = w[:, ~mask].sum(-1)
            U = (T * np.exp(upper[skipped] - top[:, 0])).sum(0) if skipped else np.zeros(heads)
            bound = U / (z_sel + U)
            stats[layer].append(dict(lost_mean=float(lost.mean()), lost_max=float(lost.max()),
                                     bound_max=float(bound.max()),
                                     read=len(chosen) / cold))
            return pages

        cache.selected = observe
        shared = SharedPrefix(s, doc)
        shared.start(doc)
        for token in tail[:args.steps]:
            s.step([token], decode=True)
    summary = []
    for layer in sorted(stats):
        rows = stats[layer]
        summary.append(dict(layer=layer,
                            read=round(float(np.mean([r["read"] for r in rows])), 3),
                            lost_mean=round(float(np.mean([r["lost_mean"] for r in rows])), 4),
                            lost_p95=round(float(np.percentile([r["lost_max"] for r in rows], 95)), 4),
                            lost_worst=round(float(max(r["lost_max"] for r in rows)), 4),
                            bound_median=round(float(np.median([r["bound_max"] for r in rows])), 4)))
    for row in summary:
        print(json.dumps(row))
    print(json.dumps(dict(model=args.model, context=args.context,
                          read=round(float(np.mean([r["read"] for r in summary])), 3),
                          lost_mean=round(float(np.mean([r["lost_mean"] for r in summary])), 4),
                          worst=max(r["lost_worst"] for r in summary))))


if __name__ == "__main__":
    main()

"""Exact decode I/O microbenchmark: same synthetic prefix, several read configurations.

Prints one JSON line per configuration. Every configuration is compared with the
first one (put `resident`, plain MLX-LM with the whole FP16 cache in RAM, first
to measure against the unmodified model): max logit difference and agreement of
the greedy token at every step.
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

from ssd_kv.adapter import Session
from ssd_kv.model import load_local, logits

CONFIGS = {
    "resident": None,
    "stream": dict(workspace_bytes=0, prefetch=False),
    "stream+prefetch": dict(workspace_bytes=0, prefetch=True),
    "fused": dict(workspace_bytes=256 << 20, prefetch=False),
    "fused+prefetch": dict(workspace_bytes=256 << 20, prefetch=True),
    "fused+lookahead": dict(workspace_bytes=256 << 20, lookahead=True),
    "auto": dict(workspace_bytes=256 << 20, prefetch=True, fraction=None),
    "auto+lookahead": dict(workspace_bytes=256 << 20, lookahead=True, fraction=None),
    "auto+lookahead-nopredict": dict(workspace_bytes=256 << 20, lookahead=True,
                                     fraction=None, predictive=False),
}


def resident(model, ids, teacher):
    cache = model.make_cache()
    for i in range(0, len(ids), 512):
        y = logits(model, model.model(mx.array([ids[i:i+512]]), cache=cache))
        mx.eval(y)
    outs, times = [np.array(y)], []
    for tok in teacher:
        t = time.perf_counter()
        y = logits(model, model.model(mx.array([[tok]]), cache=cache))
        mx.eval(y)
        times.append(time.perf_counter() - t)
        outs.append(np.array(y))
    return outs, times, dict(read_MB_per_step=0.0)


def paged(model, ids, teacher, options, page, ram_mib):
    with Session(model, page_tokens=page, ram_bytes=ram_mib << 20, disk_bytes=4 << 30,
                 context_limit=len(ids) + len(teacher) + 1, directory=".", **options) as s:
        y = s.prefill(ids)
        mx.eval(y)
        store = s.cache.store
        calls, read = store.read_calls, store.read_bytes
        outs, times = [np.array(y)], []
        for tok in teacher:
            t = time.perf_counter()
            y = s.step([tok], decode=True)
            times.append(time.perf_counter() - t)
            outs.append(np.array(y))
        decode_bytes = store.read_bytes - read
        extra = dict(read_MB_per_step=round(decode_bytes / len(times) / 1e6, 2),
                     reads_per_step=(store.read_calls - calls) / len(times),
                     effective_GB_s=round(decode_bytes / sum(times) / 1e9, 3),
                     fused=s.fused_calls, streamed=s.stream_calls, **s.pipeline_stats())
    return outs, times, extra


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=".models/smol")
    p.add_argument("--context", type=int, default=8000)
    p.add_argument("--decode", type=int, default=8)
    p.add_argument("--page", type=int, default=128)
    p.add_argument("--ram-mib", type=int, default=4)
    p.add_argument("--workspace-mib", type=int, default=256,
                   help="workspace of the fused/auto configurations")
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    args = p.parse_args()
    model, _ = load_local(args.model)
    rng = np.random.default_rng(42)
    ids = rng.integers(100, model.args.vocab_size - 100, args.context).tolist()
    teacher = rng.integers(100, model.args.vocab_size - 100, args.decode).tolist()
    reference = None
    for name in args.configs:
        mx.clear_cache()
        t = time.perf_counter()
        if CONFIGS[name] is None:
            outs, times, extra = resident(model, ids, teacher)
        else:
            options = dict(CONFIGS[name])
            if options["workspace_bytes"]:
                options["workspace_bytes"] = args.workspace_mib << 20
            outs, times, extra = paged(model, ids, teacher, options, args.page, args.ram_mib)
        outs = np.stack(outs).astype(np.float32).reshape(len(outs), -1)
        if reference is None:
            reference = outs
        top = outs.argmax(-1) == reference.argmax(-1)
        print(json.dumps(dict(
            config=name, context=args.context, total_s=round(time.perf_counter() - t, 1),
            decode_tps=round(len(times) / sum(times), 3),
            p50_ms=round(float(np.median(times)) * 1000, 1),
            p95_ms=round(float(np.percentile(times, 95)) * 1000, 1),
            max_abs_vs_first=float(np.abs(outs - reference).max()),
            argmax_agree=f"{int(top.sum())}/{len(top)}", **extra)), flush=True)


if __name__ == "__main__":
    main()

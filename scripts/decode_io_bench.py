"""Exact decode I/O microbenchmark: same synthetic prefix, several read configurations.

Prints one JSON line per configuration. Logits of every configuration are compared
with the first one, so a faster read path must also be bit-identical.
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

from ssd_kv.adapter import Session
from ssd_kv.model import load_local

CONFIGS = {
    "stream": dict(workspace_bytes=0, prefetch=False),
    "stream+prefetch": dict(workspace_bytes=0, prefetch=True),
    "fused": dict(workspace_bytes=256 << 20, prefetch=False),
    "fused+prefetch": dict(workspace_bytes=256 << 20, prefetch=True),
    "fused+lookahead": dict(workspace_bytes=256 << 20, lookahead=True),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=".models/smol")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--decode", type=int, default=8)
    p.add_argument("--page", type=int, default=128)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    args = p.parse_args()
    model, _ = load_local(args.model)
    rng = np.random.default_rng(42)
    ids = rng.integers(100, model.args.vocab_size - 100, args.context).tolist()
    teacher = rng.integers(100, model.args.vocab_size - 100, args.decode).tolist()
    reference = None
    for name in args.configs:
        mx.clear_cache()
        with Session(model, page_tokens=args.page, ram_bytes=4 << 20, disk_bytes=1 << 30,
                     context_limit=args.context + args.decode + 1, directory=".",
                     **CONFIGS[name]) as s:
            t = time.perf_counter()
            y = s.prefill(ids)
            mx.eval(y)
            prefill = time.perf_counter() - t
            store = s.cache.store
            calls, read = store.read_calls, store.read_bytes
            outs, times = [np.array(y)], []
            for tok in teacher:
                t = time.perf_counter()
                y = s.step([tok], decode=True)
                times.append(time.perf_counter() - t)
                outs.append(np.array(y))
            decode_bytes = store.read_bytes - read
            row = dict(config=name, context=args.context, prefill_s=round(prefill, 2),
                       decode_tps=round(len(times) / sum(times), 3),
                       p50_ms=round(float(np.median(times)) * 1000, 1),
                       read_MB_per_step=round(decode_bytes / len(times) / 1e6, 2),
                       reads_per_step=(store.read_calls - calls) / len(times),
                       effective_GB_s=round(decode_bytes / sum(times) / 1e9, 3),
                       fused=s.fused_calls, streamed=s.stream_calls)
        outs = np.stack(outs).astype(np.float32)
        if reference is None:
            reference = outs
        row["max_abs_vs_first"] = float(np.abs(outs - reference).max())
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

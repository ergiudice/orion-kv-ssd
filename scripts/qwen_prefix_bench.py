"""Reproduce the Qwen4 prefix/rewind check without saving prompts or logits."""
import argparse
import hashlib
import json
from time import perf_counter

import mlx.core as mx
import numpy as np

from ssd_kv.qwen4_run import Qwen4, Tokenizer, find_local, make_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--memory-gib", type=int, default=8)
    parser.add_argument("--baseline", action="store_true", help="run without SharedPrefix")
    args = parser.parse_args()
    tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")
    ids = make_prompt(tok, args.context)
    mx.set_cache_limit(128 << 20)
    start = perf_counter()
    with Qwen4(find_local(), len(ids)+80, memory_gib=args.memory_gib) as s:
        if args.baseline:
            y = s.forward(ids)
        else:
            from ssd_kv.prefix import SharedPrefix
            doc = SharedPrefix(s, ids)
            y = doc.start(ids)
        cold = perf_counter()-start
        suffix = [123, 456, 789]
        out = np.stack([np.asarray(y)]+[np.asarray(s.forward([t])) for t in suffix])
        row = dict(cold_s=cold, tile=s.tile, context=len(ids), budget=args.memory_gib,
                   sha256=hashlib.sha256(out.tobytes()).hexdigest(),
                   greedy=out.argmax(-1).tolist(), peak_mlx=mx.get_peak_memory())
        if not args.baseline:
            for name, tokens in (("warm", suffix), ("cross_page", list(range(36))),
                                 ("repeated", suffix), ("original", [])):
                start = perf_counter()
                y = doc.start(ids+tokens)
                mx.eval(y)
                row[name+"_s"] = perf_counter()-start
                if name != "cross_page":
                    np.testing.assert_array_equal(y, out[-1 if tokens else 0])
        print(json.dumps(row))


if __name__ == "__main__":
    main()

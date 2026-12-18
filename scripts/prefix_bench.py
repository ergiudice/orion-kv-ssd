"""Interleaved single-session benchmark with identical, teacher-forced suffixes."""
import argparse
import json
from time import perf_counter

import mlx.core as mx
import numpy as np

from ssd_kv.adapter import Session
from ssd_kv.model import load_local
from ssd_kv.prefix import SharedPrefix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=".models/smol")
    parser.add_argument("--context", type=int, default=8000)
    parser.add_argument("--workspace-mib", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    model, tok = load_local(args.model)
    rng = np.random.default_rng(42)
    ids = rng.integers(100, model.args.vocab_size-100, args.context).tolist()
    a, b = [tok.encode(text, add_special_tokens=False) for text in
            (" What is the correct answer?", " What is the colour of the car?")]
    reference = None
    mx.set_cache_limit(128 << 20)
    for rep in range(args.repeat):
        for spill in ([False, True] if rep%2 == 0 else [True, False]):
            mx.clear_cache()
            mx.reset_peak_memory()
            with Session(model, page_tokens=128, ram_bytes=4<<20, disk_bytes=1<<30,
                         workspace_bytes=args.workspace_mib<<20, prefetch=True,
                         context_limit=len(ids)+128, spill_hidden=spill) as s:
                t = perf_counter()
                doc = SharedPrefix(s, ids)
                cold = perf_counter()-t
                reads = s.cache.store.read_bytes
                out, times = [], []
                for suffix in (a, b, a):
                    t = perf_counter()
                    y = doc.start(ids+suffix)
                    mx.eval(y)
                    times.append(perf_counter()-t)
                    out.append(np.array(y))
                np.testing.assert_array_equal(out[0], out[2])
                logits = np.stack(out)
                if reference is None:
                    reference = logits
                print(json.dumps(dict(rep=rep, spill=spill, cold_s=cold,
                                      first_s=cold+times[0], suffix_s=times,
                                      layer_tokens=s.layer_first_tokens, kv_read=reads,
                                      hidden_read=s.hidden_reads, hidden_written=s.hidden_writes,
                                      hot_copy=doc.hot.nbytes, peak_mlx=mx.get_peak_memory(),
                                      max_abs=float(np.abs(logits-reference).max()),
                                      greedy=logits.argmax(-1).tolist())), flush=True)


if __name__ == "__main__":
    main()

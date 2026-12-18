"""Run cold and warm in independent processes. Compare logits, including unseen suffixes."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from ssd_kv.qwen4_run import Qwen4, Tokenizer, find_local, make_prompt
from ssd_kv.prefix import SharedPrefix
from ssd_kv.persistence import cache_key, snapshot_path, model_revision, write_snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cold", "warm", "question"])
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--directory", type=Path, default=Path("results/persist-64k"))
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")
    ids = make_prompt(tok, args.context)
    mx.set_cache_limit(128 << 20)
    start = perf_counter()
    def progress(i, s):
        if (i+1)%4 == 0:
            print(i+1, round(perf_counter()-start, 2), flush=True)
    gguf = find_local()
    with Qwen4(gguf, len(ids)+128, memory_gib=args.budget, progress=progress) as s:
        key = cache_key(s, ids, model_revision(gguf))
        path = snapshot_path(args.directory/"cache", key)
        if args.mode == "cold":
            doc = SharedPrefix(s, ids)
            ready = perf_counter()
            write_snapshot(path, key, doc)
        else:
            from ssd_kv.persistence import read_snapshot
            doc = read_snapshot(path, key, s, ids)
            ready = perf_counter()
        saved = perf_counter()
        if args.mode == "question":
            # Never consume the cached last-token logits here. Measure all
            # first-use weight reads and kernel initialization after restart.
            suffix = tok.encode(" orange.\nWhat color is locker BRAVO? Answer: Locker BRAVO is",
                                add_special_tokens=False).ids
            y = doc.start(ids+suffix)
            token = mx.argmax(y).item()
            first = perf_counter()
            generated = [token]
            while not tok.decode(generated).strip() and len(generated) < 8:
                generated.append(mx.argmax(s.forward(generated[-1:])).item())
            answer = tok.decode(generated).strip()
            row = dict(key=key.hex(), context=len(ids), ready_s=ready-start,
                       first_s=first-start, suffix_tokens=len(suffix), response_s=perf_counter()-start,
                       answer=answer, correct=answer.lower()=="green")
            print(json.dumps(row), flush=True)
            (args.directory/"question.json").write_text(json.dumps(row, indent=2))
            return
        out = []
        h = hashlib.sha256()
        y = doc.start(ids)
        for i in range(33):
            h.update(np.asarray(y).tobytes())
            out.append(mx.argmax(y).item())
            if i == 0:
                first = perf_counter()
            if i < 32:
                y = s.forward(out[-1:])
        end = perf_counter()
        suffix = tok.encode("\nWhat color is locker ZETA? Answer: Locker ZETA is",
                            add_special_tokens=False).ids
        y = doc.start(ids+suffix)
        a = mx.argmax(y).item()
        elapsed = perf_counter()-end
        row = dict(mode=args.mode, context=len(ids), budget=args.budget, key=key.hex(),
                   tile=s.tile, ready_s=ready-start, save_s=saved-ready, first_s=first-start,
                   decode_s=end-first, decode_tps=32/(end-first), total_s=end-start,
                   suffix_tokens=len(suffix), suffix_s=elapsed, suffix_answer=tok.decode([a]),
                   suffix_hash=hashlib.sha256(np.asarray(y).tobytes()).hexdigest(),
                   logits=h.hexdigest(), ids=out, answer=tok.decode(out[:1]),
                   peak_mlx=mx.get_peak_memory(), bytes=path.stat().st_size,
                   mirror_calls=s.cache.store.mirror.calls if s.cache.store.mirror else 0,
                   kv_reads=s.cache.store.read_bytes)
        print(json.dumps(row), flush=True)
        (args.directory/(args.mode+".json")).write_text(json.dumps(row, indent=2))
        if args.mode == "warm":
            cold = json.loads((args.directory/"cold.json").read_text())
            for field in ("key", "ids", "logits", "suffix_hash"):
                assert cold[field] == row[field], field


if __name__ == "__main__":
    main()

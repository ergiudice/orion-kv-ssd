"""One exact prefill per length, then bounded read-only trials of the same prefix."""
from contextlib import contextmanager
import json
from pathlib import Path
import random
import time

import mlx.core as mx
import numpy as np
import psutil

from .__main__ import arguments, options, speed_options
from .adapter import Session
from .benchmark import SEED, finish, manifest
from .model import load_local


@contextmanager
def trial(s, fraction, steps):
    """Benchmark only. Appends must stay inside the existing partial page."""
    cache = s.cache
    pos = cache.positions[0]
    if (not pos % cache.page or pos % cache.page + steps > cache.page or
            steps < 1 or pos+steps > cache.context or cache.index is None):
        raise ValueError("La prova deve restare nella pagina parziale")
    states = {i: list(c.cache) for i, c in s.recurrent.items()}
    start = cache.store.written
    old = cache.fraction
    cache.fraction = fraction
    cache.index.decisions.clear()
    pipeline = getattr(s, "pipeline", None)
    if pipeline:
        pipeline.reset_history()
    try:
        yield
    finally:
        if not s.closed:
            if cache.store.written != start or any(x > pos+steps for x in cache.positions):
                s.close()
                raise RuntimeError("Il prefisso è stato modificato")
            # Tokens appended to the tail become invisible and are overwritten.
            cache.positions[:] = [pos]*len(cache.positions)
            cache.fraction = old
            for i, state in states.items():
                s.recurrent[i].cache = state


def measure(s, tok, question, fraction):
    store = s.cache.store
    start = store.read_bytes
    before = s.pipeline_stats()
    times, choices, scores = [], [], []
    with trial(s, fraction, len(question)):
        for t in question:
            tick = time.perf_counter()
            y = s.step([t], decode=True)
            choices.append(mx.argmax(y).item())
            times.append(time.perf_counter()-tick)
            scores.append(np.array(y))
        votes = dict(s.cache.index.decisions)
    row = dict(fraction=fraction, decisions=votes, steps=len(times),
               read_bytes=store.read_bytes-start, step_tps=len(times)/sum(times),
               latency_ms=[x*1000 for x in times], predictions=choices,
               answer=tok.decode([choices[-1]]).strip())
    if before:
        after = s.pipeline_stats()
        stats = {k: v if k in ("reuse_bytes", "reuse_budget") else v - before[k]
                 for k, v in after.items()}
        row["pipeline"] = stats
        requested = (stats["requests"] - stats["hits"]) * store.record_bytes
        assert row["read_bytes"] == requested + stats["wasted_bytes"]
    return row, np.stack(scores)


def synthetic_prompt(tok, context):
    def enc(text):
        return tok.encode(text, add_special_tokens=False)
    filler = enc(" Locker ALFA is blue. Locker BRAVO is green. Locker CHARLIE is white.\n")
    prefix = (filler*(1+context//len(filler)))[:context]
    expected = "orange"
    fact = enc("\nThe secret color for locker ZETA is orange. Remember this.\n")
    position = int(.46*context)
    prefix[position:position+len(fact)] = fact
    question = enc("\nWhat color is locker ZETA? Answer: Locker ZETA is")
    return prefix, question, position, expected


def experiment(model, tok, args, context, f):
    prefix, question, position, expected = synthetic_prompt(tok, context)
    mx.clear_cache()
    mx.reset_peak_memory()
    with Session(model, **options(args), fraction=None, context_limit=context+len(question)) as s:
        c = s.cache
        required = c.cold_count(context)*c.store.layers*c.store.record_bytes
        if not required or required > c.store.limit:
            raise BufferError(f"Carico su file non valido: {required}")
        print("prefill", context, "bytes", required, flush=True)
        started = time.perf_counter()
        s.prefill(prefix)
        elapsed = time.perf_counter()-started
        pre = dict(context=context, fact_position=position, expected=expected,
                   question=question, prefill_s=elapsed, prefill_read_bytes=c.store.read_bytes,
                   write_bytes=c.store.written, slots=c.slots, hot_bytes=c.hot.nbytes,
                   reserve=c.reserve, index_bytes=c.index_bytes, nocache=c.store.nocache,
                   layer_first=s.layer_first, layer_first_tokens=s.layer_first_tokens,
                   ssd_bits=c.store.bits, record_bytes=c.store.record_bytes)
        print("prefill complete", round(elapsed, 2), flush=True)
        assert required == c.store.written
        reference = None
        for fraction in (1., *random.Random(SEED+context).sample([.5, None], 2)):
            row, scores = measure(s, tok, question, fraction)
            if reference is None:
                reference = scores
                if s.pipeline:
                    assert row["pipeline"]["requests"] * c.store.record_bytes == required*len(question)
                else:
                    assert row["read_bytes"] == required*len(question)
            if fraction is None:
                assert sum(row["decisions"].values()) == len(question)*c.store.layers
            hits = int((scores.argmax(1) == reference.argmax(1)).sum())
            row.update(**pre, matches=hits, correct=row["answer"].lower()==expected,
                       saved=1-row["read_bytes"]/(required*len(question)),
                       max_error=float(np.abs(scores-reference).max()), mlx_peak=mx.get_peak_memory(),
                       rss=psutil.Process().memory_info().rss)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(context, fraction, row["answer"], hits, row["decisions"],
                  round(row["saved"],3), round(row["step_tps"],2), flush=True)


def main():
    parser = arguments()
    speed_options(parser)
    parser.add_argument("--contexts", type=int, nargs="+", default=[8448, 16640])
    parser.add_argument("--output", required=True)
    parser.set_defaults(page=512, prefetch=True, disk_mib=2304)
    args = parser.parse_args()
    model, tok = load_local(args.model)
    mx.set_cache_limit(256*2**20)
    root = Path(args.output)
    root.mkdir(exist_ok=False, parents=True)
    (root/"manifest.json").write_text(json.dumps(manifest(model, args), indent=2))
    with (root/"runs.jsonl").open("x") as f:
        for length in args.contexts:
            experiment(model, tok, args, length, f)
    finish(root)


if __name__ == "__main__":
    main()

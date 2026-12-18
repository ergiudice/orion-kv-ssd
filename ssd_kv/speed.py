"""Interleaved end-to-end trials with the same model, prefix and question."""
from contextlib import ExitStack
import gc
import json
from statistics import median
import time

import mlx.core as mx

from .__main__ import arguments, options, precision
from .adapter import Session
from .long_context import synthetic_prompt
from .model import load_local, logits


def run_trial(model, tok, args, prefix, question, bits):
    gc.collect()
    mx.reset_peak_memory()
    limit = len(prefix) + len(question) + args.generate
    if limit > model.args.max_position_embeddings:
        raise ValueError("Finestra nativa superata")
    with ExitStack() as stack:
        if bits is None:
            # Synchronous MLX-LM, same last-token readout and greedy decoding.
            profile = "mlx-native"
            store = None
            start = time.perf_counter()
            cache = model.make_cache()

            def step(chunk):
                hidden = model.model(mx.array([chunk]), cache=cache)
                result = logits(model, hidden)
                mx.eval(result)
                return result

            for i in range(0, len(prefix), 1024):
                hidden = model.model(mx.array([prefix[i:i+1024]]), cache=cache)
                mx.eval(hidden)
            mx.eval(logits(model, hidden))
            del hidden
        else:
            profile = f"fast-{bits}" if bits else "stream-16"
            config = options(args)
            if not bits:
                config.update(reuse_bytes=0, lookahead=False, fine=False, scratch_bytes=0)
            config.update(workspace_bytes=args.workspace_mib * 2**20 if bits else 0,
                          ssd_bits=bits or 16, context_limit=limit)
            start = time.perf_counter()
            s = stack.enter_context(Session(model, **config, fraction=None))
            store = s.cache.store

            def step(chunk):
                return s.step(chunk, decode=True)

            s.prefill(prefix)
        ready = time.perf_counter()
        pre = store.read_bytes if store else 0
        calls = store.read_calls if store else 0
        for token in question:
            y = step([token])
        generated = [mx.argmax(y).item()]
        answered = time.perf_counter()
        reads = store.read_bytes - pre if store else 0
        q_calls = store.read_calls - calls if store else 0
        for _ in range(args.generate):
            if generated[-1] in tok.eos_token_ids:
                break
            y = step([generated[-1]])
            generated.append(mx.argmax(y).item())
        end = time.perf_counter()
        return dict(profile=profile, layer_first=s.layer_first if store else False,
                    layer_first_tokens=s.layer_first_tokens if store else 0,
                    slots=s.cache.slots if store else None, prefill_s=ready-start, prefill_reads=pre,
                    question_steps_s=len(question)/(answered-ready),
                    question_bytes_per_step=reads/len(question),
                    question_calls_per_step=q_calls/len(question),
                    answer=tok.decode(generated[:1]).strip(), generated=generated,
                    generation_steps=len(generated)-1, generation_s=end-answered,
                    generation_reads=store.read_bytes-pre-reads if store else 0,
                    writes=store.written if store else 0, mlx_peak=mx.get_peak_memory(),
                    pipeline=s.pipeline_stats() if store else {})


def main():
    parser = arguments()
    parser.add_argument("--context", type=int, default=1088)
    parser.add_argument("--generate", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--workspace-mib", type=int, default=256)
    parser.add_argument("--reuse-mib", type=int, default=0)
    parser.add_argument("--lookahead", action="store_true")
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--scratch-mib", type=int, default=0)
    parser.add_argument("--native", action="store_true",
                        help="aggiungi MLX-LM con cache KV interamente in RAM")
    parser.add_argument("--profiles", type=precision, nargs="+", choices=(0, 4, 8, 16, "mixed"),
                        default=[0, 16, 8, 4], help="0 = percorso per pagine FP16")
    parser.set_defaults(prefetch=True)
    args = parser.parse_args()
    if args.context < 128 or min(args.repeat, args.workspace_mib, args.generate) < 1:
        parser.error("Prefisso minimo 128, ripetizioni, spazio e generazione positivi")
    mx.set_cache_limit(64*2**20)
    model, tok = load_local(args.model)
    prefix, question, _, expected = synthetic_prompt(tok, args.context)
    rows = []
    profiles = list(dict.fromkeys(args.profiles))
    if args.native:
        profiles.append(None)
    for rep in range(args.repeat):
        shift = rep % len(profiles)
        for bits in profiles[shift:] + profiles[:shift]:
            row = run_trial(model, tok, args, prefix, question, bits)
            row.update(repeat=rep, context=args.context, correct=row["answer"].lower()==expected)
            print(json.dumps(row), flush=True)
            rows.append(row)
    for name in dict.fromkeys(r["profile"] for r in rows):
        group = [r for r in rows if r["profile"] == name]
        stats = {k: round(median(r[k] for r in group), 3) for k in
                 ("prefill_s", "prefill_reads", "question_steps_s", "question_bytes_per_step",
                  "question_calls_per_step", "mlx_peak", "writes")}
        free = [r["generation_steps"]/r["generation_s"] for r in group if r["generation_steps"]]
        print(json.dumps(dict(summary=name, correct=sum(r["correct"] for r in group),
                              trials=len(group), free_steps_s=round(median(free), 3) if free else None,
                              **stats)), flush=True)


if __name__ == "__main__":
    main()

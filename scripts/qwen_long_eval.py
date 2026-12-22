"""Long answers from the same Qwen4 128K prefix at two process memory targets.

PYTHONPATH=. .venv/bin/python scripts/qwen_long_eval.py results/long --cache results/qwen4-packed-21dec/cache
Each run starts a fresh process. Only synthetic requests are used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.qwen_context_eval import history, usage
from scripts.qwen_packed_eval import N, compare, counters, delta, emit, stage


QUESTIONS = (
    "Prepara il passaggio di consegne in italiano. Scrivi dieci frasi complete numerate, "
    "una per voce, ripetendo in ciascuna il soggetto e il dato. In ordine: parcheggio "
    "della vettura, piano del laboratorio, persona che ne custodisce le chiavi, colore "
    "della chiave OR42, colore della chiave OR24, scadenza TR91 prima e dopo la rettifica, "
    "scadenza TR19, partenza per Torino, partenza per Milano, nome del cane del custode. "
    "Usa solo i dati della conversazione.",
    "Redigi una tabella Markdown di controllo con tre colonne: oggetto, dato verificato, "
    "proprietario o riferimento. Una riga per ciascuna voce: cane del custode, gatto della "
    "vicina, gatto del custode, macchina da cucire, automobile parcheggiata, fattura TR91 "
    "aggiornata, treno per Torino, chiave del deposito OR42. Scrivi ignoto dove il dato manca. "
    "Non inventare informazioni.",
)
LIMIT = 384


def worker(out, cache, budget, mode):
    import mlx.core as mx
    import numpy as np
    import psutil
    from ssd_kv.conversation import Conversation
    from ssd_kv.persistence import persistent_prefix
    from ssd_kv.qwen4_run import Qwen4, Tokenizer, find_local

    mx.set_cache_limit(128 << 20)
    tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")
    rows, _ = history(tok, N)
    ids = [t for _, turn in rows for t in turn]
    path = find_local()
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    before = psutil.swap_memory().used
    with Qwen4(path, N+768, memory_gib=budget, reuse=32, packed_reuse=mode != "fp16",
               global_experts=mode == "global") as m:
        m._claim()
        prefix, status = persistent_prefix(m, ids, cache, path)
        store = m.cache.store
        emit(mode=mode, prefix=status, memory_gib=budget, sha256=digest, model=str(path),
             slots=m.pipeline.slots, budget=m.pipeline.budget, cold=prefix.cold,
             record=store.record_bytes, sizes=m.bank.sizes)
        if status != "hit" or store.mirror is not None:
            raise RuntimeError("Preparare prima l'istantanea con qwen_packed_eval.py --worker prepare")
        stage(store)
        conv = Conversation(m, start=prefix)
        active = m.bank.active
        trace = []

        def observe(layer, experts):
            trace.append((layer, m.bank.capacity[layer], *experts.tolist()))
            return active(layer, experts)

        m.bank.active = observe
        for i, question in enumerate(QUESTIONS):
            def enc(text):
                return tok.encode(text, add_special_tokens=False).ids
            suffix = (enc("<|im_end|>\n<|im_start|>user\n") + enc(question)
                      + enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
            prompt = ids + suffix
            if conv.match(prompt) != N or len(suffix) >= 192:
                raise RuntimeError("Verificare il prefisso e la soglia del decode")
            trace.clear()
            tokens, hashes = [], []

            def choose(y):
                tokens.append(mx.argmax(y).item())
                hashes.append(hashlib.sha256(np.asarray(y).tobytes()).hexdigest())

            initial = counters(m)
            start = time.perf_counter()
            choose(conv.prompt(prompt))
            ready = time.perf_counter()
            prompt_io = delta(m, initial)
            initial = counters(m)
            stats = m.expert_stats()
            expert_bytes = m.weights.bytes["experts"]
            while len(tokens) < LIMIT and tokens[-1] not in (248044, 248046):
                choose(conv.step(tokens[-1]))
            done = time.perf_counter()
            decode_io = delta(m, initial)
            expert_bytes = m.weights.bytes["experts"]-expert_bytes
            current = m.expert_stats()
            counts = {k: current.get(k, 0)-stats.get(k, 0) for k in
                      ("requests", "hits", "evictions", "predicted", "ready", "useful", "wasted_bytes")}
            if tokens[-1] not in (248044, 248046):
                raise RuntimeError("Risposta troncata")
            arr = np.asarray(trace, dtype=np.uint16).reshape(-1, 40, 10)
            if len(arr) != len(suffix)+len(tokens)-1 or not (arr[:, :, 0] == np.arange(40)).all():
                raise RuntimeError("Traccia del router incompleta")
            np.savez(out / f"{budget}-{mode}-{i}.npz", ids=arr[:, :, 2:].astype(np.uint8),
                     capacity=arr[:, :, 1], prompt=len(suffix))
            emit(question=i, suffix=len(suffix), answer=tok.decode(tokens), tokens=tokens, logits=hashes,
                 first_s=ready-start, total_s=done-start, decode_s=done-ready,
                 tps=(len(tokens)-1)/(done-ready), prompt_io=prompt_io, decode_io=decode_io,
                 reuse_peak=m.pipeline.peak, expert_counts=counts, expert_bytes=expert_bytes,
                 expert_cached=current["cached_bytes"], global_lru=current["global_lru"],
                 expert_budget=current["capacity_bytes"], mlx_peak=mx.get_peak_memory(),
                 footprint_peak=usage(os.getpid())[1], swap_before=before,
                 swap_after=psutil.swap_memory().used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--worker", choices=("fp16", "packed", "global"))
    parser.add_argument("--compare-global", action="store_true",
                        help="cache per livello o globale, entrambe con KV compressa")
    parser.add_argument("--budget", type=int, choices=(8, 12))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.worker:
        worker(args.out, args.cache, args.budget, args.worker)
        return
    base = None
    modes = ("packed", "global") if args.compare_global else ("fp16", "packed")
    for budget, mode in ((8, modes[0]), (8, modes[1]), (12, modes[1]), (12, modes[0])):
        path = args.out / f"{budget}-{mode}.jsonl"
        with path.open("x") as f:
            subprocess.run([sys.executable, __file__, str(args.out), "--cache", str(args.cache),
                            "--worker", mode, "--budget", str(budget)], stdout=f, check=True)
        data = [json.loads(row) for row in path.read_text().splitlines()]
        if len(data) != 1+len(QUESTIONS):
            raise RuntimeError("Prova incompleta")
        if base is None:
            base = data
        else:
            compare(base, data)
            import numpy as np
            for i in range(len(QUESTIONS)):
                ref = args.out / f"8-{modes[0]}-{i}.npz"
                with np.load(ref) as a, np.load(path.with_name(f"{path.stem}-{i}.npz")) as b:
                    if not np.array_equal(a["ids"], b["ids"]):
                        raise RuntimeError(f"Rotte MoE divergenti per {path.stem}, domanda {i}")
        emit(run=path.name, generated=[len(x["tokens"]) for x in data[1:]])


if __name__ == "__main__":
    main()

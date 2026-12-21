"""Paired Qwen4 128K runs from a common, verified synthetic prefix.

PYTHONPATH=. .venv/bin/python scripts/qwen_packed_eval.py results/packed --pairs 2
One fresh process per run. Timings exclude prefix restore and scratch staging.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.qwen_context_eval import EXPECTED, OUTPUT, history, usage


N = 131072


def stage(store):
    """Use the ordinary F_NOCACHE scratch path, not the warmed snapshot file."""
    if not store.nocache or store.snapshot is None or store.base_bytes != store.written:
        raise RuntimeError("Serve un prefisso ripristinato e un file temporaneo F_NOCACHE")
    fd = store.file.fileno()
    block = 4 << 20
    for pos in range(0, store.written, block):
        size = min(block, store.written-pos)
        data = store.raw_read(pos, size)
        if len(data) != size or os.pwrite(fd, data, pos) != size:
            raise OSError("Copia del prefisso incompleta")
    os.fsync(fd)
    store.snapshot.close()
    store.snapshot = None
    store.base_offset = store.base_bytes = 0


def counters(model):
    store = model.cache.store
    return dict(kv_bytes=store.read_bytes, calls=store.read_calls,
                hits=model.pipeline.hits, requests=model.pipeline.requests,
                weights=sum(model.weights.bytes.values()))


def delta(model, start):
    now = counters(model)
    row = {k: v-start[k] for k, v in now.items()}
    if row["kv_bytes"] != (row["requests"]-row["hits"])*model.cache.store.record_bytes:
        raise RuntimeError("Contatori di lettura KV incoerenti")
    return row


def emit(**data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def worker(out, mode):
    import mlx.core as mx
    import numpy as np
    import psutil
    from ssd_kv.conversation import Conversation
    from ssd_kv.persistence import persistent_prefix
    from ssd_kv.qwen4_run import Qwen4, Tokenizer, find_local

    mx.set_cache_limit(128 << 20)
    tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")
    rows, suffixes = history(tok, N)
    ids = [t for _, turn in rows for t in turn]
    path = find_local()
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    before = psutil.swap_memory().used
    start = time.perf_counter()
    with Qwen4(path, N+256, memory_gib=12, reuse=32, packed_reuse=mode == "packed") as m:
        m._claim()
        prefix, status = persistent_prefix(m, ids, out / "cache", path)
        store = m.cache.store
        emit(mode=mode, prefix=status, prefix_s=time.perf_counter()-start,
             sha256=digest, model=str(path), slots=m.pipeline.slots,
             budget=m.pipeline.budget, cold=prefix.cold, record=store.record_bytes)
        if mode == "prepare":
            return
        if status != "hit" or store.mirror is not None:
            raise RuntimeError("Richiesto lo stesso prefisso 128K senza mirror")
        stage(store)
        conv = Conversation(m, start=prefix)
        for i, suffix in enumerate(suffixes):
            prompt = ids + suffix
            if conv.match(prompt) != N:
                raise RuntimeError("Riutilizzo del prefisso inatteso")
            logit_hashes, tokens = [], []

            def choose(y):
                tokens.append(mx.argmax(y).item())
                logit_hashes.append(hashlib.sha256(np.asarray(y).tobytes()).hexdigest())

            initial = counters(m)
            t = time.perf_counter()
            choose(conv.prompt(prompt))
            ready = time.perf_counter()
            prompt_io = delta(m, initial)
            initial = counters(m)
            while len(tokens) < OUTPUT and tokens[-1] not in (248044, 248046):
                choose(conv.step(tokens[-1]))
            done = time.perf_counter()
            decode_io = delta(m, initial)
            if tokens[-1] not in (248044, 248046):
                raise RuntimeError("Risposta troncata")
            emit(question=i, expected=EXPECTED[i], answer=tok.decode(tokens),
                 tokens=tokens, logits=logit_hashes, first_s=ready-t,
                 total_s=done-t, decode_s=done-ready, tps=(len(tokens)-1)/(done-ready),
                 prompt_io=prompt_io, decode_io=decode_io, reuse_peak=m.pipeline.peak,
                 mlx_peak=mx.get_peak_memory(), footprint_peak=usage(os.getpid())[1],
                 swap_before=before, swap_after=psutil.swap_memory().used)
            if m.pipeline.peak > m.pipeline.budget:
                raise RuntimeError("Limite della cache di riuso superato")


def compare(reference, candidate):
    for field in ("sha256", "model", "cold", "record"):
        if reference[0][field] != candidate[0][field]:
            raise RuntimeError(f"Storie non comparabili, campo {field}")
    for a, b in zip(reference[1:], candidate[1:], strict=True):
        if a["logits"] != b["logits"] or a["tokens"] != b["tokens"]:
            raise RuntimeError(f"Divergenza alla domanda {a['question']}")
        for phase in ("prompt_io", "decode_io"):
            if a[phase]["requests"] != b[phase]["requests"]:
                raise RuntimeError("Numero di pagine richieste diverso")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pairs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--worker", choices=("prepare", "fp16", "packed"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.worker:
        worker(args.out, args.worker)
        return
    cmd = [sys.executable, __file__, str(args.out), "--worker"]
    subprocess.run(cmd + ["prepare"], check=True)
    reference = None
    for i, mode in enumerate(("fp16", "packed", "packed", "fp16")[:2*args.pairs]):
        path = args.out / f"{i}-{mode}.jsonl"
        with path.open("x") as f:
            subprocess.run(cmd + [mode], stdout=f, check=True)
        data = [json.loads(line) for line in path.read_text().splitlines()]
        if len(data) != 3:
            raise RuntimeError("Prova incompleta")
        if reference is None:
            reference = data
        else:
            compare(reference, data)
        emit(run=path.name, answers=[r["answer"] for r in data[1:]],
             checked_logits=sum(len(r["logits"]) for r in data[1:]))


if __name__ == "__main__":
    main()

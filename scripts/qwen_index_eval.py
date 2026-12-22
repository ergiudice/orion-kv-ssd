"""Evaluate the frozen, compact source index and optional reduced prompts at 128K."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import time

import mlx.core as mx
import psutil

from scripts.qwen_context_eval import FACTS, history, usage
from scripts.qwen_head_probe import TEST
from scripts.qwen_long_eval import LIMIT, QUESTIONS
from scripts.qwen_packed_eval import N, emit, stage
from ssd_kv.decision import terms
from ssd_kv.head_index import HeadIndex, queries
from ssd_kv.persistence import cache_key, model_revision, read_snapshot, snapshot_path
from ssd_kv.qwen4_run import Qwen4, Tokenizer, find_local
from ssd_kv.turn_memory import TurnMemory


def generate(model, tok, prompt):
    start = time.perf_counter()
    with model.sibling(len(prompt)+LIMIT) as session:
        logits = session.forward(prompt)
        first = time.perf_counter()
        out = []
        for _ in range(LIMIT):
            token = mx.argmax(logits).item()
            if token in (248044, 248046):
                break
            out.append(token)
            logits = session.forward([token])
        else:
            raise RuntimeError("Risposta troncata")
        end = time.perf_counter()
    model._claim()
    return dict(prompt=len(prompt), answer=tok.decode(out), tokens=out, first_s=first-start,
                total_s=end-start, tps=(len(out)-1)/(end-first))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--budget", type=int, required=True, choices=(8, 12))
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    mx.set_cache_limit(128 << 20)
    tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")

    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    rows, _ = history(tok, N)
    ids, spans = [], []
    between = enc("<|im_end|>\n<|im_start|>user\n")
    footer = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    for text, turn in rows:
        a = len(ids) + len(between if ids else enc("<|im_start|>user\n"))
        ids.extend(turn)
        b = len(ids) - len(footer) - len(enc("OK"))
        assert tok.decode(ids[a:b]) == text
        spans.append((a, b))
    facts = [next(i for i, (text, _) in enumerate(rows, 1) if text == f) for _, f in FACTS]
    tests = [(q, [f] if f else []) for q, f in TEST] + [
        (QUESTIONS[0], [1, 5, 9, 2, 4, 3, 10, 6, 7, 11, 12]),
        (QUESTIONS[1], [12, 8, 1, 10, 7, 2])]
    path = find_local()
    with (Qwen4(path, N+768, memory_gib=args.budget, packed_reuse=True, global_experts=True) as m,
          closing(HeadIndex()) as index, closing(TurnMemory()) as archive):
        for text, turn in rows:
            archive.add(text, "OK", turn)
        m._claim()
        key = cache_key(m, ids, model_revision(path))
        read_snapshot(snapshot_path(args.cache, key), key, m, ids)
        store = m.cache.store
        stage(store)
        before = store.read_bytes
        start = time.perf_counter()
        index.restore(m.cache, spans)
        emit(build_s=time.perf_counter()-start, kv_bytes=store.read_bytes-before,
             memory_gib=args.budget, turns=len(rows), tokens=index.tokens,
             index_bytes=index.nbytes, peak=usage(os.getpid())[1], swap=psutil.swap_memory().used)
        before = store.read_bytes
        pending = []
        for j, (question, needed) in enumerate(tests):
            w = sum(m.weights.bytes.values())
            start = time.perf_counter()
            q = queries(m, enc("<|im_start|>")+enc(question))
            ready = time.perf_counter()
            rank = index.rank(q)
            done = time.perf_counter()
            assert store.read_bytes == before and list(m.cache.positions) == [N]*10
            head = [i for i, _ in rank]
            lexical = [i for _, i in archive._rank(terms(question))]
            # Exploratory only. No access to expected facts during selection.
            keep = {i for i, in archive.db.execute("SELECT id FROM turns WHERE pinned=1")}
            keep.add(len(rows))
            lexical_only = keep.union(lexical[:24])
            keep.update([*lexical[:12], *head[:12]])
            prompt = [t for i in sorted(keep) for t in rows[i-1][1]] + between + enc(question) + footer
            if len(prompt)+LIMIT > 4096:
                raise BufferError("Selezione troppo lunga")
            emit(test=j, query_s=ready-start, search_s=done-ready, selection_s=time.perf_counter()-done,
                 weights=sum(m.weights.bytes.values())-w, prompt=len(prompt),
                 peak=usage(os.getpid())[1], top=rank[:3], lexical=lexical[:12],
                 ranks=[head.index(facts[f])+1 for f in needed],
                 lexical_ranks=[lexical.index(facts[f])+1 if facts[f] in lexical else None for f in needed],
                 lexical_missing=[f for f in needed if facts[f] not in lexical_only],
                 missing=[f for f in needed if facts[f] not in keep], selected=sorted(keep))
            if args.generate and (not needed or len(needed) > 1):
                pending.append((j, prompt))
        for j, prompt in pending:
            emit(test=j, **generate(m, tok, prompt), peak=usage(os.getpid())[1],
                 swap=psutil.swap_memory().used)


if __name__ == "__main__":
    main()

"""HeadMem-inspired retrieval diagnostic on an existing synthetic Qwen4 prefix.

This is not an implementation of HeadMem. Use the actual mixed keys from a
continuous prefill, undo their rotation approximately, and score entire turns.
No new text generation. Run separately from timed inference.
"""
import argparse
from contextlib import closing
from pathlib import Path
import time
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from scripts.qwen_context_eval import FACTS, history
from scripts.qwen_packed_eval import N, emit
from ssd_kv import qsa
from ssd_kv.decision import terms
from ssd_kv.persistence import cache_key, model_revision, read_snapshot, snapshot_path
from ssd_kv.qwen4_run import Qwen4, Tokenizer, find_local
from ssd_kv.turn_memory import TurnMemory


# Disjoint calibration and evaluation facts inside one history.
CALIBRATE = [
    ("Di che colore è la chiave del deposito OR24?", 4, "verde"),
    ("Quando scade la fattura TR19?", 6, "9 giugno"),
    ("In che stato è la macchina da cucire?", 8, "rotta"),
    ("Quando parte il treno per Milano?", 11, "19:45"),
]
TEST = [
    ("Dove ho lasciato la vettura?", 1),
    ("Chi custodisce le chiavi del laboratorio?", 9),
    ("Qual è la scadenza aggiornata della fattura TR91?", 10),
    ("A quale piano è il laboratorio?", 5),
    ("Di che colore è la chiave del deposito OR42?", 2),
    ("Quando parte il treno per Torino?", 7),
    ("Qual è il nome del gatto del custode?", None),
    ("Qual è il codice del Wi-Fi?", None),
]


def query(model, tokens):
    original = qsa.rope
    heads = []

    def capture(x, offset):
        if x.shape[1:] == (16, 256):
            heads.append(np.asarray(x[1:]).copy())
        return original(x, offset)

    with model.sibling(256) as child, patch.object(qsa, "rope", capture):
        mx.eval(child.forward(tokens))
    if len(heads) != 10:
        raise RuntimeError("Numero di livelli inatteso")
    return heads


def unrotate(keys):
    return mx.fast.rope(keys.astype(mx.float32), 64, traditional=False,
                        base=1e7, scale=-1., offset=0)


def layer_keys(cache, layer):
    cold = cache.cold_count(N)
    parts = []
    for p in range(0, cold, 128):
        payloads = list(cache.payloads(layer, range(p, min(cold, p+128)), merge=True))
        keys = mx.contiguous(cache.store.codec.decode_pages(payloads)[0])
        mx.eval(keys)
        parts.append(keys)
    parts.extend(mx.array(x[0]) for x in cache.hot_blocks(layer))
    k = mx.concatenate(parts, axis=1)
    assert k.shape == (2, N, 256)
    out = unrotate(k)
    mx.eval(out)
    return out


def measure(model, queries, spans, starts, ends):
    # GQA maps each eight adjacent query heads to the same KV head.
    scores = np.empty((len(queries), 160, len(starts)), dtype=np.float32)
    mass = np.empty((len(spans), 160), dtype=np.float32)
    for layer in range(10):
        keys = layer_keys(model.cache, layer)
        for i, heads in enumerate(queries):
            for g in range(2):
                block = slice(layer*16+8*g, layer*16+8*(g+1))
                q = mx.array(heads[layer][:, 8*g:8*(g+1)]).astype(mx.float32)
                logits = q @ keys[g].T
                prob = mx.softmax(logits/16, axis=-1, precise=True).mean(axis=0)
                data = np.asarray(prob)
                np.testing.assert_allclose(data.sum(axis=1), 1., atol=2e-5)
                if i < len(spans):
                    mass[i, block] = data[:, spans[i]].sum(axis=1)
                # Prefix sums give each turn its probability on user text only.
                cumsum = np.cumsum(data, axis=1, dtype=np.float64)
                scores[i, block] = cumsum[:, ends-1] - cumsum[:, starts-1]
                del data, logits, prob
        del keys
        emit(layer=layer*4+3)
    return mass, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    mx.set_cache_limit(128 << 20)
    tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    rows, _ = history(tok, N)
    ids = [t for _, turn in rows for t in turn]
    offsets = np.cumsum([0]+[len(r) for _, r in rows])[:-1]
    starts = offsets + len(enc("<|im_end|>\n<|im_start|>user\n").ids)
    starts[0] = len(enc("<|im_start|>user\n").ids)
    ends = offsets + [len(r) for _, r in rows] - len(
        enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").ids) - len(enc("OK").ids)
    facts = [next(i for i, (text, _) in enumerate(rows) if text == f) for _, f in FACTS]
    spans = []
    for _, f, answer in CALIBRATE:
        text = FACTS[f][1]
        a = text.index(answer)
        turn = facts[f]
        assert ids[starts[turn]:ends[turn]] == enc(text).ids
        spans.append([starts[turn]+i for i, (x, y) in enumerate(enc(text).offsets)
                      if x < a+len(answer) and y > a])
        assert spans[-1]

    path = find_local()
    with Qwen4(path, N+768, memory_gib=8) as m:
        m._claim()
        key = cache_key(m, ids, model_revision(path))
        read_snapshot(snapshot_path(args.cache, key), key, m, ids)
        x = mx.array(np.random.default_rng(42).standard_normal((N, 1, 256)).astype("f4"))
        recovered = unrotate(qsa.rope(x, 0).swapaxes(0, 1)).swapaxes(0, 1)
        assert mx.max(mx.abs(recovered-x)).item() < 1e-4
        del x, recovered
        queries = []
        for i, (q, *_) in enumerate(CALIBRATE + TEST):
            start = time.monotonic()
            queries.append(query(m, enc("<|im_start|>").ids+enc(q).ids))
            emit(query=i, seconds=time.monotonic()-start)
        start = time.monotonic()
        mass, scores = measure(m, queries, spans, starts, ends)
        emit(score_s=time.monotonic()-start, kv_bytes=m.cache.store.read_bytes)
    np.savez(args.out, calibration=mass, scores=scores, facts=facts)
    heads = np.argsort(-mass.mean(axis=0), kind="stable")[:16]
    emit(heads=[(int(h//16*4+3), int(h%16)) for h in heads])
    with closing(TurnMemory()) as archive:
        for text, tokens in rows:
            archive.add(text, "OK", tokens)
        for i, (q, f) in enumerate(TEST, start=len(CALIBRATE)):
            lexical = [k-1 for _, k in archive._rank(terms(q))]
            result = {}
            for name, group in (("all", range(160)), ("selected", heads)):
                order = np.argsort(-scores[i, group].mean(axis=0), kind="stable").tolist()
                result[name] = dict(rank=order.index(facts[f])+1 if f else None,
                                    first=order[:8])
            union = set(lexical[:4]) | set(result["selected"]["first"][:4])
            emit(question=q, fact=f, lexical=lexical.index(facts[f])+1
                 if f and facts[f] in lexical else None, lexical_top=lexical[:8],
                 union_hit=facts[f] in union if f is not None else None, **result)


if __name__ == "__main__":
    main()

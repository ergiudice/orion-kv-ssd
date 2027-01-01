"""Orion Qwen4 raw continuation or fixed-size synthetic benchmark. No downloads."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import mlx.core as mx
from tokenizers import Tokenizer

from .qwen4 import Qwen4


def chat_template(path):
    """The chat template inside the GGUF, or None. The tokenizer files come from
    Qwen3.5, whose vocabulary Qwen4 shares and whose chat format it does not."""
    from .gguf_weights import read_header
    key = "tokenizer.chat_template"
    return read_header(path, lambda k: k == key)[0].get(key)


def make_prompt(tok, n):
    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids
    distractors = enc(" Locker ALFA is blue. Locker BRAVO is green. Locker CHARLIE is white.\n")
    fact = enc("\nThe secret color for locker ZETA is orange. Remember this.\n")
    question = enc("\nWhat color is locker ZETA? Answer: Locker ZETA is")
    i = int(.46*n)
    if n < 128 or i+len(fact) >= n-len(question):
        raise ValueError("Prefisso troppo corto")
    ids = (distractors * (1+n//len(distractors)))[:n]
    ids[i:i+len(fact)] = fact
    ids[-len(question):] = question
    return ids


def run(model, tok, ids, count, event=None):
    if count < 1:
        raise ValueError("Numero di token non valido")
    signal = event or (lambda *a: None)
    signal("prefill")
    start = time.perf_counter()
    first = mx.argmax(model.forward(ids)).item()
    prefill = time.perf_counter() - start
    store = model.cache.store
    reads = store.read_bytes
    pre = model.weights.bytes.copy()
    stats = dict(prompt_tokens=len(ids), first_s=prefill, tile=model.tile,
                 ssd_bits=store.bits, page=model.cache.page,
                 prefill_reads=reads, prefill_weight_bytes=dict(pre),
                 prefill_experts=sum(model.expert_counts),
                 prefill_peak_mlx=mx.get_peak_memory())
    signal("decode", stats)
    out = [first]
    start = time.perf_counter()
    for _ in range(count-1):
        if out[-1] in (248044, 248046):
            break
        out.append(mx.argmax(model.forward(out[-1:])).item())
    elapsed = time.perf_counter()-start
    signal("end")
    if any(tok.id_to_token(t) is None for t in out):
        raise ValueError("ID di output non presente nel tokenizer")
    stats.update(generated=len(out), decode_s=elapsed, steps_s=(len(out)-1)/elapsed,
                 decode_weight_bytes=dict(model.weights.bytes-pre),
                 decode_experts=sum(model.expert_counts[40:]),
                 resident_dense=model.weights.resident_bytes, peak_mlx=mx.get_peak_memory(),
                 active_mlx=mx.get_active_memory(), kv_writes=store.written,
                 kv_decode_reads=store.read_bytes-reads, kv_record_bytes=store.record_bytes,
                 kv_pipeline=model.pipeline.stats(), expert_cache=model.expert_stats(),
                 kv_mirror_bytes=sum(a.nbytes for a in store.mirror.packed if a is not None)
                 if store.mirror else 0,
                 kv_mirror_calls=store.mirror.calls if store.mirror else 0)
    return out, stats


def find_local():
    """The file of scripts/models.py, or a unique snapshot already downloaded.
    Never contact the hub."""
    own = Path(".models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf")
    if own.is_file():
        return own.resolve()
    home = Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", home/"hub"))
    pattern = "models--*/snapshots/*/Qwen4-35B-A3B-Q4_K_M.gguf"
    matches = {path.resolve() for path in cache.glob(pattern) if path.is_file()}
    if len(matches) != 1:
        raise ValueError("Specifica un singolo file locale Qwen4 Q4_K_M con --gguf, o scaricalo con scripts/models.py qwen4")
    return matches.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, help="GGUF locale, altrimenti cerca Q4_K_M nella cache Hugging Face")
    parser.add_argument("--tokenizer", type=Path, default=Path(".models/qwen-tokenizer/tokenizer.json"))
    parser.add_argument("--benchmark", type=int, help="prefisso sintetico in token, altrimenti stdin")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--page", type=int, default=32)
    parser.add_argument("--ssd-bits", choices=["mixed", "4", "8", "16"], default="mixed")
    parser.add_argument("--scratch-mib", type=int, default=512)
    parser.add_argument("--reuse-mib", type=int, default=32)
    parser.add_argument("--global-experts", action="store_true", help="LRU globale Qwen4 sperimentale")
    parser.add_argument("--packed-reuse", action="store_true",
                        help="mantieni le pagine miste compresse nella cache di riuso QSA")
    parser.add_argument("--ram-mib", type=int, default=8)
    parser.add_argument("--disk-mib", type=lambda v: v if v == "auto" else int(v), default="auto",
                        help="limite del file KV, auto = quanto serve al contesto se c'è spazio")
    parser.add_argument("--memory-gib", type=int, default=0,
                        help="Budget indicativo del processo in GiB, 8–64. Zero per la baseline")
    parser.add_argument("--no-expert-prefetch", action="store_true")
    args = parser.parse_args()
    if args.global_experts and not args.memory_gib:
        parser.error("--global-experts richiede --memory-gib")
    if args.packed_reuse and args.ssd_bits != "mixed":
        parser.error("--packed-reuse richiede --ssd-bits mixed")
    if args.memory_gib and not 8 <= args.memory_gib <= 64:
        parser.error("Budget richiesto tra 8 e 64 GiB oppure 0")
    if args.gguf is None:
        try:
            args.gguf = find_local()
        except ValueError as exc:
            parser.error(str(exc))
    if not args.gguf.is_file() or not args.tokenizer.is_file():
        parser.error("Servono GGUF e tokenizer.json locali")
    tok = Tokenizer.from_file(str(args.tokenizer))
    if args.benchmark is None:
        ids = tok.encode(sys.stdin.read(), add_special_tokens=False).ids
    else:
        ids = make_prompt(tok, args.benchmark)
    if not ids or args.tokens < 1:
        parser.error("Servono un prompt e un numero positivo di token")
    mx.set_cache_limit(128 << 20)
    bits = "mixed" if args.ssd_bits == "mixed" else int(args.ssd_bits)
    def progress(i, model):
        if args.benchmark and (i+1) % 4 == 0:
            print(f"Prefill {i+1}/40", file=sys.stderr, flush=True)

    with Qwen4(args.gguf, len(ids)+args.tokens, page=args.page, bits=bits,
               scratch=args.scratch_mib, reuse=args.reuse_mib, packed_reuse=args.packed_reuse,
               ram=args.ram_mib, disk=args.disk_mib, progress=progress,
               memory_gib=args.memory_gib, predictive=not args.no_expert_prefetch,
               global_experts=args.global_experts) as model:
        out, stats = run(model, tok, ids, args.tokens)
        if args.benchmark:
            stats['correct'] = tok.decode(out[:1]).strip().lower() == 'orange'
        print(tok.decode(out))
        print(json.dumps(stats), file=sys.stderr)


if __name__ == '__main__':
    from .budget import give_back_freed_memory
    give_back_freed_memory()
    main()

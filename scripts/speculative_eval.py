"""Speculative decode on varied real tasks: must equal exact, token for token.

Documents are built locally (no downloads): Python standard library source code,
the project's own Italian documentation and the pydoc document with inserted
facts. Each document is prefilled once (SharedPrefix); every task is answered by
free greedy generation with exact, auto and speculative configurations.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import time
from pathlib import Path

import mlx.core as mx

from ssd_kv.adapter import Session
from ssd_kv.model import load_local
from ssd_kv.prefix import SharedPrefix
from ssd_kv.speculative import Speculator

spec = importlib.util.spec_from_file_location("qe", Path(__file__).with_name("quality_eval.py"))
qe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qe)

TASKS = {
    "code": [
        ("code-explain", "Explain what the class HelpFormatter does and list its main methods."),
        ("code-write", "Write a complete Python script that uses argparse to parse an --input "
                       "path, an optional --limit integer and a --verbose flag, then prints them."),
        ("code-locate", "Which method of ArgumentParser converts the raw argument strings into a "
                        "Namespace? Quote its signature and explain the main steps."),
    ],
    "italiano": [
        ("it-summary", "Riassumi in italiano, in un elenco puntato, le idee principali del documento."),
        ("it-how", "Spiega in italiano come si avvia il progetto su un Mac già configurato."),
    ],
    "facts": [
        ("json-extract", "Return only a JSON object with the keys access_code, fruit, ferry_time, "
                         "codename, keeper and city, filled from the document."),
        ("facts-list", "List every fact about named people that appears in the document."),
    ],
}


def document(kind, tok, tokens, docs_root=None):
    if kind == "code":
        import argparse as a, logging, json as j, csv
        import difflib, textwrap, functools, inspect as ins, dataclasses, enum, shlex, fractions
        # The first five modules give the 16K and 32K documents; the rest only
        # extend them (same prefix, same hashes) so that 64K is real code.
        modules = (a, logging, j.decoder, j.encoder, csv,
                   difflib, textwrap, functools, ins, dataclasses, enum, shlex, fractions)
        text = "\n\n".join(inspect.getsource(m) for m in modules)
    elif kind == "italiano":
        root = docs_root or Path(__file__).resolve().parents[1]
        text = "\n\n".join(p.read_text() for p in [root / "README.it.md", *sorted((root / "docs").glob("*.md"))])
    else:
        return qe.build(tok, tokens)[0]
    ids = tok.encode(text, add_special_tokens=False)
    return tok.decode(ids[:tokens])


def run(s, shared, ids, mode, limit, stops, results):
    y = shared.start(ids)
    t = time.perf_counter()
    stats = {}
    if mode.startswith("spec"):
        _, frac, width = mode.split("-")
        sp = Speculator(s, draft=None if frac == "auto" else float(frac) / 100, width=int(width))
        out = sp.generate(y, limit, stops)
        stats = dict(accept=round(sp.stats["accepted"] / max(1, sp.stats["drafted"]), 3),
                     cycles=sp.stats["cycles"], replay=sp.stats["replay"], guarded=sp.stats["guarded"],
                     guard_steps=sp.stats["guard_prefix_steps"], guard_s=round(sp.stats["guard_s"], 3),
                     guard_margins=sp.stats["guard_margins"], margin=sp.margin, ulps=sp.ulps,
                     history=sp.history)
    else:
        s.cache.fraction = 1.0 if mode == "exact" else None
        out, token = [], mx.argmax(y).item()
        try:
            while len(out) < limit and token not in stops:
                out.append(token)
                if len(out) < limit:
                    token = mx.argmax(s.step([token], decode=True)).item()
        finally:
            s.cache.fraction = None
    seconds = time.perf_counter() - t
    ref = out if mode == "exact" else results["exact"]
    same = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), min(len(out), len(ref)))
    identical = out == ref
    return out, dict(mode=mode, tok_s=round(len(out) / seconds, 2), tokens=len(out),
                     decode_s=round(seconds, 6), same_prefix=same, identical=identical,
                     output_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(), **stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=".models/llama8")
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--ram-mib", type=int, default=64)
    p.add_argument("--reuse-mib", type=int, default=384)
    p.add_argument("--documents", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--modes", nargs="+", default=["exact", "auto", "spec-10-8", "spec-25-8"])
    p.add_argument("--docs-root", type=Path, help="frozen README.it.md and docs/ for italiano")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.modes[0] != "exact":
        p.error("exact must be the first reference mode")
    model, tok = load_local(args.model)
    stops = set(tok.eos_token_ids)
    marker = "\x00DOCUMENT\x00"
    template = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    before, after = template.split(marker)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log = args.output.open("x")
    for kind in args.documents:
        body = document(kind, tok, args.context, args.docs_root)
        doc = tok.encode(before + "Read the following document carefully.\n\n" + body,
                         add_special_tokens=False)
        questions = [(name, tok.encode(f"\n\nQuestion: {q}" + after, add_special_tokens=False))
                     for name, q in TASKS[kind]]
        limit = len(doc) + max(len(q) for _, q in questions) + args.tokens + 2
        with Session(model, page_tokens=128, ram_bytes=args.ram_mib << 20, disk_bytes=12 << 30,
                     context_limit=limit, directory=".", workspace_bytes=768 << 20,
                     reuse_bytes=args.reuse_mib << 20, lookahead=True, fraction=None) as s:
            tick = time.perf_counter()
            shared = SharedPrefix(s, doc)
            prefill = time.perf_counter() - tick
            for name, suffix in questions:
                fingerprint = hashlib.sha256(json.dumps([doc, suffix]).encode()).hexdigest()
                results = {}
                for mode in args.modes:
                    out, row = run(s, shared, doc + suffix, mode, args.tokens, stops, results)
                    results[mode] = out
                    row.update(input_sha256=fingerprint, ram_mib=args.ram_mib, reuse_mib=args.reuse_mib,
                               model=args.model, context=len(doc), document=kind, task=name,
                               prefill_s=round(prefill, 1))
                    if mode == "exact":
                        row["text"] = tok.decode(out)[:400]
                    print(json.dumps(row), file=log, flush=True)
                    print(json.dumps({k: row[k] for k in ("task", "mode", "tok_s", "same_prefix",
                                                         "tokens", "identical") if k in row}
                                     | {k: row[k] for k in ("accept", "replay") if k in row}), flush=True)


if __name__ == "__main__":
    main()

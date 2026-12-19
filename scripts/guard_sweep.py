"""Near-tie guard variants: tokens vs exact, speed and guard cost on one input.

Each variant is a comma list of Speculator options, e.g.
"draft=0.25,width=8,adaptive=0,margin=0.05,ulps=0,history=64". Set both margin and
ulps to zero to disable the guard. The exact reference
also stores the top-2 logit gap of every generated token, so guard triggers can
be compared with the real near ties of exact decoding.
"""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import mlx.core as mx

from ssd_kv.adapter import Session
from ssd_kv.model import load_local
from ssd_kv.prefix import SharedPrefix
from ssd_kv.speculative import Speculator

spec = importlib.util.spec_from_file_location("se", Path(__file__).with_name("speculative_eval.py"))
se = importlib.util.module_from_spec(spec)
spec.loader.exec_module(se)


def options(text):
    out = {}
    for item in text.split(","):
        key, value = item.split("=")
        out[key] = (None if value == "auto" else bool(int(value)) if key == "adaptive"
                    else int(value) if key in ("width", "history") else float(value))
    return out


def exact(s, y, limit, stops):
    s.cache.fraction = 1.0
    out, gaps, logits = [], [], y
    try:
        while len(out) < limit:
            top = mx.topk(logits.astype(mx.float32), 2).tolist()
            token = mx.argmax(logits).item()
            if token in stops:
                break
            out.append(token)
            gaps.append(round(abs(top[0] - top[1]), 5))
            if len(out) < limit:
                logits = s.step([token], decode=True)
    finally:
        s.cache.fraction = None
    return out, gaps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--document", required=True, choices=list(se.TASKS))
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--ram-mib", type=int, default=64)
    p.add_argument("--reuse-mib", type=int, default=384)
    p.add_argument("--docs-root", type=Path)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    model, tok = load_local(args.model)
    stops = set(tok.eos_token_ids)
    marker = "\x00DOCUMENT\x00"
    template = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    before, after = template.split(marker)
    body = se.document(args.document, tok, args.context, args.docs_root)
    doc = tok.encode(before + "Read the following document carefully.\n\n" + body, add_special_tokens=False)
    questions = dict(se.TASKS[args.document])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log = args.output.open("x")
    limit = len(doc) + 200 + args.tokens
    with Session(model, page_tokens=128, ram_bytes=args.ram_mib << 20, disk_bytes=12 << 30,
                 context_limit=limit, directory=".", workspace_bytes=768 << 20,
                 reuse_bytes=args.reuse_mib << 20, lookahead=True, fraction=None) as s:
        shared = SharedPrefix(s, doc)
        for task in args.tasks:
            ids = doc + tok.encode(f"\n\nQuestion: {questions[task]}" + after, add_special_tokens=False)
            sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12]
            y = shared.start(ids)
            tick = time.perf_counter()
            ref, gaps = exact(s, y, args.tokens, stops)
            seconds = time.perf_counter() - tick
            ties = sorted((g, i) for i, g in enumerate(gaps))[:5]
            row = dict(task=task, variant="exact", sha=sha, context=len(doc), tokens=len(ref),
                       tok_s=round(len(ref) / seconds, 3), smallest_gaps=ties)
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
            for _ in range(args.repeat):
                for variant in args.variants:
                    y = shared.start(ids)
                    sp = Speculator(s, **options(variant))
                    tick = time.perf_counter()
                    out = sp.generate(y, args.tokens, stops)
                    seconds = time.perf_counter() - tick
                    first = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b),
                                 None if len(out) == len(ref) else min(len(out), len(ref)))
                    st = sp.stats
                    row = dict(task=task, variant=variant, sha=sha, tokens=len(out),
                               margin=sp.margin, ulps=sp.ulps, history=sp.history,
                               identical=out == ref, first_diff=first,
                               ref_gap=gaps[first] if first is not None and first < len(gaps) else None,
                               tok_s=round(len(out) / seconds, 3),
                               accept=round(st["accepted"] / max(1, st["drafted"]), 3),
                               cycles=st["cycles"], replay=st["replay"], guarded=st["guarded"],
                               guard_steps=st["guard_prefix_steps"], guard_s=round(st["guard_s"], 2),
                               guard_margins=st["guard_margins"], seconds=round(seconds, 2))
                    print(json.dumps(row), file=log, flush=True)
                    print(json.dumps({k: row[k] for k in ("task", "variant", "identical", "first_diff",
                                                         "tok_s", "guarded", "guard_steps", "guard_s")}),
                          flush=True)


if __name__ == "__main__":
    main()

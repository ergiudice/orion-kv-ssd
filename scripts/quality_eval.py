"""Does selective decode keep the model's abilities? Real text, real questions.

The document is natural English built locally from the Python standard library
documentation (pydoc), so nothing is downloaded. Facts ("needles") are inserted at
several depths. One shared prefill per context; then, for every mode:

1. questions answered by free greedy generation (selection active while decoding),
   scored by the expected answer and by agreement with the exact answer;
2. a teacher-forced continuation of real document text: perplexity, KL divergence
   from exact and top-1 agreement at every token.

Exact (fraction 1) is the reference: its logits match plain MLX-LM.
"""
import argparse
import hashlib
import json
import pydoc
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ssd_kv.adapter import Session
from ssd_kv.model import load_local
from ssd_kv.prefix import SharedPrefix

MODULES = ["argparse", "collections", "json", "logging", "unittest", "email.message",
           "http.client", "subprocess", "pathlib", "datetime", "decimal", "itertools",
           "functools", "asyncio.tasks", "csv", "sqlite3", "threading", "socket",
           "urllib.request", "xml.etree.ElementTree", "zipfile", "tarfile", "shutil",
           "string", "textwrap", "random", "statistics", "fractions", "heapq", "bisect"]

NEEDLES = [  # (depth, fact)
    (.10, "The secret access code for the Halvard archive is 7319."),
    (.20, "The red notebook belongs to Marguerite Lenoir."),
    (.30, "Dr. Ingrid Solberg's favourite fruit is the persimmon."),
    (.50, "The ferry to Montecarra departs every day at 6:40 in the morning."),
    (.70, "The project codename chosen by the Tallis team was BLUE HERON."),
    (.80, "Marguerite Lenoir lives in the city of Bergen."),
    (.90, "The lighthouse keeper on Isola Brava is named Ottavio Ferri."),
]
QUESTIONS = [  # (question, accepted answers, kind)
    ("What is the secret access code for the Halvard archive?", ["7319"], "fact@10%"),
    ("What is Dr. Ingrid Solberg's favourite fruit?", ["persimmon"], "fact@30%"),
    ("At what time does the ferry to Montecarra depart?", ["6:40"], "fact@50%"),
    ("What project codename did the Tallis team choose?", ["blue heron"], "fact@70%"),
    ("What is the name of the lighthouse keeper on Isola Brava?", ["ottavio"], "fact@90%"),
    ("In which city does the owner of the red notebook live?", ["bergen"], "two-hop 20%+80%"),
]
MODES = {"exact": 1.0, "auto": None, "50%": 0.5, "25%": 0.25}


def corpus(tok, tokens):
    text = []
    for name in MODULES:
        text.append(pydoc.render_doc(name, renderer=pydoc.plaintext))
        ids = tok.encode("\n\n".join(text), add_special_tokens=False)
        if len(ids) > tokens + 600:
            return ids
    raise ValueError("Documentazione insufficiente")


def build(tok, tokens):
    ids = corpus(tok, tokens)
    body = tok.decode(ids[:tokens])
    tail = ids[tokens:tokens + 128]  # real continuation for the fidelity test
    # Insert each fact at the paragraph break nearest to its depth.
    for depth, fact in sorted(NEEDLES, reverse=True):
        at = body.rfind("\n\n", 0, int(len(body) * depth))
        at = at if at > 0 else int(len(body) * depth)
        body = body[:at] + f"\n\n{fact}\n\n" + body[at:]
    return body, tail


def softmax_log(y):
    y = np.asarray(y, np.float64).reshape(-1)
    y -= y.max()
    return y - np.log(np.exp(y).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=".models/llama8")
    p.add_argument("--contexts", type=int, nargs="+", default=[8192, 16384])
    p.add_argument("--answer-tokens", type=int, default=24)
    p.add_argument("--ram-mib", type=int, default=48)
    p.add_argument("--workspace-mib", type=int, default=768)
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model, tok = load_local(args.model)
    stops = set(tok.eos_token_ids)
    # The model's own chat template, split around the user message. Reasoning
    # off, as in the launchers.
    marker = "\x00DOCUMENT\x00"
    template = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    before, after = template.split(marker)
    head = tok.encode(before + "Read the following document carefully.\n\n",
                      add_special_tokens=False)
    log = (args.output / "runs.jsonl").open("x")

    def emit(row):
        print(json.dumps(row), file=log, flush=True)

    for context in args.contexts:
        body, tail = build(tok, context)
        doc = head + tok.encode(body, add_special_tokens=False)
        emit(dict(kind="document", context=context, tokens=len(doc),
                  sha256=hashlib.sha256(body.encode()).hexdigest()))
        suffixes = [tok.encode(f"\n\nQuestion: {q} Answer briefly." + after,
                               add_special_tokens=False) for q, _, _ in QUESTIONS]
        limit = len(doc) + max(max(map(len, suffixes)) + args.answer_tokens, len(tail)) + 2
        with Session(model, page_tokens=128, ram_bytes=args.ram_mib << 20, disk_bytes=8 << 30,
                     context_limit=limit, directory=".", workspace_bytes=args.workspace_mib << 20,
                     lookahead=True, fraction=None) as s:
            t = time.perf_counter()
            shared = SharedPrefix(s, doc)
            emit(dict(kind="prefill", context=context, seconds=time.perf_counter() - t))
            exact_answers, exact_logp = {}, None
            for mode in args.modes:
                s.cache.fraction = MODES[mode]
                # 1. Questions, free generation.
                for (question, accepted, kind), suffix in zip(QUESTIONS, suffixes):
                    y = shared.start(doc + suffix)
                    out, t = [], time.perf_counter()
                    for _ in range(args.answer_tokens):
                        token = mx.argmax(y).item()
                        if token in stops:
                            break
                        out.append(token)
                        y = s.step([token], decode=True)
                    text = tok.decode(out).strip()
                    if mode == "exact":
                        exact_answers[question] = text
                    emit(dict(kind="question", context=context, mode=mode, task=kind,
                              question=question, answer=text,
                              correct=any(a in text.lower() for a in accepted),
                              same_as_exact=text == exact_answers.get(question),
                              tokens=len(out), seconds=time.perf_counter() - t))
                # 2. Teacher-forced real continuation of the document body.
                y = shared.start(doc)
                logp, t = [], time.perf_counter()
                for token in tail:
                    logp.append(softmax_log(y))
                    y = s.step([token], decode=True)
                logp = np.stack(logp)
                nll = -logp[np.arange(len(tail)), tail]
                row = dict(kind="continuation", context=context, mode=mode, tokens=len(tail),
                           perplexity=float(np.exp(nll.mean())), seconds=time.perf_counter() - t,
                           tok_s=len(tail) / (time.perf_counter() - t))
                if mode == "exact":
                    exact_logp = logp
                if exact_logp is not None:
                    kl = (np.exp(exact_logp) * (exact_logp - logp)).sum(-1)
                    row.update(kl_mean=float(kl.mean()), kl_max=float(kl.max()),
                               top1_agree=float((logp.argmax(-1) == exact_logp.argmax(-1)).mean()))
                emit(row)
                print(mode, context, {k: row[k] for k in row if k not in ("kind",)}, flush=True)
    (args.output / "end.json").write_text(json.dumps({"completed": True}))


if __name__ == "__main__":
    main()

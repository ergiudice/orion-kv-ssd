"""Measure exact vs query-ranked decode under a common continuation."""
import json
import random
from pathlib import Path

import numpy as np

from .__main__ import arguments
from .benchmark import SEED, manifest, pressure, run, system
from .model import load_local


def make_prompt(tok, length, case):
    # Move the target between the beginning, middle, and end of the history.
    values = ["violet", "silver", "orange", "yellow", "purple"]
    answer = values[case % len(values)]
    text = " The warehouse inventory includes paper, pens, envelopes and books.\n"
    filler = tok.encode(text, add_special_tokens=False)
    needle = tok.encode(f"\nThe secret color for locker ZETA is {answer}. Remember it.\n",
                        add_special_tokens=False)
    end = tok.encode("\nQuestion: What is the secret color for locker ZETA?\n"
                     "Answer: The secret color for locker ZETA is", add_special_tokens=False)
    free = length-len(needle)-len(end)
    if free < 1:
        raise ValueError("Contesto troppo corto per il prompt")
    prefix = (filler*(1+free//len(filler)))[:free]
    location = int(free * [.45, .05, .86, .27, .65][case % 5])
    return prefix[:location]+needle+prefix[location:]+end, location, answer


def compare(target, scores):
    # KL(reference || candidate) per position, excluding the common prefill logit.
    def logp(x):
        x = x[1:].astype("f8")
        x -= x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))
    a, b = logp(target), logp(scores)
    match = (target[1:].argmax(axis=1) == scores[1:].argmax(axis=1))
    return dict(matches=int(match.sum()), agreement=float(match.mean()),
                mean_kl=float(np.mean(np.sum(np.exp(a)*(a-b), axis=1))),
                max_logit_error=float(np.abs(scores-target).max()))


def main():
    parser = arguments()
    parser.add_argument("--context", type=int, default=1088)
    parser.add_argument("--decode", type=int, default=12)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model, tok = load_local(args.model)
    if min(args.repeat, args.context, args.decode, args.page) <= 0 or (
            args.context+args.decode+1 > model.args.max_position_embeddings):
        parser.error("Parametri o contesto non validi")
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    env = manifest(model, args)
    env["cases"] = [make_prompt(tok, args.context, i) for i in range(args.repeat)]
    (root/"manifest.json").write_text(json.dumps(env, indent=2))
    rng = random.Random(SEED)
    with (root/"runs.jsonl").open("x") as f:
        for i, (ids, location, answer) in enumerate(env["cases"]):
            reference, baseline = run(model, args, ids, "fp16")
            teacher = reference["predictions"]
            reference.update(case=i, location=location, expected=answer, text=tok.decode(teacher))
            print(json.dumps(reference), file=f, flush=True)
            data = {}
            for mode in rng.sample(["exact", "sparse-50", "sparse-25"], 3):
                row, scores = run(model, args, ids, mode, teacher)
                data[mode] = row, scores
                print(i, mode, round(row["decode_tps"], 2), "tok/s",
                      row["decode_read_bytes"], "bytes", flush=True)
            exact, target = data["exact"]
            if not exact["decode_read_bytes"]:
                raise ValueError("Nessuna pagina su file, ridurre la RAM o allungare il prompt")
            for mode, (row, scores) in data.items():
                if row["slots"] != exact["slots"] or row["prefill_read_bytes"] != exact["prefill_read_bytes"]:
                    raise ValueError("Budget non confrontabili, regolare --ram-mib")
                if not np.array_equal(target[0], scores[0]):
                    raise ValueError("Prefill diverso dalla prova exact")
                row.update(case=i, vs_exact=compare(target, scores), vs_resident=compare(baseline, scores),
                           saved_fraction=1-row["decode_read_bytes"]/exact["decode_read_bytes"])
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
    (root/"end.json").write_text(json.dumps(dict(system=system(), pressure=pressure()), indent=2))


if __name__ == "__main__":
    main()

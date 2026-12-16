"""Delay the question until selection is active. No teacher forcing."""
import json
from pathlib import Path
import random

import mlx.core as mx

from .__main__ import arguments, options
from .adapter import Session
from .model import load_local


def main():
    parser = arguments()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model, tok = load_local(args.model)
    rng = random.Random(42)
    def encode(s):
        return tok.encode(s, add_special_tokens=False)
    filler = encode(" Locker ALFA is blue. Locker BRAVO is green. Locker CHARLIE is white.\n")
    question = encode("\nWhat color is locker ZETA? Answer: Locker ZETA is")
    with Path(args.output).open("x") as f:
        for location, expected in [(430, "violet"), (72, "silver"), (884, "orange")]:
            fact = encode(f"\nLocker ZETA is {expected}.\n")
            prefix = (filler*100)[:1088]
            prefix[location:location+len(fact)] = fact
            for fraction in rng.sample([1., .5, .25], 3):
                with Session(model, **options(args), fraction=fraction, context_limit=1152) as s:
                    for start in range(0, len(prefix), args.page):
                        s.step(prefix[start:start+args.page])
                    before = s.cache.store.read_bytes
                    for token in question:
                        y = s.step([token], decode=True)
                    generated = []
                    for _ in range(5):
                        token = mx.argmax(y).item()
                        if token in tok.eos_token_ids:
                            break
                        generated.append(token)
                        if len(generated) < 5:
                            y = s.step([token], decode=True)
                    text = tok.decode(generated)
                    first = text.strip().lower().split()
                    hit = bool(first and first[0].strip(".,!?;:*") == expected)
                    row = dict(model=args.model, prefix=len(prefix), location=location,
                               question_tokens=len(question), expected=expected, fraction=fraction,
                               answer=text, hit=hit, ids=generated, slots=s.cache.slots,
                               question_and_decode_bytes=s.cache.store.read_bytes-before)
                    print(json.dumps(row), file=f, flush=True)
                    print(expected, fraction, repr(text), hit, flush=True)


if __name__ == "__main__":
    main()

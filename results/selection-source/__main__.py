"""Generate greedily from a local model. Prompts are never logged."""
import argparse
import json
import sys

import mlx.core as mx

from .adapter import Session
from .model import load_local


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=".models/smol")
    p.add_argument("--ram-mib", type=int, default=4, help="budget pagine e staging KV")
    p.add_argument("--disk-mib", type=int, default=256)
    p.add_argument("--page", type=int, default=128)
    p.add_argument("--directory", default=".", help="volume per file KV temporaneo")
    p.add_argument("--prefetch", action="store_true")
    p.add_argument("--cached", action="store_true", help="consenti cache del filesystem")
    return p


def options(args):
    return dict(page_tokens=args.page, ram_bytes=args.ram_mib*2**20,
                disk_bytes=args.disk_mib*2**20, directory=args.directory,
                prefetch=args.prefetch, nocache=not args.cached)


def main():
    parser = arguments()
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="frazione delle pagine su file in decode, 1 = exact")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--raw", action="store_true", help="non applicare il template chat")
    args = parser.parse_args()
    prompt = sys.stdin.read()
    if not prompt.strip() or args.tokens < 1:
        parser.error("Passa il prompt su stdin e un numero positivo di token")
    model, tok = load_local(args.model)
    if args.raw:
        ids = tok.encode(prompt)
    else:
        text = tok.apply_chat_template([dict(role="user", content=prompt)],
                                       add_generation_prompt=True, tokenize=False)
        ids = tok.encode(text, add_special_tokens=False)
    if not ids or len(ids)+args.tokens > model.args.max_position_embeddings:
        parser.error("Prompt vuoto o finestra nativa superata")
    with Session(model, **options(args), fraction=args.fraction, context_limit=len(ids)+args.tokens) as s:
        store = s.cache.store
        for i in range(0, len(ids), args.page):
            y = s.step(ids[i:i+args.page])
        prefill = store.read_bytes
        generated = []
        for i in range(args.tokens):
            if i:
                y = s.step([generated[-1]], decode=True)
            token = mx.argmax(y).item()
            if token in tok.eos_token_ids:
                break
            generated.append(token)
        print(tok.decode(generated))
        print(json.dumps(dict(prompt_tokens=len(ids), output_tokens=len(generated),
                              fraction=args.fraction, index_bytes=s.cache.index_bytes,
                              hot_bytes=s.cache.hot.nbytes, staging_budget=s.cache.reserve,
                              prefill_read_bytes=prefill, decode_read_bytes=store.read_bytes-prefill,
                              write_bytes=store.written, nocache=store.nocache)), file=sys.stderr)


if __name__ == "__main__":
    main()

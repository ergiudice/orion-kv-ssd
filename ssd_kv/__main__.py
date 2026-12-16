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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--adaptive", action="store_true", help="scegli 25/50/100%% per strato e token")
    mode.add_argument("--fraction", type=float, default=1.0,
                        help="frazione delle pagine su file in decode, 1 = exact")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--raw", action="store_true", help="non applicare il template chat")
    args = parser.parse_args()
    prompt = sys.stdin.read()
    if not prompt.strip() or args.tokens < 1:
        parser.error("Passa il prompt su stdin e un numero positivo di token")
    if not 0 < args.fraction <= 1 or args.page <= 0:
        parser.error("Servono frazione in (0, 1] e pagina positiva")
    model, tok = load_local(args.model)
    if args.raw:
        ids = tok.encode(prompt)
    else:
        text = tok.apply_chat_template([dict(role="user", content=prompt)],
                                       add_generation_prompt=True, tokenize=False, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
    if not ids or len(ids)+args.tokens > model.args.max_position_embeddings:
        parser.error("Prompt vuoto o finestra nativa superata")
    with Session(model, **options(args), fraction=None if args.adaptive else args.fraction, context_limit=len(ids)+args.tokens) as s:
        store = s.cache.store
        y = s.prefill(ids)
        prefill = store.read_bytes
        full_read = 0
        generated = []
        for i in range(args.tokens):
            if i:
                full_read += (s.cache.cold_count(s.cache.positions[0])
                              * store.layers * store.record_bytes)
                y = s.step([generated[-1]], decode=True)
            token = mx.argmax(y).item()
            if token in tok.eos_token_ids:
                break
            generated.append(token)
        print(tok.decode(generated))
        actual = store.read_bytes-prefill
        saving = round(100*(1-actual/full_read), 2) if full_read else None
        print(json.dumps(dict(prompt_tokens=len(ids), output_tokens=len(generated),
                              fraction="adaptive" if args.adaptive else args.fraction,
                              decisions=dict(s.cache.index.decisions) if args.adaptive else {},
                              index_bytes=s.cache.index_bytes,
                              hot_bytes=s.cache.hot.nbytes, staging_budget=s.cache.reserve,
                              prefill_read_bytes=prefill, decode_read_bytes=actual,
                              full_decode_bytes_same_slots=full_read, saved_percent=saving,
                              write_bytes=store.written, nocache=store.nocache)), file=sys.stderr)


if __name__ == "__main__":
    main()

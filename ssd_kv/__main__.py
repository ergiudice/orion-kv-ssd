"""Generate greedily from a local model. Prompts are never logged."""
import argparse
import json
import sys
import time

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


def precision(value):
    return value if value == "mixed" else int(value)


def speed_options(parser):
    parser.add_argument("--fine", action="store_true", help="quota adattiva a singola pagina")
    parser.add_argument("--scratch-mib", type=int, default=0,
                        help="budget stimato dei temporanei MLX durante il prefill")
    parser.add_argument("--reuse-mib", type=int, default=0,
                        help="parte dello spazio temporaneo per le pagine frequenti, massimo 50%%")
    parser.add_argument("--lookahead", action="store_true",
                        help="anticipa la lettura del prossimo strato, implica --prefetch")
    parser.add_argument("--workspace-mib", type=int, default=0,
                        help="spazio extra per prefill per strato e attenzione fusa")
    parser.add_argument("--ssd-bits", type=precision, choices=(4, 8, 16, "mixed"), default=16,
                        help="precisione KV su file, mixed = K4 e V2/V8")


def options(args):
    return dict(fine=getattr(args, "fine", False),
                scratch_bytes=getattr(args, "scratch_mib", 0)*2**20,
                page_tokens=args.page, ram_bytes=args.ram_mib*2**20,
                disk_bytes=args.disk_mib*2**20, directory=args.directory,
                prefetch=args.prefetch, nocache=not args.cached,
                workspace_bytes=getattr(args, "workspace_mib", 0)*2**20,
                reuse_bytes=getattr(args, "reuse_mib", 0)*2**20,
                lookahead=getattr(args, "lookahead", False),
                ssd_bits=getattr(args, "ssd_bits", 16))


def main():
    parser = arguments()
    speed_options(parser)
    parser.add_argument("--spill-hidden", action="store_true", help="consenti attivazioni temporanee su file nel prefill")
    parser.add_argument("--stream", action="store_true", help="mostra i token durante la generazione")
    parser.add_argument("--interactive", action="store_true", help="una richiesta per riga con pesi condivisi")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--adaptive", action="store_true", help="scegli 25/50/100%% per strato e token")
    mode.add_argument("--fraction", type=float, default=1.0,
                        help="frazione delle pagine su file in decode, 1 = exact")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--raw", action="store_true", help="non applicare il template chat")
    args = parser.parse_args()
    if not 0 <= args.reuse_mib <= args.workspace_mib // 2:
        parser.error("Il riuso non può superare metà dello spazio temporaneo")
    if args.tokens < 1 or args.workspace_mib < 0:
        parser.error("Numero di token o spazio temporaneo non valido")
    if not 0 < args.fraction <= 1 or args.page <= 0:
        parser.error("Servono frazione in (0, 1] e pagina positiva")
    if not args.interactive:
        prompt = sys.stdin.read()
        if not prompt.strip():
            parser.error("Passa il prompt su stdin")
    if args.workspace_mib:
        mx.set_cache_limit(256*2**20)
    model, tok = load_local(args.model)
    if not args.interactive:
        try:
            generate(model, tok, args, prompt)
        except (ValueError, BufferError) as exc:
            parser.error(str(exc))
        return
    while True:
        try:
            prompt = input("Domanda > " if sys.stdin.isatty() else "")
        except EOFError:
            break
        if prompt.strip().lower() == "esci":
            break
        if prompt.strip():
            try:
                generate(model, tok, args, prompt)
            except (ValueError, BufferError) as exc:
                print(str(exc), file=sys.stderr)


def generate(model, tok, args, prompt):
    if args.raw:
        ids = tok.encode(prompt)
    else:
        text = tok.apply_chat_template([dict(role="user", content=prompt)],
                                       add_generation_prompt=True, tokenize=False, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
    if not ids or len(ids)+args.tokens > model.args.max_position_embeddings:
        raise ValueError("Prompt vuoto o finestra nativa superata")
    stream = tok.detokenizer if args.stream else None
    started = time.perf_counter()
    with Session(model, **options(args), fraction=None if args.adaptive else args.fraction,
                 context_limit=len(ids)+args.tokens, spill_hidden=args.spill_hidden) as s:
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
            if i == 0:
                first = time.perf_counter()
            if token in tok.eos_token_ids:
                break
            generated.append(token)
            if stream is not None:
                stream.add_token(token)
                print(stream.last_segment, end="", flush=True)
        elapsed = time.perf_counter()-first
        if stream is not None:
            stream.finalize()
            print(stream.last_segment, flush=True)
        else:
            print(tok.decode(generated), flush=True)
        actual = store.read_bytes-prefill
        saving = round(100*(1-actual/full_read), 2) if full_read else None
        print(json.dumps(dict(prompt_tokens=len(ids), output_tokens=len(generated),
                              fraction="adaptive" if args.adaptive else args.fraction,
                              decisions=dict(s.cache.index.decisions) if args.adaptive else {},
                              ttft_ms=round((first-started)*1000, 2),
                              decode_steps=i, decode_steps_s=round(i/elapsed, 3) if i and elapsed else None,
                              layer_first=s.layer_first, layer_first_tokens=s.layer_first_tokens,
                              workspace_mib=args.workspace_mib, prefill_tile=s.tile,
                              ssd_bits=store.bits, fused_calls=s.fused_calls, stream_calls=s.stream_calls,
                              index_bytes=s.cache.index_bytes,
                              hot_bytes=s.cache.hot.nbytes, staging_budget=s.cache.reserve,
                              hidden_read_bytes=s.hidden_reads, hidden_write_bytes=s.hidden_writes,
                              prefill_read_bytes=prefill, decode_read_bytes=actual,
                              full_decode_bytes_same_slots=full_read, saved_percent=saving,
                              pipeline=s.pipeline_stats(),
                              read_calls=store.read_calls, write_bytes=store.written, nocache=store.nocache)), file=sys.stderr)


if __name__ == "__main__":
    main()

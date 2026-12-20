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
    p.add_argument("--ram-mib", type=mib, default="auto",
                   help="budget pagine e staging KV, auto = due pagine recenti per strato più la riserva")
    p.add_argument("--disk-mib", type=mib, default="auto",
                   help="limite del file KV, auto = quanto serve al contesto se c'è spazio")
    p.add_argument("--page", type=int, default=128)
    p.add_argument("--directory", default=".", help="volume per file KV temporaneo")
    p.add_argument("--prefetch", action="store_true")
    p.add_argument("--cached", action="store_true", help="consenti cache del filesystem")
    return p


def mib(value):
    return value if value == "auto" else int(value)


def _bytes(value):
    return value if value == "auto" else value*2**20


def precision(value):
    return value if value == "mixed" else int(value)


def speed_options(parser):
    parser.add_argument("--fine", action="store_true", help="quota adattiva a singola pagina")
    parser.add_argument("--scratch-mib", type=int, default=0,
                        help="budget stimato dei temporanei MLX durante il prefill")
    parser.add_argument("--reuse-mib", type=mib, default="auto",
                        help="pagine KV tenute in RAM; auto = quanto la RAM libera consente, "
                             "ricontrollato a ogni passo; un numero = parte fissa dello spazio "
                             "temporaneo, massimo 50%%")
    parser.add_argument("--lookahead", action="store_true",
                        help="anticipa la lettura del prossimo strato, implica --prefetch")
    parser.add_argument("--workspace-mib", type=mib, default="auto",
                        help="spazio extra per prefill per strato e attenzione fusa, "
                             "auto = dalla RAM libera, SSD solo se non basta")
    parser.add_argument("--ssd-bits", type=precision, choices=(4, 8, 16, "mixed"), default=16,
                        help="precisione KV su file, mixed = K4 e V2/V8")


def options(args):
    return dict(fine=getattr(args, "fine", False),
                scratch_bytes=getattr(args, "scratch_mib", 0)*2**20,
                page_tokens=args.page, ram_bytes=_bytes(args.ram_mib),
                disk_bytes=_bytes(args.disk_mib), directory=args.directory,
                prefetch=args.prefetch, nocache=not args.cached,
                workspace_bytes=_bytes(getattr(args, "workspace_mib", 0)),
                reuse_bytes=_bytes(getattr(args, "reuse_mib", 0)),
                lookahead=getattr(args, "lookahead", False),
                ssd_bits=getattr(args, "ssd_bits", 16))


def main():
    parser = arguments()
    speed_options(parser)
    parser.add_argument("--spill-hidden", action="store_true", help="consenti attivazioni temporanee su file nel prefill")
    parser.add_argument("--stream", action="store_true", help="mostra i token durante la generazione")
    parser.add_argument("--interactive", action="store_true", help="una richiesta per riga con pesi condivisi")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--speculative", action="store_true",
                      help="spec-10-8 sperimentale, bozza al 10%% e verifica su tutte le pagine")
    mode.add_argument("--adaptive", action="store_true", help="scegli 25/50/100%% per strato e token")
    mode.add_argument("--fraction", type=float, default=1.0,
                        help="frazione delle pagine su file in decode, 1 = exact")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--raw", action="store_true", help="non applicare il template chat")
    args = parser.parse_args()
    fixed = args.workspace_mib != "auto"
    reuse = args.reuse_mib != "auto"
    if fixed and reuse and not 0 <= args.reuse_mib <= args.workspace_mib // 2:
        parser.error("Il riuso non può superare metà dello spazio temporaneo")
    if args.tokens < 1 or fixed and args.workspace_mib < 0 or reuse and args.reuse_mib < 0:
        parser.error("Numero di token o spazio temporaneo non valido")
    if not 0 < args.fraction <= 1 or args.page <= 0:
        parser.error("Servono frazione in (0, 1] e pagina positiva")
    if args.speculative and args.page <= 8:
        parser.error("spec-10-8 richiede pagine di almeno 9 token")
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


def _greedy(session, logits, limit, stops):
    for i in range(limit):
        if i:
            logits = session.step([token], decode=True)
        token = mx.argmax(logits).item()
        if token in stops:
            break
        yield token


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
    fraction = None if args.adaptive or args.speculative else args.fraction
    with Session(model, **options(args), fraction=fraction,
                 context_limit=len(ids)+args.tokens, spill_hidden=args.spill_hidden) as s:
        store = s.cache.store
        y = s.prefill(ids)
        prefill = store.read_bytes
        spec = None
        if args.speculative:
            from .speculative import Speculator
            spec = Speculator(s, draft=.10, width=8)
            tokens = spec.iter_tokens(y, args.tokens, tok.eos_token_ids)
        else:
            tokens = _greedy(s, y, args.tokens, tok.eos_token_ids)
        generated = []
        first = None
        for token in tokens:
            if first is None:
                first = time.perf_counter()
            generated.append(token)
            if stream is not None:
                stream.add_token(token)
                print(stream.last_segment, end="", flush=True)
        end = time.perf_counter()
        if first is None:
            first = end
        elapsed = end-first
        # Count committed positions only. Draft and replay reads remain in actual.
        steps = s.cache.positions[0]-len(ids)
        full_read = sum(s.cache.cold_count(len(ids)+j) for j in range(steps))
        full_read *= store.layers * store.record_bytes
        if stream is not None:
            stream.finalize()
            print(stream.last_segment, flush=True)
        else:
            print(tok.decode(generated), flush=True)
        actual = store.read_bytes-prefill
        saving = round(100*(1-actual/full_read), 2) if full_read else None
        print(json.dumps(dict(prompt_tokens=len(ids), output_tokens=len(generated),
                              fraction="adaptive" if args.adaptive else args.fraction,
                              speculative=(dict(profile="spec-10-8", margin=spec.margin, ulps=spec.ulps, **spec.stats)
                                           if spec else None),
                              decisions=dict(s.cache.index.decisions) if args.adaptive else {},
                              ttft_ms=round((first-started)*1000, 2),
                              decode_steps=steps,
                              decode_steps_s=round(steps/elapsed, 3) if steps and elapsed else None,
                              layer_first=s.layer_first, layer_first_tokens=s.layer_first_tokens,
                              workspace_mib=s.workspace >> 20, workspace_auto=s.auto_workspace,
                              workspace_reserved_bytes=s.workspace_reserved(),
                              spill_hidden=s.spill_hidden, disk_limit_mib=store.limit >> 20,
                              prefill_tile=s.tile,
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

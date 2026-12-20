"""Ask independent questions about one UTF-8 document in a local session."""
import argparse
import json
from pathlib import Path
import sys
import time

import mlx.core as mx

from .__main__ import _bytes, mib
from .adapter import Session
from .model import load_local
from .prefix import SharedPrefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("--model", choices=("smol", "llama8", "defiant", "qwen4", "qwen3moe"), default="smol")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--suffix", type=int, default=512, help="spazio per domanda e risposta")
    parser.add_argument("--workspace-mib", type=mib, default="auto",
                        help="auto = dalla RAM libera, SSD solo se non basta")
    parser.add_argument("--memory-gib", type=int, default=8, help="budget Qwen4")
    parser.add_argument("--persist", action=argparse.BooleanOptionalAction, default=True,
                        help="riusa il documento tra sessioni (predefinito); --no-persist per disattivare")
    parser.add_argument("--cache-dir", type=Path, help="directory privata, implica --persist")
    parser.add_argument("--refresh", action="store_true", help="ricalcola la copia persistente")
    args = parser.parse_args()
    if args.persist or args.refresh:
        args.cache_dir = args.cache_dir or Path.home() / "Library/Caches/Orion/prefixes"
    if not 0 < args.tokens < args.suffix or args.workspace_mib != "auto" and args.workspace_mib < 0:
        parser.error("Budget di generazione o workspace non valido")
    try:
        text = args.document.read_text(encoding="utf-8").rstrip()
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    if not text:
        parser.error("Documento vuoto")
    mx.set_cache_limit(128 << 20)
    qwen = args.model == "qwen4"
    if qwen:
        from .qwen4_run import Qwen4, Tokenizer, find_local
        tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")
        # Chat template of chat_template.jinja, thinking off, as for the other models.
        prefix = tok.encode("<|im_start|>user\n"+text, add_special_tokens=False).ids
        def encode(t):
            return tok.encode(t+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                              add_special_tokens=False).ids
        stop = (248044, 248046)
        model_path = find_local()
        session = Qwen4(model_path, len(prefix)+args.suffix, memory_gib=args.memory_gib)
    else:
        model_path = Path(".models") / args.model
        model, tok = load_local(model_path)
        # Split the chat template, not the document. Tokenize the fixed part
        # only once, with a deliberate token boundary before the separator.
        marker = "__ORION_QUESTION__"
        while marker in text:
            marker += "_"
        template = tok.apply_chat_template(
            [dict(role="user", content=text+marker)], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        if template.count(marker) != 1:
            parser.error("Template chat non compatibile")
        header, footer = template.split(marker)
        prefix = tok.encode(header, add_special_tokens=False)
        def encode(t):
            return tok.encode(t+footer, add_special_tokens=False)
        stop = tok.eos_token_ids
        page, ram = {"smol": (128, 4), "llama8": (512, 96), "defiant": (512, 32),
                     "qwen3moe": (512, 64)}[args.model]
        session = Session(model, context_limit=len(prefix)+args.suffix,
                          page_tokens=page, ram_bytes=ram<<20, disk_bytes="auto",
                          workspace_bytes=_bytes(args.workspace_mib), lookahead=True,
                          reuse_bytes="auto",
                          spill_hidden=True)
    def experts():
        store = None if qwen else getattr(model, "expert_store", None)
        return store.stats() if store else {}

    with session as s:
        t = time.perf_counter()
        if args.cache_dir:
            from .persistence import persistent_prefix
            doc, status = persistent_prefix(s, prefix, args.cache_dir, model_path,
                                            refresh=args.refresh)
        else:
            doc, status = SharedPrefix(s, prefix), "disabled"
        print(json.dumps(dict(snapshot=status, prefix_tokens=len(prefix), prefill_s=time.perf_counter()-t,
                              hot_copy_bytes=doc.hot.nbytes,
                              hidden_writes=getattr(s, "hidden_writes", 0),
                              **experts())), file=sys.stderr)
        while True:
            if sys.stdin.isatty():
                print("Domanda (esci per chiudere) > ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if not line or line.strip().lower() == "esci":
                break
            if not line.strip():
                continue
            t = time.perf_counter()
            suffix = encode("\n\n"+line.strip())
            if len(suffix)+args.tokens > args.suffix:
                print("Domanda troppo lunga per --suffix", file=sys.stderr)
                continue
            y = doc.start(prefix+suffix)
            out = []
            for i in range(args.tokens):
                token = mx.argmax(y).item()
                if not i:
                    first = time.perf_counter()-t
                if token in stop:
                    break
                out.append(token)
                if i+1 < args.tokens:
                    y = s.forward([token]) if qwen else s.step([token], decode=True)
            total = time.perf_counter()-t
            print(tok.decode(out), flush=True)
            print(json.dumps(dict(reused=len(prefix), suffix=len(suffix), first_s=first,
                                  output_tokens=len(out), total_s=total,
                                  decode_tok_s=(len(out)-1)/(total-first) if len(out) > 1 else None,
                                  **experts())),
                  file=sys.stderr)


if __name__ == "__main__":
    main()

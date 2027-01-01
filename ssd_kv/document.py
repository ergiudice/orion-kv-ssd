"""Chat about one UTF-8 document (or none) in a local session.

By default every question continues the conversation: earlier questions and
answers stay in the context and are not computed again (ssd_kv.conversation).
--no-chat asks independent questions, each from the document alone."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

import mlx.core as mx

from .__main__ import _bytes, mib
from .adapter import Session
from .model import load_local
from .conversation import Conversation
from .lang import LEAVE, say
from .prefix import SharedPrefix


class Live:
    """Print an answer while it is generated. The text shown is exactly the
    final decode: a piece that may still change (a split character) waits."""

    def __init__(self, decode):
        self.decode, self.shown = decode, ""

    def show(self, out, end=False):
        text = self.decode(out)
        if text.startswith(self.shown) and (end or not text.endswith("\ufffd")):
            print(text[len(self.shown):], end="", flush=True)
            self.shown = text
        if end:
            print(flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path, nargs="?",
                        help="testo UTF-8; senza documento è una chat semplice")
    parser.add_argument("--model", choices=("smol", "llama8", "defiant", "qwen4", "qwen3moe"), default="smol")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--suffix", type=int, help="spazio per domande e risposte "
                        "(in chat cresce fino al limite nativo, 512 con --no-chat)")
    parser.add_argument("--chat", action=argparse.BooleanOptionalAction, default=True,
                        help="ogni domanda continua la conversazione (predefinito); "
                             "--no-chat per domande indipendenti sul documento")
    parser.add_argument("--adaptive-context", action="store_true",
                        help="sperimentale: seleziona turni interi da un archivio locale "
                             "temporaneo. Può cambiare la risposta")
    parser.add_argument("--semantic-context", action="store_true",
                        help="chat sperimentale con MiniLM e JevStyle locali. Mantiene "
                             "lo storico completo finché entra, poi recupera turni interi")
    parser.add_argument("--workspace-mib", type=mib, default="auto",
                        help="auto = dalla RAM libera, SSD solo se non basta")
    parser.add_argument("--memory-gib", type=int, default=8, help="budget Qwen4")
    parser.add_argument("--global-experts", action="store_true", help="LRU globale Qwen4 sperimentale")
    parser.add_argument("--head-index", action="store_true",
                        help="indicizza i messaggi utente Qwen4 per il comando /recall")
    parser.add_argument("--packed-reuse", action="store_true",
                        help="Qwen4, riuso delle pagine miste compresse fuori dal mirror")
    parser.add_argument("--persist", action=argparse.BooleanOptionalAction, default=True,
                        help="riusa il documento tra sessioni (predefinito); --no-persist per disattivare")
    parser.add_argument("--cache-dir", type=Path, help="directory privata, implica --persist")
    parser.add_argument("--refresh", action="store_true", help="ricalcola la copia persistente")
    parser.add_argument("--no-drafts", dest="drafts", action="store_false",
                        help="non proporre testo già presente nella conversazione")
    args = parser.parse_args()
    if args.global_experts and (args.model != "qwen4" or not args.memory_gib):
        parser.error("--global-experts richiede Qwen4 con --memory-gib")
    if args.head_index and (args.model != "qwen4" or not args.chat):
        parser.error("--head-index richiede una chat Qwen4")
    if args.packed_reuse and args.model != "qwen4":
        parser.error("--packed-reuse richiede --model qwen4")
    if args.semantic_context:
        args.adaptive_context = True
    if args.adaptive_context and not args.chat:
        parser.error("Il recupero dei turni richiede una chat")
    if args.semantic_context:
        from .semantic import check_install
        try:
            check_install()
        except FileNotFoundError as exc:
            parser.error(str(exc))
    if args.suffix is None and not args.chat:
        args.suffix = 512
    if args.document is None:
        args.persist = args.refresh = False
    if args.persist or args.refresh:
        args.cache_dir = args.cache_dir or Path.home() / "Library/Caches/Orion/prefixes"
    if (args.tokens < 1 or args.suffix is not None and args.tokens >= args.suffix
            or args.workspace_mib != "auto" and args.workspace_mib < 0):
        parser.error("Budget di generazione o workspace non valido")
    text = ""
    if args.document is not None:
        try:
            text = args.document.read_text(encoding="utf-8").rstrip()
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        if not text:
            parser.error("Documento vuoto")
    # Joins the document and the first question in one user message.
    joint = "\n\n" if text else ""
    mx.set_cache_limit(128 << 20)
    qwen = args.model == "qwen4"
    if qwen:
        from .qwen4_run import Qwen4, Tokenizer, find_local
        tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")
        # The chat format inside the GGUF, thinking off, as for the other models.
        prefix = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"+text,
                            add_special_tokens=False).ids
        def encode(t):
            return tok.encode(t+"<|im_end|>\n<|im_start|>assistant\n<think></think>",
                              add_special_tokens=False).ids
        # After an answer: close it and open the next user message.
        between = "<|im_end|>\n<|im_start|>user\n"
        stop = (248044, 248046)
        model_path = find_local()
        limit = None if args.suffix is None else len(prefix) + args.suffix
        session = Qwen4(model_path, limit, memory_gib=args.memory_gib,
                        packed_reuse=args.packed_reuse, global_experts=args.global_experts)
        if args.chat and args.drafts:
            from .qwen4_dflash import attach
            attach(session)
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
        between = _between(tok)
        if between is None:
            parser.error("Template chat senza turni successivi")
        stop = tok.eos_token_ids
        page, ram = {"smol": (128, 4), "llama8": (512, 96), "defiant": (512, 32),
                     "qwen3moe": (512, 64)}[args.model]
        limit = (None if args.suffix is None else
                 min(len(prefix)+args.suffix, model.args.max_position_embeddings))
        session = Session(model, context_limit=limit,
                          page_tokens=page, ram_bytes=ram<<20, disk_bytes="auto",
                          workspace_bytes=_bytes(args.workspace_mib), lookahead=True,
                          reuse_bytes="auto",
                          spill_hidden=True)
    def experts():
        store = None if qwen else getattr(model, "expert_store", None)
        return store.stats() if store else {}

    with session as s, ExitStack() as cleanup:
        index = None
        if args.head_index:
            from .head_index import HeadIndex, queries
            index = HeadIndex()
            cleanup.callback(index.close)
            previews = []
        archive = None
        if args.adaptive_context:
            from .turn_memory import TurnMemory
            archive = TurnMemory(semantic=args.semantic_context)
            cleanup.callback(archive.close)
        c = s.cache
        # Include the hot ring. The disk budget is a ceiling, not an allocation.
        disk_pages = c.store.limit // (c.store.layers * c.store.record_bytes)
        context = min(c.context, (c.slots + disk_pages) * c.page)
        if context <= len(prefix) + args.tokens:
            parser.error("Documento troppo lungo per la finestra del modello o lo spazio SSD")
        args.suffix = context - len(prefix)
        t = time.perf_counter()
        if args.cache_dir:
            from .persistence import persistent_prefix
            doc, status = persistent_prefix(s, prefix, args.cache_dir, model_path,
                                            refresh=args.refresh)
        else:
            doc, status = SharedPrefix(s, prefix), "disabled"
# At a terminal: text as it comes, no counters. Scripts get both, unchanged.
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
        if not interactive:
                    print(json.dumps(dict(snapshot=status, prefix_tokens=len(prefix), prefill_s=time.perf_counter()-t,
                                  hot_copy_bytes=doc.hot.nbytes,
                                  hidden_writes=getattr(s, "hidden_writes", 0),
                                  **experts())), file=sys.stderr)
        conv = Conversation(s, start=doc) if args.chat else None
        history = list(prefix)
        active = []
        while True:
            if sys.stdin.isatty():
                print(("\n" if interactive else "") + say("Domanda (esci per chiudere) > ", "Question (exit to close) > "), end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if not line or line.strip().lower() in LEAVE:
                break
            if not line.strip():
                continue
            t = time.perf_counter()
            question = line.strip()
            if index is not None and question.split()[0] == "/recall":
                query = question[len("/recall"):].strip()
                try:
                    tokens = tok.encode("<|im_start|>" + query, add_special_tokens=False).ids
                    ranked = index.rank(queries(s, tokens)) if previews else []
                    print(json.dumps(dict(candidates=[dict(turn=i, score=p, preview=previews[i-1])
                                                       for i, p in ranked[:3]],
                                          indexed=len(previews), index_bytes=index.nbytes,
                                          index_error=index.error), ensure_ascii=False), flush=True)
                except (ValueError, OSError) as exc:
                    print(f"Ricerca non disponibile: {exc}", file=sys.stderr)
                continue
            more = archive.count if archive else len(history) > len(prefix)
            suffix = encode((between if more else joint) + question)
            decision = {}
            if not args.chat and len(suffix)+args.tokens > args.suffix:
                print(say("Domanda troppo lunga per --suffix", "Question too long for --suffix"), file=sys.stderr)
                continue
            if args.chat:
                if archive:
                    try:
                        selected = archive.select(question, args.suffix - len(suffix) - args.tokens,
                                                  active=active)
                    except BufferError as exc:
                        print(str(exc), file=sys.stderr)
                        continue
                    if active != selected.turns:
                        history = prefix + archive.read_tokens(selected)
                    decision = dict(context_mode=selected.mode, history_tokens=archive.total,
                                    omitted_turns=selected.omitted, recalled_turns=len(selected.turns),
                                    **selected.stats)
                    if selected.omitted:
                        print(f"Contesto adattivo: {selected.omitted} turni esclusi dalla domanda",
                              file=sys.stderr)
                ids = history + suffix
                if len(ids) + args.tokens > len(prefix) + args.suffix:
                    print(say("Conversazione piena: limite di contesto o SSD raggiunto",
                              "Conversation full: context or SSD limit reached"), file=sys.stderr)
                    continue
                if index is not None and index.error is None:
                    # Preserve the chat tokenizer's exact boundaries.
                    sep = between if more else joint
                    start = len(history) + len(tok.encode(sep, add_special_tokens=False).ids)
                    end = len(ids) - len(encode(""))
                    with index.capture(s, start, end):
                        y = conv.prompt(ids)
                    if index.error is None:
                        previews.append(question[:200])
                    else:
                        print(f"Indicizzazione sospesa: {index.error}", file=sys.stderr)
                    decision.update(index_bytes=index.nbytes, indexed=len(previews))
                else:
                    y = conv.prompt(ids)
            else:
                y = doc.start(prefix+suffix)
            out = []
            live = Live(tok.decode) if interactive else None
            if args.chat and args.model in ("smol", "llama8", "defiant", "qwen4"):
                tokens = conv.generate(args.tokens, stop, drafts=args.drafts)  # same tokens, drafted from the chat
            else:
                def one_by_one(y=y):
                    for i in range(args.tokens):
                        token = mx.argmax(y).item()
                        if token in stop:
                            return
                        yield token
                        if i+1 < args.tokens:
                            y = conv.step(token) if args.chat else (
                                s.forward([token]) if qwen else s.step([token], decode=True))
                tokens = one_by_one()
            first = None
            for token in tokens:
                first = first or time.perf_counter()-t
                out.append(token)
                if live:
                    live.show(out)
            first = first or time.perf_counter()-t
            answer = tok.decode(out)
            if archive:
                archive.add(question, answer, suffix + out)
                active = selected.turns + [archive.count]
            if args.chat:
                history = ids + out
            total = time.perf_counter()-t
            if live:
                live.show(out, end=True)
                if len(out) == args.tokens:
                    print(say("[risposta interrotta al limite di --tokens]", "[answer cut at the --tokens limit]"), file=sys.stderr)
                continue
            print(answer, flush=True)
            print(json.dumps(dict(reused=len(prefix), suffix=len(suffix), first_s=first,
                                  context_limit=context, active_tokens=s.cache.positions[0],
                                  workspace_reserved_bytes=None if qwen else s.workspace_reserved(),
                                  **decision,
                                  output_tokens=len(out), total_s=total,
                                  decode_tok_s=(len(out)-1)/(total-first) if len(out) > 1 else None,
                                  **(conv.stats() if conv else {}),
                                  **experts())),
                  file=sys.stderr)


def _between(tok):
    """Template text from the end of an answer to the start of the next question."""
    marks = ["__ORION_A__", "__ORION_B__", "__ORION_C__"]
    try:
        text = tok.apply_chat_template(
            [dict(role="user", content=marks[0]), dict(role="assistant", content=marks[1]),
             dict(role="user", content=marks[2])], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return None
    if any(text.count(m) != 1 for m in marks):
        return None
    return text[text.index(marks[1]) + len(marks[1]):text.index(marks[2])]


if __name__ == "__main__":
    from .budget import give_back_freed_memory
    give_back_freed_memory()
    main()

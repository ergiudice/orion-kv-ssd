"""Cold restore and topic switch from identical synthetic Italian chat histories.

Run with PYTHONPATH=. .venv/bin/python scripts/qwen_context_eval.py OUTDIR
on macOS. One fresh Qwen4 process per history length and policy.
"""
import argparse
from contextlib import closing, nullcontext
import ctypes
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time


QUESTIONS = (
    "Scrivi solo i quattro valori richiesti separati da |, in ordine. Dove ho lasciato la vettura? "
    "Chi custodisce le chiavi del laboratorio? Qual è la scadenza aggiornata della fattura TR91? "
    "A quale piano è il laboratorio?",
    "Scrivi solo tre valori separati da |, in ordine. Di che colore è la chiave del deposito OR42? "
    "Quando parte il treno per Torino? Qual è il nome del gatto del custode?",
)
EXPECTED = (("via Glicine 38", "Martina", "7 maggio", "terzo"),
            ("azzurra", "18:25", "ignoto"))
FACTS = (
    (.00, "Usa solo le informazioni della conversazione. Se manca un dato scrivi ignoto. "
          "Rispondi sempre in italiano, senza spiegazioni."),
    (.07, "L'automobile è parcheggiata in via Glicine 38."),
    (.14, "La chiave del deposito OR42 è azzurra."),
    (.21, "La fattura TR91 scade il 3 maggio."),
    (.29, "La chiave del deposito OR24 è verde."),
    (.37, "Il laboratorio si trova al terzo piano."),
    (.46, "La fattura TR19 scade il 9 giugno."),
    (.54, "Il convoglio diretto a Torino lascia la stazione alle 18:25."),
    (.61, "La macchina da cucire è rotta."),
    (.68, "Le chiavi del laboratorio sono in custodia a Martina."),
    (.76, "Rettifica, la nuova scadenza della fattura TR91 è il 7 maggio."),
    (.85, "Il treno per Milano parte alle 19:45."),
    (.94, "Il custode ha un cane di nome Bruno. Il gatto della vicina si chiama Leo."),
)
LIMIT = 8192
OUTPUT = 48


def history(tok, total):
    """Fill exactly total tokens, including separators. No external documents."""
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    head = enc("<|im_start|>user\n")
    between = enc("<|im_end|>\n<|im_start|>user\n")
    end = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    answer = enc("OK")
    rng = random.Random(20261221)
    places = "porto mercato bosco parco cortile sentiero ponte giardino campo museo teatro".split()
    objects = "tavoli scaffali pannelli materiali arredi pavimenti cartelli cestini prodotti attrezzi".split()
    verbs = "ispezionato controllato verificato fotografato esaminato ripulito sistemato".split()
    rows = []
    remaining = total
    facts = iter(FACTS)
    fact = next(facts)
    while remaining:
        start = between if rows else head
        room = remaining - len(start) - len(end) - len(answer)
        if fact and total - remaining >= int(total * fact[0]):
            text = fact[1]
            fact = next(facts, None)
        else:
            text = "Verbale del sopralluogo. " + " ".join(
                f"Nel {rng.choice(places)} il gruppo ha {rng.choice(verbs)} i {rng.choice(objects)} "
                f"del settore {rng.randrange(100, 999)}." for _ in range(5))
        ids = enc(text)
        if room < len(ids) + 60:
            ids = (ids + enc(" Fine") * 60)[:room]
            text = tok.decode(ids)
        rows.append((text, start + ids + end + answer))
        remaining -= len(rows[-1][1])
    assert not fact and sum(len(r[1]) for r in rows) == total
    return rows, [between + enc(q) + end for q in QUESTIONS]


def emit(**data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def worker(n, mode):
    import mlx.core as mx
    from ssd_kv.conversation import Conversation
    from ssd_kv.qwen4_run import Qwen4, Tokenizer, find_local
    from ssd_kv.turn_memory import TurnMemory

    mx.set_cache_limit(128 << 20)
    tok = Tokenizer.from_file(".models/qwen-tokenizer/tokenizer.json")
    rows, suffixes = history(tok, n)
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    semantic = mode == "semantic"
    started = time.monotonic()

    def progress(i, model):
        if (i + 1) % 4 == 0:
            emit(layer=i + 1, elapsed=round(time.monotonic() - started, 2))

    archive = closing(TurnMemory(semantic=True)) if semantic else nullcontext()
    with archive as mem, Qwen4(find_local(), (LIMIT if semantic else n + 256),
                               memory_gib=12, progress=progress) as model:
        if mem:
            for text, ids in rows:
                mem.add(text, "OK", ids)
        all_ids = [t for _, ids in rows for t in ids]
        conv = Conversation(model)
        active = []
        emit(mode=mode, history=n, sha256=digest, turns=len(rows),
             setup_s=time.monotonic()-started)
        for k, (question, suffix) in enumerate(zip(QUESTIONS, suffixes)):
            start = time.monotonic()
            extra = {}
            if mem:
                selected = mem.select(question, LIMIT - len(suffix) - OUTPUT, active=active)
                active = selected.turns
                ids = mem.read_tokens(selected)
                extra = dict(selected=active, selection=selected.mode, **selected.stats)
            else:
                ids = all_ids
            t = time.monotonic()
            prompt = ids + suffix
            reuse = conv.match(prompt)
            emit(question=k, prompt=len(prompt), reused=reuse, retrieval_s=t-start, **extra)
            # Save the history boundary for an independent second question.
            y = conv.prompt(prompt, mark=len(ids))
            first = mx.argmax(y).item()
            ready = time.monotonic()
            tokens = [first]
            while len(tokens) < OUTPUT and tokens[-1] not in (248044, 248046):
                tokens.append(mx.argmax(conv.step(tokens[-1])).item())
            done = time.monotonic()
            emit(question=k, answer=tok.decode(tokens), expected=EXPECTED[k],
                 generated=len(tokens), eos=tokens[-1] in (248044, 248046),
                 first_s=ready-start, model_s=ready-t, total_s=done-start,
                 decode_tps=(len(tokens)-1)/(done-ready), kv_file=model.cache.store.written,
                 mlx_peak=mx.get_peak_memory())


def usage(pid):
    # Darwin rusage_info_v4. UUID occupies two uint64 slots.
    data = (ctypes.c_uint64 * 40)()
    if ctypes.CDLL(None).proc_pid_rusage(pid, 4, ctypes.byref(data)):
        return None
    return data[9], data[30]


def supervise(out, n, mode):
    import psutil

    name = f"{n}-{mode}"
    print(time.ctime(), name, "start", flush=True)
    stats = dict(samples=0, peak=0, main_peak=0, helper_peak=0, joint_sample=0,
                 helper_samples=0, swap_before=psutil.swap_memory().used)
    with (out / (name + ".jsonl")).open("x") as log, (out / (name + ".log")).open("x") as err:
        with subprocess.Popen([sys.executable, __file__, str(out), "--worker", str(n), mode],
                              stdout=log, stderr=err) as p:
            root = psutil.Process(p.pid)
            while p.poll() is None:
                own = usage(p.pid)
                if own:
                    stats["samples"] += 1
                    stats["main_peak"] = max(stats["main_peak"], own[1])
                    children = 0
                    try:
                        for child in root.children(recursive=True):
                            value = usage(child.pid)
                            if value:
                                children += value[0]
                    except psutil.NoSuchProcess:
                        pass
                    if children:
                        stats["helper_samples"] += 1
                        stats["helper_peak"] = max(stats["helper_peak"], children)
                    stats["joint_sample"] = max(stats["joint_sample"], own[0] + children)
                time.sleep(.05)
    stats.update(peak=max(stats["joint_sample"], stats["main_peak"]),
                 exit=p.returncode, swap_after=psutil.swap_memory().used)
    (out / (name + ".memory.json")).write_text(json.dumps(stats))
    print(time.ctime(), name, stats, flush=True)
    if p.returncode:
        raise RuntimeError(f"{name} failed, see {out}/{name}.log")
    if not stats["samples"] or (mode == "semantic" and not stats["helper_samples"]):
        raise RuntimeError("Physical memory sampling unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", nargs=2)
    sizes = [32768, 65536, 131072]
    parser.add_argument("--sizes", nargs="+", type=int, choices=sizes, default=sizes)
    parser.add_argument("--modes", nargs="+", choices=["full", "semantic"], default=["full", "semantic"])
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Physical footprint sampling requires macOS")
    if args.worker:
        worker(int(args.worker[0]), args.worker[1])
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        for length in args.sizes:
            for policy in args.modes:
                supervise(args.out, length, policy)

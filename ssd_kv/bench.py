"""How fast Orion is on this Mac, in one to three minutes, as a text to share.

    .venv/bin/python -m ssd_kv.bench

Qwen4 with the same budget, texts and order for everybody: a long text read,
three short answers, one answer after the long text. It prints the numbers and
the Mac they come from: chip, memory, macOS, versions. No name, no path, no
serial number, and nothing is sent: whoever wants to share it pastes it."""
import argparse
import ctypes
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from .lang import say

WHERE = "https://github.com/ergiudice/orion-kv-ssd/issues/new?template=benchmark.md"
LONG, ANSWER, GIB = 8192, 160, 1 << 30
QUESTIONS = ("Explain how a small carpentry workshop is organised: spaces, machines and safety.",
             "Write a Python module that parses INI files with sections, comments and typed values, with a short usage example.",
             "Explain how a relational database executes a join, and when a hash join beats a merge join.")


def ask(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def mac():
    """What the numbers depend on, and nothing that says whose Mac it is."""
    import mlx.core as mx
    import psutil
    power = ask("pmset", "-g", "batt")
    saving = any(line.split() == ["lowpowermode", "1"] for line in ask("pmset", "-g").splitlines())
    root = Path(__file__).resolve().parents[1]
    version = ask("git", "-C", str(root), "rev-parse", "--short", "HEAD") or "?"
    if ask("git", "-C", str(root), "status", "--porcelain", "--untracked-files=no", "--", "ssd_kv"):
        version += "+"
    return dict(chip=ask("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine(),
                memory=round(psutil.virtual_memory().total / GIB),
                free=round(psutil.virtual_memory().available / GIB, 1),
                macos=platform.mac_ver()[0] or platform.platform(), orion=version, mlx=mx.__version__,
                power="battery" if "Battery Power" in power else "mains", saving=saving)


def peak():
    """The most memory this process ever had, as Activity Monitor counts it."""
    data = (ctypes.c_uint64*40)()
    if sys.platform != "darwin" or ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ctypes.byref(data)):
        return None
    return data[30] / GIB


def disk(path, seconds=3.0, size=3 << 19, readers=4):
    """GiB/s of scattered reads as large as an expert, past the file cache."""
    import fcntl
    total, last = [0]*readers, os.path.getsize(path) - size
    end = time.perf_counter() + seconds

    def read(n):
        places, fd = random.Random(n), os.open(path, os.O_RDONLY)
        try:
            if hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            while time.perf_counter() < end:
                total[n] += len(os.pread(fd, size, places.randrange(max(1, last)) >> 14 << 14))
        finally:
            os.close(fd)
    threads = [threading.Thread(target=read, args=(n,)) for n in range(readers)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sum(total) / (time.perf_counter() - start) / GIB


def report(machine, model, budget, n):
    """Always in English: it is read by people from everywhere."""
    low = ", low power mode" if machine["saving"] else ""
    top = f"{n['peak']:.2f} GiB" if n["peak"] else "?"
    return f"""### Orion benchmark: {machine['chip']}, {machine['memory']} GB

| | |
|---|---|
| Mac | {machine['chip']}, {machine['memory']} GB, macOS {machine['macos']} |
| Before the test | {machine['free']} GiB available, {machine['power']} power{low} |
| Model | {model} |
| Memory budget | {budget} GiB |
| Orion, MLX | {machine['orion']}, {machine['mlx']} |
| SSD, expert-sized reads | {n['disk']:.1f} GiB/s |
| Reading {n['long']:,} tokens | {n['read']:.0f} tokens/s |
| Writing, short chat | {n['write']:.1f} tokens/s (median of {len(n['each'])}: {', '.join(f'{x:.1f}' for x in n['each'])}) |
| Writing, after {n['long']:,} tokens | {n['after']:.1f} tokens/s |
| Peak memory of the process | {top} |
| Swap added | {n['swap']:.1f} GiB |"""


def long_text(tok, count):
    """The source of Python's own library: everyone has it, and nobody wrote it for us."""
    import argparse as a
    import ast as b
    import configparser as c
    import inspect
    ids = tok.encode("\n\n".join(inspect.getsource(m) for m in (a, b, c)), add_special_tokens=False)
    return ids[:count]


def measure(path, budget, tell):
    import mlx.core as mx
    import psutil
    from mlx_lm.utils import load_tokenizer

    from .conversation import Conversation
    from .qwen4_chat import ChatTokenizer
    from .qwen4_dflash import attach
    from .qwen4_run import Qwen4
    mx.set_cache_limit(128 << 20)
    swap, out = psutil.swap_memory().used, {}
    tell(say("1/4 velocità dell'SSD", "1/4 speed of the SSD"))
    out["disk"] = disk(path)
    tell(say("2/4 caricamento del modello", "2/4 loading the model"))
    folder = Path(".models/qwen-tokenizer")
    tok = ChatTokenizer(load_tokenizer(folder), folder / "tokenizer.json")
    prompt = lambda text: tok.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                                                  add_generation_prompt=True, reasoning_effort="off")
    model = Qwen4(path, None, memory_gib=budget)
    try:
        attach(model)
        talk = Conversation(model)

        def write(ids, count):
            """Tokens a second after the first, as they reach the reader."""
            talk.prompt(ids)
            answer = talk.generate(count, ())
            next(answer)
            start = time.perf_counter()
            n = sum(1 for _ in answer)
            return n / (time.perf_counter() - start)
        write(prompt("Say hello in three languages."), 24)      # the first answer also fills the memory
        tell(say("3/4 tre risposte brevi", "3/4 three short answers"))
        out["each"] = [write(prompt(q), ANSWER) for q in QUESTIONS]
        out["write"] = statistics.median(out["each"])
        tell(say("4/4 un testo lungo", "4/4 a long text"))
        text = long_text(tok, LONG)
        start = time.perf_counter()
        talk.prompt(text)
        out["read"], out["long"] = len(text) / (time.perf_counter() - start), len(text)
        end = prompt("Say what this code is for, and describe its main parts one by one.")
        out["after"] = write(text + end, ANSWER)
    finally:
        model.close()
    out["peak"] = peak()
    out["swap"] = max(0, psutil.swap_memory().used - swap) / GIB
    return out


def name_of(path):
    """Name and size of the model, never where it is."""
    from .gguf_weights import read_header
    meta, _ = read_header(path, lambda k: k in ("general.name", "general.file_type"))
    kind = {15: "Q4_K_M"}.get(meta.get("general.file_type"), "GGUF")
    name = str(meta.get("general.name") or "Qwen4").replace("|", " ").replace("\n", " ")[:80]
    return f"{name}, {kind}, {os.path.getsize(path)/1e9:.1f} GB"


def main():
    parser = argparse.ArgumentParser(description=say("Misura Orion su questo Mac. Non invia nulla.",
                                                     "Measure Orion on this Mac. Nothing is sent."))
    parser.add_argument("--memory-gib", type=int, default=8, help=say("budget, 8 predefinito", "budget, 8 by default"))
    args = parser.parse_args()
    from .qwen4_run import find_local
    try:
        path = find_local()
    except (OSError, SystemExit, ValueError):
        raise SystemExit(say("Qwen4 non è installato: apri prima Installa Orion.command.",
                             "Qwen4 is not installed: open Install Orion.command first."))
    machine = mac()
    print(say("Da uno a tre minuti. Chiudi le altre app pesanti e non usare Orion nel frattempo.\n",
              "One to three minutes. Close other heavy apps and do not use Orion meanwhile.\n"), flush=True)
    numbers = measure(path, args.memory_gib, lambda text: print(text + "...", flush=True))
    print("\n" + report(machine, name_of(path), args.memory_gib, numbers) + "\n")
    print(say("Non è stato inviato nulla. Per condividerlo, copia la tabella qui:",
              "Nothing was sent. To share it, paste the table here:"), WHERE)


if __name__ == "__main__":
    from .budget import give_back_freed_memory
    give_back_freed_memory()
    main()

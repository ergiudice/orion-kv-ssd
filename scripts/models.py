"""Downloads the models of Orion, one file at a time, and checks them.

    .venv/bin/python scripts/models.py            asks which ones
    .venv/bin/python scripts/models.py smol       without asking
    .venv/bin/python scripts/models.py --list

Every file comes from a fixed revision on Hugging Face and must match its
size and SHA-256. An interrupted download goes on from where it was. Only the
standard library: it also runs before anything else is installed."""
import hashlib
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUB = "https://huggingface.co"
ENGLISH = os.environ.get("ORION_LANG", "").lower().startswith("en")
MARGIN = 5 << 30        # free space left on the disk, the conversations need some

QWEN = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"    # same vocabulary as Qwen4
SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"
LLAMA = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "241a666dad6cb93c8ff213d39a7f34a36bf26db4"
GGUF = "lmstudio-community/Qwen4-35B-A3B-GGUF", "bfb8d610311d828f233e15a756c7e99210ec1bf2"
DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
SIGHT = "ggml-org/Qwen4-35B-A3B-GGUF", "3491e7cd686ae33d406931faf76db98fc6cb9c06"


def say(italian, english):
    return english if ENGLISH else italian


# name: (Italian, English, licence, [((repository, revision), file, folder, bytes, sha256)])
MODELS = {
    "smol": ("SmolLM2 135M, solo per provare l'installazione", "SmolLM2 135M, only to try the installation",
             "Apache 2.0", [
        (SMOL, "config.json", "smol", 861, "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"),
        (SMOL, "tokenizer.json", "smol", 2104556, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
        (SMOL, "tokenizer_config.json", "smol", 3764, "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"),
        (SMOL, "special_tokens_map.json", "smol", 655, "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52"),
        (SMOL, "model.safetensors", "smol", 269060552, "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c")]),
    "llama8": ("Llama 3.1 8B, chat", "Llama 3.1 8B, chat", "Llama 3.1 Community License", [
        (LLAMA, "config.json", "llama8", 1017, "e809729d4bc2d0fa9a920c91165dfbf79875821c1b357df2aaf51bff07df382e"),
        (LLAMA, "tokenizer.json", "llama8", 9084449, "bbc1904d35169c542dffbe1f7589a5994ec7426d9e5b609d07bab876f32e97ab"),
        (LLAMA, "tokenizer_config.json", "llama8", 55350, "0514fcf4017bff6ac7bba1cd68247b841060f3d942c2d428d929d5a932477085"),
        (LLAMA, "special_tokens_map.json", "llama8", 296, "6f38c73729248f6c127296386e3cdde96e254636cc58b4169d3fd32328d9a8ec"),
        (LLAMA, "model.safetensors.index.json", "llama8", 52381, "9a76e05055778bb04cacb7aff616b378da0e57c87a181c932037a943efba5997"),
        (LLAMA, "model.safetensors", "llama8", 4517488999, "08eff50fa4eb1fe499ead69eaeb4c5177ae82f218da0b55e0e31d7a989debb92")]),
    "qwen4": ("Qwen4 35B, agenti e conversazioni lunghissime", "Qwen4 35B, agents and very long conversations",
              "Apache 2.0", [
        (QWEN, "tokenizer.json", "qwen-tokenizer", 12807982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        (QWEN, "tokenizer_config.json", "qwen-tokenizer", 16710, "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8"),
        (QWEN, "chat_template.jinja", "qwen-tokenizer", 7756, "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"),
        (DRAFT, "config.json", "qwen4-dflash2", 2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
        (DRAFT, "model.safetensors", "qwen4-dflash2", 790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
        (GGUF, "Qwen4-35B-A3B-Q4_K_M.gguf", "qwen4", 36078191840, "f471cd0986419792f35f7f8459f710490375c91eec7960a3a72bbde8fd50b88b")]),
    "vision": ("La vista di Qwen4: schermate, foto, documenti", "Images for Qwen4: screenshots, photos, documents",
               "Apache 2.0", [
        (SIGHT, "mmproj-Qwen4-35B-A3B-Q8_0.gguf", "qwen4-vision", 614194208, "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491")]),
}


def gb(n):
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{max(n / 1e6, .1):.1f} MB"


def missing(name):
    """The files of a model not here yet. A file in place was checked when it came."""
    return [f for f in MODELS[name][3] if not (ROOT/".models"/f[2]/f[1]).is_file()]


def here(name):
    """A model complete here. Qwen4 may also be in the cache of Hugging Face."""
    lacking = missing(name)
    if name == "qwen4" and [f[2] for f in lacking] == ["qwen4"]:
        home = Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))
        cache = Path(os.environ.get("HF_HUB_CACHE", home/"hub"))
        return any(cache.glob("models--*/snapshots/*/Qwen4-35B-A3B-Q4_K_M.gguf"))
    return not lacking


def fetch(file, show=sys.stderr):
    (repo, revision), name, folder, size, digest = file
    target = ROOT/".models"/folder/name
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(name + ".part")
    done, total = hashlib.sha256(), 0
    if part.exists():
        if part.stat().st_size > size:
            part.unlink()
        else:
            with part.open("rb") as old:
                while block := old.read(1 << 24):
                    done.update(block)
                    total += len(block)
    tries, last = 0, 0.0
    while total < size:
        ask = urllib.request.Request(f"{HUB}/{repo}/resolve/{revision}/{name}", headers={
            "User-Agent": "model-downloader/1", "Range": f"bytes={total}-"})
        before = total
        try:
            with urllib.request.urlopen(ask, timeout=60) as source, part.open("ab") as out:
                if total and source.status != 206:      # the server starts over: so do we
                    out.truncate(0)
                    done, total = hashlib.sha256(), 0
                while block := source.read(1 << 20):
                    out.write(block)
                    done.update(block)
                    total += len(block)
                    if show.isatty() and time.monotonic() - last > .5:
                        last = time.monotonic()
                        print(f"\r  {name}  {gb(total)} / {gb(size)}  {100 * total // size}%   ",
                              end="", file=show, flush=True)
        except (OSError, urllib.error.URLError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429:
                raise SystemExit(f"\n{name}: {exc}")
        tries = 0 if total > before else tries + 1
        if tries == 5:
            raise SystemExit(say(f"\n{name}: la rete non risponde. Riavvia e si riprende da {gb(total)}.",
                                 f"\n{name}: no answer from the network. Start again and it goes on from {gb(total)}."))
        if total < size:
            time.sleep(min(2 ** tries, 20))
    if total != size or done.hexdigest() != digest:
        part.unlink()
        raise SystemExit(say(f"\n{name}: il file scaricato non è quello atteso e l'ho cancellato. Riprova.",
                             f"\n{name}: the downloaded file is not the expected one, so it was deleted. Try again."))
    part.replace(target)
    print(f"\r  {name}  {gb(size)}  " + say("verificato", "checked") + " " * 20, file=show, flush=True)


def get(name):
    files = missing(name)
    parts = sum(p.stat().st_size for f in files
                if (p := ROOT/".models"/f[2]/(f[1] + ".part")).exists())
    need, free = sum(f[3] for f in files) - parts, shutil.disk_usage(ROOT).free
    if need + MARGIN > free:
        raise SystemExit(say(f"Servono {gb(need + MARGIN)} liberi sul disco, ce ne sono {gb(free)}.",
                             f"{gb(need + MARGIN)} of free disk space needed, {gb(free)} available."))
    for file in files:
        fetch(file)


def menu():
    names = list(MODELS)
    print(say("Quali modelli vuoi scaricare?\n", "Which models do you want to download?\n"))
    for i, name in enumerate(names, 1):
        size = sum(f[3] for f in MODELS[name][3])
        state = say("già presente", "already here") if here(name) else gb(size)
        print(f"{i}  {say(*MODELS[name][:2])}\n   {state} · {MODELS[name][2]}")
    chosen = input(say("\nNumeri separati da spazi, Invio per nessuno > ",
                       "\nNumbers separated by spaces, Enter for none > ")).replace(",", " ").split()
    if any(not c.isdigit() or not 1 <= int(c) <= len(names) for c in chosen):
        raise SystemExit(say("Scelta non valida.", "Not a valid choice."))
    return [names[int(c) - 1] for c in dict.fromkeys(chosen)]


def main(args):
    if args == ["--list"]:
        for name in MODELS:
            print(name, say("presente", "here") if here(name) else gb(sum(f[3] for f in missing(name))))
        return
    if unknown := [a for a in args if a not in MODELS]:
        raise SystemExit(say("Modello sconosciuto: ", "Unknown model: ") + ", ".join(unknown)
                         + ". " + ", ".join(MODELS))
    for name in args or menu():
        if here(name):
            print(f"{name}: " + say("già presente", "already here"))
            continue
        print(f"{name}:")
        get(name)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(say("\nInterrotto. Riavvia e si riprende da qui.",
                             "\nStopped. Start again and it goes on from here."))

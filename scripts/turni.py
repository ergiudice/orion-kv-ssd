"""Chi sta facendo cosa: registro dei turni fra gli agenti che lavorano in questa cartella.

    python3 scripts/turni.py                                      chi ha cosa e le ultime mosse
    python3 scripts/turni.py prendi Stu "README" README.md docs/  tutto o niente
    python3 scripts/turni.py lascia Stu [README.md ...]           senza file lascia tutto
    python3 scripts/turni.py nota Stu "esito o domanda"
    python3 scripts/turni.py nota Stu "a Cod: testo"              per qualcuno, o "a tutti: …"
    python3 scripts/turni.py leggi Cod                            le note per Cod non ancora lette

Una risorsa è un file, una cartella o `misure`, cioè GPU, SSD e RAM per le prove
di velocità. `prendi` esce con 1 se qualcosa è di un altro e non prende nulla.
`misure` vale per una prova alla volta, anche fra due prove dello stesso agente.
Chi prende o lascia un turno vede anche le note per sé, una volta sola.
"""
import fcntl
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / ".turni"         # locale, fuori da Git


def resource(name):
    if name == "misure":
        return name
    path = Path(os.path.abspath(ROOT / name))
    if path == ROOT or ROOT not in path.parents:
        raise SystemExit(f"{name}: indica un file o una cartella dentro il progetto")
    return path.relative_to(ROOT).as_posix()


def overlap(a, b):
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


@contextmanager
def board():
    """The claims {resource: [who, what, when]}, saved on exit, one process at a time."""
    STORE.mkdir(exist_ok=True)
    with open(STORE / "blocco", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = STORE / "turni.json"
        claims = json.loads(path.read_text()) if path.exists() else {}
        yield claims
        fresh = path.with_suffix(".nuovo")
        fresh.write_text(json.dumps(claims, ensure_ascii=False, indent=1))
        fresh.replace(path)


def log(who, text):
    with open(STORE / "registro.txt", "a") as out:
        out.write(f"{time.strftime('%d/%m %H:%M')} {who}: {' '.join(text.split())}\n")


def inbox(who):
    """Print the notes addressed to `who` that it has not been shown yet."""
    history, seen = STORE / "registro.txt", STORE / "letti.json"
    with board():
        lines = history.read_text().splitlines() if history.exists() else []
        read = json.loads(seen.read_text()) if seen.exists() else {}
        fresh = []
        for line in lines[read.get(who, 0):]:
            _, _, rest = line.split(" ", 2)
            author, _, text = rest.partition(": ")
            to, colon, _ = text.partition(":")
            names = to.lower().replace(",", " ").split()
            if author != who and colon and names[:1] == ["a"] and {who.lower(), "tutti"} & set(names[1:]):
                fresh.append(line)
        read[who] = len(lines)
        seen.write_text(json.dumps(read))
    if fresh:
        print(f"Note per {who}:", *fresh, sep="\n  ")
    return fresh


def take(who, what, names):
    names = sorted({resource(n) for n in names})
    with board() as claims:
        busy = [(n, r, c) for n in names for r, c in claims.items() if overlap(n, r) and (c[0] != who or r == "misure")]
        if not busy:
            claims.update({n: [who, what, time.time()] for n in names})
            log(who, f"prende {', '.join(names)} per {what}")
    for n, r, (owner, why, _) in busy:
        print(f"{n}: occupato da {owner} ({r}, {why})")
    return not busy


def leave(who, names):
    names = [resource(n) for n in names]
    with board() as claims:
        mine = [r for r, c in claims.items() if c[0] == who and (not names or r in names)]
        for r in mine:
            del claims[r]
        if mine:
            log(who, f"lascia {', '.join(mine)}")
    print("lasciati:", ", ".join(mine) or "nessuno")
    return not set(names) - set(mine)


def show():
    with board() as claims:
        rows = sorted((c[0], c[1], r, c[2]) for r, c in claims.items())
    last = None
    for who, what, r, when in rows:
        if (who, what) != last:
            print(f"{who} · {what}")
            last = who, what
        print(f"    {r}  (da {(time.time() - when) / 60:.0f} min)")
    if not rows:
        print("Tutto libero.")
    history = STORE / "registro.txt"
    if history.exists():
        print("\nUltime mosse:", *history.read_text().splitlines()[-8:], sep="\n  ")
    return True


def main(args):
    if not args or args == ["stato"]:
        return show()
    if args[0] == "prendi" and len(args) > 3:
        inbox(args[1])
        return take(args[1], args[2], args[3:])
    if args[0] == "lascia" and len(args) > 1:
        inbox(args[1])
        return leave(args[1], args[2:])
    if args[0] == "leggi" and len(args) == 2:
        if not inbox(args[1]):
            print("Nessuna nota nuova.")
        return True
    if args[0] == "nota" and len(args) == 3:
        with board():
            log(args[1], args[2])
        return True
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:]) else 1)

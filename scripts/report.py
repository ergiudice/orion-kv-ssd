"""Recompute the Markdown tables from the benchmark JSON files."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


print("# Misure su Apple M4\n")
print("Mediane tra esecuzioni per velocità, TTFT e letture del sistema. Per i picchi e l’errore si riporta il massimo. Il minimo accordo greedy confronta cinque posizioni dello stesso prompt per contesto.\n")
print("| Token | File | Modo | Prove | TTFT ms | Token/s | KV allocata MiB¹ | Picco MLX MiB | RSS campionato MiB | Δ max logits | Accordo |")
print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
io = []
for path in sorted(Path("results").glob("smol-*/runs.jsonl"), key=lambda p:(int(p.parent.name.split("-")[1]),p.parent.name)):
    manifest = json.loads((path.parent/"manifest.json").read_text())
    args = manifest["args"]
    context = args["context"]
    groups = defaultdict(list)
    for row in rows(path):
        groups[row["mode"]].append(row)
    for mode in ["fp16", "q8", "q4", "exact"]:
        if args["cached"] and mode != "exact":
            continue  # Companion run isolates filesystem policy. Raw controls remain in JSONL.
        runs = groups[mode]
        assert len(runs) == args["repeat"]
        r = runs[0]
        policy = "cache OS" if args["cached"] else "F_NOCACHE"
        allocated = r.get("resident_allocated", r.get("hot_allocated", 0)+r.get("reserve", 0))
        def med(key):
            return median(row[key] for row in runs)
        def peak(key):
            return max(row[key] for row in runs)
        agreement = min(row["greedy_agreement"] for row in runs)
        print(f"| {context} | {policy if mode=='exact' else '—'} | {mode} | {len(runs)} | "
              f"{med('ttft_ms'):.1f} | {med('decode_tps'):.2f} | {allocated/2**20:.2f} | "
              f"{peak('mlx_peak')/2**20:.2f} | {peak('rss_max_sampled')/2**20:.1f} | "
              f"{peak('max_logit_error'):.4f} | {agreement:.0%} |")
        if mode == "exact":
            page = args["page"]
            def read_at(t):
                return max(0, (t+page-1)//page-r["slots"]) * manifest["layers"] * r["record_bytes"]
            for row in runs:
                assert row["prefill_read_bytes"] == sum(read_at(t) for t in range(0, context, page))
                assert row["decode_read_bytes"] == sum(read_at(context+i) for i in range(args["decode"]))
                assert row["prefill_write_bytes"]+row["decode_write_bytes"] == read_at(context+args["decode"])
                assert allocated <= args["ram_mib"]*2**20 and row["nocache"] == (not args["cached"])
            io.append((context, policy, med("prefill_read_bytes"), med("decode_read_bytes")/args["decode"],
                       med("prefill_write_bytes")+med("decode_write_bytes"),
                       median(x["system_delta"]["disk_read"] for x in runs),
                       max(abs(x["system_delta"]["swap"]) for x in runs)))
print("\n¹ Capacità allocata da MLX-LM",
      "incluse le pagine di crescita, oppure pool NumPy più riserva per il trasferimento in modalità exact. "
      "I picchi MLX includono il modello e non includono il pool NumPy. Le metriche si sovrappongono e non vanno sommate. Per la ripetizione con cache OS sono mostrate solo le misure exact.\n")
print("## Traffico della modalità exact\n")
print("| Token | Politica | Letture prompt MB | Letture MB/passo | Scritture totali MB | Letture sistema MB | Massima variazione assoluta swap MB |")
print("|---:|---|---:|---:|---:|---:|---:|")
for n, policy, *values in io:
    print(f"| {n} | {policy} | " + " | ".join(f"{v/1e6:.2f}" for v in values) + " |")
print("\nLe prime tre colonne di traffico misurano byte richiesti dall’applicazione. I contatori di sistema coprono l’intero Mac per tutta la prova, incluse altre applicazioni.\n")
print("## Letture posizionali su file da 64 MiB\n")
print("Mediane di cinque prove, in MB/s. F_NOCACHE richiesto. I thread sono worker software. Queste prove brevi non stimano la banda sostenuta del dispositivo.\n")
print("| Blocco KiB | Sequenziale 1 thread | Sequenziale 4 | Casuale 1 | Casuale 4 |")
print("|---:|---:|---:|---:|---:|")
probe = rows(Path("results/io.jsonl"))
for size in [64,512,1024]:
    speeds = [median(r["MB_s"] for r in probe if r["block_bytes"] == size*1024 and r["order"] == order and r["workers"] == workers)
              for order in ["sequential","random"] for workers in [1,4]]
    print(f"| {size} | " + " | ".join(f"{v:.0f}" for v in speeds) + " |")

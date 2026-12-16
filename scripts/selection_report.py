"""Validate the read counts and derive a table from the recorded cases."""
import json
from pathlib import Path
from statistics import median

print("# Selezione delle pagine su Apple M4\n")
print("Per ogni modello, cinque prompt sintetici di 1.088 token e 12 passi di decode per prompt. "
      "Le pagine contengono 128 token. Il prefill è completo, anche con la selezione attiva. "
      "Le velocità sono mediane sui cinque casi, escluso il prefill. "
      "L’accordo misura le scelte greedy su un prefisso comune imposto dalla baseline residente, "
      "escludendo il primo logit che deriva dal prefill. La divergenza KL media è in nat.\n")
for name, label in [("llama8-selection", "Llama 3.1 8B Instruct · pesi MLX 4 bit"),
                    ("defiant-selection", "Defiant Fable 9B · copia MLX 8 bit")]:
    root = Path("results")/name
    if not (root/"end.json").exists():
        continue
    env = json.loads((root/"manifest.json").read_text())
    rows = [json.loads(x) for x in (root/"runs.jsonl").read_text().splitlines()]
    args = env["args"]
    assert args["repeat"] == 5 and args["decode"] == 12 and args["context"] == 1088
    print(f"## {label}\n")
    print(f"{env['full_layers']} strati paginati su {env['layers']}. Budget pagine, buffer e indice di {args['ram_mib']} MiB.\n")
    print("| Modalità | MB letti per passo | Risparmio decode | Token/s | Scelte uguali a exact | KL rispetto a exact | TTFT s |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for mode in ["fp16", "exact", "sparse-50", "sparse-25"]:
        group = [r for r in rows if r["mode"] == mode]
        assert sorted(r["case"] for r in group) == list(range(5))
        def med(key):
            return median(r[key] for r in group)
        baseline = mode == "fp16"
        if not baseline:
            for r in group:
                assert r["slots"] == 1 and r["nocache"]
                assert r["hot_allocated"]+r["reserve"]+r["index_bytes"] <= args["ram_mib"]*2**20
                block = env["full_layers"] * r["record_bytes"]
                assert r["decode_read_bytes"] == 8*r["fraction"]*block*args["decode"]
                assert r["prefill_read_bytes"] == 28*block
                assert r["prefill_write_bytes"] == 8*block and r["decode_write_bytes"] == 0
            saved = f'{med("saved_fraction"):.0%}'
            agree = f'{sum(r["vs_exact"]["matches"] for r in group)}/60'
            kl = f'{sum(r["vs_exact"]["mean_kl"] for r in group)/5:.5f}'
        else:
            saved, agree, kl = "—", "—", "—"
        print(f'| {mode} | {med("decode_read_bytes")/12e6:.2f} | {saved} | {med("decode_tps"):.2f} | '
              f'{agree} | {kl} | {med("ttft_ms")/1000:.2f} |')
    exact = [r for r in rows if r["mode"] == "exact"]
    print(f'\nExact coincide con la baseline residente in {sum(r["vs_resident"]["matches"] for r in exact)}/60 scelte. '
          f'Per prompt, il prefill richiede {med("prefill_read_bytes")/1e6:.2f} MB di letture in ogni variante su file. '
          f'Indice in modalità selettiva di {med("index_bytes")/2**20:.2f} MiB. '
          f'[Dati grezzi]({name}/runs.jsonl) · [Manifest]({name}/manifest.json)\n')
print("I byte sono richieste logiche di lettura sul file temporaneo, incluso il padding. "
      "F_NOCACHE è attivo. I contatori fisici nel JSONL riguardano il Mac intero. "
      "I prompt differiscono per colore da recuperare e posizione. La risposta inizia già nel prefill. "
      "L’accordo nei passi successivi non dimostra l’accuratezza del recupero con selezione attiva.")

print("\n## Recupero con domanda ritardata\n")
print("Qui anche la domanda viene elaborata un token alla volta dopo il prefill. "
      "Il modello genera autonomamente fino a cinque token. Si considera corretta la prima parola se corrisponde al colore richiesto. "
      "I tre prefissi da 1.088 token contengono distrattori e il dato utile alle posizioni 430, 72 e 884. "
      "Il campione è indicativo e non stima la qualità generale.\n")
print("| Modello | Lettura | Colori corretti | Risposte complete identiche a exact |")
print("|---|---:|---:|---:|")
for name, label in [("llama8-selection","Llama 8B"), ("defiant-selection","Defiant 9B")]:
    path = Path("results")/name/"recall.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    exact = {r["location"]:r for r in rows if r["fraction"]==1}
    assert sorted(exact)==[72,430,884]
    for fraction in [1, .5, .25]:
        cases = [r for r in rows if r["fraction"]==fraction]
        assert sorted(x["location"] for x in cases)==[72,430,884]
        for x in cases:
            assert x["slots"] == 1
            assert x["question_and_decode_bytes"] > 0
        hits = sum(row["hit"] for row in cases)
        same = sum(row["ids"] == exact[row["location"]]["ids"] for row in cases)
        print(f'| [{label}]({name}/recall.jsonl) | {fraction:.0%} | {hits}/3 | {same}/3 |')
print("\n## Memoria e limiti\n")
print("I pesi di Defiant sono stati ricodificati da GGUF a MLX 8 bit. I suoi 24 stati ricorrenti rimangono residenti. "
      "I limiti di 8 e 24 MiB riguardano il pool KV, i buffer e l’indice. "
      "Lo swap globale del Mac era circa 2,7 GiB con Llama caricato, 7,3 GiB con Defiant caricato e 7,0 GiB alla fine della serie Defiant. "
      "I contatori sono acquisiti dopo il caricamento dei pesi e includono gli altri processi. Non isolano la causa della variazione. "
      "Le prove usano un limite KV imposto. Non dimostrano un superamento della RAM fisica.\n")
check = json.loads(Path("results/defiant-selection/ollama.json").read_text())
print("## Controllo sul GGUF originale\n")
print(f"Il primo prompt è stato inviato anche a Ollama locale in modalità raw con temperatura zero. "
      f"Token di input {check['prompt_eval_count']}, token generati {check['eval_count']}. "
      f"Nel singolo caso provato il testo {'coincide' if check['response']==check['mlx_resident'] else 'non coincide'} "
      "con il controllo MLX residente. "
      "Questa verifica non misura la selezione su Ollama. "
      "[Risultato del confronto](defiant-selection/ollama.json)")

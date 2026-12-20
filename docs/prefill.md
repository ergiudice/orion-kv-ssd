# Prefill e chat

Dalla radice del progetto, usa un documento UTF-8. Il programma prepara il documento una volta, poi accetta una domanda per riga. Scrivi `esci` per terminare.

```sh
.venv/bin/python -m ssd_kv.document README.it.md --model smol
.venv/bin/python -m ssd_kv.document README.it.md --model llama8 --workspace-mib 256
.venv/bin/python -m ssd_kv.document README.it.md --model qwen4 --memory-gib 8
```

La chat cresce fino alla finestra nativa del modello e al limite del file KV calcolato all’avvio. `--suffix N` limita la somma di domande e risposte oltre il prefisso. Con `--no-chat` ogni domanda ha 512 token di margine predefinito. Il comando riserva spazio per la prossima risposta (32 token di default, `--tokens`). Include il testo aggiunto dal template. SmolLM2, Llama e Defiant usano il template chat. Il documento e il suffisso vengono tokenizzati separatamente. Qwen4 usa completamento testuale, KV mista e un passo di decode per ogni token della domanda. Domande molto lunghe possono quindi essere costose. Il tempo `first_s` di ogni domanda esclude il caricamento iniziale `prefill_s`.

## Stato riutilizzato

`SharedPrefix(session, ids)` richiede una sessione nuova con modello e opzioni invariati. `start(ids_completi)` verifica la corrispondenza esatta dei token iniziali. Le richieste sono sequenziali. Il prefisso resta nel file KV temporaneo originale. Si conservano anche i token, i logits finali, una copia delle pagine recenti e, quando presenti, stati ricorrenti e indici QSA. Questa memoria aggiuntiva è esterna al budget del solo anello KV. `hot_copy_bytes` misura la sola copia delle pagine.

Con `--no-chat`, prima di ogni nuova domanda il motore tronca le pagine aggiunte, ripristina gli stati del documento e dal riuso delle pagine di decode toglie solo quelle aggiunte dopo il documento: le pagine del documento restano in RAM, quindi la domanda successiva non le rilegge. I pesi già caricati possono restare in cache. La conversazione termina alla chiusura. Il documento è [persistente](persistenza.md) per impostazione predefinita. Non condividere la sessione tra utenti. Per cambiare documento avvia una sessione nuova. Il confronto numerico corretto usa gli stessi confini fra prefill e continuazione. Elaborare documento e domanda in un unico prefill può dare risultati diversi, specie con KV compressa.

## Memoria dinamica

In modalità automatica il tetto del workspace resta stabile per la scelta dei kernel. Per decidere quante pagine ed esperti tenere residenti, la sessione standard sottrae solo lo spazio necessario per la sequenza attiva e il prossimo passo, arrotondato alla pagina. La quota scende al ripristino di un prefisso più breve. Un workspace numerico resta fisso. I contatori `context_limit`, `active_tokens` (posizione KV) e `workspace_reserved_bytes` (stima per il passo successivo, assente o null su Qwen4) distinguono limite, uso e riserva logica. Il picco del processo va misurato separatamente.

Gli indici selettivi crescono per blocchi. Il layout delle pagine recenti resta stabile. Nella chat Qwen4 automatica la copia compressa cresce fino a 384 MiB. Oltre quella soglia l’attenzione recupera le pagine selezionate dal file. La selezione delle chiavi è nativa del modello. Il server conserva il proprio tetto `--context`.

## Attivazioni temporanee

Nel percorso MLX standard, la modalità documento permette di conservare su file le attivazioni fra strati. In `python -m ssd_kv` serve `--spill-hidden`. Se entra l'intero prefisso si usa il percorso in memoria. Se entra una singola KV di strato più i buffer per un blocco ma mancano le attivazioni complete, si usa un file temporaneo privato nella stessa directory della KV con verifica CRC. Se il budget SSD combinato o lo spazio di lavoro non bastano si torna al prefill parziale. Le scritture logiche aggiuntive sono circa `2 × token × hidden_size × (strati - 1)` byte, con altrettante letture. La cache del filesystem può usare RAM. Lo spazio di lavoro non limita il picco dell'intero processo.

## Misure locali del 18 dicembre 2026

Apple M4, 24 GiB. Su SmolLM2, prefisso sintetico di 8.000 token, workspace 10 MiB, budget KV 4 MiB, tre ripetizioni alternate. Mediane in secondi. Il primo passaggio comprende il salvataggio dello stato. La terza domanda ripete la prima dopo una domanda diversa.

| Percorso | Preparazione | Preparazione + domanda A | Domanda A ripetuta | Letture KV in preparazione |
|---|---:|---:|---:|---:|
| Parziale | 5,272 | 5,553 | 0,204 | 3.290 MB |
| Attivazioni su file | 1,864 | 2,081 | 0,217 | 0 MB |

Il file di attivazioni ha richiesto 267,26 MB di letture e altrettante scritture. Copia anello 2,81 MiB. Le due strategie danno gli stessi argmax sui tre suffissi, differenza massima dei logits 0,0546875. Ogni ripetizione A/B/A ha riprodotto esattamente i logits di A nello stesso percorso. La prova usa token sintetici e misura il costo, senza valutare la qualità del testo.

Su Qwen4 35B A3B, 4.096 token sintetici, budget 8 GiB, tile 512. Tempo inclusa apertura del modello, esclusa la lettura del tokenizer. Il commit di riferimento `568e745` ha impiegato 37,19 e 36,57 s. La versione con letture parallele degli esperti e una sola concatenazione KV per strato ha impiegato 35,16, 35,31 e 35,09 s, incluso il salvataggio dello stato. Le quattro serie di logits (prefisso e tre passi forzati) coincidono esattamente con il riferimento. Nell'ultima prova, tre token aggiunti hanno impiegato 0,230 s, una continuazione diversa di 36 token 6,004 s, quindi gli stessi tre token 0,534 s con logits identici. Il ripristino senza suffisso ha richiesto 0,0009 s. Questi tempi risentono della cache del sistema e del carico. Nessuna estrapolazione a 64K.

```sh
PYTHONPATH=. .venv/bin/python scripts/prefix_bench.py
PYTHONPATH=. .venv/bin/python scripts/qwen_prefix_bench.py
# Confronto con i soli sorgenti Python della vecchia versione in una cartella temporanea
old=$(mktemp -d)
git archive 568e745 ssd_kv | tar -xf - -C "$old"
PYTHONPATH="$old" .venv/bin/python scripts/qwen_prefix_bench.py --baseline
```

Il confronto Qwen4 usa l'hash SHA-256 dei logits FP32. Il parametro `--baseline` evita la creazione di SharedPrefix, mentre la scelta della versione del motore dipende da PYTHONPATH.

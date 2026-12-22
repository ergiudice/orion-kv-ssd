# Qwen4 a 128K con cache globale degli esperti e indice delle fonti

Prove del 21 dicembre 2026 su Mac M4 con 24 GiB, Qwen4-35B-A3B Q4_K_M locale. I due esperimenti rispondono a domande diverse. La cache cambia quali pesi sono già disponibili quando il router li chiede. L'indice stima quali messaggi possono contenere un dato. Solo la prova di riduzione del prompt esclude turni dalla generazione. Entrambe le funzioni sono facoltative.

## Esito a 131.072 token

**Qualità prima dei tempi.** La cache per livello e la globale danno tutte le 10 voci richieste nel passaggio di consegne e le 8 della tabella, a entrambi i budget. La vecchia scadenza TR91 e la rettifica sono riportate insieme. Il gatto Leo resta della vicina, il nome del gatto del custode è ignoto. Coincidono i 178 e 166 token, comprese le terminazioni, le impronte di tutti i 344 vettori dei logits di risposta e le rotte MoE anche sui token delle domande.

| Obiettivo e cache | Primo token A / B | Generazione | Totale A + B | Picco fisico | Hit esperti | Letture esperti | GGUF totale |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 GiB per livello | 49,47 / 39,41 s | 2,84 tok/s | 209,32 s | 7,72 GiB | 82,82% | 34,13 GiB | 62,49 GiB |
| 8 GiB globale | 48,96 / 39,61 s | 2,86 tok/s | 208,15 s | 7,71 GiB | 83,81% | 32,04 GiB | 60,13 GiB |
| 12 GiB globale | 46,89 / 36,06 s | 3,31 tok/s | 186,26 s | 11,71 GiB | 96,69% | 6,77 GiB | 21,78 GiB |
| 12 GiB per livello | 42,73 / 33,31 s | 3,54 tok/s | 172,76 s | 11,73 GiB | 95,75% | 8,76 GiB | 24,90 GiB |

Una sola prova per profilo nell'ordine indicato, con processi separati e la stessa istantanea di 1.198 turni sintetici già ripristinata. Tempi dal prompt aggiuntivo fino a EOS, esclusi il prefill iniziale e il ripristino. Velocità ponderata sui 342 passi successivi ai primi token. Riuso KV compresso da 32 MiB, 12,80 GiB di letture KV per profilo. Le letture degli esperti coprono la sola generazione, 109.440 richieste, e sono incluse nel GGUF totale. Sono byte richiesti ai file, non misure dei trasferimenti fisici del disco. Il picco è l'impronta fisica del processo. Lo swap di sistema varia da 6,67 a 7,16 GiB agli estremi delle misure, senza attribuzione al processo.

**Decisione.** Mantenere la cache per livello come predefinita. Con 8 GiB la globale legge il 6,1% in meno di esperti e impiega lo 0,6% in meno, differenza di tempo inconcludente. A 12 GiB legge il 22,7% in meno ma impiega il 7,8% in più. Il limite medio effettivo per gli esperti era 8,31 GiB con la globale e 7,82 GiB per livello. A 8 GiB entrambe avevano circa 3,67 GiB.

Per isolare la politica ho [riprodotto le rotte](../scripts/qwen_moe_replay.py) usando per entrambe le code le stesse capacità passo per passo. Escludendo gli anticipi sprecati, le letture stimate a 12 GiB passano da 8,34 a 8,02 GiB sulla traccia per livello e da 7,13 a 6,43 GiB su quella globale. Il risparmio a parità di capacità varia quindi dal 3,8 al 9,8%. A 8 GiB è circa il 6,4% su entrambe le tracce. Il simulatore riproduce i conteggi di hit misurati. Non stima la latenza.

## Esperimento con meno contesto

L'indice occupa 93,19 MiB su SSD per 113.104 token utente. Ricostruirlo dall'istantanea richiede 267.649.024 byte di letture KV e 1,27 s a 8 GiB o 1,02 s a 12 GiB. La ricerca successiva non rilegge la KV della chat. Sulle otto domande brevi, elaborare la richiesta e cercare nell'indice costa in media 1,78 s a 8 GiB e 1,67 s a 12 GiB. La sola scansione costa 0,33 e 0,32 s.

La fonte corretta è fra i primi tre risultati in **6/6 casi**, contro 5/6 con la ricerca lessicale. Anche per le due domande senza risposta si ottengono candidati. Il modello non attribuisce Leo al custode e risponde «Ignoto» sul Wi-Fi. Per il gatto spiega la distinzione, disattendendo la richiesta di scrivere solo «ignoto». I turni scelti e i token generati coincidono fra i due budget.

La sola prova offline usa la cache globale e ricostruisce un prompt cronologico con i primi 12 risultati per metodo, i turni protetti e l'ultimo turno. La prima domanda lunga recupera tutte le 11 fonti necessarie, mentre la ricerca lessicale da sola con 24 candidati e le stesse protezioni ne perde quattro. La seconda recupera tutte le sei fonti con entrambi i metodi. I prompt finali sono di 940 e 1.197 token.

| Obiettivo | Voci corrette A / B | Ricerca A / B | Generazione inclusa elaborazione del prompt A / B | Totale con ricerca | Picco processo |
|---|---:|---:|---:|---:|---:|
| 8 GiB | 9/10 e 8/8 | 5,24 / 5,48 s | 42,53 / 43,00 s | 96,25 s | 7,59 GiB |
| 12 GiB | 9/10 e 8/8 | 5,03 / 5,09 s | 37,56 / 34,25 s | 81,93 s | 11,59 GiB |

I tempi includono la selezione e il nuovo prefill dei turni, esclusa la costruzione iniziale dell'indice. Le due richieste seguono quelle brevi nello stesso processo. Le risposte hanno lunghezze diverse dal controllo. **Niente riduzione automatica.** A entrambi i budget il modello usa due righe per la rettifica TR91 e omette Bruno, il cane del custode, pur avendo la fonte nel prompt. Il recupero completo delle fonti non garantisce una risposta completa. Le misure riguardano un'unica storia e non dimostrano un guadagno generalizzabile.

## Uso

```sh
.venv/bin/python -m ssd_kv.document --model qwen4 --memory-gib 8 --global-experts --packed-reuse --head-index
```

La chat continua normalmente. Dopo qualche messaggio, scrivere ad esempio `/recall Dove ho lasciato la vettura?`. La ricerca restituisce fino a tre candidati numerati da 1 con i primi 200 caratteri del messaggio e il punteggio. Il comando non aggiunge un turno, non inserisce testo nel prompt e non influenza la selezione degli eventuali percorsi adattivi. Il punteggio è una quota di attenzione sull'archivio indicizzato. Anche una richiesta priva di risposta può assegnare punteggi alti.

## Cache degli esperti

[ExpertCache](../ssd_kv/experts.py) mantiene una coda LRU comune alle coppie livello ed esperto. Vale per una famiglia di sessioni Qwen4 che condivide lo stesso GGUF. Le quote già calcolate in funzione della memoria fisica diventano un unico limite in byte. L'evizione considera le dimensioni reali di gate, up e down. In prefill resta il filtro per livello. Quando la memoria cala, il limite può arrivare a zero e gli esperti necessari sono letti senza trattenerli. Gli otto ID per livello, il loro ordine e le matrici restano quelli del modello. L'anticipo resta attivo in entrambe le configurazioni.

`--global-experts` è disponibile in `ssd_kv.qwen4_run`, `ssd_kv.document` e `ssd_kv.server` per Qwen4 con un budget fra 8 e 64 GiB. La politica per livello resta quella predefinita. Il confronto deriva dalla [simulazione sulle rotte osservate](qwen4-esperti-headmem.md) e dalle strategie di [Palm-Infra](https://github.com/TencentYoutuResearch/Palm-Infra/blob/main/docs/ssd-offload.md) e [MoE-Infinity](https://arxiv.org/abs/2401.14361).

## Recupero dei messaggi

[HeadIndex](../ssd_kv/head_index.py) riprende da [HeadMem](https://arxiv.org/html/2611.41395v1) l'uso di teste del modello per il recupero. Le 16 teste di query, fissate nella [sonda precedente](../scripts/qwen_head_probe.py) con quattro domande di calibrazione, condividono sei teste KV dei livelli 3, 7, 11 e 23. Le sei domande positive di verifica riguardano fatti diversi nella stessa storia. La valutazione resta esplorativa.

- Nella chat si osservano le chiavi normalizzate prima di RoPE solo per i nuovi token utente. Documento, delimitatori, risposte e storico ricalcolato sono esclusi. Le chiavi sono quantizzate a 4 bit in gruppi di 64 con scala e bias FP16, 864 byte per token. Quattro file temporanei privati senza cifratura, con `F_NOCACHE` su macOS e controllo CRC, vengono chiusi all'uscita. Il limite è 131.072 token utente o 4.096 messaggi, al massimo 108 MiB di dati. Se l'indice si riempie la chat continua e segnala che l'indicizzazione è sospesa.
- Nel test su istantanea si leggono le pagine miste dei quattro livelli una volta, si inverte approssimativamente RoPE e si quantizzano le chiavi. Questo percorso eredita anche l'errore della KV su disco. Le misure di ricostruzione riguardano il prefisso ripristinato.
- Una domanda di 1–128 token viene elaborata in una sessione separata fino al livello 23 incluso, con pesi ed esperti condivisi. Le chiavi vengono lette per blocchi di 2.048 token. La normalizzazione globale considera solo il testo utente. Si accumula la massa per turno e si media su teste e token della domanda. La matrice dei punteggi aggregati occupa al massimo 32 MiB oltre ai blocchi di lavoro. Ogni ricerca scansiona l'indice completo e può modificare quali esperti restano residenti.

## Riproduzione

Usare una cartella di destinazione nuova e l'istantanea della [prova precedente](qwen4-esperti-headmem.md). Il confronto completo richiede processi separati. Eseguire i comandi in sequenza sullo stesso Mac.

```sh
PYTHONPATH=. .venv/bin/python scripts/qwen_long_eval.py results/global --compare-global --cache results/qwen4-packed-21dec/cache
PYTHONPATH=. .venv/bin/python scripts/qwen_index_eval.py results/qwen4-packed-21dec/cache --budget 8 --generate > results/global/index-8.jsonl
PYTHONPATH=. .venv/bin/python scripts/qwen_index_eval.py results/qwen4-packed-21dec/cache --budget 12 --generate > results/global/index-12.jsonl
.venv/bin/python scripts/qwen_moe_replay.py results/global
ORION_TEST_SEMANTIC=1 .venv/bin/python -m pytest -q tests
```

I file di questa sessione sono in `results/qwen4-global-21dec/`, esclusi da Git. I JSONL completi contengono le risposte e gli hash dei logits, gli NPZ le tracce del router. I JSONL dell'indice contengono posizioni delle fonti, turni selezionati e risposte generate. I numeri dei test partono da 0 e i numeri dei turni da 1.

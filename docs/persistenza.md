# Riaprire un documento tra sessioni

Esegui il comando, poni una domanda, digita `esci` e rilancia lo stesso comando. Usa un file di testo UTF-8. Il documento e il modello originali devono restare disponibili.

```sh
.venv/bin/python -m ssd_kv.document README.it.md --model smol --persist
.venv/bin/python -m ssd_kv.document README.it.md --model qwen4 --memory-gib 12 --persist
```

Il JSON su stderr riporta `snapshot`. Il valore `created` indica una prima elaborazione, `hit` una riapertura, `rebuilt` una copia danneggiata ricalcolata e `refresh` una nuova elaborazione esplicita. Con `--no-persist` il valore è `disabled`. La persistenza è attiva per impostazione predefinita; la cartella è limitata a 24 GiB (`persistence.CACHE_LIMIT`) e dopo ogni nuova copia `prune` elimina i file `.kv` usati meno di recente, mai quello appena scritto. Ogni riapertura aggiorna la data d'uso. Con `--refresh` il motore ricrea la copia anche se esiste. `--cache-dir private/documenti` implica la persistenza e sceglie un'altra cartella. Le domande restano indipendenti. La CLI rilegge il documento e tokenizza il prefisso per verificare la corrispondenza.

## Dati e spazio

- La directory predefinita è `~/Library/Caches/Orion/prefixes`. I permessi richiesti sono privati, 0700 per la directory e 0600 per i file. Il sistema può liberare lo spazio di una cache.
- I file `.kv` contengono stati del modello che possono rivelare informazioni sul documento. **Non sono cifrati**. Usali solo in una directory personale fidata. Le domande successive e le risposte non sono salvate. La copia si crea prima di accettare domande. Il benchmark sintetico comprende invece una domanda nel prefisso.
- Un file per combinazione compatibile. Le versioni vecchie restano disponibili finché non vengono rimosse. A sessioni chiuse puoi eliminare dal Finder i file `.kv` nella cartella scelta. La copia persistente richiede spazio extra oltre ai budget temporanei. In aggiornamento serve spazio per la nuova copia fino alla sostituzione atomica.
- Il nome deriva da SHA-256 dei token, della revisione locale dei pesi, delle versioni MLX e MLX-LM e delle opzioni di layout. La revisione usa percorso, dispositivo, inode, dimensione e tempi di modifica dei file locali. Presuppone pesi locali affidabili e immutabili durante l'uso. Non è un hash integrale dei pesi. Dal 1 gennaio 2027 comprende anche il formato della KV compressa: le copie di Qwen4 salvate prima si rielaborano una volta. Una modifica del documento che cambia i token richiede il ricalcolo completo, senza riuso parziale.
- Il file include versione, stato in formato safetensors, pagine originali e checksum SHA-256. Il checksum rileva danni accidentali e non autentica un autore. Il ripristino verifica tutto il file, usa le pagine in sola lettura e scrive le nuove pagine in un file temporaneo separato. Gli indici di selezione e gli stati ricorrenti vengono ripristinati. Per Qwen4 si ricostruisce anche la copia compressa in memoria quando prevista. Pesi ed esperti si caricano dal GGUF su richiesta.

## Riferimenti tecnici

[MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py) separa stato e metadati per il salvataggio della cache. [vLLM](https://docs.vllm.ai/en/latest/design/prefix_caching/) usa token e identità del contesto per identificare blocchi riutilizzabili. [Prompt Cache](https://arxiv.org/abs/2311.04934) evidenzia l'importanza delle posizioni durante il riuso. In Orion si ripristina solo un prefisso intero nello stesso ordine, mantenendo il file delle pagine separato dalle continuazioni.

## Confronto Qwen4 a 65.536 token

Dalla radice del progetto, esegui i tre comandi in sequenza. Il primo esegue sempre il prefill. Gli altri due richiedono la copia prodotta dal primo. I dati sintetici e le misure locali restano in `results/persist-64k`.

```sh
PYTHONPATH=. .venv/bin/python scripts/persistent_bench.py cold
PYTHONPATH=. .venv/bin/python scripts/persistent_bench.py warm
PYTHONPATH=. .venv/bin/python scripts/persistent_bench.py question
```

Il cronometro parte dopo la tokenizzazione e prima dell'apertura del GGUF. Il primo token della domanda su ZETA è ricavato dai logits finali già disponibili. La verifica confronta anche tutti i logits dei 32 passi generati e l'ultima predizione dopo un suffisso. La terza prova misura dal riavvio del modello fino alla risposta alla nuova domanda su BRAVO, includendo il caricamento dei pesi necessari.

### Esito locale del 18 dicembre 2026

M4 con 24 GiB, Qwen4 35B A3B Q4_K_M, 65.536 token, target processo 12 GiB, blocchi da 512, KV mista. Una misura per processo. L'altro benchmark speculativo era attivo e il sistema usava swap. In una precedente prova a 12 GiB il primo token richiedeva 494,40 s. Il tempo a freddo di questa esecuzione è sensibilmente più alto e il rapporto di velocità non è generalizzabile.

| Fase | Prima apertura | Processo riavviato |
|---|---:|---:|
| Modello e preparazione del prefisso | 922,69 s | 5,66 s |
| Scrittura snapshot | 1,44 s | 0 s |
| Primo token, stessa domanda | 924,16 s | 5,67 s |
| Generazione di 32 token ulteriori | 43,73 s | 13,06 s |
| Tempo totale per 33 token | 967,89 s | 18,73 s |
| Picco MLX, esclusi buffer esterni | 10,04 GiB | 5,97 GiB |

Il file occupa 449.249.456 byte (428,44 MiB). La risposta a ZETA inizia con `orange`. I 33 ID coincidono anche con il run storico a 12 GiB. Nei due processi l'hash SHA-256 dei logits FP32 coincide (`6dd5c63aee310b3274b1f7a305f3c71178ef1105dcef38a14effaf0a3b8e0b89`). Entrambi i percorsi usano lo specchio KV compresso durante il decode. Le letture logiche KV durante la generazione sono zero. Il ripristino legge e verifica lo snapshot su disco prima della generazione.

La ripetizione del suffisso ZETA dopo il prefisso che già contiene la domanda produce un a capo in entrambi i processi. Anche qui i logits coincidono. Questa prova misura riproducibilità, non correttezza semantica. Nel terzo processo il suffisso di 16 token completa ZETA e chiede il colore di BRAVO. La risposta `green` è corretta in 13,55 s complessivi, inclusi 5,92 s di ripristino. Le misure sono in `results/persist-64k/{cold,warm,question}.json` (locali).

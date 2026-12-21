# Qwen4 a 128K con riuso delle pagine compresse

**21 dicembre 2026.** Nelle quattro esecuzioni le risposte e i logits delle 29 posizioni generate per prova sono identici bit per bit. In entrambe le ripetizioni la modalità compressa completa le due risposte prima del riferimento. Il picco fisico medio cresce di circa 81 MiB. La modalità rimane facoltativa.

## Qualità e fedeltà

| Domanda | Risposta ottenuta con entrambe le modalità | Verifica delle fonti |
|---|---|---|
| A. Auto, custode delle chiavi, fattura TR91 aggiornata e piano | via Glicine 38 · Martina · 7 maggio · terzo piano | 4/4, inclusa la rettifica |
| B. Chiave OR42, treno per Torino e gatto del custode | azzurra · 18:25 · Leo | 2/3. Leo appartiene alla vicina. La risposta richiesta era «ignoto». |

Il risultato è **6/7** con entrambe le modalità. La cache non risolve l'errore di attribuzione. La storia completa rimane disponibile. Non c'è recupero selettivo dei turni.

## Misure reali a 128K

Medie di due esecuzioni per modalità. I tempi totali sommano le due domande. La velocità aggregata divide i passi di generazione successivi al primo token per il tempo impiegato in quei passi. Il prefill comune è durato 566 s, incluso il salvataggio del prefisso, e resta fuori dai tempi sotto.

| Misura | FP16 | Riuso compresso | Variazione |
|---|---:|---:|---:|
| Campi corretti | 6/7 | 6/7 | invariati |
| Primo token A | 33,00 s | 26,96 s | −18,3% |
| Primo token B | 25,46 s | 20,15 s | −20,8% |
| Generazione | 2,42 tok/s | 3,00 tok/s | +24,0% |
| Due risposte complete | 69,61 s | 56,10 s | −19,4% |
| Letture del file KV | 6,13 GiB | 3,66 GiB | −40,3% |
| Chiamate di lettura KV | 337.069 | 221.033 | −34,4% |
| Richieste servite dalla cache | 59.102 su 460.929 | 221.046 su 460.929 | 12,82% → 47,96% |
| Letture GGUF registrate | 13,33 GiB | 13,35 GiB | +0,1% |
| Picco dati di riuso | 31,875 MiB | 31,904 MiB | entro il limite |
| Picco MLX medio | 10,37 GiB | 10,40 GiB | +0,3% |
| Picco fisico medio del processo | 11,52 GiB | 11,60 GiB | +0,7% |

Durante la sola generazione le richieste mancanti passano da 66.635 a 38.173 (−42,7%). La simulazione precedente stimava −56,0% su tracce a **32K**. La lunghezza e gli accessi sono diversi. La riduzione delle letture KV non si applica ai pesi GGUF, che rimangono la maggior parte dei byte richiesti. Lo swap di sistema era già occupato e si è ridotto da 8,37 a 8,09 GiB nell'intera sequenza. Non si può attribuire la variazione a Orion.

| Ordine dei processi | Primo token A / B in s | Totale in s | tok/s | Picco fisico in GiB |
|---|---:|---:|---:|---:|
| 1 · FP16 | 32,71 / 25,49 | 69,33 | 2,425 | 11,523 |
| 2 · Compresso | 26,90 / 19,99 | 55,86 | 3,008 | 11,596 |
| 3 · Compresso | 27,02 / 20,32 | 56,35 | 2,998 | 11,607 |
| 4 · FP16 | 33,29 / 25,42 | 69,88 | 2,418 | 11,522 |

I risultati grezzi sono locali in `results/qwen4-packed-21dec/`. La storia ha impronta SHA-256 `233a105078ca675f46bda515cfd9f7e19303a80b4ed158b9a1618381941f246d`. Il prefisso contiene 4.084 pagine fredde per livello e 669.122.560 byte di KV su file. Il picco misurato nei quattro processi include il ripristino, senza il processo separato che ha creato l'istantanea.

## Cosa cambia

[Lo studio a 32K](qwen4-indice.md) suggeriva che il formato delle pagine residenti incidesse più di una diversa classifica di rilevanza. La prova a 128K usa il modello reale e il file KV di Orion. Come in [HiSparse](https://arxiv.org/abs/2608.07009) e nella [gestione della cache di SGLang](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx), la selezione del modello rimane separata dalla scelta di cosa tenere in memoria. In Orion il livello di capacità è l'SSD del Mac.

Le due modalità leggono lo stesso formato misto K4/V2 con ripristino a V8 dei gruppi selezionati dal codec. La versione standard decodifica le pagine e mantiene copie FP16. Con `--packed-reuse`, Orion trattiene solo i 15.488 byte di dati compressi di ogni pagina ammessa, senza ricomprimerli e senza trattenere il buffer della lettura contigua. Le pagine richieste sono decodificate in un unico gruppo per livello, con gli stessi parametri di dequantizzazione e nello stesso ordine. Il confronto dei tempi include entrambi i cambiamenti.

Ogni pagina mancante viene comunque letta e verificata. La politica di riuso privilegia la pagina zero e le pagine frequenti, con invecchiamento dei contatori. Dopo un ritorno al prefisso comune rimangono valide solo le pagine interamente comprese nella parte immutabile. Il file, i dati recenti e le posizioni scelte dall'attenzione restano gli stessi.

## Protocollo riproducibile

- Mac Apple Silicon M4, 24 GiB. GGUF locale dealignai Qwen4-35B-A3B Uncensored Q4_K_M. Storia italiana di 1.198 turni, 131.072 token prima di ciascuna domanda. Stessi dati e sette campi attesi del [confronto semantico](qwen4-contesto.md). Nessun selettore semantico o drafter. Generazione greedy.
- Obiettivo del motore 12 GiB. Cache di riuso limitata a 32 MiB complessivi, dieci livelli, pagine di 32 token, anello e trasferimenti da 8 MiB. Il mirror completo non entra nei 384 MiB previsti. Lo spazio per i dati trattenuti permette 51 pagine FP16 o 216 miste per livello. Buffer temporanei, metadati e pesi rientrano nella misura del processo, separata dal limite di riuso.
- Un solo prefill salvato. Ogni prova riparte in un processo nuovo, verifica la stessa istantanea e copia le pagine su un file temporaneo privato aperto con `F_NOCACHE`. I tempi iniziano dopo il ripristino e la copia, così il costo comune della preparazione non viene attribuito al riuso. La seconda domanda ricomincia dal prefisso, senza la prima risposta.
- Per ogni posizione generata, compreso il token di fine, il programma confronta ID e impronta SHA-256 dell'intero vettore dei logits. Verifica anche numero di pagine richieste, letture registrate e rispetto del limite sui dati residenti. Il confronto dei contenuti usa le fonti della storia, perché due risposte identiche possono contenere lo stesso errore.
- Letture KV e GGUF sono byte richiesti dal motore ai file. I contatori non misurano il traffico fisico del controller SSD. Il picco fisico viene da `proc_pid_rusage` del processo di inferenza. Lo swap è dell'intero sistema. I tempi comprendono la raccolta delle impronte, identica per tutte le prove.

Dalla radice del progetto, con i pesi locali già installati, usare una cartella nuova. Il comando crea o recupera il prefisso nella sua sottocartella privata `cache` e scrive i risultati senza sovrascrivere prove già presenti.

```sh
PYTHONPATH=. .venv/bin/python scripts/qwen_packed_eval.py results/qwen4-riuso-nuovo --pairs 2
```

Per l'uso interattivo vedere la [guida Qwen4](qwen4.md). Il confronto usa risposte brevi su una storia sintetica. Non stima la velocità del prefill, né garantisce equivalenza per tutti i modelli, hardware o prompt.

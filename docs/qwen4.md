# Qwen4 35B A3B su Apple Silicon

Il motore sperimentale di Orion usa MLX e legge un GGUF locale Q4_K_M dell’architettura `qwen4exp`. Esegue un solo flusso di testo. Richiede il tokenizer locale compatibile e le dipendenze in `requirements.lock`. I pesi originali restano in sola lettura. Non si caricano il proiettore visivo o il modello MTP.

Formato di chat, ragionamento e strumenti: [studio del 28 dicembre 2026](qwen4-formato.md).

## Esecuzione

Per il confronto fra storico completo e recupero con MiniLM e JevStyle vedi [qualità, memoria e tempi a 32K, 64K e 128K](qwen4-contesto.md).

Lo [studio dell'indice QSA e di DFly2](qwen4-indice.md) distingue il recupero dei turni archiviati dal riuso delle pagine durante la generazione.

Il [confronto con risposte lunghe a 8 e 12 GiB](qwen4-esperti-headmem.md) include le prove di caricamento degli esperti MoE e la ricerca delle fonti ispirata a HeadMem.

Per la chat apri [Avvia Orion.command](../Avvia%20Orion.command). I comandi qui sotto eseguono la verifica sintetica a 64K e il completamento di un testo. Orion cerca un solo `Qwen4-35B-A3B-Q4_K_M.gguf` nella cache di Hugging Face. Rispetta `HF_HOME` e `HF_HUB_CACHE`. Se il file si trova altrove, passa `--gguf` al comando. L’inferenza non scarica file.

```sh
.venv/bin/python -m ssd_kv.qwen4_run --benchmark 65536 --tokens 33 --memory-gib 12
printf '%s' 'The capital of Italy is' | .venv/bin/python -m ssd_kv.qwen4_run --tokens 8 --memory-gib 8
```

Il testo su stdin è un prefisso da completare. Il comando usa di default `.models/qwen-tokenizer/tokenizer.json`. Puoi indicare un file alternativo con `--tokenizer`. Il vocabolario deve corrispondere al GGUF. L’implementazione non applica un template chat. Il testo generato va su stdout, l’avanzamento e le metriche JSON su stderr.

La prova sintetica include la domanda nei 65.536 token. Inserisce il dato atteso «orange» al 46% della sequenza. I distrattori si ripetono e richiedono poche righe distinte della tabella degli n-grammi. Testi più vari possono avere costi diversi. Il primo token verifica il recupero del colore. Gli altri token misurano la generazione greedy fino a EOS o al limite richiesto. Una risposta corretta su un esempio non garantisce fedeltà su documenti reali.

## Profili di memoria

Il lanciatore propone 12 GiB e accetta 8, 12, 16 o 0. La CLI mantiene la baseline come impostazione predefinita. Con `--memory-gib 0` gli esperti selezionati vengono riletti e dequantizzati a ogni passo. Per confrontare i profili, ripeti lo stesso comando in processi separati cambiando solo il budget.

Con un budget positivo si attivano quattro ottimizzazioni.

1. Durante il prefill si conservano i pesi compressi degli esperti più frequenti. La cache si aggiorna durante la generazione in base a frequenza e recenza, con dimezzamento dei contatori ogni otto passi.
2. Nelle sessioni con `--head-index` il prefetch cerca corrispondenze tra il suffisso già generato e gli ultimi 1.024 token del prefisso. Filtra le corrispondenze richiedendo almeno cinque esperti su otto in comune nello strato attuale. Anticipa fino a tre esperti dello strato successivo, con almeno il 75% di voti tra le corrispondenze rimaste. Ogni 24 previsioni circa, se il tasso di successo è inferiore al 50%, sospende le letture anticipate fino a otto passi. Fino a quattro thread leggono in parallelo le matrici mancanti. Il router sceglie sempre tutti e otto gli esperti. Una previsione errata comporta solo letture aggiuntive. `--no-expert-prefetch` disabilita la previsione e conserva le letture parallele su richiesta.
3. Durante la generazione Metal moltiplica direttamente i blocchi Q4_K e Q6_K per i vettori di ingresso degli esperti e delle proiezioni dense più grandi. I valori vengono dequantizzati nei registri con accumulo FP32. L’ordine delle somme può cambiare l’output greedy. Per KV mista e pagine da 32 token, se l’intera copia compressa entra in 384 MiB, Metal legge le posizioni scelte in memoria. Il file KV viene comunque scritto. Senza questa copia si usa il recupero a pagine.
4. La capacità della cache viene ricalcolata per strato durante il prefill e per token durante la generazione. Si usa l’impronta fisica del processo, con riserve per le attivazioni, il lavoro transitorio e il sistema. Il budget è un obiettivo adattivo. Non limita macOS, gli altri processi o la cache del filesystem. Gli stati obbligatori e i picchi transitori possono superarlo.

`expert_cache` espone i byte in cache, il picco, la capacità finale, le richieste e i successi. `predicted`, `useful`, `ready`, `pauses` e `wasted_bytes` descrivono le letture anticipate. I contatori assenti valgono zero. `kv_mirror_bytes` misura la copia compressa e `kv_mirror_calls` conta gli accessi. `steps_s` esclude il primo token, già incluso in `first_s`. Un confronto corretto include anche la latenza del primo token, il picco fisico e la verifica della risposta.

## Riuso delle pagine compresse

L'opzione sperimentale `--packed-reuse` è disponibile in `ssd_kv.qwen4_run`, `ssd_kv.document --model qwen4` e `ssd_kv.server --model qwen4`. Richiede la KV mista. La modalità standard conserva le pagine riutilizzate in FP16. Attivando l'opzione, Orion conserva direttamente i dati compressi già letti dal file e decodifica insieme le pagine richieste per ogni livello. Il formato del file e i prefissi persistenti restano compatibili. Il selettore QSA mantiene tutti i gruppi che avrebbe scelto prima.

Con pagine da 32 token, 10 livelli e 32 MiB disponibili entrano fino a **216 pagine per livello** da 15.488 byte, contro 51 da 65.536 byte in FP16. Il limite riguarda i dati trattenuti. Metadati, memoria temporanea di decodifica e pesi contribuiscono separatamente al picco. Se lo spazio finisce, le pagine meno richieste possono uscire dalla cache e vengono lette di nuovo dal file quando servono. La scelta non riduce il lavoro di prefill. Dal 28 dicembre 2026 la copia in RAM (mirror) serve conversazioni di ogni lunghezza, quindi con la KV mista e un budget `--memory-gib` positivo questa opzione non ha più effetto: resta per `--memory-gib 0`.

```sh
.venv/bin/python -m ssd_kv.qwen4_run --benchmark 131072 --tokens 33 --memory-gib 12 --reuse-mib 32 --packed-reuse
```

Il test qui sopra usa il prompt sintetico sul colore. Per ripetere il confronto sulle domande della chat italiana vedi [prova a 128K](qwen4-riuso-128k.md). Nelle metriche della CLI, `kv_pipeline.reuse_packed` indica la configurazione, `requests` e `hits` contano le richieste di pagine e i riusi, `reuse_peak` indica i byte massimi trattenuti. Un valore nullo di `requests` può indicare che il mirror copre la sequenza.

## Cosa passa tra SSD e memoria unificata

- Il router seleziona otto esperti su 256 per token in ciascuno dei 40 strati. Durante il prefill si leggono una volta per strato gli esperti distinti richiesti. Il prefill espande gli esperti in FP16 a gruppi di 16, oppure li moltiplica compressi, con gli stessi bit ([come](#file-letti-in-una-chat-aperta)). In generazione la baseline rilegge le sole matrici selezionate. Il profilo adattivo riutilizza le matrici compresse e può leggere in anticipo alcuni esperti.
- Le tabelle di embedding restano sul disco. Per ciascun blocco si leggono le sole righe distinte indicate dai token o dagli hash di bigrammi e trigrammi. I pesi densi già usati, l’uscita, gli stati ricorrenti e l’indice QSA rimangono in memoria.
- I dieci strati con attenzione sparsa usano l’indice appreso del modello. Per ogni query si scelgono fino a 512 gruppi completi di quattro token, più la coda parziale. Solo le pagine necessarie vengono recuperate e gli indici sono rimappati prima dell’attenzione. Le pagine recenti e quelle riutilizzate possono evitare una lettura. Lo stesso file temporaneo non viene condiviso fra richieste.
- Durante il prefill si conservano le attivazioni del prefisso e la KV dello strato corrente. Il formato della KV su disco influisce sulla generazione successiva. Il primo token viene calcolato prima di dover rileggere le pagine compresse. Il profilo usa pagine da 32 token, 8 MiB per anello e trasferimenti, fino a 32 MiB di riuso e 2 GiB di limite su file.

## Budget e precisione

`--scratch-mib 512` guida la dimensione dei blocchi del prefill. La stima tiene conto della memoria disponibile, della larghezza del modello e dei quattro flussi residui. La dimensione effettiva compare nel campo `tile`. Questa stima non pone un tetto all’intero processo. I pesi, le attivazioni trattenute, il file mappato, il comportamento dell’allocatore e gli stati ricorrenti richiedono spazio separato.

`--ssd-bits mixed` comprime le chiavi a 4 bit e i valori a 2 bit. Nelle pagine da 32 token, quelle predefinite, toglie prima la media di ciascun canale e la conserva a 4 bit ([perché e misure](#kv-compressa-più-precisa-1-gennaio-2027)), poi ricodifica a 8 bit un trentaduesimo dei gruppi di valori da 64 componenti, quelli con l’errore quadratico maggiore. Nelle altre pagine non toglie la media e ricodifica un sedicesimo dei gruppi, almeno uno. I record includono scale, bias, posizioni, CRC e allineamento a 4 KiB. Per cambiare la precisione della KV sono disponibili anche 4, 8 e 16. Il GGUF resta invariato. La quantizzazione mista è approssimata.

I campi `prefill_weight_bytes` e `decode_weight_bytes` separano gli esperti, le matrici dense e le tabelle di embedding. `kv_writes` indica la dimensione del file KV temporaneo alla fine della risposta. `kv_decode_reads` conta i byte richiesti durante la generazione. Le letture logiche dal GGUF possono essere soddisfatte dalla cache del filesystem. Le metriche MLX non comprendono tutti i buffer di processo.

## Varianti che condividono gli esperti

Alcuni modelli derivati da Qwen4 cambiano solo una parte dei pesi. Swift-Qwen4, per esempio, cambia le sole matrici di attenzione. Dal 1 gennaio 2027 il server li carica con un GGUF piccolo sopra quello normale:

```sh
.venv/bin/python -m ssd_kv.server --model qwen4 --variant FILE.gguf
```

Il file contiene solo le matrici diverse, con gli stessi nomi e le stesse forme. Tutto il resto, esperti compresi, si legge dal GGUF di base. Una matrice sconosciuta, di forma diversa o di un esperto ferma l'avvio con un errore. Le chat e le istruzioni salvate di una variante restano separate da quelle del modello di base. Con Swift il file pesa 1 GB. [Prova di Swift](prossimi-passi.md#swift-qwen4-stessi-esperti-meno-ragionamento): più rapido, non dimostrato altrettanto bravo, quindi non è il predefinito.

## Il file scaricato dall'installazione, 1 gennaio 2027

`scripts/models.py qwen4` scarica il Q4_K_M di [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF), fatto dal Qwen4 originale. Le altre misure di questo documento vengono da una versione della comunità con la stessa struttura. Scaricato con lo script su una cache vuota (36,1 GB, impronta giusta), aperto da `Start Orion.command` e confrontato con lo stesso motore, 8 GiB, temperatura 0:

| | Originale | Versione misurata |
|---|---:|---:|
| Scrittura, chat brevi, mediana di tre prove alternate | 15,60 tok/s | 15,92 tok/s |
| Token accettati per giro | 1,47 | 1,77 |
| Tempo per giro, mediana | 94,2 ms | 111,2 ms |
| Lettura di 131.072 token | 442,6 s | 446,7 s |
| Scrittura a 131.072 token, due risposte | 15,5 e 13,6 tok/s | 14,9 e 15,1 tok/s |
| Picco a 131.072 token | 7,55 GiB | 7,59 GiB |
| 12 domande su immagini | 12 | 11 (31 dicembre) |
| 24 compiti da agente | 23 giusti, 902 s | 22 giusti, 650 s |
| Programma per le spese di casa | 13 controlli su 15, 618 s | 15 su 15, 596 s |

- **Dati lontani:** a 131.072 token nessun valore sbagliato nelle due risposte, con entrambi i file.
- **Compiti più lenti:** 10.673 token contro 6.316. Quasi tutta la differenza viene da tre compiti in cui l'originale ragiona più a lungo. Una sola prova per versione.
- **Difetti del programma, verificati a mano:** accetta `nan` e `inf` come importi e tratta «cibo» e «Cibo» come categorie diverse, quindi il limite superato non viene segnalato.
- **Non provati con questo file:** 12 compiti difficili, 160 domande, un sito, contesti oltre 131.072 token.

## Altri modelli

Per i modelli densi del percorso standard le nuove opzioni sono facoltative.

```sh
.venv/bin/python -m ssd_kv.speed --model .models/smol --page 64 --ram-mib 4 \
  --workspace-mib 32 --scratch-mib 8 --reuse-mib 6 --lookahead --fine \
  --context 2112 --profiles 0 8 mixed --repeat 1 --generate 8
```

`--fine` con selezione adattiva mantiene la pagina zero e sceglie il numero minimo di altre pagine necessario a coprire il 65% dei voti. La quantità varia a passi di una pagina. I voti servono a ordinare i candidati, senza garantire una frazione dell’attenzione reale. La modalità standard mantiene le quote 25/50/100%. Il percorso Qwen4 usa sempre il proprio indice QSA.

## Verifica di più token

`Qwen4.verify(tokens)` calcola più token in un passaggio e restituisce per ognuno gli stessi logits, bit per bit, di `forward([t])` un token alla volta. `commit(m)` tiene i primi `m`, gli altri non lasciano tracce. Serve a controllare parole proposte in anticipo (`speculative.ExactLookup`) e, dal 24 dicembre 2026, a leggere i messaggi sotto i 192 token: a 3.000 token di contesto, 150 token in 10–11 s invece di 23–24, 95 in 8 invece di 17–20, 24 in 1–2,4 contro 1,7–2,1. Stessi bit in 12 prove su 12 (`results/chat-24dec/gruppi.py`).

- Ogni riga usa le operazioni e le forme del passo singolo. Si attende il router una volta per strato invece di una volta per token, e le matrici compresse si leggono una volta (`qmm`). I prodotti FP16 restano separati, perché MLX arrotonda in modo diverso quelli raggruppati (`gemm_bits.py`).
- Stati ricorrenti, PLE e indice QSA si conservano dopo ogni token. Un passaggio resta dentro la pagina KV corrente, al massimo 32 token, così un token rifiutato non ha mai spostato una pagina su file.
- Non servono ripetizioni né controlli sui quasi pareggi, a differenza di Defiant e Llama.

| Prova del 23 dicembre 2026, M4 24 GiB, 12 GiB | Esito |
|---|---|
| 1.500 token di prompt, 96 token, gruppi da 1 a 16, proposte giuste e sbagliate | bit identici |
| 3.000 token di prompt, gruppi da 1 a 32 | bit identici |
| 131.072 token, pagine lette dall'SSD senza specchio, `--packed-reuse` | bit identici, 64 token in 13,0–14,9 s contro 21,1 |
| Tempo per token a gruppi di 1 / 2 / 4 / 8 / 16 | 120 (passo singolo) / 74 / 62 / 48 / 42 ms |
| Riscrivere un file con proposte dal testo | 6,2 → 13,3 tok/s |
| Racconto nuovo | invariato |
| 9 richieste reali di un agente | identiche, 7,0 → 7,8 tok/s, fino a +26% dove riscrive codice |

L'ultima riga è il caso realistico con le sole proposte dal testo. Script in `results/qwen4-unsloth-22dec/`.

## Modello ausiliario DFlash-2

[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache 2.0) propone fino a 7 token di testo nuovo, `verify` li controlla tutti. **La risposta resta quella greedy, token per token.** Chat e server lo usano da soli se trovano i file, `--no-drafts` lo spegne nel server e nella chat. Serve un `--memory-gib` positivo e temperatura 0.

```bash
mkdir -p .models/qwen4-dflash2 && for f in config.json model.safetensors; do curl -fL -o .models/qwen4-dflash2/$f https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/$f; done
```

- **File:** 790 MB, SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`. In RAM 514 MiB a 8 bit, dentro lo stesso budget: li cede la cache degli esperti.
- **Ingressi:** l'uscita del mix che precede l'attenzione negli strati 20, 24, 28, 32 e 36, come nel [fork di llama.cpp](https://github.com/n-belokopytov/llama.cpp/commit/92dac8bff80215025c82274d9760259e159ce340). Contesto proprio di 2.048 token, riallineato quando la conversazione torna indietro (`qwen4_dflash.py`).
- **Quanti token verificare:** decide la sicurezza del selettore contro il costo misurato del passaggio. Le ripetizioni lunghe hanno la precedenza. Se per almeno 24 proposte il bilancio è in perdita, pausa di 32 token.
- L'ausiliario è addestrato sul Qwen4 originale. Con la variante Uncensored locale un ciclo rende in media 3,3 token su un racconto, 3,4 sul codice, 4,6 in matematica, se si verificano tutte le 7 proposte.

| Prova del 23 dicembre 2026, M4 24 GiB | Un token alla volta | Con DFlash-2 | Token identici |
|---|---:|---:|---|
| Cinque testi nuovi, 8 GiB | 5,3 tok/s | 8,8 (1,64×) | 1.500/1.500 |
| di cui racconto / codice / matematica / spiegazione / JSON | | 1,28 / 1,70 / 1,87 / 1,61 / 1,80× | |
| Documento di circa 14.000 token, tre domande, 8 GiB | 5,1 | 9,8 (1,93×) | 1.050/1.050 |
| 9 richieste reali di un agente, 12 GiB, due prove | 6,8–7,0 | 8,6–8,8 (+25–26%) | 9/9 richieste |

Con le richieste reali il guadagno va da zero a +68% secondo la richiesta. Il documento è stato misurato prima di rendere meno sensibile la pausa. La lettura del prompt non cambia. Una prova per riga salvo l'ultima, con altre app aperte: contano i rapporti. Dati in `results/qwen4-dflash2-23dec/`.

## Esperti letti mentre la GPU lavora

Dal 24 dicembre 2026, stessi bit di prima. A 8 GiB il profilo mostrava dal 30 al 45% del tempo di generazione speso a leggere gli esperti e copiarli.

- **La GPU non aspetta.** Appena il router sceglie, partono insieme la lettura degli esperti mancanti e il calcolo di quelli già in RAM. Un esperto comune a più token si decodifica una volta.
- **Lettura sul posto.** Il file viene letto direttamente nella memoria dell'esperto che esce dalla cache, senza copie. Quell'esperto non serve al passaggio in corso e la GPU ha già finito di usarlo.
- **Un token alla volta** segue la stessa strada: 154 → 129 e 174 → 143 ms, alternando i due percorsi sullo stesso testo. L'anticipo degli esperti (`--no-expert-prefetch`) riguarda ormai solo le sessioni con `--head-index`.
- **Quanti token proporre** dipende dal tempo misurato dei passaggi recenti, una retta che segue macchina e contesto (`speculative.Pace`, dal 26 dicembre più bassa oltre i 4 token), non più da una formula fissa.
- **Lettura del prompt.** Le righe sparse della tabella di n-grammi si leggono con 16 lettori invece che una alla volta, le tre matrici degli esperti insieme.

| M4 24 GiB, budget 8 GiB, DFlash-2 attivo | Prima | Dopo |
|---|---:|---:|
| Generazione, tre richieste da 180 token (due prove prima, tre dopo) | 7,4 e 7,5 tok/s | 9,1–9,7 tok/s |
| di cui codice / lettera / riscrittura di un file | 6,8 / 8,4 / 7,3 | 8,7 / 11,1 / 9,0 |
| Prompt di 30 token | 4,4 s | 3,6 s |
| Prompt di 400 token | 9,4 s | 8,6 s |
| Prompt di 1.600 token | 14,6 s | 11,7 s |
| Prompt di 6.000 token | 35,7 s | 26,8 s |
| Messaggio di 300 token in una chat aperta | 8,8–9,4 s | 7,8–8,2 s |

Verifiche contro la versione precedente: logits bit identici dopo prompt da 30, 400, 1.600, 3.000 e 6.000 token, a passi singoli e a gruppi di 1, 3, 4 e 8, con proposte sbagliate, senza la copia compressa della KV in RAM (5.000 token) e sul percorso di `--head-index`. Tutti i 540 token delle tre richieste coincidono. Prompt e messaggi: una o due prove. Il 25 dicembre riprovati 32.768 e 131.072 token contro la versione pubblicata: stessi bit, prima parola in 107 e 507–509 s. Non riprovato il budget da 12 GiB.

**Provato e scartato.** Dodici varianti della politica di cache, simulate su richieste reali agli esperti: la migliore leggeva lo 0,8% in meno. Conoscendo il futuro si scenderebbe del 41%, quindi il margine sta nel prevedere, non nel riordinare. Più di quattro lettori non aumentano la velocità dell'SSD, già a 3,2 GiB/s. Una riserva di memoria più ampia per il prefill rendeva fra 0 e 10% e occupava fino a 2 GiB. La bozza costa circa 20 ms per proposta su un ciclo di circa 250: snellirla ancora varrebbe l'1–2%. Dati e script in `results/migliorie-24dec/`.

## Token calcolati insieme, e il limite che resta

Dal 24 dicembre 2026 i token proposti dalla bozza condividono anche la fusione dei quattro flussi (`mix`), il router e l'esperto comune, prima ripetuti per ognuno. Con tutto in RAM `mix` era la voce più cara: 31 ms su 112 con quattro token, contro i 18 degli esperti.

Un normale lotto di righe cambia gli arrotondamenti, perché MLX passa al prodotto fra matrici. Lasciando un vuoto fra una riga e l'altra resta sul kernel a riga singola (`qwen4.each`): 0 differenze su 210 confronti. Un test se ne accorge se una nuova versione di MLX cambia scelta.

| M4 24 GiB, 8 GiB | Prima | Dopo |
|---|---:|---:|
| Quattro token, esperti già in RAM | 112 ms | 100 ms |
| Otto token, esperti già in RAM | 198 ms | 178 ms |
| Tre richieste da 150 token, DFlash-2, cache dei file vuota | 11,4 e 11,6 tok/s | 12,0 tok/s (una prova) |

Token identici sulle tre richieste, logits bit identici dopo 3.000 token a passi singoli, a gruppi di 1, 3, 4 e 8 e con proposte sbagliate. Queste velocità non si confrontano con quelle della sezione precedente: richieste e RAM libera erano diverse.

**Provato e scartato**, sulle stesse tre richieste e togliendo ogni volta il GGUF dalla cache dei file (`pari.py`):

| Idea | tok/s | Perché no |
|---|---:|---|
| Budget 11 e 14 GiB | 11,2 e 11,4 | dal disco arriva quasi la stessa quantità: in risposte brevi mancano soprattutto esperti mai usati. Sessioni lunghe non misurate. Durante le due prove lo swap del Mac è cresciuto di circa 1,5 GiB |
| Esperti usati nelle pagine del file, senza copia | 10,4 | 4,2–4,9 GiB invece di 7,5, ma con tutto in RAM un token passa da 57 a 145 ms: Metal riaggancia le pagine a ogni uso. Codice in `senza-copie.patch` |
| Leggere prima gli esperti dello strato successivo, 8 o 4 per token | 11,8 e 11,5 | l'attesa del disco scende da circa 70 a 52 ms, ma la previsione costa alla GPU quasi altrettanto e metà delle letture è inutile |

**Compressione senza perdita degli esperti, misurata e non costruita** (`comprimi.py`, 36 matrici a campione). Gli esperti occupano 18,2 GiB e sono già quasi incomprimibili: zlib toglie il 2,1% alle matrici Q4_K e lo 0,2% alle Q6_K. L'entropia, 3,86 bit su 4 per peso, stima un limite intorno al 6% per le Q4_K. LZFSE decomprime a 1,1 GiB/s su un core, meno dei 3,2 dell'SSD.

**Dove si ferma questa strada.** Un passaggio tiene in media da 2,0 a 2,6 token e dura 160–195 ms, più 27 per la bozza. Con quattro token che avanzano nel testo, circa un terzo del tempo è attesa del disco: anche una cache perfetta renderebbe meno di 1,5 volte.

## Scrittura con la bozza, 26 dicembre 2026

Stessi bit, budget 8 GiB. Una chat con tre domande, 200 token l'una, versioni alternate: da 11,9 e 12,2 a 12,4 e 12,8 tok/s, circa **+5%**. Tre richieste brevi (`pari.py`), due prove per versione: 10,7 → 11,1 tok/s. La lettura non cambia.

- **Bozza in due tempi.** La matrice finale costa più della rete: 7 proposte 19 ms, 3 proposte 12. `Draft.chain` guarda le prime 3 posizioni e calcola le altre solo se l'ultima vista conviene ancora. Le proposte sono le stesse.
- **Ricorrenza in una chiamata anche nella verifica.** Se una proposta viene rifiutata, `commit` ripete la ricorrenza sui soli token tenuti, dentro il passaggio successivo.
- **Esperti già in RAM** copiati e non riletti quando arriva un messaggio da 192 token in su: a 6.000 token, 192 token leggono 7,4 GiB invece di 8,8.

Logits identici a passi singoli, a gruppi di 1, 3, 4 e 8, con proposte sbagliate (3.000 token) e in 20 confronti a 6.000. Token identici in tutte le prove.

**Provato e scartato** (`results/scrittura-26dec/`):

| Idea | Esito |
|---|---|
| Budget automatico, da 8 a 12 GiB con RAM libera, esperti letti fuori dalla cache dei file (`F_NOCACHE`) | letture chieste dimezzate, ma 12,5 tok/s contro 12,2, come la sola bozza più leggera, e lettura dei messaggi da 9,7 a 11,3 s. Le prime prove non alternate davano +27%: era oscillazione del Mac. Codice in `experts-memoria-automatica.py` |
| Indovinare sulla CPU gli esperti dello strato successivo dai conteggi | giusto 1 su 4 |
| Inviare alla GPU gli esperti a gruppi invece che uno alla volta | +2 e +5 ms per verifica, cioè nessun guadagno |

### Selezione dei candidati di DFlash-2

La bozza applica `matrows` a tutte le righe della proiezione finale. Divide poi le 248.320 voci in 1.940 blocchi da 128 e seleziona i 16 blocchi con i massimi maggiori. Bastano 2.048 punteggi per la seconda selezione. Ogni blocco escluso ha almeno 16 concorrenti con un massimo maggiore o uguale. Ordinando i blocchi scelti per indice si mantiene l’ordine del vocabolario. A parità di punteggio MLX non garantisce un ordine specifico. È sempre Qwen4 a verificare la proposta. Nessuna riduzione del contesto o dei pesi, nessuna nuova cache persistente.

In `results/cod-26dec/`, con 8 GiB, `confronto.py` misura la bozza completa su sette posizioni in 13,7 ms contro 16,9. Con `prosa.py` sullo stesso racconto di 120 token, ordine prima/ora/ora/prima, 8,70 / 8,56 / 9,31 / 8,67 tok/s. Token identici. La media aggregata passa da 8,69 a 8,92 tok/s ma una prova peggiora. Il vantaggio sulla scrittura completa è incerto.

**Hermes Agent reale, 26 dicembre.** Due turni con Qwen4 nella copia delle 17:52, prima delle successive modifiche agli esperti. Nel primo Hermes legge un file di tempi e lo commenta (84,3 s inclusa la chiamata allo strumento). Nel secondo propone un esperimento nella stessa sessione (58,9 s, riuso di 12.076 token su 12.121). Tre richieste senza errori. Generazione delle risposte di 210 e 411 token a 9,32 e 8,18 tok/s. Con i 40 token della chiamata allo strumento, 661 token a 8,42 tok/s durante la generazione. Il modello ha riportato le misure e segnalato il limite della prova singola, ma ha suggerito anche di cambiare le dimensioni dei file, introducendo una variabile indesiderata. Nessun comando di pulizia eseguito. Sessione singola, senza confronto Hermes prima/dopo. Dati in `results/cod-26dec/hermes2/`, strumenti `live.py`, `server.py` e `analisi.py`.

### Accordo tra bozze successive di Qwen4

Il selettore conserva l'ultimo blocco di DFlash (al massimo sette token), anche dove Orion ha deciso di fermarsi prima della verifica. Al passo successivo confronta le previsioni solo se il tratto già attraversato coincide interamente con i token effettivi, incluso quello che apre la nuova proposta. Sulla parte comune aumenta la fiducia quando le due previsioni concordano e la riduce quando divergono. Quando manca un seguito allineato, stima la fiducia in modo più prudente. Queste stime intervengono solo sulla lunghezza della proposta. Il verificatore, la scelta greedy, il contesto e il budget restano invariati. Nessun peso extra o accesso SSD aggiuntivo per conservare la previsione.

Prove in `results/accetta-26dec/`. Sei tracce di sviluppo, con posizioni di pagina diverse, per scegliere gli esponenti (`accordo.py`). Su un racconto di 160 token, due giri alternati per versione, 72/135 → 66/115 token accettati, 8,16 → 9,10 tok/s. Tutti i token coincidono con il giro senza bozza. Più alta la percentuale ma meno token utili in assoluto. Una variante che premia di più gli accordi è stata scartata: in `hermes2/` passa dal 70,74 al 69,76% e da 10,23 a 9,69 tok/s, 551 token identici.

Hermes Agent reale con il profilo di prova, Qwen4 e DFlash-2, due turni e una lettura di file. Ogni sessione è confrontata con un nuovo server che rigioca le stesse richieste usando la politica precedente e lo stesso resto del motore. I contatori diretti escludono le estensioni copiate dal testo. Il tempo di generazione include le verifiche e i passi singoli ma esclude la lettura del prompt. Le prove sono sempre nella sequenza nuovo, precedente. I tempi dipendono anche dallo stato della cache. L'identità dei token non garantisce la correttezza fattuale della risposta.

| Sessione | Proposte dirette accettate prima → ora | Generazione prima → ora | Token identici |
|---|---|---|---|
| hermes | 172/232 → 169/222 | 9,82 → 9,72 tok/s | 466/466 |
| hermes3, codice congiunto delle 20:06 | 267/384 → 262/360 | 10,15 → 10,20 tok/s | 649/649 |

Complessivamente 71,27 → 74,05%, otto token accettati in meno e otto passaggi in più. I rifiuti diretti scendono da 177 a 151. Velocità sostanzialmente invariata (10,01 → 10,00 tok/s). La seconda sessione con la regola adottata richiede 72,5 e 48,7 secondi per i due turni dal vivo. Suite su questa versione: 402 superati, 2 saltati.

## Disco e GPU insieme, 26 dicembre 2026

Stessi bit, budget 8 GiB, versioni alternate (prima, ora, ora, prima). Durante la scrittura circa metà del tempo era attesa dell'SSD, che legge già alla sua velocità massima con quattro lettori: né più lettori né pezzi più piccoli la cambiano (`letture.py`, `uno.py`).

| Uso | Prima | Ora |
|---|---:|---:|
| Riscrivere un file cambiando un nome, 260 token, quattro prove per versione | 13,0–14,1 tok/s | 15,4–17,0 tok/s (+19%) |
| Messaggio di 12 token, chat da 800 | 0,87 e 0,86 s | 0,67 e 0,66 s (−24%) |
| Messaggio di 50 token | 2,26 e 2,13 s | 1,97 e 1,96 s (−10%) |
| Messaggio di 150 token | 4,36 e 4,35 s | 3,62 e 3,66 s (−17%) |
| Testo e codice nuovi con DFlash-2, 300 token, quattro prove per versione | 8,6–8,9 tok/s | 8,6–9,5 tok/s (+4% in media, vicino all'oscillazione fra prove; due delle quattro con i soli gruppi sfalsati) |

- **Due gruppi sfalsati** (`Qwen4._staggered`). Da 5 token in su (da 4 per la lettura con pagine, `SPLIT_MIN`) la verifica si divide in due gruppi, il secondo uno strato indietro: mentre l'SSD legge gli esperti che mancano a uno, la GPU calcola l'altro. KV e stati ricorrenti arrivano al secondo come se il primo fosse già passato. A parità di testo 4 token scendono del 12%, 6 del 19%, 8 e 16 del 25%. Con 2 o 3 non si guadagna nulla, ed è il caso più comune nel testo nuovo.
- **Anche i messaggi sotto i 192 token** (`Qwen4.read`). Ogni gruppo ha le proprie aree per gli esperti che non restano in cache, quindi il secondo può rileggerne alcuni: a 150 token le letture chieste salgono da 7,1 a 9,0 GiB. Il picco passa da 8,1 a 8,2 GiB, poco sopra il budget come prima.
- **Copie più lunghe**, fino a 31 token invece di 15. La probabilità che una copia sia giusta ora pesa i token e non le passate: prima una copia riuscita da 28 contava quanto una da 1 e le successive erano troppo prudenti.
- **Stima dei tempi** (`speculative.Pace`): dalla quinta riga un token costa circa 0,6 delle prime. Senza saperlo, dopo i primi passi freddi Orion sceglieva copie da 3 token.

Token identici in tutte le prove. Logits identici fra le due versioni dopo messaggi da 5, 40, 120 e 191 token e dopo i passi seguenti, e contro i passi singoli a gruppi di 1, 3, 4, 8 e 11, con proposte sbagliate (3.000 token).

**Corretto:** con `--global-experts` e poca memoria, un messaggio con molti esperti mancanti chiudeva la sessione. Ora quelli che non trovano posto si usano senza tenerli.

**Provato e scartato** (`results/scrivi-26dec/`):

| Idea | Esito |
|---|---|
| Prevedere gli esperti dallo stesso token, dalla stessa coppia di token o dallo strato precedente | giusti dall'11 al 31%, coprono al massimo il 18% dei mancanti |
| Caricare la bozza senza lasciare 490 MiB occupati | nessun effetto: il budget se li riprende già alla prima lettura |
| Margine di memoria da 480 a 128 MiB, 0,25 GiB di esperti in più | 7% di letture in meno, stessa velocità, picco più vicino al budget |
| Tenere le aree prestate finché anche il secondo gruppo ha finito | meno riletture, stessa velocità, 0,25 GiB di picco in più |
| Un solo nucleo Metal per due delle tre matrici di un esperto | stessi tempi, bit diversi |

## Bozza che prosegue e calcoli più leggeri, 26 dicembre 2026

Stessi bit, budget 8 GiB, versioni alternate (prima, ora, ora, prima), due prove per versione.

| Uso | Prima | Ora |
|---|---:|---:|
| Modificare funzioni di un file, 130 token | 11,1 e 11,9 tok/s | 12,7 e 13,3 tok/s (+13%) |
| Chiamate di strumenti con testo citato | 9,4 e 9,9 tok/s | 11,0 e 11,4 tok/s (+16%) |
| Elenco JSON | 13,8 e 14,5 tok/s | 14,3 e 14,8 tok/s (+3%) |
| Prosa nuova | 9,1 e 9,3 tok/s | 9,4 e 9,4 tok/s (+2%, entro il rumore) |
| Messaggi di 40, 120 e 191 token, chat da 800 | 2,20, 3,49 e 4,44 s | 1,96, 3,09 e 3,95 s (−11%) |
| Sessione mista: tre file, tre messaggi, sei risposte da 60 token | 108,2 e 101,5 s | 108,7 e 105,9 s (**nessun guadagno**) |

Nella sessione mista domina la lettura dal disco (circa 130 GiB) e il testo è quasi tutto nuovo: lì questi cambi non si vedono.

- **La bozza prosegue con il testo** (`ExactLookup._model`). Dopo le proposte sicure di DFlash-2, se le ultime parole compaiono già nella chat per più di tre token, Orion aggiunge fino a 8 token copiati da lì. La fiducia in queste aggiunte si impara a parte.
- **Attenzione di più token insieme** (`SparseLayer._prepare` e `_attend_rows`). Nei messaggi sotto i 192 token e nella verifica, i token della stessa pagina condividono indice, scelta e chiavi espanse. In un messaggio da 139 token l'attenzione passa da 0,88 a circa 0,45 s.
- **Pesi Q4_K decompressi più in fretta** (`qmv._Q4_WEIGHTS`). Scale e minimi si caricano a coppie: dal 5 al 21% in meno per esperto in una prova isolata.
- **Righe degli esperti prese insieme** (`ExpertCache.begin_rows`): una sola raccolta per gruppo di esperti, circa il 7% in meno con 5 token, quasi nulla con uno.

Token identici in tutte le prove, logits identici dopo messaggi da 5, 40, 120, 191 e 40 token, 1.152 confronti su 48 matrici fra il nucleo nuovo e il vecchio.

**Provato e scartato** (`results/nucleo-26dec/`, `results/riserva-26dec/`, `results/proposte-26dec/`):

| Idea | Esito |
|---|---|
| Esperti di riserva in memoria che macOS può riprendersi | sessione mista più lenta del 5%, 3,7 GiB di RAM vera in più: la cache dei file fa già parte del lavoro |
| Leggere tre o quattro strati in anticipo nei file invece di due | più lento |
| Leggere i primi tre strati mentre il motore è fermo | circa −5% a 1.000 token, entro il rumore; nulla a 139; 1,4 GiB di letture a ogni pausa |
| Esperti calcolati per livelli (tutti gli ingressi, poi tutte le uscite) | nessun guadagno oltre alla raccolta unica |
| Più righe della matrice per gruppo di thread | Q4_K più lento; Q6_K −17% solo oltre 16 righe, circa 1% di un messaggio |
| Tarare la fiducia di DFlash-2 | già ben calibrata, stima sotto l'1% |

**Misurando il nucleo:** se la GPU resta ferma fra una prova e l'altra, lo stesso esperto costa 55 µs invece di 31. I controlli dei bit vanno fuori dal ciclo delle misure.

## GPU senza fermate, 27 dicembre 2026

Prima la GPU si fermava a ognuno dei 40 strati per dire quali esperti le servivano e aspettare la consegna successiva. Ora riceve tutti gli strati insieme: scrive la domanda in una memoria che condivide con la CPU e aspetta lì la risposta. Una domanda con risposta costa circa 15 microsecondi. L'idea è di [dotori](https://github.com/sciencemj/dotori) (MIT, [licenza](licenze/dotori.txt)), nuclei, cache e controlli sono nostri. Codice in `ssd_kv/flow.py`.

| 8 GiB, prove alternate | Prima | Ora |
|---|---:|---:|
| Tre domande brevi, 70 token l'una | 8,4 tok/s | **12,7** |
| Chat con file veri, fino a 4.900 token nuovi, 200 token l'una (una prova per versione) | 8,8 tok/s | **12,7** |
| Chat su un file da 1.300 token, 160 token l'una (`scrivi.py`) | 10,3 e 10,4 tok/s | **14,2 e 14,2** |
| Riscrivere un file già nel testo (`copia.py`) | 20,3–23,4 tok/s | 20,4–21,6, invariato |
| Picco di memoria | 7,6 GiB | 7,5 GiB |

**La riscrittura non cambia** perché verifica molti token insieme, e oltre 3 si passa ancora dal metodo a due gruppi. [Provato anche lì, non rende](#oltre-tre-token-insieme-provato-e-scartato).

**Con 131.072 token il guadagno in scrittura non si vede** (una prova): 5,8 e 6,2 tok/s, contro 5,9 e 4,6 del 26 dicembre. Token identici, 178/178 e 166/166 logits, picco 7,87 GiB, lettura 481 s, prima parola dopo 12,3 e 10,0 s. L'attenzione, uno strato su quattro, si ferma ancora a leggere la KV dal file.

Token e logits identici ai riferimenti salvati. A 12 GiB 13,8 tok/s, ma con 2 GiB di swap in più sul Mac da 24: resta consigliato 8.

Dal server vero, due turni da 150 token: 15,0–16,9 → 12,1–13,5 s, stesse risposte. Token identici anche in una chat ripresa dal disco dopo un riavvio e con `--global-experts`, che continua a fermarsi a ogni strato.

**Cosa ha reso, in ordine:**

1. *GPU senza fermate*: 9,0 → 13,4 tok/s nel prototipo, a memoria già agganciata.
2. *Memoria agganciata alla GPU* mentre si scrive una risposta (`ExpertCache.hold`): +14% da sola, +7% insieme al punto 1. Agganciarla e lasciarla costa 1 ms, quindi Orion la lascia a fine risposta e quando macOS segnala poca memoria.
3. *Esperti dello strato dopo letti in anticipo*: la GPU applica il router successivo a ciò che si sa già e segnala le scelte che staccano la nona di almeno 0,1. Copre il 50% degli esperti mancanti, il 71% di queste letture serve. Circa +5%.
4. *Operazioni di ogni strato fuse* con `mx.compile`: inutili da sole, +3% ora che la GPU non aspetta.
5. *Due strati consegnati in anticipo*, e risposte anche mentre la CPU prepara gli strati: circa +2%.

**Come resta corretto:**

- Ogni parola scambiata porta il numero del passaggio: una risposta vecchia non può sembrare nuova.
- Un posto si riempie di nuovo solo con esperti usati per l'ultima volta in un passaggio precedente.
- Se la risposta tarda più di circa 0,8 secondi la GPU rinuncia, e il passaggio si rifà fermandosi a ogni strato. Dopo tre volte si resta al metodo di prima. Provato interrompendo apposta 133 passaggi: testo identico.
- Fermate come prima per il primo token di una pagina KV (il file riceverebbe la pagina due volte), per più di 4 token insieme e per il primo passaggio di una chat ripresa dal disco.
- Gli esperti stanno in blocchi di almeno 4 (`Banks`), restituiti uno alla volta quando lo spazio cala. Con un'altra app che prende 4 GiB la velocità resta 13,6 tok/s.

**Trappole, per chi ci mette mano:**

- Fra `Flow.ask` e la risposta la CPU non deve aspettare la GPU (`mx.eval`, prima lettura di un peso): si bloccherebbero a vicenda fino alla rinuncia. Chiamare prima `serve()`.
- MLX si ferma oltre dieci lavori in sospeso, e spezza un lavoro quando gli ingressi superano circa 40 MB. Per questo c'è una consegna per strato e ai nuclei si passano solo i primi byte di ogni blocco.

**Provati e scartati:** 8 lettori invece di 4, priorità più alta ai lettori, lavori più grandi per la GPU (`MLX_MAX_MB_PER_BUFFER`), GPU tenuta sveglia da un altro lavoro, soglia 0,3 per le ipotesi, bozza che sceglie fra 65.536 parole invece di 248.320 (al massimo 3%, e copre solo l'82–84% dei nostri testi).

### Prima prova oltre tre token, 27 dicembre

Stessi testi, stessi punti, quattro giri alternati per riga, bit identici, 8 GiB (`results/bozza-27dec/righe.py`). Tempo di un passaggio con due gruppi sfalsati e senza fermate:

| Token insieme | Modifica di un file | Spiegazione con codice |
|---|---:|---:|
| 3 | 229 → 200 ms (−13%) | 185 → 164 ms (−11%) |
| 4 | 242 → 250 ms (+3%) | 215 → 192 ms (−11%) |
| 5 | 284 → 291 ms (+2%) | 239 → 226 ms (−6%) |
| 6 | 321 → 352 ms (+9%) | 259 → 263 ms (+2%) |
| 8 | 399 → 420 ms (+5%) | 310 → 329 ms (+6%) |

Il 27 dicembre si è mantenuto il limite di tre token. Lo spazio non è l'ostacolo: 8 token chiedono in genere 34–37 esperti diversi per strato, su 56 posti. La spiegazione probabile è che con più token crescono gli esperti da leggere, e i due gruppi danno alla GPU altro lavoro nell'attesa. In più, qui un esperto usato da più token si decodifica una volta per token. Non misurato quanto pesi ciascuna causa.

### Verifica di quattro token, 28 dicembre 2026

Quando si verificano quattro token (quello iniziale e tre proposte) ora passano insieme negli strati. Prima due gruppi da due ripetevano parte del lavoro di attenzione e delle attese. La differenza si osserva anche senza letture di esperti dal disco. I gruppi più grandi continuano a usare il percorso sfalsato.

La GPU può chiedere fino a 32 esperti per strato. Le tre sezioni della memoria condivisa contengono ciascuna 32 parole. `ExpertCache.expect` lascia liberi i posti necessari alle scelte effettive, mantenendo la riserva precedente per i gruppi da uno a tre. Se uno strato ha meno di 32 posti, la verifica da quattro rimane unita ma attende il router a ogni strato. Il primo token della pagina KV e il ripristino da disco mantengono le protezioni precedenti.

**Stesso punto, 49.160 token, 8 GiB.** Alternando i percorsi sulla stessa sequenza, mediana di 24 passaggi per caso, tre righe richiedono 86,2 ms, quattro sfalsate 157,45 ms e quattro unite 91,5 ms. Logits identici per le righe comuni. Le letture mediane degli esperti sono zero in tutti e tre i casi. Questa misura isola il passaggio a pesi caldi. In una chat che avanza gli esperti cambiano e il guadagno dipende dalle letture necessarie.

**Proposte errate.** A 49 mila token, accettando a turno da una a quattro righe, tutti i logits confrontati coincidono bit per bit. In 43 passaggi da quattro righe per versione la media scende da 236 a 200 ms. Le letture degli esperti passano da 359 a 417 MiB per passaggio. È il costo della maggiore sovrapposizione fra calcolo e letture anticipate.

**Hermes Agent.** Tre turni di prosa con 19 strumenti disponibili e 51.423–51.991 token in ingresso. Nella prova dal vivo una suite concorrente ha interferito con la prima lettura. Ripetendo le stesse richieste separatamente a 8 GiB, con la stessa gestione della memoria, la scrittura passa da 12,96 a 13,14 token/s. I 707 token coincidono in tutte e tre le esecuzioni. Le verifiche da quattro sono rare (7 prima, 6 dopo), con mediana 173 e 164 ms rispettivamente. Il +1,4% complessivo è entro la variabilità della misura.

### Attesa delle letture e proiezioni di DFlash-2, 1 gennaio 2027

`ExpertCache.active_rows` avvia le letture degli esperti mancanti appena sono noti. Può farlo anche se alcune previsioni dello strato precedente devono ancora arrivare, perché hanno già un posto riservato. Prima di restituire gli esperti pronti attende tutte le matrici richieste. `Flow.serve` controlla se la GPU ha già previsto gli esperti dello strato successivo prima di aspettare la prima lettura. Nessuna modifica alle scelte del router o al budget di memoria.

`Draft.flush` di Qwen4 avvia in asincrono le proiezioni delle chiavi e dei valori di DFlash. La CPU intanto prepara gli input del blocco. L'attenzione dipende dalle proiezioni e le usa solo quando sono pronte. Glimmer conserva l'attesa sincrona. Qwen4 verifica ogni proposta come prima.

**Confronti alternati a 8 GiB.** Ogni serie scarta un giro di riscaldamento. L'attesa somma il tempo della CPU in `_land` e nell'iteratore delle letture mancanti per passaggio, compresa la consegna dei risultati. È una stima del tempo in cui la GPU aspetta. Il costo della bozza è per chiamata a `Draft.chain`, anche se propone più token.

| Testi per versione | Attesa per passaggio | DFlash per chiamata | Scrittura |
|---|---:|---:|---:|
| 5 giri, 4 risposte da 110 token, formato di chat ufficiale | 27,69 → 26,65 ms | 12,10 → 11,68 ms | 15,65 → 15,79 tok/s |
| 2 giri, 4 risposte da 200 token, stessi input e conteggio di `vuoti.py` | 34,76 → 31,98 ms | 12,56 → 12,23 ms | 13,50 → 13,97 tok/s |

I 24 ms dello studio precedente non si sono ripetuti nemmeno sulla versione di partenza. Nella prima serie la stima delle letture di esperti (mancanti più anticipate) è quasi invariata, 128.045 → 127.858. La memoria del processo a fine giro è circa 7,4 GiB. Tre confronti su cinque sono più veloci nella prima serie, uno su due nella seconda. I 3.800 token confrontati coincidono, come i 160 del controllo senza bozza. Una variante in cui la GPU calcolava in due fasi gli esperti residenti e quelli in arrivo ha guadagnato il 2,93% nella prima serie, sotto il 3% richiesto per introdurre una seconda attesa Metal.

**Hermes Agent in locale.** Tre turni consecutivi di testo nuovo da cinque documenti tecnici completi, 59.310–59.956 token di ingresso, 19 strumenti disponibili e nessuno invocato. Profilo di prova isolato, `orion-qwen4-nothink`, temperatura 0, stesso formato KV. Il motore aggiornato risponde a Hermes. La versione precedente riceve poi le stesse richieste, con cache dei prefissi separata e gli stessi conteggi di token riusati. Sono esclusi dalla velocità di scrittura il caricamento e la lettura del prompt.

| Tre risposte, 780 token identici su 780 | Prima | Ora |
|---|---:|---:|
| Tempo di scrittura | 69,79 s | 68,66 s |
| Token/s | 11,18 | 11,36 |
| Passaggi di Qwen4 | 561 | 551 |
| Attesa stimata per passaggio | 30,91 ms | 30,40 ms |
| Costo per chiamata alla bozza | 14,83 ms | 13,95 ms |
| Proposte dirette accettate | 218/314 (69,4%) | 228/333 (68,5%) |
| Accettate comprese le copie | 219/318 | 229/338 |

La bozza è stata chiamata 401 volte contro 378. Il numero di proposte varia perché il motore ne regola la lunghezza in base ai tempi. L'accettazione percentuale è scesa anche se Qwen4 ha accettato dieci token diretti in più. Il terzo turno ha richiesto 0,70 s in più di scrittura. Il guadagno complessivo dell'1,6% è entro la variabilità di una singola sessione.

### Ricalibrazione del selettore DFlash, 1 gennaio 2027

**Prova scartata.** Sul Qwen4 locale di dealignai, 8 GiB e temperatura zero, si è dimezzato il contributo del token precedente rispetto al punteggio di vocabolario. La seconda versione stimava anche la probabilità di accettazione in base alla posizione, alla somma dei pesi degli altri candidati e al peso del concorrente più forte. Verifica e scelta finale di Qwen4 invariate. Nessun addestramento o cambio di pesi. Il risultato non è stato verificato sul GGUF originale di lmstudio-community.

**A parità di proposte.** Scelta su sei testi di sviluppo, controllo su altri sei con riferimento generato senza bozza. A ogni posizione si contano i token corretti consecutivi fra le prime tre proposte, fermandosi al primo errore. Sulle 1.122 posizioni di controllo si passa da 1.624 a 1.664 token corretti su 3.366. Le posizioni si sovrappongono. La generazione reale avanza invece di un numero variabile di token.

| Generazione di testo nuovo | Dirette accettate prima → prova | Quota prima → prova | Scrittura prima → prova |
|---|---:|---:|---:|
| Chat brevi, inclusi i giri lenti | 1.829/2.443 → 1.754/2.241 | 74,87% → 78,27% | 14,98 → 14,49 tok/s |
| Hermes, tre turni | 224/312 → 245/314 | 71,79% → 78,03% | 13,38 → 12,84 tok/s |
| Finestra piena, altri sei testi | 919/1.151 → 947/1.208 | 79,84% → 78,39% | 15,42 → 15,57 tok/s |

**Hermes.** Profilo isolato, 19 strumenti disponibili, nessuna chiamata a strumenti. I tre turni da 61.128 a 61.819 token di ingresso sono stati rigiocati sul motore precedente dopo la prova dal vivo. I 792 token coincidono. I passaggi scendono da 564 a 543, ma l’attesa misurata per passaggio sale da 23,63 a 30,63 ms e la scrittura da 59,20 a 61,67 secondi. Una sola sessione, senza alternanza.

**Controllo indipendente.** Con almeno 2.048 posizioni nella KV di DFlash, due domande per ciascun prefisso di 2.967, 10.940 e 50.474 token. Due coppie alternate per domanda, ripristinando lo stesso stato. I 2.040 token per versione coincidono. La quota di proposte accettate peggiora malgrado 28 token utili in più. La versione per finestre piene non ha quindi soddisfatto i criteri del [registro delle prove](prove.md). Il selettore in uso resta invariato.

### Costo di DFlash nelle chat lunghe, 2 gennaio 2027

**Integrato.** In un blocco di DFlash gli strati con lo stesso numero di posizioni di contesto vedono la stessa maschera di attenzione. Ora la condividono. Quando la lunghezza cambia, la maschera viene ricalcolata. La regola vale anche per Glimmer. Per la sola bozza di Qwen4, MLX compila la convoluzione a due coefficienti sulle sequenze di almeno due righe. La somma distribuisce i coefficienti del gruppo direttamente sui canali. Il percorso a una riga e le altre dimensioni del filtro restano invariati. Nessun peso, prefisso o dato in più da conservare su SSD. Restano gli stessi limiti per KV e cache degli esperti.

**Quanto costa una chiamata.** Con la finestra piena e tre proposte, confrontando 13 serie alternate da 10 chiamate e scartando la prima serie per i tempi, la mediana delle medie di serie passa da 11,812 a 11,405 ms. Stessi token proposti e stessi punteggi per tutte le 130 chiamate. Unire le proiezioni di attenzione e della rete feed-forward ha cambiato i punteggi e non è stato adottato.

**Hermes.** Qwen4 di dealignai, budget di 8 GiB, KV predefinita, temperatura zero, profilo isolato con 19 strumenti disponibili e nessuna chiamata a strumenti. Ogni sessione ha tre turni di scrittura originale su cinque documenti integrali. Il confronto riguarda la scrittura dopo la lettura. Ogni richiesta viene ripetuta ripristinando lo stesso stato e alternando l'ordine delle versioni. Il denominatore conta le proposte dirette sottoposte a verifica. Le continuazioni copiate sono escluse. Le decisioni sul numero di token da verificare dipendono dai tempi recenti, perciò il numero di proposte può variare anche a selettore invariato.

Prima sessione, 62.868–63.554 token di ingresso. Con il selettore del 1 gennaio e i calcoli ottimizzati la bozza scende da 12,88 a 12,23 ms per chiamata. Le chiamate salgono da 837 a 863. La quota passa da 544/744 (73,12%) a 521/711 (73,28%) e la scrittura da 13,41 a 13,36 token/s. Due esecuzioni per versione e turno, 1.570 ID identici per versione.

Seconda sessione, 62.869–63.487 token di ingresso. Una variante aumenta la prudenza sulle posizioni successive e sospende la bozza per sei occasioni dopo sei perdite consecutive se anche il guadagno medio è negativo. Due esecuzioni per versione e turno, 1.416 ID identici per versione.

| Versione | Dirette accettate | Quota | Chiamate | ms/chiamata | Passaggi Qwen4 | Scrittura | Token/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prima | 400/587 | 68,14% | 708 | 12,17 | 1.003 | 105,064 s | 13,48 |
| Calcoli ottimizzati, selettore prudente e pausa | 350/466 | 75,11% | 734 | 11,65 | 1.056 | 105,586 s | 13,41 |
| Calcoli ottimizzati, selettore originale | 417/613 | 68,03% | 755 | 11,88 | 985 | 105,137 s | 13,47 |

**Decisione.** La variante con pausa perde 50 proposte utili. I calcoli ottimizzati riducono il costo per chiamata in tutti e tre i turni. La differenza sul tempo totale è inferiore allo 0,1%, entro il rumore. Il 78,03% del 1 gennaio era riferito a un'altra sessione. Non è una percentuale garantita su nuovi testi.

**Controllo finale sulla versione installata.** Terza sessione Hermes, da 62.869 a 63.463 token in ingresso. Prima di ogni risposta si è generato il riferimento un token alla volta, disattivando DFlash e le copie. Ripristinato il punto di partenza, il motore con la bozza ha generato gli stessi 247, 233 e 227 token, compresa la fine di ogni risposta. In tutto 707/707 ID, con 180/251 proposte dirette accettate (71,71%). Contando anche le copie sono 222/310. La scrittura con bozza ha richiesto 53,94 secondi (13,11 token/s). Il riferimento ha scaldato la cache degli esperti, quindi questa prova verifica la fedeltà e non misura il guadagno di velocità. Le prove riguardano il modello locale di dealignai. Glimmer ha il controllo unitario della maschera non causale, senza una nuova sessione sul modello reale.

### Mescolatore a 8 bit e operazioni fuse, 2 gennaio 2027

In un passaggio la GPU pesa più del disco: su 107 ms circa 65 di calcoli, 28 di attesa del disco, 9 di bozza. Le matrici che uniscono i quattro flussi (`hc_*`) nel file sono a 16 bit, occupavano 645 MiB e venivano lette circa una volta e mezza a passaggio, contando la previsione degli esperti.

- **8 bit.** In memoria sono gruppi di 64 numeri con una scala FP16 (`fuse.pack8`). Anche la lettura del prompt usa gli stessi numeri. Errore per prodotto circa 0,5%.
- **Meno passaggi.** In `ssd_kv/fuse.py` mescolatore, scelta degli otto esperti ed esperto comune hanno nuclei propri. L'esperto comune si usa dai byte del file, senza espanderlo a 16 bit.
- **Memoria.** Le matrici fisse scendono da 2.232 a 1.752 MiB. Lo spazio va agli esperti, da circa 4.356 a 4.816 MiB.

| M4 24 GiB, 8 GiB, quattro risposte da 110 parole, due coppie alternate | Prima | Ora |
|---|---:|---:|
| Scrittura | 15,85 e 15,90 tok/s | 17,61 e 17,34 tok/s |
| Tempo per passaggio di Qwen4 | 97,4 e 98,3 ms | 82,7 e 84,2 ms |
| Esperti mancati per passaggio | 57 | 49 |
| Picco | 7,4 GiB | 7,4 GiB |

**Le risposte non sono più quelle di prima.** A temperatura 0 i quattro testi divergono dopo 15–27 parole e la parola preferita cambia nel 3% dei casi. La precisione non peggiora: su 32 testi scritti da persone la NLL passa da 0,8039 a 0,8020, intervallo al 95% della differenza da −0,0039 a −0,0003. È troppo poco per parlare di miglioramento. Nessuna prova sui compiti da agente.

**Cosa resta identico.** Ogni riga dà gli stessi bit da sola o insieme ad altre, quindi la bozza non cambia il testo: 180 parole uguali con e senza, su un prompt breve e uno più lungo. I prompt di sistema salvati su disco si rileggono una volta. Velocità nelle chat lunghe non misurata.

**La bozza rende ancora.** Sei testi da 130 parole, ordine senza, con, con, senza, stesse parole in tutte le prove: 15,18 e 15,43 tok/s senza, 16,70 e 16,67 con. La bozza occupa circa 510 MiB che senza andrebbero agli esperti.

| Testo | Senza | Con | Differenza |
|---|---:|---:|---:|
| Spiegazione in inglese | 13,49 | 16,57 | +23% |
| Codice | 15,16 | 17,45 | +15% |
| Spiegazione in italiano | 17,03 | 18,55 | +9% |
| Riassunto di un testo lungo | 14,76 | 15,72 | +7% |
| Riscrittura di codice | 14,42 | 14,79 | +3% |
| Racconto in italiano | 17,82 | 17,60 | −1% |

Spegnerla solo dove perde darebbe lo 0,2%. Evitare ogni chiamata che non porta proposte darebbe al massimo il 3%.

### La bozza riaddestrata da Inco AI, provata e scartata

[incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (Apache 2.0, revisione `c57d1bb`) è la nostra bozza riaddestrata su testi lunghi. Stesso formato, pesi diversi al massimo del 4%.

| Stesse posizioni, 17 testi, 4.597 posizioni | Nostra | Inco AI |
|---|---:|---:|
| Prima proposta giusta | 83,7% | 84,7% |
| Proposte giuste di fila, fino a 2.048 token | 3,24 | 3,22 |
| Proposte giuste di fila, oltre 2.048 token | 4,24 | 4,45 |

Il vantaggio viene soprattutto da poche richieste di un agente oltre i 44.000 token, dove spesso Orion copia dal testo senza chiedere alla bozza. Nei tempi veri [non si vede](server.md#hermes-agent). Resta la nostra.

**Addestrarne una nostra non conviene.** Stima sulle stesse tracce, con tempi dei passaggi approssimati: eliminando il 20% degli errori +2,8% sui testi nuovi e +0,7% con Hermes, con una bozza perfetta +14% e +3% (`tetto.py`).

## Messaggi nelle chat lunghissime, 31 dicembre 2026

M4 da 24 GiB, budget di 8 GiB, messaggi sempre nuovi, script in `results/medi-31dec/`. Logits e token identici a prima, a parità di via di lettura.

| Attesa della prima parola | Prima | Ora |
|---|---:|---:|
| 380 token in una chat da 524.288 | 11,8 s | 6,0 s |
| 380 token in una chat da 131.072 | 6,0 s | 4,6 s |
| 130 token in una chat da 524.288 | 6,1 s | 4,2 s |
| 760 token in una chat da 524.288 | 15 s | 8 s |
| Picco del processo, 380 token a 524.288 | 7,1 GiB | 6,1 GiB |
| Picco del processo, 760 token a 524.288 | 8,45 GiB | 7,07 GiB |

A 131.072 token la misura «ora» è quella con la sola lettura a blocchi.

- **La causa.** Un messaggio da 192 token in su passa strato per strato, e ognuno dei dieci strati di attenzione rileggeva tutta la storia una pagina alla volta: 6,7 secondi su 11,8, a circa un decimo della velocità dell'SSD.
- **Lettura a blocchi** (`PageStore.read_into`, `qsa_mirror.whole_pages`). Le pagine vanno dal disco alla memoria della GPU senza passaggi intermedi, e un solo nucleo Metal le decomprime mentre arriva il blocco dopo. Intestazione e checksum di ogni pagina si controllano come prima.
- **Solo le pagine richieste** (`SparseLayer._message`). Prima si sceglie che cosa guardare, poi si leggono quelle pagine: in media il 35%. Vale fino a 2.048 token.
- **Pagine mancanti in parallelo.** Anche mentre scrive, le pagine che non sono nella copia in RAM arrivano quattro letture alla volta. A 524.288 token 8,2 → 8,9 e 11,2 → 11,5 tok/s su due domande.
- **Copie larghe** (`COPY_AGAIN`). Da 393.216 token Orion ricopia un testo a 80 token per volta: riscrivere un file a 524.288 passa da 14,1 a 17,6 tok/s, con pause fino a 4,2 s. Fra 51.200 e 393.216 restano spente: a 131.072 davano solo il 10%.
- **Soglia** (`short`). Nelle chat lunghissime conviene leggere come testo già da 128 token. Le due vie arrotondano in modo diverso, quindi fra 128 e 191 token il testo può cambiare in qualche parola.

## Copie lunghe e pezzi di Strata, 27 dicembre 2026

Chiesto dall'utente: provare i miglioramenti trovati in mattinata, poi leggere il codice di [Strata](https://github.com/Niko1221/Strata) (MIT) e [Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0) e prendere ciò che serve. Script e risultati in `results/copia-27dec/`.

**Che cosa cambia quando Qwen4 riscrive un testo che ha già davanti**

- **Copie larghe.** Dopo 128 token copiati giusti di fila, `ExactLookup._wide` ne propone fino a 96 in un passaggio invece di 32. `Qwen4.copy` li calcola uno strato alla volta attraversando le pagine della KV, come per i messaggi brevi. Se uno è sbagliato, `Qwen4.keep` torna al punto di prima e rilegge solo quelli giusti. Ogni errore raddoppia l'attesa prima della copia larga successiva.
- **File ripuliti.** Gli agenti ricevono i file con i numeri di riga o dentro un JSON, e li riscrivono senza. `server.plain_files` prepara il testo pulito come seconda fonte da cui copiare. Il modello non lo legge mai. Si usa solo con almeno 8 token uguali, e se coincide più a lungo della chat.
- **Dove copiare** (`Repeats`, regole di Strata, [licenza](licenze/strata.txt)). Fra gli ultimi 32 posti simili vince quello che coincide più a lungo. Dopo una riga cambiata la copia riprende da dove era. Se le corrispondenze brevi non concordano, si propone solo la parte comune. Con la bozza DFlash-2 servono 6 token uguali invece di 3. Costa circa 4 byte per token.

| Riscrittura di 700 token, 8 GiB, due prove alternate | Prima | Ora |
|---|---:|---:|
| File cambiando un nome | 23,6 tok/s | 31,9 |
| File identico | 23,0 | 30,4 |
| File letto da un agente, con i numeri di riga | 18,2 | 33,5 |
| File con aggiunte sparse | 16,5 | 16,9 |

Token identici in tutte, picco del processo al massimo 7,86 GiB (`riscrivi3.py`, `verifica.txt`). Copia tutta giusta e sei errori messi apposta: stesse scelte, stessi logits per i tre token dopo, stesso stato (`indietro.py`). Le sole regole di Strata, provate con blocchi da 192: file identico 28,6 → 35,8, file dell'agente 36,9 → 42,8. **Difetto:** il testo copiato arriva a blocchi, con pause fino a 3,6 s contro 1,3.

**Perché 96 e non 192.** I blocchi da 192 sforano il budget già a 16.000 token. Il picco contato da MLX non lo mostrava, va guardato quello del processo (`medio.txt`, 600 token):

| Contesto | Normali | Blocchi da 96 | Blocchi da 192 |
|---:|---:|---:|---:|
| 16.384 | 24,4 tok/s, 7,60 GiB | 30,8, 7,81 GiB | 33,2, 8,14 GiB |
| 32.768 | 23,9, 7,62 | 30,1, 7,86 | 34,5, 8,17 |
| 49.152 | 22,0, 7,59 | 28,3, 7,90 | 31,1, 8,32 |
| 131.072 | 8,0, 7,73, pausa 3 s | non misurato | 9,3–11,2, 8,37, pausa 19 s |

Oltre 51.200 token (`COPY_MAX`) le copie larghe si spengono: a 131.072 il picco resta 7,65 GiB in scrittura e 7,93 in lettura.

Sulle tracce registrate le regole di Strata tolgono il 4–5% del tempo di scrittura (stima), quasi tutto in pochi passi in cui l'agente riscrive codice. Sul testo nuovo non cambia nulla.

**Provati e scartati**

| Idea | Da | Esito |
|---|---|---|
| Le tre matrici di un esperto vicine su disco, 18 GiB in più | Strata, +17% sul loro M4 | fra −2 e +3% di tempo di lettura sul nostro SSD (`vicini.py`) |
| Letture necessarie davanti a quelle anticipate | Strata | +2%, vicino al rumore, 60 righe in più |
| Le stesse, annullando le ipotesi sbagliate | Strata | nessuna differenza |
| Anticipare tutti i primi 8 esperti dello strato dopo | Strata | copre il 65% dei mancanti invece del 49%, legge il 20% in più, stessa velocità |
| Sequenze di numeri | Strata | nessun effetto sui nostri testi |
| Esperti da tenere scelti con i punteggi del router | Magnitude | 90,8 MiB letti per token contro 89,7 di oggi (`cache_mag.py`) |
| Altre 25 regole per la cache | nostre e varianti | la migliore 88,4, −1,5% |
| Una parola della bozza in più per passaggio, simile alle «righe in avanti» | Magnitude | −2,5 e −2,8%; con due parole −7%. Solo l'8% di quelle aggiunte è giusto (`piu.txt`) |

Una cache che conoscesse il futuro leggerebbe 49,6 MiB per token. Il «91 contro 102» citato altrove confronta invece esperti **fissi**: non dice che la nostra regola è vicina all'ideale.

**Trappola di misura:** la prima prova della parola in più dava +3% ma la modifica veniva annullata due righe dopo. Le letture identiche fra le versioni lo mostravano. Contare sempre passaggi e proposte, non solo la velocità: in queste prove 1–3% può essere rumore.

## Più esperti in RAM nelle chat lunghe, 27 dicembre 2026

Oltre i 44.000 token la scrittura rallentava. L'attenzione c'entra poco: con gli stessi esperti già in RAM, un passaggio da 1, 2 e 3 token costa 54, 67 e 82 ms a 49.160 token e 53, 63 e 76 ms a 3.016 (`dove.py`). La conversazione non si rilegge dal disco: la copia compressa in RAM basta fino a circa 83.000 token. Mancava spazio agli esperti, che si rileggevano più spesso. Script e risultati in `results/chat-44k/`.

**Chi lo occupava, e cosa è cambiato**

- **Memoria già liberata.** macOS trattiene i blocchi grandi che il programma libera: 613 MiB dopo aver ripreso una chat da 49.152 token, 129 in una chat breve (`vmmap`, «Malloc Large (empty)»). Contano nel processo e quindi negli 8 GiB. `malloc_zone_pressure_relief` non li restituisce, la variabile `MallocLargeCache=0` sì, ma si legge solo all'avvio: `budget.give_back_freed_memory` riavvia il programma una volta, stesso numero di processo. Vale per server e chat di tutti i modelli. Chi scrive uno script di misura la imposti a mano.
- **Punti di ripresa.** Ognuno teneva circa 100 MiB a 49.000 token (stati ricorrenti 61, indice 30, pagina viva 8), e una chat ne conserva fino a 7. Ora restano in RAM l'ultimo e quello da cui riparte di solito la richiesta dopo. Gli altri vanno in un file temporaneo senza nome (`SharedPrefix.rest`), con un controllo di integrità, e tornano da soli se servono. L'indice cresce soltanto, quindi i punti vecchi condividono quello nuovo (`share`). Se il disco è pieno restano in RAM. Costo: circa 70 MiB scritti a turno.
- **Copia compressa della KV.** Raddoppiava a ogni crescita, ora cresce di un ottavo: 77 MiB in meno a 49.000 token.

| Chat da agente a 49.000 token, 7 punti, 120 token scritti, prove alternate | Prima | Ora |
|---|---:|---:|
| Esperti in RAM | 2.672 e 2.665 MiB | 3.898 e 3.890 |
| Esperti mancati | 4.306 e 4.315 | 3.047 e 3.099 |
| Scrittura | 12,51 e 12,57 tok/s | 13,29 e 12,75 |
| Picco del processo | 7,62 e 7,60 GiB | 7,58 e 7,57 |

Token identici, anche tornando a un punto messo sul disco (0,9–1,0 s come prima). Leggere 12.000 token da zero resta a 39,5–39,9 s. Nelle chat brevi 195–260 MiB in più agli esperti, velocità invariata entro il rumore. Con Glimmer nessun guadagno misurabile: 1,71 e 1,81 tok/s prima, 1,59 e 1,89 con `MallocLargeCache=0`, stessi token.

**Il guadagno in velocità è piccolo**, circa 4%, perché il disco è solo una parte del tempo. Conta di più quando un passaggio chiede molti esperti: con 976 posti in tutto (24 per strato) un passaggio da 4 token costava 281 ms contro 82 da 3.

**Con Hermes**, 11 richieste vere rigiocate contro il codice della mattina, due prove alternate per versione, risposte identiche (`results/mezzo-27dec/hermes.txt`): oltre 44.000 token la scrittura passa da 18,1 a 20,2–20,9 tok/s e tre richieste da 91–93 a 85 s. Nelle chat brevi nessuna differenza: 82–83 s. Una suite di test di 47 s ha girato durante una delle prove nuove.

## Contesti fino a 524.288 token, 28 dicembre 2026

Mezzo milione di token entra in 8 GiB. Fino al 27 dicembre leggerlo ne avrebbe chiesti almeno 12. M4 da 24 GiB, budget di 8 GiB, DFlash-2 attivo, testo sintetico di verbali in italiano. Script e dati in `results/mezzo-27dec/`.

| Token | Lettura da zero | Picco leggendo | Prima parola di due domande | Scrittura | Picco scrivendo | KV su SSD |
|---:|---:|---:|---:|---:|---:|---:|
| 131.072 | 7 min 26 s | 7,16 GiB | 7,1 e 3,5 s | 12,7 e 14,1 tok/s | 7,66 GiB | 0,6 GiB |
| 262.144 | 16 min 23 s | 7,29 GiB | 9,0 e 5,1 s | 9,7 e 8,7 | 7,77 GiB | 1,25 GiB |
| 524.288 | 37 min 51 s | 7,96 GiB | 10,2 e 7,3 s | 7,6 e 8,1 | 7,91 GiB | 2,5 GiB |

Una lettura per lunghezza. La scrittura a 131.072 e 524.288 è l'ultima di più prove, quella con il codice definitivo. La conversazione resta salvata: le domande dopo la prima lettura non la rileggono.

**Contro il codice di prima**, stessa conversazione ripresa dal disco:

| Scrittura | Prima | Ora |
|---|---:|---:|
| 131.072 token, prove alternate | 4,9–5,8 tok/s | 11,5–12,9 |
| 262.144, una prova per versione | 5,2–5,3 | 8,7–9,7 |
| 524.288, una prova per versione | 4,4–4,7 | 7,4–7,9 |
| KV letta dal disco per token, 131.072 e 524.288 | 22–25 e 30–33 MiB | 0,8–1,3 e 5,8–6,6 MiB |

«Prima» a 262.144 e 524.288 è la versione con la sola lettura a pezzi.

**Risposte.** A 131.072 token stessi token e stessi logits delle risposte salvate il 21 dicembre, 178/178 e 166/166. A 262.144 e 524.288 non esiste un riferimento: le versioni provate danno lo stesso testo fra loro. A 262.144 i dati chiesti sono tutti corretti. **A 524.288 c'è un errore su 18 dati:** la chiave del deposito OR42 è azzurra, la seconda risposta la dice verde come la OR24. La prima risposta, sullo stesso testo, l'aveva detta giusta. Il testo è ripetitivo: non garantisce lo stesso esito su documenti veri.

**L'errore viene dalla KV compressa** (30 dicembre). Stesso testo e stesse domande con la conversazione in FP16 (`bits=16`): 18 dati giusti su 18. È una sola prova, su un solo testo. Dal 1 gennaio 2027 la compressione è più precisa e la stessa prova dà 18 su 18 ([misure](#kv-compressa-più-precisa-1-gennaio-2027)).

| 524.288 token, 8 GiB | KV mista, predefinita | KV esatta |
|---|---|---|
| Dati giusti | 17 su 18 | 18 su 18 |
| Prima lettura | 37 min 51 s | 37 min 20 s |
| Prima parola di una domanda | 7,3–10,2 s | 31 s |
| Scrittura | 7,6–8,1 tok/s | 2,8 tok/s |
| KV letta dal disco per token | 5,8–6,6 MiB | 189–192 MiB |
| Picco del processo | 7,96 GiB | 7,98 GiB |

La copia della KV in RAM oggi lavora solo con il formato misto, quindi quella esatta rilegge tutto dal disco. Il formato misto resta il predefinito. Manca un confronto con più dati e con 8 bit.

**Cosa è cambiato**

- **Lettura a pezzi** (`pieces.py`, `Qwen4._in_pieces`). Un prompt passa strato per strato, e le sue attivazioni aspettano in memoria: circa 24 KiB per token. Oltre 32.768 token ora si legge a pezzi di quella misura. Ai pezzi dopo servono K e V esatte, non quelle arrotondate del file: vanno in un file temporaneo senza nome, 20 KiB per token, circa 10 GiB a mezzo milione, con un controllo di integrità. Senza spazio la lettura non parte e lo dice. Stessi bit di una lettura unica.
- **Scelta dei gruppi senza ordinare** (`qsa._top_groups`). Per ogni token QSA sceglie 512 gruppi fra tutti quelli della conversazione, e prima li ordinava tutti. Ora un nucleo Metal conta i punteggi per fasce, idea di [RadiK](https://arxiv.org/abs/2501.14336) riscritta qui. Stessi indici in 40 prove su 40. Per 64 token: 23,1 → 1,65 ms a 524.288, 5,2 → 1,35 a 131.072.
- **Copia della KV in RAM a pagine richieste** (`qsa_mirror.py`). La copia compressa tiene 384 MiB. Oltre circa 83.000 token non bastava e si spegneva del tutto: ogni token rileggeva la KV dall'SSD in circa 1.500 letture. Ora contiene le pagine chieste più di recente. Da un token all'altro sono quasi le stesse.
- **Indice contato nel budget** (`ExpertCache.index`). A ogni passaggio l'indice veniva ricopiato, 320 MiB in più a mezzo milione: il picco era 8,24 GiB. Ora non si ricopia più, vedi sotto.

**Indice senza copia** (`qsa.Grown`). Oltre 65.536 token le parti vecchie dell'indice restano ferme e cresce solo l'ultima, al massimo 2.048 gruppi. I 320 MiB della copia vanno agli esperti. Il punteggio di ogni parte usa almeno 2.048 colonne, altrimenti MLX potrebbe scegliere un altro nucleo e arrotondare diversamente.

| Budget 8 GiB, stesse risposte | Prima | Ora |
|---|---:|---:|
| Esperti in RAM a 524.288 token | 3.100–3.107 MiB | 3.590–3.625 MiB |
| Esperti in RAM a 131.072 token | 3.777–3.778 MiB | 3.859–3.913 MiB |
| Picco del processo a 524.288 | 7,72–7,92 GiB | 7,55–7,68 GiB |
| Scrittura a 524.288, prima domanda | 8,26 e 8,40 tok/s | 8,43 e 8,14 |
| Scrittura a 524.288, seconda domanda | 8,46 e 8,48 tok/s | 9,07 e 9,04 |
| Scrittura a 131.072, due domande, una prova | 13,69 e 14,29 tok/s | 13,02 e 14,62 |

A 524.288 token due prove per versione, in ordine prima/ora/ora/prima. La velocità cresce del 7% su una domanda e resta uguale sull'altra. A 131.072 i logits sono identici a quelli del 21 dicembre.

**Limiti.** La prima lettura di mezzo milione di token dura quasi 40 minuti. Le copie larghe restano spente oltre 51.200 token. Oltre 524.288 non è stato provato.

## KV compressa più precisa (1 gennaio 2027)

I 32 token di una pagina hanno molto in comune: in ogni canale di chiavi e valori conta quanto ciascuno si scosta dalla media degli altri. Orion ora toglie quella media prima di comprimere, la conserva a 4 bit e la riaggiunge quando legge. Lo spazio viene da metà dei gruppi di valori a 8 bit: **il record resta di 15.488 byte**, come prima. L'idea è di [SealKV](https://arxiv.org/abs/2612.02036), nessun codice preso.

Distanza (KL) fra le probabilità calcolate con la KV compressa e quelle con la KV esatta, sulla stessa continuazione:

| Testo | Prima | Ora | Differenza (intervallo 95%) |
|---|---|---|---|
| 131.072 token, codice e documenti veri, 24 richieste | 0,0635 | 0,0432 | −32% (−37, −26), migliorate 23 richieste su 24 |
| 131.072 token, verbali artificiali, 8 richieste | 0,0579 | 0,0489 | −16% (−36, +14), non conclusiva |
| 524.288 token, verbali artificiali | 0,0980 | 0,0604 | −38% (−51, −19) |
| 524.288 token, dati giusti | 17 su 18 | 18 su 18 | torna giusta la chiave OR42 |
| Tempo per passaggio, 131.072 e 524.288 token | 167,3 e 228,2 ms | 165,3 e 226,5 ms | entro il rumore |

La parola scelta coincide con quella della KV esatta nel 93,8% dei casi sul testo vero, prima nel 92,1%. Resta un'approssimazione. La prima prova a 131.072 token non raggiungeva la soglia fissata, −25%. La seconda, più grande e su testo mai usato, è stata decisa dopo averla vista, con la stessa soglia e una condizione in più.

- **Chat già salvate.** Si riaprono senza rileggere nulla e continuano nel formato di prima (firma `SKVM`, la nuova è `SKVN`). Provato con il modello vero: 12.095 token ripresi, 400 token di risposta identici al motore di prima (`riapre.py`).
- **Istruzioni iniziali e documenti salvati.** Si rileggono una volta, altrimenti ogni chat nuova di un agente resterebbe nel formato vecchio.
- **Testo diverso da prima.** A parità di richiesta le risposte possono cambiare rispetto alle versioni precedenti, perché la conversazione è più vicina a quella esatta.

Script e dati in `results/sealkv-31dec/`.

## Messaggi brevi in una chat aperta

Dal 25 dicembre 2026, stessi bit. Un agente manda a ogni passo il risultato di uno strumento, spesso meno di 200 token. Sotto i 192 token (`CHUNK_MIN`) Qwen4 li leggeva a gruppi di 32, uno per pagina della KV, e ogni gruppo ripercorreva tutti gli strati: gli stessi esperti uscivano dalla cache e si rileggevano. Per 189 token arrivavano dall'SSD circa 18 GiB, quanto tutti gli esperti del modello.

- **Uno strato alla volta.** `Qwen4.read` finisce uno strato per tutto il messaggio prima di passare al successivo, così ogni esperto mancante si legge una volta (dal 26 dicembre [una volta per gruppo](#disco-e-gpu-insieme-26-dicembre-2026)). I gruppi dell'attenzione restano quelli di prima. Le pagine della KV si scrivono strato per strato nello stesso posto del file (`PageStore.expect`).
- **Parti ricorrenti insieme.** La ricorrenza procede comunque token per token dentro la GPU: una sola chiamata al posto di 189 per strato dà gli stessi bit (`delta_state` con `each`, 16 prove con i pesi veri in `ricorrente.py`). Da sola rende circa il 6%.
- **Memoria riusata.** Gli esperti che non restano in cache si leggono nelle stesse aree da uno strato all'altro (`ExpertCache.lend`), invece di crearne circa 4.800 per messaggio.
- **Righe raccolte in una volta.** La somma degli 8 esperti di ogni token usa una sola raccolta per strato, non un ritaglio per token ed esperto (`compute_rows`). Vale anche per i token proposti dalla bozza.

| M4 24 GiB, 8 GiB, senza bozza | Prima | Ora |
|---|---:|---:|
| 189 token, chat da 6.000 | 7,5–9,6 s, 16–20 GiB letti | 4,2–5,8 s, 6–8 GiB letti |
| 100 token, chat da 6.000 | 4,2 s | 2,5 s |
| 189 token, chat da 40.000 | 10,2–11,2 s, 19–20 GiB letti | 5,2–5,9 s, 7–8 GiB letti |
| Generazione con DFlash-2, tre richieste, due prove alternate | 10,4 e 10,6 tok/s | 11,2 e 11,2 tok/s |

Logits identici in 28 confronti su 28, dopo ogni messaggio e dopo gli 8 token seguenti, e token identici nelle tre richieste. Tre o quattro messaggi da 189 token per riga, uno da 100. Script e dati in `results/brevi-25dec/`. Con 192 token o più il percorso non cambia.

**Tra 192 e 511 token (26 dicembre 2026).** Il prefill non legge più in anticipo tutti gli esperti dello strato successivo (`WARM_MIN` = 512): ne servono meno della metà. Stessi bit, 192 token da 6,9 a 6,3 s, 384 da 8,0 a 7,7 s; a 768 la lettura anticipata conviene ancora (9,0 contro 9,9 s). Due messaggi per lunghezza, ordine alternato (`anticipo.py`). Vale solo per il primo prompt: dai successivi si anticipano gli esperti giusti, come sotto.

**La soglia `CHUNK_MIN` resta a 192, provato.** Leggere a righe anche i messaggi più lunghi conviene solo fino a circa 600 token, per 1–2 s l'uno: tra lo 0,3 e l'1,3% del tempo stimato in sei sessioni registrate. Le risposte però cambiano: 4 su 4 diverse dal prefill entro 100 token, due già dal primo (`soglia.py`, `risposte.py`). Diverse non vuol dire peggiori, ma l'utente le vuole identiche.

**Superato dal 30 dicembre 2026** con il [formato ufficiale](server.md#qwen4-formato-di-chat-e-quanto-ragiona). Con il vecchio, quando un turno finiva, il formato di chat toglieva i segnaposto del ragionamento dai messaggi passati, e il turno andava riletto (fino a 18.600 token in una sessione di OpenCode). Orion lo faceva in anticipo dopo la risposta, quindi si aspettava solo se la domanda successiva arrivava subito.

## File letti in una chat aperta

Dal 26 dicembre 2026, stessi bit. Da 192 token in su un messaggio passa dal prefill, che costava 9–11 s anche per poche centinaia di token. Budget 8 GiB, due prove alternate per versione a 2.000 token di contesto, una a 20.000:

| Messaggio | Prima | Ora |
|---|---:|---:|
| 400 token, chat da 3.400 | 9,2 e 9,0 s | 4,6 e 4,8 s (−48%) |
| 1.400 token, chat da 2.000 | 11,4 e 11,7 s | 7,2 e 7,0 s (−39%) |
| 4.000 token, chat da 3.800 | 20,8 e 20,6 s | 15,8 e 15,5 s (−24%) |
| 1.400 token, chat da 20.000 | 13,0 s | 7,7 s (−41%) |
| 9.000 token, chat da 21.400 | 40,4 s | 35,9 s (−11%) |
| Prompt iniziale da 2.000 | 14,4 e 13,9 s | 10,3 e 10,2 s (−27%) |
| Prompt iniziale da 20.000 | 73,2 s | 73,2 s |

Quattro cambi:

- **Esperti a gruppi di 16** (`Weights.through_experts`). Prima ogni strato allocava fino a 1,5 GiB per espandere tutti i suoi esperti e poi li liberava. Ora tre aree fisse si alternano: la GPU calcola un gruppo mentre arriva il successivo. Il picco del processo scende di 1,3–1,5 GiB sul prompt iniziale.
- **Matrici dense dalla RAM.** Dopo il primo prompt restano in memoria compresse, ma ogni messaggio le rileggeva dal file.
- **Lettura anticipata mirata** (`Qwen4.warm`). Si anticipano due strati, solo gli esperti che il prompt precedente ha usato e che non sono già in RAM, e ci si ferma quando il router ha scelto. Giusti circa 9 su 10. Anche le righe della tabella di n-grammi partono subito.
- **Prodotto sui pesi compressi** (`gguf_metal.gather_product`). Fino a 128 righe per esperto in media, il nucleo Metal legge i blocchi GGUF e ripete le operazioni di `gather_mm` di MLX nello stesso ordine, senza espandere. Al primo uso confronta i bit con MLX: se non coincidono, per esempio con un'altra GPU o versione, torna all'espansione.

Logits identici in 12 confronti su 12, dopo ogni messaggio e dopo i 16 token seguenti, e in `results/migliorie-24dec/bit.py` a 3.000 token.

**Provato e scartato:** tenere 3,3–3,9 GiB di esperti in RAM durante la lettura invece di 1,4, usando la memoria liberata. Lettura più lenta del 3%, nessun vantaggio sui 16 token seguenti. Codice in `results/file-26dec/scartate/`, script e misure in `results/file-26dec/`.

**Prompt lunghi, stesso giorno.** Altri quattro cambi, stessi bit, confrontati con la versione della tabella qui sopra. Due prove alternate, una sola a 20.000 token:

| Lettura | Prima | Ora |
|---|---:|---:|
| Prompt iniziale da 12.000 | 44,6 e 44,7 s, 34,5 GiB letti | 40,5 e 39,5 s, 17,7 GiB letti (−10%) |
| Prompt iniziale da 20.000 | 73,6 s, 52,1 GiB letti | 64,4 s, 17,8 GiB letti (−12%) |
| 4.000 token, chat da 12.000 | 16,3 e 16,6 s | 15,3 e 15,3 s (−7%) |
| 1.400 token, chat da 16.000 | 8,3 e 8,3 s | 7,6 e 7,5 s (−9%) |

- **Una passata sugli esperti** fino a 32.768 token (`EXPERT_BATCH`), prima ogni 8.192.
- **Somma degli 8 esperti sul posto** (`gguf_metal.weigh`): le uscite dei gruppi non si uniscono né si riordinano più, da 79 a 7 ms per strato a 12.000 token nella prova isolata (`somma.py`).
- **Attenzione a quattro valori per volta** nel nucleo di `qsa.py`, 9% più rapido da solo, somme nello stesso ordine (`attend.py`).
- **Quattro flussi sommati in un passaggio** (`_join`), da 0,43 a 0,27 ms per blocco (`fusione.py`).

Logits identici in 8 confronti su 8 e in `bit.py` a 3.000 token. Il picco cresce di circa 0,2 GiB a 20.000 token; tra 20.000 e 32.768 non è stato misurato.

**Provato e scartato:** non aspettare la GPU dopo ogni blocco (43,1 contro 42,8 s a 12.000 token: era già sempre occupata) e raggruppare gli esperti per frequenza (fino al 15% in più sugli esperti dei messaggi da 1.400 token, niente sui lunghi). Il resto del tempo è quasi tutto prodotti di matrici a 3–3,6 TFLOPS, vicino al massimo misurato su questo M4 (`pezzi.py`). Script e dati in `results/lunghi-26dec/`.

## Budget e velocità

**Budget di memoria**, stesse quattro richieste, 594 token identici. Una prova per 8 e 16 GiB, due per 12.

| `--memory-gib` | Generazione | Esperti già in RAM | RAM disponibile, minimo | Swap in più |
|---:|---:|---:|---:|---:|
| 8 | 8,7 tok/s | 78% | 7,0 GiB | 0 |
| 12 | 7,4 e 8,3 | 92% | 4,4–4,8 GiB | 0 |
| 16 | 9,8 | 97% | 3,1 GiB | 3,7 GiB |

A 16 GiB la prima parola arriva più tardi.

**Predefinito 8 GiB per chat e server** (dal 24 dicembre 2026, prima il server usava 12). Stesse risposte token per token, DFlash-2 attivo, `results/ram-qwen4-24dec/`:

| Situazione | 8 GiB | 12 GiB |
|---|---:|---:|
| RAM libera, 2 testi (8 GiB una prova, 12 due) | 8,4 e 9,2 tok/s | 8,6–9,3 tok/s |
| Altro programma che usa 4 GiB, dopo 4.300 token letti, due prove | 5,8 e 5,9 | 3,0 e 3,8 |
| Lo stesso, domanda breve, due prove | 5,8 e 6,0 | 5,7 e 5,5 |
| Testo di 21.700 token, 2 domande, due prove | 9,7–10,6 | 7,9–8,7 |

Gli esperti fuori dal budget vengono riletti dal file. Con RAM libera una parte di quelle letture arriva dalla cache dei file di macOS: in una domanda breve a 8 GiB il motore ha chiesto 17,1 GiB e il disco ne ha letti 9,0 (contatore di tutto il Mac), quanto a 12 GiB (10,6). Quella cache si restringe da sola quando un'altra app chiede memoria. La memoria del processo invece può finire compressa o nello swap. Provato e scartato un budget che segue la RAM libera: 7,7–8,6 tok/s da solo, 5,6–5,8 accanto all'altro programma, mai meglio di 8 GiB fissi. Con `--memory-gib 12` il motore non reagisce all'allerta di memoria del kernel.

### 131.072 token e 12 GiB con il motore del 26 dicembre

Stessi token e stessi logits in ogni confronto: a 12 GiB contro il codice del 25 dicembre, a 131.072 token contro le risposte salvate il 21 dicembre (344 posizioni su 344 per ogni budget).

| Chat di tre domande, file da circa 900 e 4.700 token | 8 GiB, due prove | 12 GiB, due prove | 12 GiB, codice del 25, una prova |
|---|---:|---:|---:|
| Lettura dei tre messaggi | 39,0 e 39,7 s | 40,1 e 40,8 s | 65,5 s |
| Scrittura | 8,7 e 9,8 tok/s | 10,3 e 10,4 tok/s | 9,0 tok/s |
| Picco del processo | 7,6 e 7,7 GiB | 11,7 GiB | 12,9 GiB |

| 131.072 token, una prova per budget | 8 GiB | 12 GiB |
|---|---:|---:|
| Lettura completa (507–509 s il 25 dicembre) | 493 s | 483 s |
| Prima parola delle due domande (21 dicembre: 48 e 39 s, 47 e 36 s) | 17,6 e 14,4 s | 19,4 e 15,2 s |
| Scrittura (21 dicembre, senza bozza: 2,9 e 3,0–3,1) | 5,3 e 5,6 tok/s | 5,3 e 5,2 tok/s |
| Picco leggendo / scrivendo | 8,96 / 8,8 GiB | 12,8 / 12,7 GiB |

**Il valore predefinito resta 8 GiB.** Con la RAM libera e una chat breve 12 GiB scrivono più in fretta, ma lo swap del Mac è cresciuto fino a 2,6 GiB durante una prova. A 131.072 token il vantaggio sparisce. Il picco oltre il budget è stato corretto lo stesso giorno, sezione seguente. Durante le chat l'altra sessione ha eseguito brevi test sulla CPU, quindi le differenze piccole non contano. Script e dati in `results/lungo-26dec/`.

### Budget rispettato a 131.072 token (26 dicembre 2026)

Picco del processo con budget 8 GiB, token e logits identici ai riferimenti:

| 131.072 token | Prima | Dopo |
|---|---:|---:|
| Lettura completa | 8,96 GiB | 7,80 GiB |
| Domanda dopo una ripresa dal disco | 10,7–10,8 GiB | 7,87–7,96 GiB |
| Scrittura delle due risposte dopo la lettura completa | fino a 8,8 GiB | 7,88 e 7,85 GiB |
| Seconda risposta, versioni alternate | 5,77 e 6,19 tok/s | 6,25 e 6,39 tok/s |

In una chat breve il messaggio da 150 token scende da 8,24 a 7,79 GiB, alla stessa velocità. Con 12 GiB, dopo una ripresa, il picco è 11,9. Una prova sola per la lettura completa e per i 12 GiB.

Cause e correzioni:

- **Pesi densi non ancora letti.** Dopo una ripresa dal disco gli esperti occupavano lo spazio di 2,2 GiB di matrici che arrivano durante la prima passata. Ora `Weights.to_come` li conta e `ExpertCache.resize` lascia il posto.
- **Uscite degli esperti in attesa.** In un prompt lungo aspettano fino a 1 GiB, 32 KiB a token. `resize(prefill=True, waiting=…)` dice quante ne permette il budget: il gruppo si riduce solo quando la memoria è poca. In quel caso scende anche la riserva di buffer di MLX, da 512 a 128 MiB.
- **Esperti prestati a un messaggio** (`lend`). `resize(message=…)` lascia il loro spazio, fino a 512 MiB.
- **Pagine KV lette dall'SSD.** Restavano vive fino alla fine del gruppo di token. Ora ogni riga parte subito (`SparseLayer.verify`).
- **Matrice finale, 397 MiB.** Veniva letta e poi copiata. Ora si legge direttamente al suo posto.

**Testo lungo dopo una chat, 30 dicembre 2026.** Nel server la lettura di 262.144 token dopo una chat breve arrivava a 8,42 GiB: a fine risposta gli esperti occupano tutto il budget e facevano posto solo al primo strato, quando i dati del testo erano già in memoria. Ora si fanno da parte prima (`resize(coming=…)` in `Qwen4._pass`). Con 32.768 token dopo una chat breve il picco passa da 8,44 a 7,66–7,67 GiB, logits identici, 101,2 contro 100,1 e 101,5 s. Oltre i 32.768 token restava uno sforamento, 8,24 GiB a 262.144: dopo il calcolo del budget uno strato aggiunge 1,55 GiB e il margine ne contava 1,41. Con `GROWTH` da 416 a 704 MiB la stessa lettura dal server arriva a 7,96 GiB (8,03 per un istante, secondo il contatore di macOS), 993 s contro 991. Due conversazioni lunghe non c'entravano: con due chat da 262.144 token aperte insieme il processo resta a 7,55–7,65 GiB. Script in `results/ottimizza-30dec/`.

Il limite inferiore resta: se pesi densi, attivazioni e bozza da soli superano il budget, il motore non può rispettarlo. Script e dati in `results/picco-26dec/`.

Chi usa il motore da uno script deve chiamare `mx.set_cache_limit(128 << 20)`, come fanno chat e server: senza, la riserva di MLX porta il processo a 18 GiB e lascia zero spazio agli esperti.

### Budget dinamico, provato il 30 dicembre 2026

Idea: chiedere più RAM solo quando serve e restituirla. Il processo parte da 8 GiB e sale fino a 12, aggiunge posti solo per esperti che mancavano, lascia 3,5 GiB agli altri programmi e torna a 8 per un minuto quando macOS segnala poca memoria. Quattro risposte da 320 token per chat, token identici, velocità mediana di due prove alternate:

| Chat | 8 GiB | Dinamico | Esperti mancati |
|---|---:|---:|---:|
| 3.000 token | 15,5 tok/s | 16,6 (+7%) | da 10 a 6% |
| 49.152 token | 16,4 tok/s | 17,4 (+6%) | da 11 a 5% |
| 3.000 token, un'altra app prende 4 GiB dopo la prima risposta | 14,5 tok/s | 15,4 (+6%), swap +1,1 e +1,6 GiB | 10% |

**Non integrato.** La regola, scritta prima, chiedeva il 10% in entrambe le lunghezze e meno di 0,5 GiB di swap. Dimezzare gli esperti mancati rende poco perché il disco è ormai una parte piccola del tempo. A budget fisso di 12 GiB: +15% a 3.000 token su due risposte, niente a 131.072, +6% a 524.288, con 2,6 GiB liberi. Chi vuole può usare `--memory-gib 12`. Codice in `results/ottimizza-30dec/ram-dinamica.patch`, prove in `dinamica.py` e `budget.py`.

Sotto gli 8 GiB il budget è già dinamico: a ogni passaggio Orion guarda la RAM disponibile e, se manca, restituisce esperti.

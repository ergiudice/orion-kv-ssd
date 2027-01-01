# Orion KV-SSD · KV cache attiva su SSD

[English](README.md) · [Installazione su un altro Mac](#installazione-su-un-altro-mac)

Prototipo locale per Mac Apple Silicon. Durante l’elaborazione del prompt e la generazione, il modello rilegge le pagine KV precedenti da un file temporaneo. Il percorso exact consulta tutto il prefisso. Nel percorso standard i pesi rimangono nel modello MLX caricato. Il percorso [Qwen4 35B A3B](docs/qwen4.md) legge gli esperti selezionati e le righe di embedding dal GGUF locale.

Qwen4 supporta l'opzione `--packed-reuse` per le pagine KV miste quando non c'è la copia compressa in RAM (`--memory-gib 0`). Con 32 MiB dedicati al riuso, ciascuno dei dieci livelli sparsi può trattenere 216 pagine compresse anziché 51 decodificate. Il [confronto a 128K](docs/qwen4-riuso-128k.md) verifica risposte, letture KV e tempi.

Con il modello ausiliario DFlash-2 di RadixArk in `.models/qwen4-dflash2`, chat e server Qwen4 propongono più token alla volta e li verificano tutti in modo esatto. A temperatura 0 il testo resta identico token per token: 5,3 → 8,8 tok/s su cinque testi nuovi a 8 GiB, 6,8–7,0 → 8,6–8,8 su nove richieste reali di un agente a 12 GiB (M4, 24 GiB). [Installazione e misure](docs/qwen4.md#modello-ausiliario-dflash-2). Dal 24 dicembre 2026 la GPU calcola mentre arrivano gli esperti mancanti: altri 7,4–7,5 → 9,1–9,7 tok/s su tre richieste a 8 GiB, stessi token, e un prompt di 6.000 token in 26,8 s invece di 35,7. [Come e misure](docs/qwen4.md#esperti-letti-mentre-la-gpu-lavora). Con il lavoro del 25 e 26 dicembre, sempre a 8 GiB e con gli stessi token, una chat di tre domande genera 12,4–12,8 tok/s, un messaggio da 1.400 token in una chat aperta si legge in circa 7 s invece di 11,5 ([misure](docs/qwen4.md#file-letti-in-una-chat-aperta)) e un prompt iniziale da 20.000 token in 64 s. Riscrivere un file già presente nel testo va a 15,4–17,0 tok/s invece di 13,0–14,1 ([misure](docs/qwen4.md#disco-e-gpu-insieme-26-dicembre-2026)), modificarne alcune funzioni a 12,7–13,3 invece di 11,1–11,9 ([misure](docs/qwen4.md#bozza-che-prosegue-e-calcoli-più-leggeri-26-dicembre-2026)). Dal 27 dicembre la GPU non si ferma più a ogni strato: una chat di tre domande su un file, prove alternate, passa da 10,3–10,4 a 14,2 tok/s con gli stessi token. Nelle chat lunghe da agente restano in RAM più esperti, 3,8 GiB invece di 2,6 a 49.000 token, con circa il 30% di letture mancate in meno ([misure](docs/qwen4.md#più-esperti-in-ram-nelle-chat-lunghe-27-dicembre-2026)). Dal 28 dicembre 2026 Qwen4 regge **524.288 token in 8 GiB**: circa 38 minuti per la prima lettura, poi 7–10 s per la prima parola e 7,4–8,1 tok/s. A 131.072 token la scrittura passa da 4,9–5,8 a 11,5–14,1 tok/s con gli stessi token ([misure e limiti](docs/qwen4.md#contesti-fino-a-524288-token-28-dicembre-2026)). Dal 1 gennaio 2027 la conversazione compressa è più precisa a pari spazio e velocità: un terzo di errore in meno a 131.072 token e 18 dati giusti su 18 a 524.288, prima 17 ([misure](docs/qwen4.md#kv-compressa-più-precisa-1-gennaio-2027)). Dallo stesso giorno le copie lunghe si verificano fino a 96 token alla volta, nelle chat fino a circa 51.000 token: riscrivere un file invariato passa da 23,0 a 30,4 tok/s, uno letto da un agente con i numeri di riga da 18,2 a 33,5, stessi token. Il testo copiato arriva a blocchi, con pause fino a 3,6 s ([misure](docs/qwen4.md#copie-lunghe-e-pezzi-di-strata-27-dicembre-2026)). Con un budget di 8 GiB il picco del processo resta sotto 8 GiB a ogni lunghezza provata.

Con Qwen4 e un budget `--memory-gib` positivo, l'opzione sperimentale `--global-experts` condivide la memoria degli esperti fra i livelli. Nella chat `ssd_kv.document --model qwen4 --head-index`, usa `/recall Dov'è l'auto?` per cercare nei tuoi messaggi precedenti. L'indice conserva chiavi compresse in file temporanei senza cifratura e mostra fino a tre anteprime. Può proporre messaggi irrilevanti e non li inserisce nel prompt. Vedi le [prove a 128K con 8 e 12 GiB](docs/qwen4-cache-globale.md).

**Muse-Glimmer 1.5 30B** (GGUF Q4_K_M) risponde in chat e dal server leggendo dall'SSD i pesi che non entrano in RAM. Le bozze DFlash vengono verificate e i token restano quelli del decode normale, a circa 0,4–0,8 s per token. [Uso, misure e limiti](docs/glimmer.md).

## Più domande sullo stesso documento

```sh
.venv/bin/python -m ssd_kv.document README.it.md --model smol
```

Passa un file di testo UTF-8 e digita una domanda per riga. Scrivi `esci` per terminare. Modelli disponibili `smol`, `llama8`, `defiant`, `qwen4` e `qwen3moe` (Qwen3-30B-A3B 4 bit MLX in `.models/qwen3moe`, esperti letti dall'SSD). Ogni domanda continua la conversazione: domande e risposte precedenti restano nel contesto e non vengono ricalcolate (`ssd_kv/conversation.py`). Se la storia cambia, Orion riparte dall'ultimo punto salvato che coincide, di solito la fine della domanda precedente. Senza file è una chat semplice. `--no-chat` torna alle domande indipendenti, ognuna dal solo documento. La chat cresce fino al limite nativo e allo spazio SSD disponibile. Con `--suffix N` puoi impostare un limite inferiore per la somma di domande e risposte. Il documento e lo spazio per la risposta devono entrare nella finestra. Il documento resta salvato tra riavvii in una cache locale privata, non cifrata, in `~/Library/Caches/Orion/prefixes`: dalla seconda domanda la prima parola arriva in pochi secondi. La cache è limitata a 24 GiB e le copie usate meno di recente vengono eliminate per prime. `--no-persist` la disattiva. [Gestione della cache e confronto a 64K](docs/persistenza.md).

Per provare il recupero dei turni precedenti usa `.venv/bin/python -m ssd_kv.document --model llama8 --adaptive-context`. La modalità è sperimentale. Mantiene un archivio SQLite locale temporaneo dei turni, seleziona scambi interi e segnala le omissioni. Può cambiare la risposta e aumentare il tempo al primo token. Senza questa opzione Orion mantiene l'intera chat fino al limite. [Comportamento e limiti](docs/prefill.md#recupero-adattivo-sperimentale).

Per cercare anche parafrasi prova `--semantic-context` al posto di `--adaptive-context`. Finché la chat entra, Orion la mantiene completa. Al limite, MiniLM cerca negli scambi originali e JevStyle può aggiungere fonti. I due modelli girano in locale in un ambiente separato. Aumentano temporaneamente la memoria e la latenza, e possono perdere dettagli. [Installazione e limiti](docs/prefill.md#minilm-e-jevstyle).

**Varianti.** Un modello derivato da Qwen4 che cambia solo una parte dei pesi si carica con un file piccolo sopra quello normale: `--variant FILE.gguf`. [Come funziona](docs/qwen4.md#varianti-che-condividono-gli-esperti).

**Immagini.** Con Qwen4 il server legge anche schermate, foto e documenti, caricando il pezzo per la vista solo quando arriva un'immagine. [Come si attiva](docs/server.md#immagini).

**Dory2.0 4B.** Modello piccolo di NVIDIA che ripassa i suoi strati da 1 a 4 volte. A 2 giri scrive in media 26 token al secondo, a 4 giri 20, in meno di 8 GiB. Qualità ancora in corso di misura. [Note](docs/dory.md).

**Con OpenCode, Unsloth Studio e altri agenti.** `.venv/bin/python -m ssd_kv.server --model defiant` espone Orion con le API di OpenAI su `http://127.0.0.1:8080/v1`: streaming, chiamate di strumenti, ragionamento separato e riuso della conversazione fra le richieste. Se il ragionamento di Qwen4 gira a vuoto, Orion lo chiude e la risposta arriva comunque. Con OpenCode un compito con lettura di file richiede circa 1 minuto e 10 secondi con Defiant e 2 minuti con Qwen4. Il prompt di sistema dell'agente resta su disco: dalla seconda sessione lo stesso compito richiede 30 s con Defiant (prima richiesta da 52 a 8 s) e la prima richiesta di Qwen4 scende da 67 a 20 s. In una cartella nuova la prima parola arriva in 4 s con Defiant e 13 s con Qwen4. [Configurazione, misure e limiti](docs/server.md). Le conversazioni riprendono dopo un riavvio (Qwen4, 7.100 token: 40 → 5 s) e una chat può usare ciò che hai detto in un'altra. I testi restano su questo Mac, non cifrati: `--no-chats` e `--no-memory` li disattivano. [Memoria delle conversazioni](docs/memoria.md). Qwen4 usa completamento testuale e budget predefinito di 8 GiB. La CLI standard accetta anche `--spill-hidden` per usare un file temporaneo quando la memoria di lavoro è insufficiente per tutte le attivazioni. [Costi, limiti e prove](docs/prefill.md). Un agente che non vede le immagini può controllare una pagina web con `python3 ssd_kv/look.py PAGINA`: la apre da computer e da telefono e dice a parole che cosa non va ([come](docs/server.md#controllare-una-pagina-senza-vederla)).

## Avvio sul Mac già configurato

**Apri [Avvia Orion.command](Avvia%20Orion.command).** Scegli il modello, poi la chat nel Terminale, OpenCode o [Hermes Agent](docs/server.md#hermes-agent) su una cartella, oppure il server per altre app. **[Avvia Hermes.command](Avvia%20Hermes.command)** apre l'app desktop di Hermes con tutti i modelli adatti agli agenti: si cambia modello da lì. Nella chat il testo scorre mentre viene generato e la conversazione resta in memoria. I comandi qui sotto servono per prove tecniche. [Guida breve: quale modello scegliere, tempi e limiti](docs/guida.md).

Per completare un testo con Qwen4 o eseguire il test sintetico da 65.536 token usa `ssd_kv.qwen4_run` ([comandi](docs/qwen4.md#esecuzione)) con il GGUF Q4_K_M già presente nella cache di Hugging Face. Scegli un budget del processo di 8, 12 o 16 GiB per usare la cache adattiva degli esperti e il calcolo Metal sui pesi compressi. Il valore 0 ripristina la baseline.

Con `--stream --interactive` la CLI carica il modello una volta e mostra la risposta durante la generazione ([comando completo](docs/velocita.md)). Ogni riga apre una sessione indipendente. Digita `esci` per liberare i pesi. Il valore proposto è `exact`, che consulta tutte le pagine. Inizia con 16 bit. Se le letture su SSD sono il collo di bottiglia, prova 8 bit. La selezione adattiva e la compressione possono cambiare la risposta.

La CLI standard offre anche `--speculative` (spec-10-8, sperimentale). Propone fino a otto token con il 10% delle pagine su file e verifica le proposte con tutte le pagine. Funziona con `--stream` e `--interactive`. Usalo senza `--fraction` e senza `--adaptive`. Il percorso predefinito resta exact. Nei quasi pareggi gli arrotondamenti possono cambiare il testo e la verifica aggiuntiva può rallentare la risposta. [Istruzioni e verifica su Defiant](docs/selezione.md#decodifica-speculativa-con-verifica-completa).

[Guida alla modalità veloce e misure riproducibili](docs/velocita.md)

Per **Defiant Fable 9B** o **Llama 3.1 8B** puoi scegliere la percentuale di pagine da rileggere durante la generazione con `--fraction`. Il valore predefinito 1 usa la modalità esatta. Con `--adaptive` il motore cambia quota per strato e token. La modalità selettiva è approssimata. La versione di Defiant è una copia MLX 8 bit ricavata dal GGUF locale, solo testo. Il modello originale di Ollama rimane invariato.

[Guida alla selezione e alla conversione](docs/selezione.md) · [Benchmark 8B e 9B](results/SELEZIONE.md) · [Contesti da 8.448 e 16.640 token](results/LONG_CONTEXT.md)

Per il test leggero con SmolLM2 usa il Terminale, dalla cartella del progetto. Il piccolo modello dimostrativo risponde meglio in inglese. Il primo caricamento può richiedere qualche secondo.

```sh
printf '%s' 'What is the capital of France?' | .venv/bin/python -m ssd_kv --prefetch --tokens 16
.venv/bin/python -m ssd_kv --help
```

La risposta va su stdout, i contatori JSON su stderr. Per un prompt corto è normale avere zero letture. `decode_read_bytes` conta i byte richiesti al file dopo il primo logit, incluse le eventuali letture per decidere di terminare.

## Prima prova con SmolLM2 del 16 dicembre 2026

Mac M4 con 24 GiB, MLX 0.32.5 su Metal, MLX-LM 0.32.2. [SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) ha 30 layer, 9 teste query, 3 teste KV, dimensione 64. I pesi floating point sono stati convertiti in FP16 per tutti i percorsi. Ogni token richiede 23.040 byte KV FP16.

| Token di prompt | Prove | FP16 residente tok/s | Exact su file tok/s | Primo token exact | Letture per passo exact |
|---:|---:|---:|---:|---:|---:|
| 512 | 5 | 177,69 | 9,02 | 0,28 s | 11,52 MB |
| 2.048 | 5 | 148,69 | 3,77 | 3,29 s | 48,38 MB |
| 8.187 | 1 | 106,55 | 1,68 | 33,27 s | 193,54 MB |

Il pool e la riserva per il trasferimento occupano insieme 3,20 MiB di budget in tutti e tre i casi. A 8.187 token il percorso FP16 residente ha allocato 180 MiB per la KV. Il massimo misurato da MLX è 263,85 MiB con exact e 598,94 MiB con FP16 residente. Il picco RSS campionato è simile tra le due prove. Queste misure descrivono grandezze diverse. La prova usa un limite KV imposto di 4 MiB. Il modello e la cache completa entrano anche nei 24 GiB del Mac.

Per ogni lunghezza, tutti e cinque gli argmax di exact coincidono con la baseline residente. Massimo errore assoluto dei logits 0,078125. La KV nativa a 8 bit ha dato gli stessi argmax e prestazioni molto superiori in questa prova. **Se la KV quantizzata entra in memoria, conviene provarla per prima.** Il campione è troppo piccolo per concludere che la qualità generale sia invariata.

[Misure complete e microbenchmark I/O](results/RISULTATI.md) · [Decisioni e sorgenti esaminati](docs/scelte.md) · [Manifest della prova lunga](results/smol-8187/manifest.json) · [Dati grezzi](results/smol-8187/runs.jsonl)

## Configurazione

| Opzione | Default | Significato |
|---|---:|---|
| `--model` | .models/smol | Cartella locale Llama full attention, Qwen3-MoE in formato MLX (gli esperti restano sull'SSD, `ssd_kv/moe.py`) oppure copia testuale di Defiant prodotta dal convertitore. Su Qwen3-30B-A3B 4 bit i logits sono identici bit a bit al modello tutto in memoria (2K token, 16 passi) con picco di 6,5 GB invece di 18,6. |
| `--ram-mib` | auto | Limite per pool, riserva di trasferimento e indice. `auto` vale due pagine recenti per strato più la riserva: è fisso per modello e pagina, non dipende dalla RAM libera, perché con `--ssd-bits` compressi il numero di pagine in RAM cambia il risultato. |
| `--adaptive` | spento | Sceglie tra il 25%, il 50% e il 100% a ogni passo per strato. Incompatibile con `--fraction`. |
| `--fraction` | 1 | Quota delle pagine su file per ogni passo di decode, maggiore di 0 e fino a 1. |
| `--disk-mib` | auto | Dimensione logica massima del file della sessione, inclusi header e padding. `auto` la calcola dal contesto (KV completa più attivazioni temporanee) e si ferma con un messaggio se sull'SSD non c'è spazio con 2 GiB di margine. |
| `--page` | 128 | Token per pagina e dimensione massima del chunk di prefill. |
| `--directory` | . | Cartella esistente sul volume scelto per il file temporaneo. |
| `--prefetch` | spento | Avvia la lettura della pagina successiva con un solo worker. |
| `--workspace-mib` | auto | Memoria aggiuntiva per il prefisso, l’attenzione fusa e il riuso. `auto` usa la RAM libera fino a quanto serve all'intero contesto e lascia libero un quarto della memoria disponibile (almeno 1,5 GiB). Se uno strato intero non entra, le attivazioni vanno sull'SSD; sotto quella soglia resta la lettura per pagine. `0` forza la lettura per pagine. |
| `--reuse-mib` | auto | Pagine KV tenute in RAM durante la generazione, così non vengono rilette dal file a ogni parola. `auto` le adatta a ogni passo alla RAM libera: crescono con il contesto finché resta libero il margine di sistema (un ottavo della RAM, almeno 1,5 GiB) oltre allo spazio di lavoro e alla cache degli esperti, e si riducono se altri programmi chiedono memoria: in base alla RAM libera e al livello di pressione del kernel di macOS (con un'allerta liberano metà delle pagine a ogni passo, con pressione critica tutte), perché la RAM disponibile comprende memoria comprimibile e non segnala in tempo la pressione. Le pagine liberate tornano al sistema. Con 8 GiB occupati da un altro programma attivo a metà generazione (Llama 8B, 32K) Orion libera tutto in tre passi, si comporta come senza riuso (blocco iniziale 29 s contro 22 s, swap +3,4 GB contro +2,7) e torna a 4,2 tok/s due passi dopo il rilascio. Il risultato resta identico bit a bit: cambia solo da dove arrivano le pagine. Llama 8B a 32K: 1,7 → 4,2 tok/s, letture per 16 passi 63,8 → 4,0 GB; a 8K 5,3 → 10,2. Con i MoE ed esperti letti dall'SSD le pagine del contesto hanno la precedenza sulla cache degli esperti: una pagina in RAM evita una lettura a ogni parola, un esperto solo quando un token lo sceglie. La cache degli esperti prende quello che resta (almeno 1 GiB) e, sotto pressione, cede memoria per prima. Dopo la lettura del documento Orion restituisce al sistema la riserva di memoria liberata che MLX tiene per sé (fino a 10 GB nelle prove). Qwen3-MoE a 32K: 1,6–1,7 → 2,55 tok/s, logits identici. Un numero riserva invece una parte fissa dello spazio temporaneo, fino a metà. |
| `--lookahead` | spento | Anticipa la lettura per lo strato successivo e abilita anche `--prefetch`. Con `--workspace-mib auto` lo spazio di lavoro comprende anche la finestra di lettura, così il decode resta sull'attenzione fusa, il percorso di riferimento. L'attenzione fusa di ogni strato parte in modo asincrono: mentre la GPU calcola, Orion legge le pagine dello strato successivo e salva K/V di quello precedente, con logits identici bit a bit (Llama 8B a 1K: 5,8 → 14,2 tok/s senza lettura anticipata, 16,6 con). |
| `--ssd-bits` | 16 | Precisione delle pagine su file. 8 e 4 bit introducono approssimazione. |
| `--cached` | spento | Lascia attiva la cache ordinaria del filesystem. Su Mac il default richiede F_NOCACHE. |
| `--tokens` | 32 | Limite di generazione greedy, con arresto su EOS. |
| `--raw` | spento | Passa direttamente il testo al tokenizer, utile senza template chat. |

Per il percorso FP16 standard, per adattare il budget a un altro modello calcola P = 4 × teste KV × dimensione testa × token per pagina. Un record R contiene P più 28 byte di intestazione, arrotondati a multipli di 4 KiB. La riserva è 2R + 2P. In modalità selettiva sottrai anche lo spazio per l’indice descritto nella guida. Servono almeno la riserva più una pagina P per layer. Il numero di pagine per layer è la parte intera del budget rimanente diviso per P × layer, limitata alla finestra del modello. Esempio con 32 layer, 8 teste KV, dimensione 128 e pagine da 128 token, usa almeno 19 MiB. Il limite esclude pesi, temporanei FP32, grafi e allocatore MLX, oggetti Python e cache di macOS. Una pagina più grande aumenta anche il costo della matrice dei punteggi.

## Implementazione e limiti

- [PageStore](ssd_kv/store.py) usa un file temporaneo privato per sessione, record SKV1 numerati per pagina assoluta e layer, CRC32 e I/O posizionale. Gli offset si calcolano senza un indice che cresce con il contesto. Il file viene chiuso a fine sessione o dopo un errore interno. Nessuna garanzia di cancellazione fisica o ripresa dopo arresto.
- [PagedKV](ssd_kv/cache.py) mantiene un anello preallocato per layer. Scrive una pagina completa quando ne serve lo spazio, una sola volta. Verifica il limite disco prima del passo. Le pagine parziali restano in memoria.
- [Session](ssd_kv/adapter.py) riusa i moduli MLX-LM senza modificarli. Applica RoPE in posizione assoluta. [Exact](ssd_kv/attention.py) accumula massimo, denominatore e numeratore in FP32, sincronizzando ogni blocco. Tutte le pagine storiche sono visibili. Il nuovo chunk è triangolare causale. Il costo di lettura per token cresce linearmente con la cache su file e il prefill completo può generare traffico quadratico.
- Batch singolo, una richiesta per sessione, nessuna estensione del contesto. Testati SmolLM2 e modelli Llama sintetici anche con proiezioni a 4 bit. Nelle prove originali la quantizzazione KV riguarda i controlli residenti. Il nuovo percorso opzionale comprime le pagine su SSD. Le prove 8B e 9B usano limiti KV imposti. Restano da validare contesti oltre la memoria fisicamente disponibile, garanzie di accuratezza adattiva, rollback speculativo, Unsloth/LoRA, GGUF generici, server OpenAI e kernel dedicati.

## Installazione su un altro Mac

Con uv e Python 3.11 arm64, dalla cartella principale del progetto, in una sessione con accesso a Metal, esegui i comandi seguenti. Lo script del modello usa una revisione fissa e controlla i digest SHA-256. I checkout in .refs non servono per l’esecuzione.

```sh
uv --cache-dir .uv-cache venv --python 3.11 .venv
uv --cache-dir .uv-cache pip install -r requirements.lock
sh scripts/download_smol.sh
.venv/bin/python -m pytest -q
./"Avvia Orion.command"
```

Per eseguire solo i test di archiviazione senza Metal usa `.venv/bin/python -m pytest -q tests/test_storage.py`.

## Ripetere le misure

Ogni benchmark richiede una cartella nuova. Per ripetere le prove senza sovrascrivere i dati pubblicati, scegli una destinazione locale libera.

```sh
.venv/bin/python -m ssd_kv.benchmark --output results/local/smol-512 --prefetch
.venv/bin/python -m ssd_kv.benchmark --output results/local/smol-512-cached --prefetch --cached
.venv/bin/python -m ssd_kv.benchmark --output results/local/smol-2048 --prefetch --context 2048
.venv/bin/python -m ssd_kv.benchmark --output results/local/smol-8187 --prefetch --context 8187 --repeat 1
.venv/bin/python scripts/io_probe.py > results/local/io.jsonl
.venv/bin/python scripts/report.py results/local > results/local/RISULTATI.md
```

Il modello è già caricato al momento della misura. Un primo passaggio FP16 genera la continuazione di riferimento. Le altre prove usano gli stessi token in ingresso per confrontare i logits a parità di prefisso. Ogni misura comprende il primo token e quattro passi di decode, anche oltre un eventuale EOS. Il TTFT include inizializzazione della cache e prefill. L’ordine delle quattro modalità è randomizzato con seed 42. Il benchmark residente alloca la KV completa, quindi usare solo contesti che entrano in memoria. Per la sola generazione su file usare il comando principale.

I manifest registrano chip, capacità della RAM, versioni software, impronte dei sorgenti e del modello, parametri e prompt sintetico. Le misure di I/O indicano i byte richiesti dal motore. F_NOCACHE è una richiesta al sistema operativo. Le prove con cache ordinaria non impongono che i dati siano già caldi. Il microbenchmark legge un file temporaneo da 64 MiB senza svuotare le cache di sistema.

## Dati dei benchmark

Usa `prompts/` per gli input privati. Git ignora i nuovi file in `prompts/` e `results/`, ma continua a tracciare le modifiche ai file già pubblicati. Prima di condividere una prova verifica i prompt, i nomi dei file del modello e gli ID dei token, dai quali si può ricostruire il testo.

Gli strumenti in `ssd_kv/` omettono percorsi locali, orari di esecuzione, spazio libero e contatori globali del Mac. Per le nuove misure usa questi strumenti. La copia storica in `results/selection-source/` precede le modifiche alla raccolta dei dati.

## Prove in azienda e uso commerciale

Se stai valutando Orion in azienda o lo stai integrando in un prodotto commerciale, puoi [contattare @ergiudice aprendo una issue su GitHub](https://github.com/ergiudice/orion-kv-ssd/issues/new). Sono particolarmente utili la lunghezza dei contesti, i limiti di memoria e le esperienze di integrazione. Le issue sono pubbliche, quindi evita informazioni riservate.

Il contatto è facoltativo. La licenza Apache 2.0 consente le prove e l’uso commerciale senza autorizzazione preventiva.

## Licenza

Copyright 2026 ergiudice. Orion KV-SSD è distribuito con [licenza Apache 2.0](LICENSE). Le attribuzioni sono in [NOTICE](NOTICE). Le dipendenze esterne e i pesi dei modelli conservano le rispettive licenze.

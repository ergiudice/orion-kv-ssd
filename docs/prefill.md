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

## Recupero adattivo sperimentale

```sh
.venv/bin/python -m ssd_kv.document --model llama8 --adaptive-context
```

Il comportamento predefinito della chat conserva ogni turno e rifiuta il superamento del limite. Con `--adaptive-context` il limite riguarda la sequenza presentata al modello. Il documento originale resta sempre nel prefisso. Il server e `--no-chat` non usano il selettore.

Il comando conserva i token degli scambi completi e un indice SQLite FTS5 in una directory temporanea privata, in chiaro. La chiusura normale rimuove l'archivio. Una terminazione anomala può lasciare file temporanei. Non c'è invio di testo o download di modelli. La persistenza tra processi continua a riguardare solo il documento.

1. Finché la cronologia entra nello spazio disponibile, fino a 4.096 token o tre turni viene conservata integralmente. Il motore sottrae prima il documento, la domanda e la riserva di risposta.
2. Nelle chat lunghe, o se il turno non entra, la ricerca lessicale propone fino a 32 scambi. Una regressione logistica locale classifica la pertinenza con sei coefficienti, usando copertura dei termini, coppie consecutive e identificativi numerici. Il modello si addestra una volta su 20 coppie positive e 20 negative incluse in `decision.py`. È un primo modello lessicale distinto da Jev. La soglia 0,5 è sperimentale. Sinonimi, negazioni e riferimenti impliciti possono sfuggire.
3. Restano il primo e l'ultimo turno, le istruzioni permanenti riconosciute da espressioni regolari e le correzioni riconosciute con il turno precedente. I turni scelti tornano in ordine cronologico. Se possibile si mantiene la selezione già attiva per riusare i calcoli. Per una richiesta generale riconosciuta si ripristina lo storico completo oppure si segnala il superamento del limite.
4. Quando manca spazio per i turni richiesti o un rimando ambiguo non si risolve, la domanda viene rifiutata. Per un cambio di argomento senza corrispondenze forti si può usare solo la parte recente con gli scambi protetti. Controllare l'avviso sulle omissioni.
5. Nei messaggi oltre 600 caratteri contano come istruzioni solo la prima e l'ultima frase. Il resto è trattato come testo incollato: parole come «tutto» o «sempre» al suo interno non attivano richieste globali, e un turno con possibili istruzioni solo nel testo incollato resta se c'è spazio, senza far rifiutare la domanda. Un'istruzione scritta in mezzo a un testo lungo può quindi essere omessa.
6. In una nuova richiesta di scrittura («Scrivi una frase sulla pioggia») i turni che condividono solo parole presenti in almeno tre turni non sono obbligatori. Domande, codici e richieste fatte solo di parole già note continuano a richiedere tutte le loro fonti.

Il 22 dicembre, con dati iniziali e una correzione, Llama 8B ha risposto a 11 messaggi su 11 con 300 token di spazio (prima 9) e a 8 su 8 con 8.000 token (prima 6). Qwen4 9 su 11 e 8 su 8: con 300 token i turni protetti da soli riempiono lo spazio. Muse-Glimmer, con uno script di prova, 11 su 11 e 8 su 8 a 3.500 token. Una nuova selezione richiede la rilettura dei turni scelti: a circa 6.000 token 27–29 s con Llama e 37–40 s con Qwen4 alla prima parola.

L'uscita può cambiare e il ricalcolo dopo una modifica può rallentare la risposta, soprattutto su Qwen4.

Le statistiche su stderr riportano `history_tokens` (escluso il documento), `recalled_turns`, `omitted_turns` e `context_mode`. I valori sono `full` per tutta la storia, `recent` per i turni recenti e protetti, `selected` per la selezione e `reuse` per una selezione stabile. Il recupero dei turni non elimina pagine KV interne al calcolo dell'attenzione.

### MiniLM e JevStyle

La [memoria tra le chat](memoria.md) usa una copia di MiniLM addestrata su quel compito, in `.models/context/memoria/model.onnx`, e non ha bisogno di JevStyle per scegliere i brani. Il recupero nei documenti, descritto qui sotto, usa i due modelli originali.

Per una chat con recupero semantico su Apple Silicon usa `.venv/bin/python -m ssd_kv.document --model llama8 --semantic-context`. La modalità è sperimentale, vale anche senza documento e include il recupero adattivo. Il server e le domande indipendenti sono esclusi. La configurazione provata su questo Mac usa i pesi pubblicati, senza addestramento sui dialoghi.

Su un nuovo Mac prepara dalla radice del progetto un ambiente dedicato con Python 3.11 e `uv`. Il download iniziale richiede la rete. L'ambiente con i due modelli occupa circa 1,7 GiB sotto `.models/context`, esclusa da Git. JevStyle usa una versione di MLX-LM diversa da Orion e carica il proprio runtime dal pacchetto del modello.

```sh
uv venv --python .venv/bin/python .models/context/env
uv pip install --python .models/context/env/bin/python 'jev-style[mlx]==0.6.3' 'onnxruntime==1.32.0'
HF_HOME="$PWD/.models/context/hf" .models/context/env/bin/jev-style download --backend mlx --precision 8bit --release 0.8b-v3
HF_HOME="$PWD/.models/context/hf" .models/context/env/bin/hf download cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 --revision 1427fd652930e4ba29e8149678df786c240d8825 tokenizer.json onnx/model.onnx
ORION_TEST_SEMANTIC=1 .venv/bin/python -m pytest tests/test_semantic_context.py -q
```

1. Finché entra tutto, anche oltre 4.096 token e dopo una selezione precedente, la chat usa lo storico completo. Puoi provare un limite ridotto con `--suffix`. L'archivio temporaneo in chiaro contiene anche il testo originale delle domande e delle risposte.
2. Quando lo spazio manca, Orion mantiene i vincoli del recupero lessicale e protegge le corrispondenze esatte dei termini contenenti cifre anche oltre i 32 risultati di FTS. Un processo locale apre l'archivio in sola lettura. [MiniLM mMARCO](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) su CPU valuta uno scambio per volta in finestre sovrapposte di 512 token inclusa la domanda. Oltre 384 caratteri prova anche le singole frasi. Conserva i due migliori turni e il primo per ogni parte di una domanda composta riconosciuta in italiano o inglese.
3. [JevStyle 0.8B v3](https://github.com/lawrence3699/jev-style) su MLX a 8 bit sceglie fra i quattro migliori estratti per la domanda completa, in due ordini opposti. Entrambi i voti aggiungono fonti. Nessun voto può togliere un turno obbligatorio. Al modello principale arrivano gli scambi originali interi in ordine cronologico. Se lo spazio manca per questi scambi, se la domanda supera 384 token MiniLM o quattro parti, oppure se il processo fallisce o supera 180 secondi, Orion rifiuta la domanda e conserva l'archivio.
4. Le fonti possono essere incomplete. Le regole per riconoscere correzioni, riferimenti e domande multiple sono euristiche. Una domanda priva di risposta può comunque produrre candidati. Le omissioni non garantiscono lo stesso risultato dello storico completo. I modelli ausiliari vengono ricaricati a ogni ricerca e rilasciati prima del prefill. La memoria di picco può crescere mentre il modello principale resta caricato. Il costo della scansione cresce con la cronologia.

Durante il recupero, `context_mode` vale `semantic` oppure `reuse`. I campi `semantic_scanned`, `semantic_parts`, `jev_agreed`, `jev_added` e `semantic_s` indicano turni esaminati, sottodomande, accordo dei voti, turni votati oltre quelli di MiniLM e secondi complessivi del recupero semantico. Su macOS `semantic_peak_rss_bytes` è il picco di memoria residente del solo processo ausiliario. Non misura la memoria unificata complessiva né tutta la memoria Metal.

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

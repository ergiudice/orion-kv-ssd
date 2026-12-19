# Selezione delle pagine durante la generazione

## Uso sul Mac configurato

Apri **Avvia selettivo.command**. Premi Invio per usare Defiant Fable 9B e scegli auto, 25, 50 o 100. Il valore proposto è 100. Premi ancora Invio per la prova integrata, oppure scrivi una domanda. Ogni richiesta avvia una nuova sessione. Il comando usa MLX direttamente. Non occorre avviare Ollama e non si deve caricare contemporaneamente la stessa rete nei due motori.

Dalla directory del progetto, per usare un file di testo come prompt si può eseguire il comando seguente.

```sh
.venv/bin/python -m ssd_kv --model .models/defiant --ram-mib 8 --disk-mib 512 \
    --fraction 0.5 --prefetch --tokens 96 < prompt.txt
```

Per Llama usa `--model .models/llama8 --ram-mib 24`. Questi limiti piccoli servono a far entrare in gioco il file già su prompt brevi. Un budget più ampio riduce le letture, fino ad azzerarle se la cache entra in RAM. La riga JSON riporta il confronto con una lettura completa a parità di numero di pagine residenti. Il campo `saved_percent` vale null se non c’erano pagine da rileggere. Misura il solo decode.

## Quale quota scegliere

Per entrambi i modelli parti da 100 e pagine FP16. Nei test su testo reale a 16K (128 token), la perplessità di Defiant passa da 15,54 con tutte le pagine a 28,02 al 50% e 57,48 in auto. Su Llama 8B auto coincide con il primo candidato di exact sul 97,7% dei passi a input identico. Nelle tre prove di generazione libera sul codice a 16K, auto coincide con exact solo nei primi 8, 48 e 64 token rispettivamente. La bozza al 10% con verifica esatta e ampiezza 8 riproduce 128/128 token su ciascuna prova. Le velocità dipendono dal compito e dal carico concorrente.

Nei cinque casi sintetici iniziali il 50% ha dimezzato le letture in decode. Sull’8B ha anche ottenuto la migliore velocità tra le tre modalità su file. Sul 9B il 25% è più veloce, ma in una prova di recupero ha prodotto «red» invece di «orange». Con esattezza prioritaria scegli 100. Quando la cache intera entra in RAM, la baseline residente è stata più veloce.

Con poche pagine il risparmio può essere inferiore a quello nominale per l’arrotondamento verso l’alto. Nella demo da Finder con Defiant al 50% il modello ha restituito il codice 7246 e il risparmio sul decode è stato del 42,86%. Il caricatore Transformers può segnalare la chiave mrope_section della configurazione Qwen durante la configurazione del tokenizer. Il percorso testuale utilizza il modulo RoPE di MLX-LM e ha superato i confronti con l’attenzione residente.

## Come decide il motore

1. Il prefill usa tutte le pagine. Il primo token della risposta proviene dal prefill. Per evitare approssimazioni accidentali, la selezione si attiva solo con `Session.step([token], decode=True)`.
2. Al trasferimento di una pagina completa sul file, [PageIndex](../ssd_kv/index.py) salva il minimo e il massimo delle Key dopo RoPE per ciascuna dimensione di ogni testa KV. I valori sono già FP16. Con P token per pagina l’indice richiede 1/P del payload KV equivalente. Con 128 token è circa lo 0,78%. La riserva è preallocata considerando il massimo di pagine archiviabili entro il limite di sessione e lo spazio disco.
3. Per ogni testa query, una componente positiva usa il massimo della Key, una negativa il minimo. La somma dei prodotti divisa per la radice della dimensione dà un limite superiore teorico allo score della pagina. Il calcolo usa FP32. La tecnica si ispira a [Quest](https://proceedings.mlr.press/v235/tang24l.html).
4. Tutti i token recenti nell’anello restano accessibili. Tra le N pagine su file il budget è `ceil(N × fraction)`, inclusa la prima pagina obbligatoria. Con budget 1 si legge solo la prima pagina. Per le altre, ogni testa esprime un voto con softmax sugli score delle pagine candidate. Si sommano i voti delle teste per decidere quali pagine leggere, perché ogni record contiene tutte le teste KV. I pareggi favoriscono pagine recenti. Si leggono i record scelti in ordine cronologico, con al massimo una lettura anticipata.
5. Le pagine non scelte restano disponibili sul file. L’attenzione esegue la stessa softmax online sul sottoinsieme selezionato. Il voto è una stima, non misura la massa di attenzione realmente omessa. Una scelta errata può cambiare anche i token successivi. Usare frazione 1 fin dall’inizio per un confronto esatto.

Il budget RAM comprende pool, riserva di trasferimento e indice. Le matrici di punteggi, le attivazioni, i pesi e la cache dell’allocatore MLX sono esclusi. Con Defiant restano inoltre in memoria i 24 stati ricorrenti e convoluzionali. Il limite di 8 MiB nel test riguarda le pagine dei suoi 8 strati di attenzione completa. Su prompt molto lunghi può essere necessario alzare RAM e spazio file. Il prefill resta il costo principale per risposte brevi.

6. Con `--lookahead` e una selezione parziale, mentre calcola lo strato *i* il motore stima la query dello strato successivo applicando la sua proiezione Q all’ingresso dello strato *i*, come in [InfiniGen](https://www.usenix.org/conference/osdi24/presentation/lee). Con questa stima anticipa la lettura delle pagine probabili. La previsione decide solo cosa leggere in anticipo: le pagine usate dall’attenzione le sceglie sempre la query vera, quindi i logits sono identici bit per bit a quelli senza previsione. Un errore costa solo una lettura in più. `predictive=False` la disattiva.

## Qualità rispetto al modello originale

### Logits su token sintetici

Llama 3.1 8B, 14 passi teacher-forced, confronto con MLX-LM con l’intera cache FP16 in RAM (`scripts/decode_io_bench.py`).

| Contesto | exact (100) | auto |
|---:|---|---|
| 4.160 | logits identici, argmax 15/15 | differenza max 0,76, argmax 15/15 |
| 8.192 | logits identici, argmax 15/15 | differenza max 0,62, argmax 15/15 |
| 16.384 | logits identici, argmax 15/15 | differenza max 0,85, argmax 14/15 |

### Compiti su testo reale

`scripts/quality_eval.py`, 18 dicembre 2026. Il documento è inglese naturale (documentazione pydoc della libreria standard Python, generata in locale) con sette fatti inseriti a profondità diverse. Le domande sono sei: cinque richiedono un fatto e una richiede due fatti distanti (20% e 80%). Le risposte si generano liberamente. La continuazione misura 128 token reali del documento in teacher forcing, rispetto all’exact. Template chat del modello, ragionamento disattivato. Risultati locali in `results/quality-18dec/` e `results/quality-defiant-18dec/`.

| Modello | Contesto | Modalità | Risposte giuste | Uguali a exact | Perplexity | KL medio (max) | Top-1 = exact |
|---|---:|---|---:|---:|---:|---:|---:|
| Llama 8B | 8K | exact | 6/6 | — | 2,25 | 0 | 100% |
| Llama 8B | 8K | auto | 6/6 | 6/6 | 2,24 | 0,003 (0,05) | 97,7% |
| Llama 8B | 16K | exact | 6/6 | — | 1,85 | 0 | 100% |
| Llama 8B | 16K | auto | 6/6 | 6/6 | 1,80 | 0,012 (0,26) | 97,7% |
| Llama 8B | 16K | 50% | 6/6 | 6/6 | 1,83 | 0,005 (0,10) | 98,4% |
| Defiant 9B | 8K | exact | 6/6 | — | 3,47 | 0 | 100% |
| Defiant 9B | 8K | auto | 6/6 | 6/6 | 2,89 | **0,83 (24)** | **91,4%** |
| Defiant 9B | 8K | 50% | 6/6 | 6/6 | 3,63 | 0,14 (5,6) | 96,1% |
| Defiant 9B | 16K | exact | 6/6 | — | 15,5 | 0 | 100% |
| Defiant 9B | 16K | auto | 6/6 | 6/6 | **57,5** | **1,39 (30)** | **82,0%** |
| Defiant 9B | 16K | 50% | 6/6 | 6/6 | 28,0 | 0,46 (18) | 94,5% |

Conclusioni:

- **Solo exact garantisce le stesse capacità del modello originale.** I suoi logits coincidono con quelli di MLX-LM.
- **Llama 8B** tollera la selezione fino a 16K: risposte identiche, KL sotto 0,013, oltre il 97% di accordo sul token successivo.
- **Defiant 9B non la tollera.** Le risposte brevi restano giuste, perché la domanda passa per il prefill exact. Nella generazione lunga, invece, la distribuzione si allontana molto dall’originale: a 16K con auto la perplexity quadruplica e un token su cinque cambia. Defiant ha solo 8 strati di attenzione completa, e ogni pagina omessa pesa di più. Con questo modello va usata la modalità exact.
- Sei domande e 128 token sono un campione piccolo. Servono a rilevare degradi evidenti, non a certificare l’equivalenza.
- Con la previsione e `--lookahead`, auto su Llama è arrivata a 6,89 tok/s a 8K e 5,24 a 16K, contro 4,72 e 2,71 dell’exact con `--lookahead`.

## Cosa perde la selezione e come evitarlo

`scripts/selection_diagnosis.py` calcola, a ogni token generato, l’attenzione vera su tutto il documento e misura quanta ne cade sulle pagine scartate (8K, 24 token, testo reale).

| Modello | Pagine lette | Attenzione persa (media) | Caso peggiore |
|---|---:|---:|---:|
| Llama 8B, 32 strati di attenzione | 38% | 3,3% | 81% |
| Defiant 9B, 8 strati di attenzione | 26% | 3,7% | 47% |

Ogni selezione perde parti del documento. Il limite di Quest (minimo e massimo per pagina) non riesce mai a certificare la perdita, perché il suo valore mediano è 1. Llama compensa grazie a 32 strati, Defiant no.

### Decodifica speculativa con verifica completa

La CLI standard offre `--speculative` (profilo sperimentale spec-10-8). Il valore predefinito resta exact. Si può usare anche con `--interactive` e `--stream`, che mostra solo i token già verificati. L'opzione è alternativa a `--fraction` e `--adaptive` e richiede almeno 9 token per pagina. Il percorso Qwen4 e la CLI documento rimangono separati.

```sh
.venv/bin/python -m ssd_kv --model .models/llama8 --page 128 --ram-mib 64 \
  --disk-mib 4096 --workspace-mib 768 --reuse-mib 384 --lookahead \
  --speculative --stream --tokens 128 < prompt.txt
```

[Speculator](../ssd_kv/speculative.py) propone fino a otto token leggendo il 10% delle pagine fredde arrotondato per eccesso. La verifica usa tutte le pagine nella precisione scelta. Per confronti di qualità usare FP16. Senza pagine fredde, al confine di pagina o se il costo stimato è sfavorevole, il motore esegue un passo ordinario. La bozza resta nella pagina parziale. Le proposte non verificate non entrano nella risposta. Sui modelli ricorrenti un rifiuto richiede la ricostruzione dello stato e dei logits sul prefisso accettato. Il JSON `speculative` include cicli, proposte, accettazioni, replay, controlli dei quasi pareggi e passi seriali. I byte effettivi comprendono anche bozze e ripetizioni.

Riferimenti per la revisione: [TriForce](https://arxiv.org/abs/2404.11912), [MagicDec](https://github.com/Infini-AI-Lab/MagicDec/), [MLX-LM generate](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py) e [discussione sui limiti del rollback ricorrente](https://github.com/ml-explore/mlx-lm/issues/1446).

#### Verifica della divergenza su Defiant

Il caso storico `it-how` usa i testi italiani del commit `8e39454`. Il testo presente al momento della revisione era diverso dal token di indice 12.701. Il benchmark ora registra `input_sha256` su prefisso e suffisso e richiede exact come prima misura. Per congelare gli input della prova storica:

```sh
frozen=$(mktemp -d)
git archive 8e39454 README.it.md docs | tar -xf - -C "$frozen"
PYTHONPATH=. .venv/bin/python scripts/speculative_eval.py --model .models/defiant \
  --documents italiano --docs-root "$frozen" --modes exact spec-10-8 spec-25-8 \
  --output results/nuovo/defiant-it.jsonl
```

Dopo 46 token uguali, il riferimento preferisce ` ap` (18,109375) a ` nella` (18,09375). Ripartendo da stati seriali e verificando sei token insieme, entrambi raggiungono 18,09375. La causa è compatibile con l'arrotondamento del calcolo a blocchi. Il divario osservato da solo non identifica il tipo numerico o il kernel responsabile.

Quando il margine fra i due logits migliori è un quasi pareggio, il motore ripete il ciclo un token alla volta. Prima ricostruisce anche lo stato recente entro la pagina corrente, fino a 63 passi iniziali. Controllare soltanto l'ultimo blocco lasciava la divergenza riproducibile con lunghezza fissa 8. Lo stato precedente alla finestra di ripristino può ancora differire. Il controllo limita il rischio e non garantisce identità numerica.

**Soglia del quasi pareggio** (dal 19 dicembre): `max(0,02; 1,5 ulp del logit migliore)`. Prima era un valore fisso di 0,05. Parametri `Speculator(margin=0.02, ulps=1.5, history=64)`.

La verifica e il replay richiedono `native_logits=True` per conservare la precisione della proiezione. Le altre chiamate a `Session.step` restituiscono ancora float32. Per ogni riga si usa l'esponente del logit vincente, anche se negativo. In float16 con massimo 12 il minimo assoluto copre anche due ulp (0,015625). Con massimo 40 un’ulp vale 0,03125 e il controllo relativo diventa decisivo. Per disattivare la guardia nei test servono insieme `margin=0,ulps=0`.

**Misure precedenti alla revisione della precisione.** In `8d5753c` la conversione in float32 precedeva la guardia e rendeva dominante la soglia assoluta di 0,02 per i valori osservati. Nel caso divergente il logit vale 18,1 e lo scarto è 0,0156, cioè 1 ulp. Con 0,05 la guardia scattava anche con scarti di 2–3 ulp (0,031 e 0,047). Senza guardia quei casi davano comunque testo identico. Ogni guardia ricostruisce però fino a 60 passi exact. Prove in `results/guard-sweep-19dec/`, script `scripts/guard_sweep.py`:

| Caso | 0,05 fisso | senza guardia | nuova soglia |
|---|---|---|---|
| Defiant 16K it-how, 25% fisso (×2) | identico | **diverge al token 46** | identico (1 guardia, 0,0156) |
| Llama 32K code-explain | 0,87× (3 guardie, 43 s) | 1,88× | **1,87×**, identico |
| Llama 32K code-locate | 1,58× (1 guardia) | 2,98× | 1,45–1,59×, identico (pareggio vero di 1 ulp) |
| Defiant 64K code-locate | 0,92× (2 guardie, 52 s) | 3,41× | **3,40–3,51×**, identico |
| Defiant 64K code-explain | 1,21× (matrice) | — | **2,43×**, identico |

Le 12 conferme e le 8 prove con soglia fissa di 0,02 hanno restituito gli stessi token di exact. Queste prove storiche non convalidano la componente relativa della soglia corretta. Accorciare la storia ricostruita non è affidabile: 16 passi bastano, 32 no e 64 sì. Conta il punto da cui riparte la ricostruzione, quindi la storia resta a 64.

Misure della revisione, una generazione di 128 token per configurazione sullo stesso documento, dopo il prefill. Il profilo CLI è il 10% adattivo. Il 25% è un controllo di laboratorio.

| Percorso | Token/s | Token uguali al riferimento | Passi precedenti ricostruiti |
|---|---:|---:|---:|
| Exact | 6,55 | 128 | 0 |
| Bozza 10%, fino a 8 | 6,38 | 128 | 0 |
| Bozza 25%, fino a 8 | 6,28 | 128 | 0 |
| Bozza 25%, 8 fissi se possibile | 4,80 | 128 | 37 |

Il modello di costo misura anche un passo singolo reale. Tiene conto del tempo di replay e dei controlli, e stima la probabilità di accettazione dalle sole proposte verificate fino al primo rifiuto. I contatori `drafted` e `accepted` riportano invece tutte le proposte non EOS e quelle usate. I pesi espansi, le copie degli stati ricorrenti e i logits temporanei richiedono memoria oltre al budget del solo anello KV.

#### Misure precedenti alla revisione

16K token, riassunto libero di 96 token del documento, `scripts/speculative_bench.py`, cache di riuso 384 MiB.

| Modello | exact | auto | speculativa | Testo uguale a exact |
|---|---:|---:|---:|---|
| Llama 8B | 3,21 tok/s | 5,69 (diverge al token 30) | **5,45** (bozza 10%, k=8) | 96/96 |
| Defiant 9B | 5,85 tok/s | 9,42 (diverge al token 3) | **8,10** (bozza 25%, k=8) | 96/96 |

Il testo segue la generazione exact. Solo l’arrotondamento del passaggio su più token differisce, e in caso di quasi parità può cambiare una scelta.

Con `adaptive=True` (predefinito) la lunghezza della bozza si sceglie a ogni ciclo, da 0 a k, in base all’accettazione e ai tempi misurati. Il valore 0 corrisponde a un passo exact normale. Il costo può superare quello di exact, soprattutto quando si ripetono molti passi. Gli arrotondamenti dipendono anche dalla lunghezza del blocco.

#### Compiti vari

`scripts/speculative_eval.py` prepara tre documenti locali con un solo prefill per documento (`SharedPrefix`). Poi genera 128 token greedy per ogni compito:

- **codice**: sorgenti di argparse, logging, json e csv; tre compiti (spiegare una classe, scrivere uno script, trovare un metodo e citarne la firma);
- **italiano**: README e docs del progetto; due compiti (riassunto a punti, istruzioni di avvio);
- **fatti**: documento pydoc con fatti inseriti; due compiti (estrazione JSON, elenco dei fatti).

Riuso 384 MiB. Le velocità sono la media pesata sui token.

| Modello, contesto | exact | auto | spec 10%, k=8 | spec 25%, k=8 |
|---|---:|---:|---:|---:|
| Llama 8B, 16K (7 compiti) | 2,43 tok/s, 7/7 | 4,58, **1/7 uguali** | 3,76, **7/7** | 3,51, **7/7** |
| Defiant 9B, 16K (7 compiti) | 3,81, 7/7 | 8,74, **2/7 uguali** | 7,38, **7/7** | 7,74, 6/7 |
| Llama 8B, 32K (5 compiti, codice e fatti) | 1,19, 5/5 | — | **3,22**, 5/5 | 2,75, 5/5 |

- In 37 esecuzioni speculative su 38 il testo è identico all’exact, per un totale di 4.592 token.
- Auto produce testo identico all’exact in 3 compiti su 14. Negli altri diverge fra il token 2 e l’87.
- L’unica differenza speculativa riguarda Defiant, compito it-how, bozza 25%, dopo 46 token uguali. Le elaborazioni in blocco possono cambiare un argmax vicino a un pareggio. La tabella riporta esecuzioni del codice precedente alla correzione.
- A 32K la speculazione è 2,3–2,7 volte più veloce dell’exact, perché ogni ciclo legge le pagine fredde una volta sola per k token.
- Le velocità a 16K vengono da una prova singola. È stata misurata in parte mentre girava un altro benchmark pesante. Usare i rapporti come ordine di grandezza.

Dati locali in `results/spec-eval-18dec/`. Per ripetere la prova:

```sh
PYTHONPATH=. .venv/bin/python scripts/speculative_eval.py --model .models/llama8 --output results/nuovo/llama-16k.jsonl
```

## Modelli e conversione

- [Llama 3.1 8B Instruct MLX 4 bit](https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit/tree/241a666dad6cb93c8ff213d39a7f34a36bf26db4) usa il percorso Llama dense. Il download occupa circa 4,53 GB e lo script controlla l’hash del file dei pesi.
- Defiant Fable 9B usa l’architettura Qwen3.5. Il [convertitore](../ssd_kv/qwen.py) accetta lo specifico blob GGUF locale con SHA-256 `7bb1add7edb0caf63fcbb8f07c5a0871e71ced2dffaf7445ada5f4fc9a39ea1b`. Il GGUF viene aperto in sola lettura. Il proiettore visivo separato non viene caricato. Le matrici Q6_K e la testa di uscita BF16 vengono dequantizzate a blocchi e ricodificate in MLX affine 8 bit, gruppi da 64. La copia occupa circa 8,9 GiB. La conversione comporta un ulteriore arrotondamento.
- Il ripristino dell’ordine delle teste ricorrenti e dei parametri di decadimento segue le trasformazioni presenti nel [convertitore Qwen di llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py). Per l’inferenza testuale si usano i moduli MLX-LM GatedDeltaNet e la proiezione con gate prevista da Qwen3.5. Il [tokenizer base](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) corrisponde al GGUF sui primi 248.070 ID. Gli ulteriori 250 ID audio e padding del GGUF non sono coperti. Si usa il template testuale Qwen di base e si disabilita il ragionamento esplicito nel launcher.
- I confronti interni al 9B usano sempre la stessa copia convertita. I risultati non stabiliscono equivalenza numerica o comportamentale con Ollama. Non è stato aggiunto un backend a Ollama e le richieste inviate alla sua API non attivano questa cache.

## Riproduzione

Per una nuova installazione, dopo i passaggi nel README, eseguire i comandi seguenti. La conversione richiede il file locale esatto e una destinazione nuova. Sul Mac configurato i pesi sono già presenti.

```sh
sh scripts/download_8b.sh
sh scripts/download_qwen_tokenizer.sh
.venv/bin/python -m ssd_kv.qwen "/percorso/al/blob/sha256-7bb1add7edb0caf63fcbb8f07c5a0871e71ced2dffaf7445ada5f4fc9a39ea1b"
```

Per ripetere i test usare nuove directory. Le prove caricano un solo modello alla volta. Il controllo residente richiede abbastanza memoria per l’intero contesto.

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m ssd_kv.compare --model .models/llama8 --ram-mib 24 --disk-mib 256 --prefetch --repeat 5 --output results/nuovo-8b
.venv/bin/python -m ssd_kv.compare --model .models/defiant --ram-mib 8 --disk-mib 128 --prefetch --repeat 5 --output results/nuovo-9b
.venv/bin/python -m ssd_kv.recall --model .models/llama8 --ram-mib 24 --prefetch --output results/nuovo-8b/recall.jsonl
.venv/bin/python -m ssd_kv.recall --model .models/defiant --ram-mib 8 --prefetch --output results/nuovo-9b/recall.jsonl
```

[Tabella e dati delle prove](../results/SELEZIONE.md). I manifest contengono le impronte SHA-256 dei sorgenti al momento delle misure. Una copia dei sorgenti di misura è in [selection-source](../results/selection-source). Lo script `scripts/selection_report.py` verifica i byte attesi e rigenera il report dai due esperimenti originali.

## Modalità adattiva e prove lunghe

L’opzione `--adaptive` sostituisce `--fraction`. La scelta si ripete per ogni layer di attenzione completa a ogni passo di decode. La pagina iniziale rientra sempre nel budget, ma è esclusa dal calcolo dei voti. Per le altre pagine, il selettore calcola la media dei voti delle teste e li ordina per rilevanza. Se le pagine ammesse dal budget del 25% raccolgono almeno il 65% dei voti, usa quel budget. Altrimenti ripete il controllo al 50%. Se anche questo è insufficiente, oppure ci sono meno di quattro pagine su file, legge tutto. Il 65% è una soglia sperimentale. La massa dei voti non equivale alla massa dell’attenzione. La modalità esatta dall’inizio resta il riferimento.

La demo Finder usa pagine da 128 token e budget volutamente bassi. Per un file lungo su Defiant già convertito, dalla cartella del progetto usa il comando seguente.

```sh
.venv/bin/python -m ssd_kv --model .models/defiant --page 512 --ram-mib 32 \
    --disk-mib 2304 --prefetch --adaptive --tokens 64 < prompt.txt
```

Per Llama usa `--model .models/llama8 --ram-mib 96`. Il JSON riporta quante volte il motore ha scelto ciascuna quota. La CLI salta il calcolo dei logits intermedi durante il prefill. La riduzione min/max dell’indice usa un temporaneo FP32 durante lo scaricamento di ogni pagina. Gli estremi memorizzati restano FP16.

Nelle [prove lunghe](../results/LONG_CONTEXT.md), ogni modello riceve due prefissi sintetici, da 8.448 e 16.640 token. Il fatto da ritrovare compare al 46% del prefisso. Soltanto la domanda finale è elaborata un token alla volta con ciascuna politica. Confrontiamo i passi al secondo e la prima parola della risposta. I tre percorsi condividono il prefill esatto e la stessa disposizione delle pagine su file. Il banco di prova ripristina le posizioni e gli stati ricorrenti fra i tentativi. I token aggiunti devono restare nell’ultima pagina parziale. Questo meccanismo è confinato alle prove e non costituisce un rollback generale. Le prove sono singole e le velocità dipendono anche dal carico di sistema.

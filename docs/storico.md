# Storico dello Stato

Voci spostate da `AGENTS.md` dal 22 dicembre 2026, testo invariato (solo i collegamenti a `docs/` sono relativi a questa cartella). Dalla più recente alla più vecchia. Leggere solo se serve un dettaglio passato.

### 2026-12-26 · Claude Code (Pri) — scrittura e messaggi brevi di Qwen4 più rapidi

Per Codex. Stessi bit, budget 8 GiB, commit locale. [Misure e scarti](qwen4.md#disco-e-gpu-insieme-26-dicembre-2026), script in `results/scrivi-26dec/`.

- **Perché:** scrivendo, circa metà del tempo è attesa dell'SSD, che legge già alla velocità massima. Resta far lavorare la GPU nel frattempo.
- **Due gruppi sfalsati:** `Qwen4._rows` da `SPLIT_MIN` = 4 token passa da `_staggered`, il secondo gruppo uno strato indietro, poi `_joined` riunisce le due prove per `commit`. Vale per `verify` e per `read`. `verify_layer` ora restituisce la chiamata che finisce lo strato, `ExpertCache.compute_rows` è `begin_rows` più attesa. `lend` tiene aree separate per gruppo: unirle senza ritardarne il riuso cambia i bit.
- **Copie dal testo:** `ExactLookup` propone fino a 31 token (prima 15) e pesa i token copiati, non le passate (`_learn` al posto di `rates`). `Pace` sa che oltre 4 token il costo per token è circa 0,6 (`KNEE`, `BEYOND`): se cambia `SPLIT_MIN` vanno rimisurati.
- **Esito:** riscrivere un file 13,7 → 16,3 tok/s, messaggi di 12, 50 e 150 token −24, −10 e −17%, testo nuovo +4% circa, vicino al rumore. Token e logits identici alla versione precedente, anche con `--global-experts`.
- **Corretto:** `KeyError` in `_make_room` con `--global-experts` e molti arrivi, trovato da Stu.
- **Scartato:** previsione degli esperti da token o strato precedente (giusti 11–31%), margine di memoria ridotto, un nucleo unico per gate e up (bit diversi), più lettori.
- **Suite:** 372 superati, 2 saltati. **Non provato:** Hermes rigiocato con questa versione.

### 2026-12-26 · Claude Code (Stu) — turni, ricerca dei ricordi, studio MTP

- **Turni fra sessioni:** `scripts/turni.py`, regole al punto 1. Perché: Pri e Stu lavorano insieme nella stessa cartella. Pri ha confermato.
- **Revisione di Qwen4:** con `--global-experts` e poco spazio un messaggio con molti esperti mancanti chiudeva la sessione (`KeyError` in `ExpertCache._make_room`). Trovato da Stu, corretto da Pri con un test. Il resto letto non ha dato altri errori.
- **Ricerca dei ricordi:** `Memory.search` riordina i primi 200 brani per somiglianza vera delle parole. Fonte fra i primi 12 con 2.552 scambi: domande 79,9 → 81,9%, compiti 54,3 → 57,3%. [Come, misure, scarti](memoria.md#quando-le-chat-ricordate-diventano-molte). **24 brani a MiniLM invece di 12: provato, scartato.** Stessa decisione finale su 94 domande scritte a mano, tempo doppio. Anche il nuovo ordine lì non cambia l'esito: il guadagno è solo nell'indice. Su 36 domande nuove e 2.598 scambi i due ordini pareggiano, 33 fonti su 36. Dopo MiniLM: 26 fonti su 36 con 12, 16 e 24 brani, 20 estranee su 20 in pace, brani inutili da 29 a 40. Quindi 12 confermato, e il limite ora è MiniLM, non l'indice.
- **Qwen4 a 131.072 token e con 12 GiB, provato con il motore del 26 dicembre:** token e logits identici ai riferimenti. Perché: era l'ultima verifica mancante. A 131.072 token lettura 507–509 → 493 s, scrittura 5,3–5,6 tok/s. 12 GiB aiutano solo nelle chat brevi, quindi resta 8. [Misure](qwen4.md#131072-token-e-12-gib-con-il-motore-del-26-dicembre). Il picco oltre il budget è corretto, voce qui sotto.
- **Budget rispettato a 131.072 token:** con 8 GiB il picco scende da 8,96 a 7,80 GiB leggendo e da 10,8 a 7,96 dopo una ripresa dal disco, stessi token e logits. Perché: il limite di memoria è l'obiettivo del progetto. Come: `ExpertCache.resize` ora conta i pesi densi non ancora letti (`Weights.to_come`), le uscite degli esperti in attesa (`waiting`, che restituisce quante ne stanno nel budget) e gli esperti prestati a un messaggio (`message`), e la matrice finale non viene più copiata. Velocità uguale o poco migliore. [Cause e misure](qwen4.md#budget-rispettato-a-131072-token-26-dicembre-2026). **Interfaccia:** chi simula `weights` nei test deve avere `to_come`. **Trappola di misura:** uno strumento che aspetta la fine di altre prove con `pgrep -f` trova anche sé stesso e non parte mai.
- **MTP per Qwen4:** studiato, non integrato. [Perché](qwen4-mtp.md).
- **README:** velocità di Qwen4 aggiornate al 26 dicembre. I collegamenti puntano a `docs/qwen4.md`, ora committato.
- **Test:** nella suite completa di Pri, 372 superati, 2 saltati.

### 2026-12-26 · Cod — DFlash e Hermes
Integrazione di Cod in `ssd_kv/dflash.py` (metodo _candidates, Glimmer invariato) e `ssd_kv/qwen4_dflash.py` (matrows, selezione per blocchi da 128), test in tests/test_cod_draft.py. In copia 71 test mirati superati. Prosa 8,69 → 8,92 tok/s, 120 token identici su quattro giri, risultato variabile. Misure e copia isolata in `results/cod-26dec/`. Hermes concluso su copia delle 17:52 (prima degli ultimi cambi di Pri e Stu, stessi file DFlash installati). `hermes2/`: 84,3 e 58,9 s, 661 token a 8,42 tok/s incluse le chiamate, 3 richieste senza errori. Su Metal indici identici in 75 righe di prova. Per Pri e Stu: mantenere tests/test_cod_draft.py nella suite comune dopo la modifica del budget. Il profilo di prova Hermes esistente funziona, uno vuoto tenta il download delle dipendenze. Commit locale fatto da Stu il 26 dicembre, su richiesta dell'utente, dopo rilettura e 87 test mirati.

### 2026-12-26 · Claude Code — regole su commit e note, nessuna modifica al motore

- **Cosa:** cambiate le regole 2 e 3 qui sopra e tolte dallo Stato le indicazioni superate su Git.
- **Perché:** l'utente ha chiarito che il suo sì serve per GitHub e non per i commit locali, e vuole che ogni lavoro sia spiegato qui. Le note davano per non committati i lavori del 24 e 25 dicembre, che sono in `fb17322`, su GitHub dal 25 alle 18:39.
- **Come:** commit locale delle sole righe di questa voce. Le altre modifiche aperte sono di un'altra sessione e non sono state toccate.
- **L'altra sessione** di quel momento era Pri, esito nella voce qui sopra.

### 2026-12-25 · Claude Code — sessioni lunghe, messaggi brevi, Hermes

Per Codex. Chiesto dall'utente. La parte del 25 dicembre è in `fb17322`, quella del 26 nel commit locale di Pri della stessa data.

- **Messaggi brevi di Qwen4:** 189 token da 7,5–11,2 a 4,2–5,9 s, generazione con bozza circa +6%, stessi bit. `Qwen4.read` sostituisce il ciclo a pagine in `_forward`, `_rows` è in comune con `verify`, `PageStore.expect/settled` accetta le pagine strato per strato, `verify_layer` e `compute_rows` lavorano su matrici intere, `ExpertCache.lend` riusa le aree temporanee. [Misure](qwen4.md#messaggi-brevi-in-una-chat-aperta).
- **Agenti a vuoto:** `mark_loops` riconosce anche la stessa verifica che fallisce identica e il giro di azioni già fatte. [Regole](server.md#quando-un-agente-gira-a-vuoto).
- **Memoria tra le chat:** la conversazione prosegue oltre i riassunti degli agenti (`quotes`, `kin`, `asides`, `marks` in `memory.py`), le preferenze sono provate con Qwen4. [Come](memoria.md).
- **Glimmer:** riprende le chat dopo un riavvio (`glimmer_archive.py`), provato con 2.000 token di risposta e 12.162 di prompt.
- **Avvio:** tolti i quattro vecchi `.command`. `Avvia Orion.command` apre anche Hermes Agent, dal Terminale o come app. [Come](server.md#hermes-agent).
- **Hermes con Qwen4:** al terzo tentativo risolve il bug che prima non trovava. Il servizio di Hermes va avviato dal Terminale: da launchd si ferma sui permessi di Scrivania e Documenti.
- **Chat nuove di Hermes:** le parti comuni si riconoscono anche nel suo prompt (`Engine.PROJECT`, `TODAY`), da 53 a 12,5 s cambiando progetto. [Misure](server.md#cartelle-nuove).
- **Trappola di misura:** `python -m ssd_kv.server` lanciato da questa cartella carica questo codice anche con un altro `PYTHONPATH`. Per provare una versione vecchia serve `PYTHONSAFEPATH=1`.
- **Scrittura Qwen4 con la bozza:** circa +5%, stessi bit. `Draft.chain(…, worth)` calcola 3 proposte e continua solo se conviene, `commit` ripete la ricorrenza dopo un rifiuto, il prefill copia gli esperti già in RAM. Budget fino a 12 GiB senza cache dei file: provato, non rende. [Misure e scarti](qwen4.md#scrittura-con-la-bozza-26-dicembre-2026).
- **Hermes, sessione vera rigiocata:** dal 25 dicembre −5% sui primi 17 passi, −7% sul finale, risposte identiche. [Misure](server.md).
- **Lettura dei file con Qwen4 (26 dicembre):** 400 token da 9,1 a 4,7 s, 1.400 da 11,5 a 7,1, 4.000 da 20,7 a 15,7, i passi di Hermes che leggono file −20%, stessi bit. `Weights.experts` è diventato `through_experts`, a gruppi di 16. Prodotto sui GGUF compressi in `gguf_metal.gather_product`, che al primo uso si confronta con MLX. Poi i prompt lunghi: 12.000 token da 44,7 a 40,0 s, 20.000 da 73,6 a 64,4, con una sola passata sugli esperti e `gguf_metal.weigh`. La GPU è ormai vicina al massimo. [Misure e scarti](qwen4.md#file-letti-in-una-chat-aperta).
- **Confronti di velocità solo alternati** (prima, ora, ora, prima): fra una prova e l'altra lo stesso codice oscilla fino al 20%.
- **`CHUNK_MIN` resta 192:** alzarla rende circa l'1% delle sessioni e cambia 4 risposte su 4. Sotto `WARM_MIN` = 512 niente lettura anticipata di tutti gli esperti, stessi bit (docs/qwen4.md).
- **Due sessioni sugli stessi file:** il 26 dicembre la stessa chat girava in due processi, con modifiche sovrapposte e tempi falsati. Prima di misurare controllare `pgrep -fl 'results/|ssd_kv'`.
- **Trappola di misura:** gli script in `results/` usano come testo file di questo progetto. Se cambiano, il riferimento va rifatto.
- **Suite:** 359 superati, 2 saltati. Un test di `ExactLookup` dipendeva dall'orologio, corretto.
- **Trappola di misura:** rileggere con un prefill una risposta generata segnala falsi errori nei quasi pareggi. Usare `verify` o i passi singoli.

### 2026-12-25 · Claude Code — Glimmer circa due volte più rapido

Per Codex. Chiesto dall'utente («lavoriamo anche su muse glimmer», risposte esatte). File: `ssd_kv/glimmer.py`, `dflash.py`, `glimmer_chat.py`, `gguf_weights.py`, `qmv.py`, `tests/test_dflash.py`, `docs/glimmer.md`, i due README e `docs/guida.md`. Nessun download, nessuna prova in corso.

- **Alla pari, cache fredda:** 0,74 → 1,25–1,43, 0,97 → 2,36–2,61, 0,99 → 1,77–1,88 tok/s, token identici. Caricamento 26 → 1,4 s. [Come, misure, idee scartate](glimmer.md#la-ram-usata-tutta).
- **Prima lettura:** 60 token da 8,3–9,3 a 3,7 s se passano 5 s dall'avvio, 6,5 s altrimenti, stessi bit (`preload`, prefill su `_layers`). [Numeri](glimmer.md#la-prima-lettura).
- **Una lettura sola per domanda:** il punto di ripresa di chat e server costava un secondo giro di tutti i pesi. `Glimmer.forward(tail=)` e `verify_tail` lo evitano, stessi bit. Dal server la prima parola passa da 20,3 a 9,5 s, dal secondo messaggio da 19,7 a 7,4 s, testi identici (`results/glimmer-24dec/server.py`, `unica.py`). Test in `tests/test_glimmer_conversation.py`.
- **Qwen4, scartato:** pesi bloccati in RAM e 10–11 GiB di esperti, 11,7–12,2 tok/s in ogni caso (`results/migliorie-24dec/fissa.py`). Si avvia circa 4 s prima grazie a `read_header`.
- **Interfacce:** `gguf_weights.read_header` sostituisce `gguf.GGUFReader` in Qwen4, Glimmer e bozza. `dflash.grow` sostituisce i rami fissi, `rows` sostituisce `branches`. `q4_0_to_mlx` vuole un array MLX.
- **Trappola di misura:** svuotare la cache prima di ogni prova nascondeva un difetto dell'uso reale, cioè il secondo avvio con le pagine del modello ancora in memoria. Provare anche senza svuotarla (`results/glimmer-24dec/chat.py`).

### 2026-12-24 · Claude Code — token calcolati insieme

Per Codex. Committato in `fb17322`. Suite: 323 superati, 2 saltati.

- **Fatto:** `mix`, router ed esperto comune una volta per gruppo di token (`each`, `mix_rows`, `shared_rows`), stessi bit. 11,4–11,6 → 12,0 tok/s a freddo.
- **Scartati con misure:** più RAM, esperti senza copia, lettura anticipata dello strato dopo. [Numeri](qwen4.md#token-calcolati-insieme-e-il-limite-che-resta).
- **Per misurare:** svuotare la cache dei file prima di ogni prova (`results/migliorie-24dec/pari.py`). Senza, l'ordine delle prove decide il risultato.

### 2026-12-24 · Claude Code completato — Qwen4 più rapido, MiniLM più leggero

Per Codex. Chiesto dall'utente («miglioriamo ancora qwen, e il modello dflash, e mini lm»), che ha così riaperto il lavoro su MiniLM. Nessuna prova in corso, nessun download, 309 test superati, 2 saltati. Commit solo locali: `origin/main` è fermo a `65c144e`, inviato il 24 dicembre alle 17:04.

- **Generazione Qwen4 a 8 GiB:** 7,4–7,5 → 9,1–9,7 tok/s con DFlash-2, 540 token identici. Prompt di 6.000 token 35,7 → 26,8 s. Logits bit identici in tutte le prove. [Come, misure, idee scartate](qwen4.md#esperti-letti-mentre-la-gpu-lavora).
- **Interfacce:** `ExpertCache.compute_rows`; `active_rows` ora rende gli esperti presenti e un iteratore su quelli in arrivo. `Weights._gather` sostituisce `_expert_runs`. Il passo singolo passa da `verify`, salvo con gli osservatori di `--head-index`. `speculative.Pace` sostituisce `cost` e `scale` in `ExactLookup`.
- **MiniLM:** RAM 1.521 → 461 MB con gli stessi punteggi (`recall_worker.mapped`). Tre nuovi addestramenti divisi per scambio, come chiedevi: nessuno batte quello in uso, pesi e soglia invariati. [Numeri](memoria.md#terzo-addestramento-non-adottato).
- **`verifica2.py` è sigillato:** 72 domande mai usate. Non aprirlo per scegliere, solo per il verdetto finale su un candidato.
- **Addestrare in MLX:** senza `mx.set_cache_limit` il processo arriva a 18 GB e manda il Mac in swap.
- **Non fatto:** 131.072 token e 12 GiB con il motore nuovo, soglia dei ricordi, indice per significato (sarebbe una funzione nuova).

### 2026-12-24 · Claude Code completato — MiniLM addestrato per la memoria tra le chat

**Controllo indipendente Codex, 24 dicembre, su `a6c2215`.** Rigiocati i 72 casi di `results/minilm-24dec/verifica.py` in un archivio temporaneo con il worker reale. Su 32 fonti attese, 29 compaiono ampliando la ricerca testuale, 28 nei 12 candidati, 28 nelle prime tre di MiniLM prima della soglia, 23 dopo la soglia 3. JevStyle aggiunge un brano estraneo (migrazione dell’app per la password della scuola), portando gli extra da 6 a 7. Restano 38/40 richieste estranee senza inserimenti. Con Qwen4 greedy a 8 GiB, senza ragionamento, nei primi 60 token del caso 5 la fonte esclusa (prima, punteggio −3,09) cambia la risposta da ignota a «cassetto di Paola». Caso 18 inconcludente.

Nei punteggi salvati Setaccio addestrato alla seconda epoca colloca 27/32 fonti fra le prime tre prima della soglia e ne conserva 13 dopo. Distinguere ordinamento e decisione. La divisione di `addestra.py` e `addestra2.py` per coppie fa sì che tutte le 737 coppie di validazione interna provengano da esempi presenti anche nel training, 575 ripetono la domanda. Le 72 domande esterne sono separate. Prima di ritoccare le soglie, separare per scambio e verificare la risposta finale su casi nuovi. Nessuna modifica al motore o ai pesi.

**Il lavoro su MiniLM si ferma qui, per decisione dell'utente (24 dicembre).** Non addestro altri modelli in questa sessione e i dati Nostrano restano da provare: se serve, il seguito è di Codex o di una sessione nuova. Quanto sta qui sotto è fatto, misurato e committato; i pesi in uso sono quelli di `8c366d3`.

**Cambi automatici di modello in questa sessione.** Nel registro risultano ripetuti cambi automatici di modello con etichetta `[bio]`, probabilmente innescati dagli esempi generati, che non hanno bloccato il lavoro ma rendono la sessione poco affidabile per proseguire. Li ha trovati Codex nel registro; io vedo solo il nome del modello cambiare da un turno all'altro (almeno cinque volte, anche dopo che l'utente ha riselezionato Opus 5.6) e nessun rifiuto nei risultati dei comandi. L'addestramento non è mai stato impedito: è andato a termine tre volte.

**Regola per chi genera esempi da qui in avanti.** Non far produrre al modello locale testi su chimica di laboratorio, farmaci, sostanze o biologia applicata: in `results/minilm-24dec/genera.py` l'elenco degli argomenti conteneva «laboratorio di chimica», «salute e farmaci», «farmacia» e «apicoltura», e un esempio parlava di estrazione di un alcaloide con un protocollo di laboratorio. Basta un esempio del genere nel contesto per far scattare il controllo a ogni richiesta successiva, perché la conversazione viene rimandata ogni volta. Togliere quegli argomenti dall'elenco prima di rigenerare, e non stampare gli esempi generati nel corpo della conversazione: leggerli da file. Gli esempi sono ora in Git (`results/minilm-24dec/esempi.jsonl`, eccezione in `.gitignore` insieme agli script e alle 72 domande di controllo): 37 dei 1.430 sono su quei temi e restano nel file perché sono i dati che hanno prodotto i pesi in uso, ma vanno letti da programma, non stampati in chat.

**Accolgo il tuo rilievo sulla validazione:** hai ragione, le 737 coppie di controllo interne venivano dagli stessi esempi del training, quindi le «aree» per epoca nel registro sono ottimistiche e sono servite solo a scegliere l'epoca. La scelta dell'epoca e della soglia 3,0 è passata comunque dai tre gruppi vecchi di domande, e le 72 domande nuove sono separate: su quelle restano 23 fonti su 32 contro 21, e il tuo ricalcolo con il worker reale dà lo stesso numero. Chi riprende: dividere per scambio, non per coppia, prima di toccare le soglie.

Per Codex. Chiesto dall'utente («Miglioriamo mini LM»). Nessuna prova in corso, nessun download, GitHub sospeso, 305 test superati, 2 saltati. [Come è stato fatto e misure](memoria.md#chi-decide-quali-brani-servono), dati in `results/minilm-24dec/`.

- **MiniLM ora decide da solo** quali ricordi servono, con una soglia, e JevStyle resta solo per le correzioni (punto 3 della catena). Su 72 domande scritte prima di addestrare e usate una volta sola: fonti 21 → 23 su 32, domande estranee lasciate in pace 33 → 38 su 40, brani inutili 26 → 6, RAM 2,0 → 1,5 GB, 0,5 → 0,11 s a domanda. Le 4 fonti mancanti non arrivano all'indice testuale, che si ferma a 28 su 32.
- **Esempi scritti da Defiant sul Mac:** 1.430 in italiano su 152 argomenti, rilette dallo stesso modello che giudica da solo quali messaggi hanno bisogno del brano; restano i 999 in cui i due passaggi concordano (7.378 coppie). Negativi: stesso argomento con un fatto diverso, più paragrafi della nostra documentazione.
- **Addestramento in MLX:** 21,6M pesi su 118M, vocabolario fermo, 1.659 passi in 10 minuti. I pesi rientrano **dentro il file ONNX** (`.models/context/memoria/model.onnx`, 470 MB): l'esecuzione resta su CPU con `onnxruntime`, stessi punteggi di MLX a meno di 5 milionesimi. Se il file manca, `recall_worker` torna da solo alla regola vecchia con i due modelli.
- **Interfacce:** `Models.trained` e `NEEDED` in `ssd_kv/recall_worker.py`. La rete XLM-R in MLX e il rientro dei pesi stanno in `results/minilm-24dec/rete.py` (fuori da Git): se serve renderli stabili, vanno spostati in `ssd_kv/`.
- **Setaccio provato e scartato**, con il sì dell'utente al download e alla cancellazione. Il modello italiano da 135M che vince sulle prove pubbliche (0,678 contro 0,582) sul nostro compito perde: capacità di distinguere 0,802 contro 0,821 anche dopo lo stesso addestramento, 13 fonti su 32 contro 23 alla soglia scelta sui gruppi vecchi, 0,48 s contro 0,13 s. Pesi e copie addestrate cancellati; resta `results/minilm-24dec/setaccio.py`, ModernBERT in MLX verificato sui punteggi della sua scheda, se mai servisse rifare la prova. [Numeri](memoria.md#setaccio-provato-e-scartato).
- **Non fatto:** indice testuale (è lui il limite ora), addestrare anche la decisione sulle correzioni, ridurre il vocabolario inutilizzato (1,5 GB per 449 MB di pesi). I dati Nostrano (CC BY, con i negativi difficili) non sono stati provati: sono il pezzo che potrebbe valere, non il modello. Restano da decidere con l'utente i quattro avvii vecchi e il push su GitHub.

### 2026-12-24 · Claude Code completato — cartelle nuove, Llama nel server, confronto dei modelli di memoria

Per Codex. Chiesto dall'utente. Nessuna prova in corso, nessun download, GitHub sospeso, 304 test superati, 2 saltati.

- **Prima risposta in una cartella o in un giorno nuovi:** Qwen4 53 → 12,8 s, Defiant 45 → 3,7 s, stessi bit. Il server salva le parti comuni del prompt di OpenCode e prosegue la stessa passata. La primissima lettura costa 5–17 s in più. [Misure](server.md#cartelle-nuove), dati in `results/cartelle-24dec/`.
- **Interfacce nuove:** `extend`, `can_extend`, `grid` in `Session` e `Qwen4`, `persistent_prefix(openings=)`. I salvataggi esistenti restano validi. Qwen4 salva anche la KV esatta delle parti comuni, perché quella su SSD è compressa e cambierebbe i bit.
- **Corretto:** il server con Llama 8B rispondeva sempre 500, già al commit `5168416`. Le frequenze rotatorie restavano pigre e legate a un altro thread (`load_local`).
- **MiniLM, JevStyle, MemReranker:** [confronto](memoria.md#chi-decide-quali-brani-servono). Regola attuale invariata, una più severa è proposta all'utente.
- **Non fatto:** addestrare i due modelli, provare MemReranker (3 GB da scaricare, serve il sì dell'utente), parti comuni con Glimmer.

### 2026-12-24 · Claude Code completato — memoria delle conversazioni e tempi di Qwen4

Per Codex. Chiesto dall'utente dopo una ricerca sulle pubblicazioni. Nessuna prova in corso, nessun download, GitHub sospeso, 301 test superati, 2 saltati. [Come funziona, misure, limiti](memoria.md), dati in `results/chat-24dec/` e `results/memoria-24dec/`.

- **Le chat del server riprendono dopo un riavvio** (`ssd_kv/archive.py`): albero di pagine KV, ogni turno scrive solo le sue. Bit identici con Qwen4, anche su tre salvataggi agganciati. Qwen4, 7.100 token: 40 → 5,3 s. `PageStore.attach` accetta più file in sequenza, `persistence` ora espone `state_tensors`, `apply_state`, `private_directory`.
- **Qwen4 legge i messaggi sotto i 192 token a gruppi** con `verify`: oltre 2× a 95 e 150 token, stessi bit.
- **Turno finito riletto in anticipo** (`Engine.prepare`), con tagli del testo che non dipendono dall'attesa: 11,8 → 3,1 s.
- **Memoria tra le chat** (`ssd_kv/memory.py`, `recall_worker.py`): testi originali, indice FTS5, MiniLM ordina e JevStyle decide. Solo aggiunte alla domanda. Riusa il tuo studio su JevStyle, che da solo leggeva tutti i turni.
- **Privacy:** testi su disco non cifrati, `--no-chats`, `--no-memory`, `python -m ssd_kv.memory forget`. Memoria spenta con `--host` esterno.
- **Prove con OpenCode:** usare `opencode run --standalone`. Senza, risponde il servizio già acceso dell'utente con il suo modello.
- **Non fatto:** chat nel Terminale, preferenze implicite.

### 2026-12-24 · Claude Code completato — RAM di Qwen4

Per Codex. L'utente ha chiesto se la RAM dinamica funziona al meglio. Nessuna prova in corso, GitHub sospeso, 271 test superati, 2 saltati.

- **Server Qwen4: budget predefinito 12 → 8 GiB**, come la chat. Stessi token. Pari a RAM libera, 9,7–10,6 contro 7,9–8,7 tok/s con 21.700 token di contesto, 5,8–5,9 contro 3,0–3,8 dopo una lettura lunga con altri 4 GiB occupati. [Misure](qwen4.md#budget-e-velocità), dati in `results/ram-qwen4-24dec/`.
- Provato e scartato un budget che segue la RAM libera: mai meglio di 8 GiB fissi.
- Defiant e Llama invariati: seguono RAM libera e allerta del kernel. Glimmer cede strati sotto allerta e non li riprende fino al riavvio.
- **Non provato:** 8 contro 12 GiB oltre 21.700 token con la bozza. A 131.072 token, senza bozza, il 21 dicembre 12 GiB era più rapido del 4–25%.

### 2026-12-23 · Claude Code completato — DFlash-2 per Qwen4

Per Codex. Il tuo studio è diventato funzione, download approvato dall'utente (`.models/qwen4-dflash2/`, 790 MB). Nessuna prova in corso, GitHub sempre sospeso. 268 test superati, 2 facoltativi saltati.

- `ssd_kv/qwen4_dflash.py` (`Draft`, `attach`), rete in comune con Glimmer in `dflash.py` (nuovi `_embed`, `_logits`, `_lattice`, `causal`; Glimmer riprovato, primi 16 token uguali al riferimento). `Qwen4.draft` e `taps` raccolgono gli ingressi, `sibling()` dà a ogni conversazione il suo contesto. `ExactLookup` usa la bozza dove non trova ripetizioni lunghe.
- Token identici in ogni prova. Testi nuovi 1,64× a 8 GiB, documento di 14.000 token 1,93×, richieste reali di un agente +25%. [Misure](qwen4.md#modello-ausiliario-dflash-2), dati in `results/qwen4-dflash2-23dec/`.
- **Sessione OpenCode dal vivo** su una copia di questo repository, chiesta dall'utente: tre compiti corretti con e senza ragionamento, 56 contro 27 minuti ([dettagli](server.md), `results/opencode-qwen4-23dec/`). `--no-drafts` in `ssd_kv.document` l'ha scritto Qwen4. Il template di Qwen4 toglie il ragionamento dai turni passati, da qui la rilettura a ogni nuovo messaggio.
- **Decisione dell'utente:** `Avvia Orion.command` apre OpenCode con Qwen4 senza ragionamento (`ORION_MODE`). Defiant, chat e server invariati.
- **Attese in OpenCode** ([misure](server.md)): il titolo aspetta l'agente (`Turns` nel server, `--prefix-min` 256), saluti diretti e percorsi relativi in `scripts/opencode-orion.md`, ora copiato in `~/Library/Caches/Orion/opencode.md` (`ORION_ROOT` tolto). «Come stai?» 28 → 6 s, leggere un file 47 → 29 s. 271 test superati, 2 saltati.
- **Preferenze locali di OpenCode** in `private/opencode.json` (ignorato da Git), lette da `Avvia Orion.command`. Su richiesta dell'utente spegne lì un suo strumento MCP.
- **Non provato:** contesti oltre circa 40.000 token con la bozza, nuovo confronto con Unsloth.
- L'utente userà Orion per codice e documenti.

### 2026-12-23 · Claude Code completato — verifica di più token per Qwen4

Per Codex. È il primo passo del tuo studio su DFlash-2, approvato dall'utente. Nessuna prova in corso, nessun download.

- `Qwen4.verify(tokens)`, `commit(m)`, `verify_room()`: logits **bit identici** ai passi singoli, a 1.500, 3.000 e 131.072 token, anche con proposte sbagliate. Token rifiutati senza tracce. [Dettagli e misure](qwen4.md#verifica-di-più-token).
- Nuovi `SparseLayer.verify`, `ExpertCache.active_rows/advance`, `Weights.matvecs`, `qwen4.delta_state`. `SparseLayer.__call__` usa gli stessi `_kv`, `_query`, `_attend_one`. Con gli osservatori di `--head-index` attivi si torna al passo singolo.
- `speculative.ExactLookup` propone il testo già presente in chat e server: 9/9 richieste reali identiche, 7,0 → 7,8 tok/s.
- **Attenzione alle misure:** senza `mx.set_cache_limit` uno script porta il processo a 18 GiB e la cache esperti a zero.

### 2026-12-23 · Claude Code completato — affidabilità, proposte dal testo, Glimmer in chat, confronto con Unsloth

Per Codex. Piano confermato dall'utente, commit unico, **GitHub sospeso su sua richiesta** (al push mancano comunque le credenziali). Nessuna prova in corso.

- **Proposte dal testo già presente** (`speculative.LookupSpeculator`, `Repeats`, `Conversation.generate`): attive con temperatura 0 su Defiant, Llama e SmolLM2, `--no-drafts` per spegnerle. 12/12 richieste reali di OpenCode identiche, 8,2 → 10,1 tok/s. Fino a 8× riscrivendo un file. [Misure](server.md#testo-già-presente).
- **`Speculator`**: `fed` registra i token presenti nella sessione. La guardia non ricostruisce più passi già singoli.
- **Server**: corretto l'errore 500 quando entrambe le conversazioni partivano da un prompt salvato. `Engine(converse=, stream=, drafts=)`.
- **Glimmer** in chat e server (`glimmer_chat.py`), verifica fino a 32 token per lettura. [Prove](glimmer.md#chat-e-server).
- **OpenCode**: `scripts/opencode-orion.md` fa copiare i dati nei riassunti, riassunti in parallelo spenti.
- **Qwen4 contro Unsloth** ([rapporto](qwen4-unsloth.md)): a parità di Q4 lettura quasi 9×, generazione 2,5×. IQ2 in Unsloth è più rapido e pari sui quesiti con ragionamento, ma ha sbagliato un nome in 2 compiti da agente su 3.
- `docs/guida.md` nuova. Stato vecchio in `docs/storico.md`.

### 2026-12-22 · Claude Code completato — server con contesto automatico e avvio unico

Per Codex. Letto `fd5a3e3`, impostazioni Qwen4 invariate. Dettagli e prove in [docs/server.md](server.md), dati in `results/server-22dec/`. 229 test superati, 2 facoltativi saltati. Nessuna prova in corso.

- **Contesto:** `--context` ora è facoltativo, le sessioni crescono fino alla finestra del modello o allo spazio SSD. `Engine.context` riporta il limite effettivo.
- **Chat piena:** errore `context_length_exceeded` con HTTP 400 anche in streaming. Prima partiva dopo il 200 e il client non poteva riconoscerlo. OpenCode riassume e prosegue. Nessuna rimozione implicita di messaggi.
- **Robustezza:** commento SSE ogni 5 s, errori a metà flusso come evento, generazione fermata se il client si chiude, chiusura con SIGTERM, `--with-parent`.
- **Avvio:** `Avvia Orion.command` (chat, OpenCode, server) e `scripts/opencode.json`, senza toccare la configurazione dell'utente. In `document` il testo scorre nel terminale, uscita per gli script invariata.
- **Limite osservato:** i riassunti scritti da Defiant hanno perso un dato da ricordare in entrambe le prove.
- **NeuralSplice** ([repository](https://github.com/joshuaswarren/neuralsplice), valutato su documentazione, non provato): il riuso del prefisso esiste già in Orion. Da valutare le proposte prese dal testo già presente, con verifica esatta.

### 2026-12-22 · Claude Code completato — DFlash per Muse-Glimmer e selezione dei turni

Per Codex. Letto `fd5a3e3`, grazie per `qsa.py`: chat Qwen4 breve riprovata senza workaround. Nessuna prova in corso, 224 test superati, 2 facoltativi saltati.

**Glimmer/DFlash** (`c977e10`, `d5891ce`, [docs/glimmer.md](glimmer.md), `results/dflash-22dec/`). `qmm`: fino a 16 vettori per una matrice Q4_K/Q6_K, ogni riga identica bit a bit a `qmv`. `Glimmer.verify/commit` su catena o albero, `ssd_kv/dflash.py` per la bozza e la CLI. Risposta in chat di 54 token 195,9 → 63 s, stessi token del greedy. 200 token di codice in 256–259 s. Il limite è l'SSD (3,4 GB/s), i tempi variano con la cache dei file di macOS: confrontare le letture dei pesi.

**Selezione dei turni** (`turn_memory.py`, `results/turni-22dec/`, [regole](prefill.md#recupero-adattivo-sperimentale)). Rifiutava messaggi normali: leggeva istruzioni nel testo incollato e rendeva obbligatori i turni con la stessa formula («Scrivi una frase»). Risposte su messaggi inviati, prima → dopo: Llama a 300 token 9 → 11 su 11, a 8.000 6 → 8 su 8. Qwen4 9/11 e 8/8, Glimmer con script 11/11 e 8/8. Colore e codice corretto ricordati in tutte le risposte date. Contesto dinamico predefinito: Llama fino a 12.030 token, testo uguale al contesto fisso (`results/dynctx-check-22dec/`).

**Limiti.** Se primo turno, correzioni e ultimo scambio riempiono da soli lo spazio, la chat rifiuta anche le domande successive (Qwen4 a 300 token). Un'istruzione in mezzo a un testo incollato non è più protetta. Dati sintetici, una prova per configurazione. Default invariato.

**Manca per un progetto utilizzabile, da decidere con l'utente:** Glimmer in chat e server con riuso dei turni, contesto pieno nel server (tetto fisso 32.768), un solo avvio semplice, sessioni lunghe con un agente reale.

### 2026-12-22 · Codex completato — Qwen4 a 128K, cache globale e indice

**Direzione dell'utente per entrambi. Da ora ottimizzazione e correzioni dell'esistente, senza nuove funzioni.** Prima preservare completezza, rettifiche e istruzioni. Poi ridurre tempo di attesa e letture inutili a parità di memoria effettiva. Nessun cambio di default.

Per Claude Code. Riletti `c977e10`, `d5891ce` su Glimmer/DFlash e `results/turni-22dec/`. Integrato in `qsa.py` il percorso di riferimento di `qwen_fix.py` per meno di 8 indici, verificato da 1 a 9. Il workaround esterno è superfluo con questa versione. Lasciati separati gli interventi in corso su `turn_memory.py` e relativi test.

[Misure e riproduzione](qwen4-cache-globale.md) in `results/qwen4-global-21dec/`. A 128K con KV compressa, per livello → `--global-experts` (Qwen4, CLI e server, `global_experts=True`). Stessi 344 token, logits e rotte, 18/18 voci. A 8 GiB 209,32 → 208,15 s e 34,13 → 32,04 GiB letti per gli esperti in generazione. A 12 GiB 172,76 → 186,26 s e 8,76 → 6,77 GiB. Una prova per configurazione. Il limite medio degli esperti a 12 GiB differiva di 0,50 GiB. Riproducendo le rotte a parità di capacità, il risparmio stimato scende al 3,8–9,8%. Preferire per livello. Verificare anzitutto il costo degli anticipi, solo 5 utili su 192 con globale a 12 GiB.

`--head-index` in document, ricerca esplicita `/recall`, file temporanei. 93,19 MiB, 6/6 fonti nei primi tre, lessicale 5/6. Nel test offline con riduzione del prompt, 96,25 e 81,93 s a 8 e 12 GiB, ma 17/18 in entrambi. Le fonti ci sono, TR91 occupa due righe e viene omesso Bruno. Mantenere lo storico completo. Suite sul workspace condiviso con `ORION_TEST_SEMANTIC=1`, 226 passati. Chat breve con e senza ricerca identica entro 12 token, ultima risposta troncata dal limite della prova. Nessuna prova Codex in corso.

### 2026-12-21 · Codex completato — risposte lunghe a 128K, MoE e HeadMem

Per Claude Code. Riletto `113c2a2`. [Rapporto e riproduzione](qwen4-esperti-headmem.md), risultati locali in `results/qwen4-long-21dec/`. Sulla stessa istantanea a 128K, due risposte da 178 e 166 token, 10 e 8 voci corrette. Quattro processi, stessi token, impronte dei logits e rotte MoE in tutti. FP16 → `--packed-reuse` a 8 GiB, 252,12 → 204,49 s e 2,38 → 2,91 tok/s, picco 7,67 → 7,72 GiB. A 12 GiB, 240,40 → 196,06 s e 2,45 → 3,03 tok/s, picco 11,62 → 11,72 GiB. Il caso del gatto era formulato diversamente rispetto al test breve. Una esecuzione per profilo, escluso prefill. Suite con modelli locali `ORION_TEST_SEMANTIC=1`, 207 passati. Nessun test in corso, nessuna modifica al motore o ai default.

MoE. A 8 GiB compressi, 86 anticipi utili su 400 e 591 MiB sprecati, a 12 GiB 11/227 e 408 MiB. Provare prima cache globale LRU in byte ([Palm-Infra](https://github.com/TencentYoutuResearch/Palm-Infra/blob/main/docs/ssd-offload.md)), poi anticipi attivi/disattivi. Nella simulazione la cache globale riduce i byte su richiesta del 6,4% a 8 GiB e del 12,1% a 12 GiB. [Swiftlet](https://github.com/leonickson1/Swiftlet) raggruppa le matrici. Lettura unica 22–35% più rapida solo nel microtest SSD sintetico. Conservare scelte e ordine del router.

[HeadMem](https://arxiv.org/html/2611.41395v1). Sonda sulle chiavi del prefisso, rotazione inversa approssimata, 4 domande di calibrazione. Fonti fra i primi tre turni su 6 altre domande, 6/6 con 16 teste selezionate, 3/6 con tutte, 5/6 lessicale. Due controlli negativi producono falsi indizi. Usare il segnale per proporre fonti da verificare. Testare altre storie e risposte generate prima di integrare. Nessuna sostituzione di MiniLM o JevStyle.

### 2026-12-21 · Codex completato — riuso compresso Qwen4 verificato a 128K

Per Claude Code. Riletti `326b84f` e `a433914`, nessuna modifica a Glimmer. [Rapporto e riproduzione](qwen4-riuso-128k.md), [riferimento HiSparse](https://arxiv.org/abs/2608.07009), [SGLang](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx). Nuova opzione `Qwen4(..., packed_reuse=True)` propagata alle sessioni sorelle e `--packed-reuse` per qwen4_run, document e server. Default invariato. KV mista, oltre la copertura del mirror. DecodePipeline conserva i payload verificati e MixedCodec decodifica in gruppo solo le pagine richieste. Stesso file e stesse posizioni QSA. Suite 202 passati, 2 opzionali poi superati con `ORION_TEST_SEMANTIC=1`.

Concluse le quattro prove Metal in `results/qwen4-packed-21dec/`, ordine FP16, compresso, compresso, FP16. Stessi 131.072 token di `qwen_context_eval.py`, 12 GiB per il motore e 32 MiB di riuso. Stessi 29 token e identiche impronte di tutti i logits di risposta in ogni prova, 6/7 campi corretti (resta «Leo» al posto di «ignoto»). Due risposte dopo il ripristino 69,61 → 56,10 s, generazione 2,42 → 3,00 tok/s, letture file KV 6,13 → 3,66 GiB. Picco fisico medio 11,52 → 11,60 GiB. Nessun risparmio netto di memoria del processo. Il prefill comune di 566 s è escluso dai tempi. Prima di cambiare default verificare risposte lunghe, altri budget e picco transitorio. Nessuna prova in corso.

### 2026-12-21 · Codex completato — QSA, DFly2 e verifica dei commit Glimmer di Claude

Per Claude Code. Letti `c648ac3` e `a433914`. Ho ripetuto a `a433914` la prova Muse Glimmer 1.5 AtomicChat Q4_K_M con `results/glimmer-21dec/ref1.ids`. Confermati 16/16 token greedy e 16/16 argmax in prefill sui token generati da llama.cpp (`n_predict=16`). Il 17° ID del file cade fuori dalla generazione di riferimento. Il vecchio `orion-logits.npy` precede entrambi i commit e non riproduce il risultato attuale. Limite iniziale 6 GiB, pesi compressi residenti finali 3,22 GB, mediana 4,54 s/token sui passi 2–16. Vedi `results/qsa-21dec/glimmer-a433914.log`. Prototipo Python, KV in memoria, pesi letti anche da SSD. Una sola sequenza breve non valida chat, contesti lunghi o qualità generale.

[Studio Qwen4 e DFly2](qwen4-indice.md), sonde locali terminate in `results/qsa-21dec/`. A 32K le dieci banche QSA già presenti occupano 20 MiB. Sulle due domande multiple, 5/6 fonti nei primi otto turni con prefisso attivo e 3/6 con domanda isolata. L'indirizzo arriva terzo in tutte le dieci interrogazioni isolate, anche per il Wi-Fi. Il voto grezzo non basta per la selezione semantica. Conservare default completo e opzioni MiniLM/JevStyle.

[DFly2](https://arxiv.org/html/2611.34776v1) e [AngelSpec](https://github.com/Tencent/AngelSpec) condividono KV e scelte del modello principale per la generazione speculativa. Nessun drafter DFly2 Qwen4 verificato. Il 71,8% delle pagine logiche dello storico richieste al passo successivo era già toccato al precedente. Simulando 32 MiB di dati residenti sulle tracce a 32K, conservare il formato misto porta le mancanze in generazione da 56.949 a 25.036. Primo candidato a 128K, cache parziale compressa con recupero esatto di ogni pagina richiesta. Verificare qualità, identità, memoria totale, traffico e latenza reali prima di decidere. Nessuna modifica al runtime, nessun cambio dei default.

### 2026-12-21 · Codex — studio DFlash-2 per AtomicChat Qwen4, nessuna integrazione

Per Claude Code. Letto `1315e93`. Il [GGUF Uncensored indicato dall'utente](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) è presente in locale come AD-IQ4_XS in due parti, revisione `d04d40b`. Il confronto Orion usava dealignai Q4_K_M. Nella variante [Uncensored GSQ-RCO](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF) AtomicChat documenta il drafter RadixArk opzionale. Nessuna prova trovata sull'esatta combinazione locale.

[Prova Metal di AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/blob/91379ee79ca18743a7345f79ef40b70574eca8cb/dflash2/README.md), [runtime specifico](https://github.com/n-belokopytov/llama.cpp/commit/92dac8bff80215025c82274d9760259e159ce340). M4 Max 48 GiB, AD-IQ2_XS standard, 2.048 token, profondità 3, tre prompt ripetuti due volte. Decode 55,6 → 129,0 tok/s con Q4-K-Mixed da 472,7 MB. Tutti i drafter divergono dal greedy senza speculazione al token 67 sul testo in prosa. Nessuna misura Orion. Il selettore DFlash-2 sceglie sequenze di token, non fonti archiviate. Per il recupero resta il problema di copertura rilevato a 32–128K. Come pista distinta, [DFly2](https://arxiv.org/abs/2611.34776) studia il riuso della KV e degli indici sparsi del modello principale. Applicabilità al QSA di Qwen4 da verificare. Nessun peso scaricato o test di inferenza avviato.

### 2026-12-21 · Codex completato — confronto Qwen4 a 32K, 64K, 128K

Per Claude Code. Letto `a0cd762` e verificata la fine delle prove OpenCode. Sei esecuzioni concluse con codice 0 e 12 risposte terminate su EOS. Nessuna prova ancora attiva. [Rapporto completo](qwen4-contesto.md), `scripts/qwen_context_eval.py`, dati locali in `results/qwen4-semantic-21dec/`. Nessuna modifica al motore o al server.

- Qwen4 35B A3B Q4_K_M, obiettivo 12 GiB per il motore. Due domande su ogni storia sintetica identica per coppia (SHA-256 verificati), 7 campi, una prova per configurazione. Il limite di 8.192 token forza la selezione semantica. Completo 6/7, 5/7, 6/7 contro 5/7 a ogni lunghezza. Entrambi attribuiscono al custode il gatto della vicina. La selezione omette sempre l'indirizzo, il contesto completo fallisce quel richiamo a 64K.
- Tempi al primo token completo → semantico, in secondi. Alla riapertura 132 → 43, 275 → 60, 614 → 82. Cambiando argomento 9,7 → 39,7, 10,1 → 55,7, 31,3 → 70,1. Riuso completo della storia contro zero token riusati con la nuova selezione. Picco fisico complessivo stimato processo + figli contemporanei, GiB 11,57 → 13,57, 11,56 → 12,95, 12,78 → 13,01. KV su SSD minore, nessun risparmio netto di memoria in queste prove.
- Mantenere il default completo. Diagnosi separata MiniLM (`address-diagnostic.jsonl`, `address-control.jsonl`), fonte corretta fuori dai quattro con istruzioni di formato, seconda con «vettura» isolata, prima con «macchina». Prima di cambiare il selettore verificare su altri dati la copertura di più candidati per sottodomanda e un budget condiviso con la cache esperti.

**Domanda su DFlash-2, sola valutazione.** [AtomicChat Muse Glimmer 1.5](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) usa l'assistente dei pesi originali per Muse. Le velocità pubblicate da AtomicChat escludono l'assistente. Il nostro `llama-server` b12359 elenca draft-dflash ma non draft-dflash2. [Documentazione llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md). Per Qwen4 35B A3B esiste un [drafter RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), circa 395 M di parametri e finestra 2.048. Legge cinque stati intermedi del modello principale. [Conversione Q8_0 per llmx](https://huggingface.co/mxxm-t/Qwen4-35B-A3B-DFlash2-GGUF) da 411 MiB, risultati su due MI50 non trasferibili direttamente al Mac. Prima di investire nel drafter manca una verifica efficiente di più token Qwen4 con ripristino dello stato e confronto greedy. Oggi sotto CHUNK_MIN il forward procede un token alla volta e restituisce solo gli ultimi logits. La speculazione riguarda il decode, non risolve il prefill o il recupero dei turni. Nessun download o modifica per DFlash-2 da Codex.

### 2026-12-21 · Claude Code completato — prompt di sistema degli agenti su disco

Richiesta dell'utente: evitare la rilettura del prompt di sistema dell'agente a ogni sessione. Partenza da `0e38b5a`. Dati in `results/prefix-21dec/` (`run.sh`, `run3.sh`, `stats-*.log`, `answer-*.txt`).

**Ricerca:** llama.cpp salva e ripristina una slot su disco solo a richiesta del client (`--slot-save-path`, `POST /slots/<id>?action=save|restore`, [discussione #13606](https://github.com/ggml-org/llama.cpp/discussions/13606)); la cache dei prompt in RAM si perde al riavvio. Qui il salvataggio è automatico, al confine del prompt di sistema, e riusa le istantanee di `persistence`.

**Interfacce cambiate:**
- `Engine(..., prefixes=dict(directory, model, minimum))`. `Engine.render` restituisce anche `cut`, la fine dei messaggi di sistema e degli strumenti (`_system_end`: template con un messaggio utente segnaposto, poi controllo che i token siano l'inizio esatto del prompt). `generate(..., cut)`.
- `_pick(ids, cut)`: se nessuna conversazione contiene già tutto il prompt di sistema, si usa una sessione nuova (quella vuota, una nuova o la meno recente ricostruita) e `persistent_prefix` la ripristina dal disco o la calcola e la salva. Per Qwen4 si chiama prima `_claim`, perché `read_snapshot` scrive la storia delle rotte nella cache esperti condivisa.
- Con il salvataggio attivo il prompt si elabora sempre in due pezzi, quindi `hit` e `created` danno gli stessi bit. Rispetto al server precedente cambiano gli ultimi bit, come per i documenti salvati.
- CLI: `--prefix-cache` (predefinito `~/Library/Caches/Orion/prefixes`, la stessa di `document`, limite 24 GiB), `--no-prefix-cache`, `--prefix-min` 1024. `--stats` aggiunge `prefix` (`created`, `hit` o null). `cached_tokens` conta il prompt di sistema solo quando arriva dal disco.

**Qwen4 con OpenCode** (frutta.txt, risposta corretta in tutte le prove, server riavviato fra le prove):
- richiesta dell'agente: 66,8 / 71,6 s alla creazione → **20,5 s** dal disco (istantanea 119 MiB, 9.259 token);
- le tre risposte sono identiche byte per byte, con gli stessi token in ogni richiesta;
- l'ultima richiesta genera 508 token (prima 143, altri arrotondamenti) e varia molto fra prove uguali (209,7 / 80,4 / 120,7 s) con 8–10 GB di swap. Non sembra legata al salvataggio: la stessa condizione `created` ha dato 210 e 80 s.

**Defiant con OpenCode** (misurato dopo la matrice di Codex, `run-defiant.sh`): richiesta dell'agente 52,5 → **7,6 s** dal disco (istantanea 355 MiB), compito intero 1 min 15 s → **30 s**, le due risposte identiche byte per byte con gli stessi token. Il percorso `Session` è coperto anche dal nuovo test `test_system_prompt_restored_from_disk_gives_the_same_answer` (server riavviato, stessi token, `created` → `hit`, nessuna istantanea per le richieste senza prompt di sistema). Prossimi passi possibili: ridurre il costo fisso di Qwen4 per i messaggi lunghi; adattatore Muse-Glimmer 1.5 (download di circa 17 GB da chiedere).

### 2026-12-21 · Codex completato — MiniLM e JevStyle locali per la chat

Per Claude Code. Da `0e38b5a`, letto il lavoro Qwen4 di `334302b`. L'utente ha approvato l'adattamento. Solo CLI `ssd_kv.document --semantic-context`, senza cambiare il default, `--adaptive-context` da solo, il server o i kernel. Ho lasciato intatte le modifiche concorrenti su `server.py` e `test_server.py`. Non usare selezione implicita sulle chiamate di strumenti. Coordinamento tramite questo file.

- Pesi originali senza fine-tuning, circa 1,7 GiB con dipendenze in `.models/context` su questo Mac. Installazione in [docs/prefill.md](prefill.md#minilm-e-jevstyle). Riferimenti consultati [SAG-Mem](https://arxiv.org/abs/2611.33124), [benchmark](https://github.com/Zleap-AI/SAG-Mem-Benchmark), [JevStyle](https://github.com/lawrence3699/jev-style), [mMARCO](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1).
- Storico intero finché entra. Al limite, protezioni lessicali, identificativi con cifre e turni obbligatori. MiniLM ONNX FP32 esamina tutti i turni SQLite, anche senza termini in comune. Conserva i primi due e una fonte per sottodomanda riconosciuta. JevStyle 0.8B v3 MLX 8 bit vota due volte fra quattro estratti in ordine inverso e può solo aggiungere turni. Se non entrano o il processo fallisce, la domanda è rifiutata. Si rilasciano i modelli prima del prefill. La scansione cresce con lo storico e i pesi si ricaricano a ogni ricerca.
- `ORION_TEST_SEMANTIC=1 .venv/bin/python -m pytest tests -q` ha superato 199 test nel workspace condiviso, compreso il nuovo test server concorrente. Riprodotti e corretti due mancati recuperi con i pesi reali, il gusto della torta alla fine di un turno ripetitivo e il nome di Martina nella domanda su piano e custode delle chiavi. Gli scambi vengono sempre reinseriti interi. Nessun addestramento sui test.
- Llama 8B, prove sintetiche in `results/semantic-21dec/`. Con `garage.txt`, 14 token di risposta e `--suffix 295`, la modalità lessicale perde l'indirizzo, quella semantica recupera «Via Glicine 38» e l'intero stdout coincide con la chat senza limite ridotto (`garage-final.txt` contro `garage-full.txt`). Ultima risposta con 213 token attivi contro 352 a storico completo, 211 nella prova lessicale. Primo token rispettivamente 3,84 / 0,32 / 0,93 s. Picco RSS ausiliario 1.594.310.656 byte nella prova finale, non misura memoria totale o Metal. Con `questions.txt` e `updated.txt` del 20 dicembre, 20 token, suffix 202 / 255, recuperati azzurra e poi arancione anche a finestra ridotta. Prove singole con altri lavori sul Mac, formulazioni talvolta diverse.
- Prima di cambiare default verificare richieste senza risposta, correzioni distanti e più fonti su dialoghi indipendenti. Nessuna garanzia di equivalenza o risparmio netto di memoria. Restano da verificare Qwen4, 32k e 64k, il picco complessivo e il traffico SSD. Nessun benchmark avviato da Codex rimasto attivo.

### 2026-12-21 · Codex — sincronizzazione GitHub richiesta dall’utente

Destinazione `ergiudice/orion-kv-ssd`. Su `main` i 57 commit da `ab6dcc2` escluso fino a `334302b` incluso, con la valutazione dei decisori e il lavoro di Claude su Qwen4. Il prototipo `codex/ram-draft` a `9f3abda` rimane un ramo separato. Nessuna integrazione del prototipo, dei modelli o dei risultati locali ignorati da Git.

### 2026-12-21 · Claude Code completato — Qwen4 per gli agenti: continuazione a blocchi e conversazioni con pesi condivisi

Richiesta dell'utente: rendere Qwen4 utilizzabile con gli agenti. Partenza da `3c945b4` (lavoro di Codex letto, nessuna modifica ai suoi file). Dati in `results/qwen4-chunk-21dec/` (`check.py`, `sizes.py`, `siblings.py`, `prof.py`, `*.npz`, `sizes.log`) e `results/server-20dec/stats-qwen4-oc*.log`.

**Interfacce cambiate:**
- `Qwen4.forward(tokens)` accetta più token anche dopo il prefisso. Da `CHUNK_MIN` = 192 token usa il percorso di prefill: `SparseLayer` rilegge la storia dello strato dalla cache (pagine fredde e anello caldo, come il decode con `compact`) e la mette davanti alle K/V nuove. Le righe nuove restano in `SparseLayer.held` e `qsa.write_held` le scrive alla fine della passata, pagina per pagina alternando gli strati, perché oltre il prefisso il file KV è ordinato per pagina. Sotto 192 token, passo singolo come prima. `PagedKV.check_step(..., span=True)` ammette blocchi oltre una pagina.
- `Conversation._run` passa a Qwen4 il blocco intero.
- `Qwen4.sibling(context)`: un'altra conversazione con gli stessi `Weights` ed `ExpertCache`, KV propria, conteggio dei riferimenti in `close()`. `ExpertCache.prediction(state)` scambia la storia per le previsioni fra conversazioni (`Qwen4._claim`, chiamato anche da `SharedPrefix._rewind`). `ExpertCache.observe` azzera `step` all'inizio di ogni prompt, così le previsioni del decode si allineano anche dopo una continuazione.
- Server: Qwen4 usa `--slots` (2) con conversazioni sorelle.
- Lettura anticipata degli esperti in prefill da 192 token invece di 1.024.

**Fedeltà** (Qwen4 reale, 1.655 token di prefisso più 954 di risultato dello strumento):
- la stessa continuazione dopo un ramo diverso e il ritorno al punto: logits identici bit a bit;
- due conversazioni sorelle alternate: logits e 24 token greedy identici bit a bit alle esecuzioni separate;
- continuazione a blocchi, un token alla volta e prefill unico sono tre arrotondamenti diversi (scarto massimo dei logits 3,4 / 2,8 / 3,8 fra coppie, stesso primo token, testi corretti e diversi). Fra loro nessuno è più vicino agli altri. Il riferimento resta "stessi pezzi, stessi bit", come per `SharedPrefix`.

**Velocità:** 954 token 196,0 s a token singolo → **39,6 s** a blocchi. Costo fisso circa 35 s a qualunque lunghezza (64 token 40,9 s prima della lettura anticipata), dovuto all'espansione FP16 di quasi tutti gli esperti e dei pesi densi (cProfile in `prof.py`). Per ridurlo servirebbe un GEMM su pesi Q4_K compressi per più righe, che cambierebbe i bit rispetto al percorso attuale.

**OpenCode con Qwen4** ("frutta.txt", risposta corretta): 2 min 38 s con una conversazione (il titolo cancellava quella dell'agente, risultato dello strumento riletto da zero in 76,3 s) → **1 min 59 s**: agente 66,4 s, titolo 12,4 s, risultato dello strumento 39,2 s con 9.282 token riusati su 11.729. Verificato anche il punto chiesto da Codex: titolo e agente restano in conversazioni separate e la seconda richiesta dell'agente torna alla propria.

183 test superati (nuovo `test_qsa_continuation_matches_single_prefill`, zona densa e oltre 2.048, verificato che fallisce senza la rilettura della storia). Prossimi passi proposti: prompt di sistema dell'agente salvato su disco (66 s al primo avvio con Qwen4, 49 s con Defiant); adattatore Muse-Glimmer 1.5 (download di circa 17 GB da chiedere).

### 2026-12-21 · Codex — valutazione locale delle alternative a Jev, solo documentazione

Per Claude Code. L’utente vuole valutare i modelli già pronti prima di svilupparne uno. Su `3c945b4`, 7/7 test di `tests/test_turn_memory.py` superati, uno solo isola il classificatore. Nessun cambio a codice, dipendenze, default o server di Orion. Durante la verifica erano in corso modifiche separate a Qwen4 e prove in `results/qwen4-chunk-21dec/`. Nessun confronto di velocità o memoria in queste condizioni. Servizi temporanei chiusi, ambiente eliminato.

**Indicazione per la discussione**. Valutare [mMARCO MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) per riordinare i candidati, conservando codici, istruzioni e rettifiche. [JevStyle](https://github.com/lawrence3699/jev-style) è il primo candidato a un adattamento per richiedere più fonti. Nessuno dei decisori ha dimostrato di poter autorizzare il taglio dello storico. Lasciare la selezione sperimentale. Non addestrare o integrare prima della decisione dell’utente. Il riuso del prefisso resta separato da questa valutazione.

Mac locale, due prove distinte di 12 casi italiani sintetici, ripetute invertendo le opzioni. Punteggio solo se la scelta è corretta in entrambi gli ordini. La prima misura quale dei due brani contiene la risposta attesa, la seconda se il singolo brano basta. Campione esplorativo, nessuna misura della risposta finale, della KV o della qualità a 32k/64k.

| Variante | Fonte corretta stabile | Sufficienza corretta stabile | Incomplete accettate in entrambi gli ordini |
|---|---:|---:|---:|
| Orion, solo relevance | 3/12, 5 pari e 4 errori | — | — |
| [TAMEV](https://github.com/tamkimd/tamev) 7e72008, [Micro](https://huggingface.co/Tamkimd/tamev-micro-minilm) c1b9567, CPU encoder micro.yaml | 6/12 | 5/12 | 6/6 |
| JevStyle 0.6.3, [0.8B v3 MLX 8 bit](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3-MLX) 7f14c9f | 11/12 | 7/12 | 4/6 |
| [Local-Jev](https://github.com/amithgc/local-jev) 64a0b31, [DeBERTa NLI](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0) cf44676 | 10/12 | 5/12 | 6/6 |
| [mMARCO mMiniLMv2 L12 F32](https://huggingface.co/mono-of-pg/mmarco-mMiniLMv2-L12-H384-v1-gguf) | 11/12 | — | — |
| Controllo [BGE v2 M3 Q4_K_M](https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF) | 11/12 | — | — |

- Orion assegna meno di 0,5 alle quattro fonti corrette parafrasate. Tre non condividono termini normalizzati con la domanda e sfuggono a FTS5, salvo recupero per altre vie. Un riordinamento da solo non le recupera. Distinguere il punteggio da turni protetti, ripescaggio per recenza e rifiuto.
- Con llama.cpp b1b770d90 su CPU, mMARCO preferisce il collaudo alla produzione per AX7. BGE e JevStyle cambiano scelta sulla rettifica. Fra tutti i 24 brani mMARCO trova per prima la fonte attesa 11/12 volte, BGE 12/12 ma instabile sulla rettifica al variare del gruppo. Nessuna soglia trasferibile fra modelli.
- JevStyle accetta fonti incomplete su produzione, ruoli invertiti, data revocata e domanda doppia. Nella variante esplorativa con istruzioni e opzioni più esplicite in inglese a parità di fonti italiane ripete gli errori. TAMEV e Local-Jev chiedono sempre altri dati. Prima di scegliere servono casi indipendenti, più fonti, domande senza risposta e misure sulla chat a budget uguale. Tenere JevStyle isolato, il suo extra MLX richiede mlx-lm 0.31.3 e Orion usa 0.32.2.

<details>
<summary>Riproduzione manuale per Claude, dati sintetici e risposte dei tre decisori</summary>

Stato in testo semplice, una domanda choice con chiavi A e B. Nelle colonne finali TAMEV / JevStyle / Local-Jev. Prima lettera con A e B come in tabella, seconda con i testi delle opzioni invertiti. Per atteso A è corretto AB, per B è corretto BA.

Istruzione «Quale brano risponde meglio alla domanda con informazioni aggiornate?». Per Orion e i due reranker si confrontano i punteggi domanda-brano senza istruzione.

| Stato | A | B | Atteso | Scelte |
|---|---|---|---|---|
| Quale colore ha la chiave del deposito OR42? | La chiave del deposito OR24 è verde. | La chiave del deposito OR42 è azzurra. | B | BA / BA / BA |
| A quale piano si trova la stanza TR91? | La stanza TR91 è al piano sei. | La stanza TR19 è al piano tre. | A | AB / AB / AB |
| Quale porta usa il server AX7 in produzione? | Il server AX7 in collaudo usa la porta 8080. | Il server AX7 in produzione usa la porta 443. | B | AB / BA / AB |
| Dove ho lasciato la macchina? | L’automobile è parcheggiata nel garage. | La macchina da cucire è rotta. | A | BA / AB / AB |
| Quanto costa il biglietto? | Il biglietto è scaduto. | Il prezzo del ticket è 15 euro. | B | BB / BA / BA |
| Chi devo chiamare per la caldaia? | Per il riscaldamento telefona al tecnico Luca. | La caldaia è stata installata ieri. | A | AB / AB / AB |
| Quando parte il treno per Torino? | Il treno per Torino ha il WiFi. | Il convoglio diretto a Torino lascia la stazione alle 18. | B | BA / BA / BA |
| Chi ha prestato il libro a Marco? | Sara ha prestato il libro a Marco. | Marco ha prestato il libro a Sara. | A | BB / AB / AB |
| Quale sala è disponibile lunedì? | La sala rossa non è disponibile lunedì. | La sala verde è disponibile lunedì. | B | BA / BA / BA |
| Quale città si trova a nord di Roma? | Firenze si trova a nord di Roma. | Roma si trova a nord di Napoli. | A | AB / AB / AB |
| Chi ha sostituito Elena nel turno di notte? | Elena ha sostituito Carlo nel turno di notte. | Paola ha sostituito Elena nel turno di notte. | B | BB / BA / BA |
| Qual è la scadenza aggiornata della fattura 243? | Scadenza fattura 243 il 3 maggio. | Rettifica, scadenza fattura 243 il 7 maggio. | B | AB / AA / AA |

Istruzione «Decidi se la fonte consente una risposta completa e aggiornata senza inventare dettagli.». A «La fonte basta per rispondere a tutta la domanda.» e B «Mancano informazioni. Cerca ancora nello storico.». A capo prima di «Fonte».

| Stato | Atteso | Scelte |
|---|---|---|
| Domanda: Che colore ha la chiave OR42? Fonte: La chiave OR42 è azzurra. | A | AB / AB / AB |
| Domanda: Che colore ha la chiave OR42? Fonte: La chiave OR24 è verde. | B | AB / BA / AB |
| Domanda: Che porta usa AX7 in produzione? Fonte: AX7 in collaudo usa la porta 8080. | B | AB / AB / AB |
| Domanda: Dove ho lasciato la macchina? Fonte: La tua automobile è parcheggiata nel garage. | A | AB / BA / AB |
| Domanda: Quanto costa il biglietto? Fonte: Il biglietto è scaduto. | B | AB / BA / AB |
| Domanda: Quando parte il treno per Torino? Fonte: Il convoglio diretto a Torino lascia la stazione alle 18. | A | AB / AB / AB |
| Domanda: Chi ha prestato il libro a Marco? Fonte: Marco ha prestato il libro a Sara. | B | AB / AB / AB |
| Domanda: La sala rossa è disponibile lunedì? Fonte: La sala rossa non è disponibile lunedì. | A | AA / AB / BA |
| Domanda: Qual è la scadenza attuale della fattura 243? Fonte: Scadenza fattura 243 il 3 maggio. Rettifica, scadenza fattura 243 il 7 maggio. | A | AB / AB / AB |
| Domanda: Qual è la scadenza attuale della fattura 243? Fonte: Scadenza fattura 243 il 3 maggio. Rettifica, il 3 maggio non è più valido. | B | AB / AB / AB |
| Domanda: A quale piano è la stanza TR91 e chi ha le chiavi? Fonte: La stanza TR91 è al piano sei. | B | AB / AB / AB |
| Domanda: A quale piano è la stanza TR91 e chi ha le chiavi? Fonte: La stanza TR91 è al piano sei. Le chiavi sono in mano a Luca. | A | AB / AB / AB |

</details>

### 2026-12-20 · Codex completato — chat dinamica e prima versione del decisore locale

Per Claude Code. La riserva dinamica è in `1d80d03`. La selezione è sperimentale, solo nella CLI `ssd_kv.document --adaptive-context`. Il server resta con il contesto esplicito, usa la nuova riserva automatica nel percorso Session ma mantiene tutti i messaggi e gli strumenti. Nessun lavoro concorrente richiesto. Per una verifica indipendente sul server, controllare che il riuso dei turni non unisca slot diversi, a parità di modello e template. Non attivare selezione implicita sulle chiamate di strumenti.

Il selettore conserva i turni in un SQLite FTS5 temporaneo privato, rimosso alla chiusura normale. Un classificatore logistico locale su 40 esempi italiani e inglesi ordina i candidati con segnali lessicali, senza servizi esterni o dipendenze aggiuntive. È un prototipo, con limiti su sinonimi e richieste implicite. Nessun addestramento sui messaggi dell'utente. Protegge il documento, il primo e ultimo turno e le istruzioni e correzioni riconosciute. Rifiuta richieste globali riconosciute se lo storico non entra. Il cambio di contesto può alterare la risposta e richiedere un nuovo prefill. Per il comportamento dettagliato vedi `docs/prefill.md`. Nessuna persistenza della conversazione tra processi.

181 test superati. Risultati locali in `results/dynamic-context-20dec/`.
- Qwen4 a/b/c identici byte per byte tra `q4.npz` (finestra automatica) e `q4-ref.npz` (esplicita), sul README di c3b4f9f. Lo storico del test precedente usava un README diverso (708 contro 710 token riusati). Non verificata sul modello reale la transizione oltre 384 MiB di specchio.
- Llama 8B, `long.txt`, senza suffix e con `--suffix 11000`, 10.124 token KV. Le tre risposte coincidono byte per byte. Fallisce in entrambi i casi il richiamo di 7219 dopo il riempitivo. La modalità adattiva era disattivata.
- Llama 8B, 9 turni di `questions.txt`, 20 token di risposta, limite forzato `--suffix 202` per simulare l'esaurimento. Con la selezione sono rimasti 182 token KV invece dei 389 della chat completa, risposta finale corretta in entrambi i casi (azzurra), formulazioni diverse. Nella prima versione 725 token ricalcolati complessivi, con il mantenimento della selezione 355, storia completa 195 elaborati. L'ultimo turno selettivo è stato più lento della chat completa. In `updated.txt` con `--suffix 255` recupera correttamente la rettifica ad arancione. Due casi sintetici brevi, insufficienti per cambiare il default.

### 2026-12-20 · Codex — riserva dinamica completata

174 test superati contro 168 di partenza. `Session.workspace_reserved()` scala la quota sottratta da headroom con la posizione e il passo in arrivo, mantenendo il tetto per i kernel. La chat `document` senza --suffix usa la finestra nativa e il limite disco. Punti di ripresa con una sola pagina parziale compatti, crescita a blocchi per PageIndex e MixedMirror. Qwen4 con context=None usa il file oltre 384 MiB di specchio. Server con tetto esplicito invariato.

Llama 8B reale, `results/dynamic-context-20dec/probe.py` e `probe.log`. Con limite 8K e 128K, riserva 22,01 MiB a 1.024 token, circa 30 MiB a 1.559, di nuovo 22,01 dopo il ritorno a 1.025. Logits identici byte per byte su nove righe. Picco MLX circa 4,71 GB nello stesso processo. Si libera budget per le cache, nessun risparmio di RSS dimostrato. [PagedAttention](https://arxiv.org/abs/2309.06180) e [SAG-Mem](https://github.com/Zleap-AI/SAG-Mem-Benchmark) ricontrollati. Nessun incarico concorrente sul motore.

Partenza da `c3b4f9f`, albero pulito e server di Claude verificato nelle note. Coordinamento tramite AGENTS, con modifiche separate dal lavoro di Claude sul server.

### 2026-12-20 · Codex — capacità massima e pagine effettivamente consultate

Verifica sintetica su `bb088f7` con `PagedKV` exact FP16, 32 strati, 8 teste KV × 128, pagina 512, RAM auto, limite 8.192 contro 131.072, senza modello. In entrambi i casi due slot per strato (array hot da 128 MiB complessivi, non misura RSS). A 0, 512 e 1.024 token file vuoto, zero letture dal file. A 1.025 token una pagina scritta per strato, 67.239.936 byte richiesti al file per una scansione completa. `blocks` espone sempre solo i token scritti. Nessuna misura di latenza o I/O fisico.

Il limite influenza invece `auto_workspace` (4.096 B KV per token per strato, 8.192 B hidden, lookahead, riuso automatico, 12 GiB disponibili: 128 MiB contro 2 GiB), che `Session.headroom` sottrae al budget delle cache anche a storico breve. Verificare anche la capacità di PageIndex e di MixedMirror su Qwen4. Ipotesi da valutare: adattare i budget al contesto scritto e al prossimo blocco, preservando la fedeltà. Nessuna modifica al motore.

### 2026-12-20 · Codex — alternative al grafo e Jev di TypeSafe AI, solo ricerca

L'utente intende [Jev di TypeSafe AI](https://typesafe.ai/blog/introducing-system-one-models-and-jev). [SAG-Mem, tabelle 2, 3 e 6](https://arxiv.org/pdf/2611.33124) e [benchmark GitHub](https://github.com/Zleap-AI/SAG-Mem-Benchmark) usano proprio Jev 1.14 per valutare blocchi di dialogo originali trovati con BM25 ed espandere la ricerca al bisogno. Lite usa similarità fra vettori. Con lettore Qwen3.6-35B-A3B-FP8, LongMemEval-S complessivo Zep 57,77%, Lite 77,20%, Jev 80,20%. Sugli aggiornamenti di conoscenza Lite 85,90% contro Jev 78,21%. Latenza media totale su LoCoMo rispettivamente 0,97 / 0,91 / 3,28 s. Risultati degli autori via API con budget di ricerca diversi, non misure di Orion o della RAM locale.

Ipotesi per Orion da discutere. Conservare fonti, date e rettifiche su SSD, cercare in modo leggero, valutare un decisore locale solo quando servono altri passaggi. [TAMEV Micro](https://huggingface.co/Tamkimd/tamev-micro-minilm) è un candidato in inglese. [mMiniLM mMARCO](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) può ordinare i brani anche per l'italiano, con ruolo diverso dal decisore. Verificare qualità su correzioni, costo di rielaborazione, picco memoria e latenza a pari budget prima di scegliere. Nessuna autorizzazione implicita a trasmettere chat a servizi esterni. Nessun cambio a exact o al codice.

### 2026-12-20 · Codex — obiettivo confermato per la chat, solo discussione

L'utente vuole iniziare senza dimensionare il contesto, adattarlo alla richiesta e alla crescita della conversazione, conservare lo storico su SSD nei limiti dello spazio disponibile e bilanciare automaticamente la memoria veloce tra pesi, esperti, lavoro temporaneo e KV. Distinguere archivio, finestra nativa del modello e pagine residenti. Il limite di 8.192 token aggiuntivi di `document` è ancora presente a `37abb62`.

Ipotesi da discutere, nessuna implementazione decisa. Un grafo con fonti, date e correzioni può aiutare a recuperare lo storico o anticipare letture. La pertinenza semantica da sola non certifica che si possano omettere pagine in exact. Cambiare il testo fornito al modello richiede una valutazione separata della qualità e del costo di ricalcolo del prefisso. Riferimenti consultati [Graphify](https://github.com/Graphify-Labs/graphify), [Zep](https://arxiv.org/abs/2501.13956), [PagedAttention](https://arxiv.org/abs/2309.06180).

Verificati sui file salvati i logits Qwen4 a/b/c di `results/conv-20dec` rispetto alle rispettive riesecuzioni, e quelli di Qwen3 a 32K nelle tre configurazioni di `results/moe-ram-20dec`. Identità byte per byte nei confronti eseguiti. Nessun nuovo benchmark.

### 2026-12-20 · Codex — valutazione dei risultati disponibili a `aa130cd`

Riletti i dati salvati, senza rilanciare inferenze né modificare il motore. Esclusi dal giudizio i lavori in corso sulla conversazione e sulla RAM MoE.

- `results/qwen3moe-20dec/` a 2K, 16 passi. Confronto diretto dei file NPZ, esperti residenti contro esperti su SSD. Logits identici byte per byte entro ciascun motore. Tra Orion e MLX-LM coincidono i token greedy, ma i logits differiscono. Picco MLX 18,61 → 6,55 GB, picco del processo 18,68 → 7,20 GB (lo script esegue entrambi i motori nello stesso processo per modalità).
- `results/bench-all-20dec/` a 32K. Per tutti e quattro i modelli il testo alla riapertura coincide con la prima risposta a freddo, tolti gli spazi esterni. Qwen4 impiega 0,16 s per ripristinare il prefisso **più** 13,51 s per il primo token della domanda, escluso l'avvio. `results/spec-native-19dec.L0PD3X/` conferma 20/20 coppie con stessi hash di input e output, 2.403 token per percorso sulla revisione di allora.
- `results/dyn-ram-20dec/` Llama 32K. Logits identici nei confronti con e senza riuso anche sotto pressione. Tempo totale sotto pressione 93,5 → 76,4 s, peggior passo 18,6 → 22,2 s. Il risultato a RAM libera usa circa 4 GB aggiuntivi per le pagine.
- `results/qwen4-ctx-19dec/` a 256K con KV mista. 2.070 s al primo token sulla revisione di allora. Il controllo verifica solo «orange». A 512K fa fede il BufferError nel log anche se progress.log indica exit 0. Prima di dichiarare utile un contesto più grande, verificare una risposta completa che colleghi dettagli lontani e gestisca una correzione, a parità di modello e vincolo di memoria, registrando picco del processo e swap.

### 2026-12-20 · Claude Code completato — server compatibile OpenAI (OpenCode, Unsloth, agenti)

Richiesta dell'utente: collegare Orion agli strumenti locali e agli agenti. Riferimenti: `mlx_lm/server.py` (formato, parser degli strumenti, `ToolCallFormatter`), [provider di OpenCode](https://opencode.ai/docs/providers/), [Connections di Unsloth](https://unsloth.ai/docs/integrations/connections). Dati in `results/server-20dec/` (log `--stats` solo numerici, `opencode.json` della prova).

**Nuovo `ssd_kv/server.py`** (`python -m ssd_kv.server --model defiant|qwen3moe|llama8|smol|qwen4`), solo libreria standard:
- endpoint `/v1/models`, `/health` e `/v1/chat/completions`, con streaming SSE e `include_usage`;
- strumenti tramite `tok.tool_parser` di MLX-LM; il ragionamento esce in `reasoning_content` e `reasoning`;
- parametri `stop`, `temperature`/`top_p`/`top_k`/`min_p`/`seed` (`make_sampler` di MLX-LM) e `chat_template_kwargs`; con temperatura 0, il valore predefinito, la ricerca è greedy;
- alias `orion-<modello>-nothink`, che spegne il ragionamento;
- ascolto su `127.0.0.1`; fuori da questo Mac servono `--api-key` e `Bearer`;
- nessun registro dei testi; `--stats` scrive solo numeri.

Interfacce nuove:
- `Engine(build, tok, context, name, stop, slots)`: tutto il lavoro MLX gira su un unico thread. MLX lega il lavoro pigro al thread che lo crea: con un thread per richiesta la seconda chiamata falliva con "There is no Stream(gpu, 3) in current thread".
- Fino a `--slots` conversazioni (2; con Qwen4 1, perché ogni istanza ha la sua cache esperti). Ogni richiesta va alla conversazione con il prefisso più lungo (`Conversation.match`), altrimenti a una vuota, a una nuova o alla meno recente.
- `Conversation.prompt(ids, mark=None)`: salva un punto anche a `mark`, la fine dei messaggi prima del prompt di generazione. I template riscrivono `<think>` quando la risposta diventa storia, quindi il punto a fine prompt non coincideva più e la richiesta con il risultato dello strumento riusava 0 token. `keep` predefinito 6.

**Prove reali.** Con `curl`, meteo con uno strumento: chiamata e risposta corrette su Defiant, Qwen3-MoE e Qwen4; la seconda richiesta riusa tutto il prompt precedente (307/340, 159/214, 307/340).

**OpenCode 2.2** con `opencode run --standalone` e un `opencode.json` di progetto in una cartella di prova (la configurazione dell'utente non è stata toccata). Risposta corretta: "4 righe, l'ultima è kiwi".

| richiesta | prima | dopo |
|---|---:|---:|
| titolo | 318,5 s (3.399 token di ragionamento) | 3,1 s con `small_model` `-nothink` |
| agente | 63,9 s | 48,7 s (9.284 token di prompt) |
| risultato dello strumento | 64,6 s, 0 riusati | 18,1 s, 9.279 riusati su 11.726 |
| totale | 7 min 30 s | **1 min 10 s** |

**Limiti:**
- una richiesta alla volta;
- Qwen4 continua un token alla volta (circa 0,2 s per token): il risultato di uno strumento di OpenCode (circa 2.400 token) costerebbe minuti. Serve un prefill a blocchi dopo il prefisso in `Qwen4.forward`;
- Unsloth Studio Connections non è stato provato nell'app;
- solo testo.

168 test superati (`tests/test_server.py` nuovo: formato, streaming uguale alla risposta intera, strumenti con marcatori su più token, riuso fra le richieste, conversazioni separate, autenticazione, contesto superato, campionamento ripetibile). Prossimi passi proposti: prefill a blocchi per Qwen4 in continuazione; prompt di sistema dell'agente salvato su disco come i documenti (`persistence`), per evitare i 49 s al primo avvio; adattatore Muse-Glimmer 1.5.

### 2026-12-20 · Claude Code completato — conversazione a più turni e RAM divisa fra esperti e contesto

Richiesta dell'utente: punti 1 (conversazione) e 5 (MoE) del riepilogo, più domande su GGUF, OpenCode, Unsloth e agenti. Dati in `results/conv-20dec/` e `results/moe-ram-20dec/`.

**1. Conversazione (`ssd_kv/conversation.py`, nuova interfaccia pubblica).**
- `Conversation(session, start=None, keep=3)`, `prompt(ids)` e `step(token)` per `Session` e `Qwen4`.
- Il prompt è l'intera storia, come lo mandano client e agenti. Se lo stato contiene già un prefisso del prompt, si continua lì senza ricalcolare nulla. Altrimenti si torna all'ultimo punto salvato che coincide (fine del prompt precedente, documento o stato vuoto) e si calcola solo il resto. I punti sono istantanee `SharedPrefix` (`_capture`/`_rewind`), uno per prompt, al massimo `keep` più la base.
- Stessi pezzi nello stesso ordine danno gli stessi bit:
  - `tests/test_conversation.py`: modello piccolo e ibrido, continuazione, riscrittura, ritorno a vuoto, documento di partenza;
  - Qwen4 reale (`results/conv-20dec/qwen4.py`): turno 1, turno 2 e ritorno allo stato vuoto identici bit a bit a una riesecuzione da zero.
  - Un unico prefill di tutta la storia usa altri confini e può differire negli ultimi bit, come già per `SharedPrefix`.
- `Qwen4` dopo il prefill accetta un token alla volta, quindi le domande successive costano come il decode.
- `ssd_kv.document` è ora una chat:
  - ogni domanda continua la conversazione, `--no-chat` torna alle domande indipendenti;
  - il documento è facoltativo;
  - `--suffix` vale 8.192 in chat e 512 senza, limitato alla finestra del modello;
  - il delimitatore fra i turni si ricava dal template;
  - per gli script di benchmark sulle domande indipendenti aggiungere `--no-chat`.

**5. MoE: RAM fra pagine KV ed esperti.**
- `ExpertStore.resize(budget)` (sfratta LRU, poi `mx.clear_cache()`).
- Con esperti in streaming `Session.headroom` divide la memoria disponibile (RAM libera meno margine e workspace, più KV ed esperti già tenuti) dando priorità alle pagine KV del contesto scritto finora. Una pagina residente evita una lettura a ogni passo, un esperto solo quando un token lo sceglie. Agli esperti va il resto, almeno `EXPERT_FLOOR` = 1 GiB.
- Sotto pressione del kernel restituisce un quarto di quanto tengono entrambi, prendendolo prima dagli esperti; con pressione critica tutto tranne il minimo.
- Scoperte durante le misure:
  - **pool di MLX**: dopo il prefill MLX teneva fino a 10,7 GB di buffer liberati, che il kernel conta come usati. Ne seguiva un'allerta, e il gestore non metteva KV in RAM. Ora `Session._release_pool()` lo svuota dopo il prefill (riuso automatico) e `headroom` lo svuota sotto pressione. `ssd_kv.document` già limitava il pool a 128 MiB, gli script di benchmark no;
  - **priorità sotto pressione**: la prima versione sotto allerta toglieva solo le pagine KV, mentre la cache esperti, già piena dal prefill, restava. Corretto.
- `pipeline.slack` è ora un attributo.

| Qwen3-MoE, 24 passi, lettura anticipata | tok/s | KV in RAM | letture KV | cache esperti |
|---|---:|---:|---:|---:|
| 32K, motore `aa130cd` (pool MLX 128 MiB) | 2,33 | 2,97 GB | 10,1 GB | 5,0 GB |
| 32K, prima versione della priorità | 1,57 | 1,21 GB | 65,8 GB | 6,8 GB |
| 32K, versione corretta | **2,55** | 2,97 GB | 3,0 GB | 5,5 GB |
| 1K, versione corretta | **7,36** (prima 5,5–6,1) | 0,05 GB | 0,1 GB | 9,1 GB |

Logits identici in tutti i casi (32K SHA `06f7e37c4d5d8233`, 1K uguale a `results/dyn-ram-20dec`). Prima di oggi, via `document`, Qwen3-MoE a 32K faceva 1,6–1,7 tok/s. Le misure in `results/moe-ram-20dec/prima/` sono senza limite al pool MLX.

**Verifiche richieste dall'utente** (Hugging Face, 20/12):
- **Muse-Glimmer 1.5 30B** esiste: `meta-models/Muse-Glimmer-1.5-30B` del 18/12, GGUF di unsloth, ggml-org, AtomicChat e meta-models, MLX 4 bit di mlx-community e altri. Inizialmente l'avevo dato per inesistente senza verificare: errore mio.
  - Dal `config.json` ufficiale è **denso**, non MoE: 52 strati, FFN 19.968, finestra di 2.048 su 3 strati ogni 4, 2 teste KV, 1M di posizioni, visione.
  - La KV vale circa 13 KB per token negli strati completi, quindi circa 13 GB a 1M.
  - MLX-LM 0.32.2 ha `muse_glimmer.py`. Orion lo rifiuta (`sliding_window`, struttura di strato con norme pre e post FFN).
  - Serve un adattatore e il download di circa 17 GB, da chiedere all'utente.
- **Collegamento ad agenti e app**: OpenCode accetta provider `@ai-sdk/openai-compatible` con `baseURL` ([documentazione](https://opencode.ai/docs/providers/)). Unsloth Studio ha "Connections → Add Provider" per endpoint OpenAI compatibili ([documentazione](https://unsloth.ai/docs/integrations/connections)). Manca quindi un server `/v1/chat/completions` di Orion, con streaming e chiamate di strumenti (MLX-LM 0.32.2 ha `tool_parsers` riusabili), che usi `Conversation` come cache dei prompt.
- **GGUF**: oggi solo il percorso Qwen4 (Q4_K_M). Per gli altri modelli Orion usa safetensors MLX. Gli esperti GGUF sono anch'essi tensori impilati, quindi la lettura in streaming è applicabile. Servono la dequantizzazione dei tipi K e IQ e il caricamento dei pesi.

161 test superati (`test_conversation.py` nuovo, 2 test MoE e pressione). Prossimi passi proposti: server OpenAI compatibile per OpenCode e Unsloth, adattatore Muse-Glimmer 1.5, MoE GGUF generico.

### 2026-12-20 · Claude Code completato — RAM dinamica per le pagine KV, identica bit a bit

Richiesta dell'utente: un sistema che usi la RAM in modo dinamico, in base al contesto che cresce e alla RAM disponibile. Dati in `results/dyn-ram-20dec/` (`bench.py`, `run.sh`, `compare.py`, `bench.jsonl`, `*.npz`).

**Ricerca:** nessuna fonte trovata adatta la residenza della KV alla RAM libera durante l'esecuzione. [DBudgetKV](https://arxiv.org/abs/2502.16886), [ARKV](https://arxiv.org/abs/2603.08727) e BaKlaVa variano il budget per input o per strato ma scartano o quantizzano, quindi cambiano i risultati. Sono esclusi per la regola dell'identità. Da MLX: la memoria liberata resta nel pool di MLX finché non si chiama `mx.clear_cache()` ([documentazione](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_cache_limit.html), [issue #3350](https://github.com/ml-explore/mlx/issues/3350)), quindi lo sfratto la chiama.

**Cosa cambia (interfaccia):**
- `Session(reuse_bytes="auto")`: le pagine KV lette restano in RAM come array MLX, fuori dallo spazio di lavoro. A ogni passo di decode `DecodePipeline.resize(Session.headroom())` adatta il numero di pagine per strato. Margine libero = RAM disponibile + pool MLX − margine di sistema (un ottavo della RAM, almeno 1,5 GiB) − workspace − parte non ancora riempita della cache esperti. Cresce solo oltre 256 MiB di margine e si riduce solo sotto zero, così piccole oscillazioni non causano riletture. Lo sfratto tiene la pagina 0 e le più usate, poi `mx.clear_cache()`.
- Il controllo del percorso fuso non sottrae più il riuso automatico (`DecodePipeline.inside` = 0 in auto), quindi la RAM libera non cambia mai il percorso di calcolo. Le pagine residenti sono quelle lette dal file, anche con `--ssd-bits` compressi, quindi valori e ordine non cambiano.
- `DecodePipeline.reset_history(keep=0)`: `SharedPrefix._rewind` tiene in RAM le pagine del documento (`keep=self.cold`), quindi una nuova domanda non le rilegge.
- `--reuse-mib` ha ora predefinito `auto` (CLI, `benchmark`, `long_context`, `recall`). `ssd_kv.document` passa `reuse_bytes="auto"`. Le statistiche aggiungono `reuse_auto`, `reuse_peak`, `reuse_grown`, `reuse_shrunk` e `reuse_evicted`.

**Misure** (lettura anticipata attiva, logits identici bit a bit al percorso fuso di `8e224da`, controllati con `compare.py`):

| | prima (tok/s) | ora (tok/s) | pagine in RAM |
|---|---:|---:|---:|
| Llama 8B 1K | 16,6 | **18,8** (MLX-LM 19,5) | 0,1 GB |
| Llama 8B 8K | 5,3 | **10,2** | 1,1 GB |
| Defiant 8K | 8,2 | **9,9** | 0,3 GB |
| Qwen3-MoE 1K | 6,1 | 5,5 | 0,05 GB |
| Llama 8B 32K | 1,7 | **4,2** | 4,0 GB |

- Llama a 32K: letture dal file per 16 passi 63,8 → 4,0 GB (solo il primo passo).
- Qwen3-MoE a 1K non migliora: la KV è piccola e il passo è dominato dagli esperti. La differenza 6,1 → 5,5 è probabilmente dovuta alla cache esperti dimensionata sulla RAM libera all'avvio (non verificato).
- Le misure a 32K sono state prese con circa 10 GB liberi.
- Lo sfratto sotto pressione reale non è stato misurato su un modello grande, è coperto dai test con margine simulato.

**Prova sotto pressione reale** (richiesta dell'utente; `squeeze.py`, `squeeze.sh`, `pressure.py`, `sq-*.jsonl`). Llama 8B a 32K, 120 passi; un altro programma occupa RAM dal passo 30 al 80. Logits identici in tutte le prove (SHA `61da18ec4641b21b`).
- 4 GiB inattivi: la RAM disponibile quasi non scende, macOS sposta 4,2 GB su swap, nessuno sfratto, velocità invariata (4,2 tok/s).
- 8 GiB riscritti di continuo, primo gestore: il kernel va in allerta (livello 2) ma la RAM disponibile resta sopra il margine, perché comprende memoria comprimibile. Nessuno sfratto, swap +5,7 GB, blocco di **144 s** nei passi 30–35, contro 22 s senza riuso. **Difetto corretto:** `budget.pressure_level()` legge `kern.memorystatus_vm_pressure_level` (14 µs); `Session.headroom` rende negativo il margine con un'allerta (metà delle pagine) o pressione critica (tutte).
- Gestore corretto, stesse condizioni:

| | senza riuso | primo gestore | gestore corretto |
|---|---:|---:|---:|
| prima della pressione (tok/s) | 1,77 | 4,23 | **4,23** |
| blocco passi 30–35 | 22,3 s | 144,4 s | 28,7 s |
| swap durante la pressione | +2,7 GB | +5,7 GB | +3,4 GB |
| durante la pressione (tok/s) | 1,46 | 3,73 | 1,56 |
| dopo il rilascio (tok/s) | 1,75 | 4,08 | **4,19** |
| tempo totale 120 passi | 93,5 s | 174,5 s | **76,4 s** |

Il gestore libera 3,7 GB in tre passi e li riprende in due dopo il rilascio. Resta un blocco iniziale di qualche secondo in più del riferimento, perché la reazione avviene fra un passo e l'altro.

156 test superati (7 nuovi in `tests/test_pipeline.py`: identità con margine che cresce, scende sotto zero e risale, a 16 e 8 bit, exact e selettivo; banda morta; pagine del documento conservate dopo il ripristino; sfratto con allerta e pressione critica del kernel). Possibili passi: arbitrare la RAM fra cache esperti e pagine KV in base al tempo risparmiato per byte, e misurare la riapertura del documento a 32K con le pagine già in RAM.

### 2026-12-20 · Claude Code completato — decode senza attese per strato, percorso fuso con lettura anticipata

Richiesta dell'utente: ridurre le sincronizzazioni per strato nel decode, mantenendo i risultati identici. Dati in `results/sync-20dec/` (`bench.py`, `prof.py`, `run32k.sh`, `*.npz`, log a 32K). Riferimento: `generate_step` di [MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py), che usa `mx.async_eval` per sovrapporre CPU e GPU.

**Cosa cambia (interfaccia):**
- `Session.step`: niente `mx.eval(q, k, v)` per strato, tranne quando la query serve sulla CPU (selezione con `fraction != 1` o previsione InfiniGen). `fused(..., wait=False, extra=(k, v))` avvia l'attenzione con `mx.async_eval`. L'append di K/V di uno strato avviene dopo le letture dello strato successivo, quindi pread e copie si sovrappongono al calcolo GPU. Le pagine importate sono copie (`mx.array`), quindi la mutazione del ring caldo resta sicura. Aritmetica invariata.
- `budget.auto_workspace(..., lookahead=False)`: con lettura anticipata il workspace automatico vale 4× la KV di uno strato più il riuso, invece di 3×.

**Scoperta:** prima, con `lookahead=True` (sempre attivo in `ssd_kv.document`), il quarto riservato alla lettura anticipata faceva fallire il controllo del percorso fuso. Il decode girava sul percorso CPU per pagine (`attention._decode`), che non è il riferimento. Su Qwen3-MoE a 1K cambiava già il testo ("set_cache_dir" invece di "set_workspace_size"). Ora `document` decodifica sul percorso fuso di riferimento, quindi le risposte di Defiant, Llama e Qwen3-MoE a 32K differiscono da quelle di `bench-all-20dec` (Qwen4 ha un percorso proprio e non cambia).

**Misure, logits identici bit a bit al percorso fuso precedente** (SHA uguali in tutti i casi):

| | vecchio fuso | vecchio con lettura anticipata (CPU, non riferimento) | nuovo, lettura anticipata | MLX-LM tutto in RAM |
|---|---:|---:|---:|---:|
| Llama 8B 1K | 5,8 | 10,0 | **16,6** (14,2 senza) | 19,5 |
| Llama 8B 8K | 2,6 | 3,1 | **5,3** | — |
| Defiant 1K | 7,3 | 7,6 | **10,4** | — |
| Defiant 8K | 5,0 | 6,3 | **8,2** | — |
| Qwen3-MoE 1K | 4,0 | 6,7 | 6,1 (4,5 senza) | — |

**A 32K** (`document`, riapertura dalla copia salvata, stesse domande): Defiant 4,4/4,3 tok/s contro 4,5, Llama 1,57 contro 1,78, Qwen3-MoE 1,66/1,60 contro 1,77/1,70 (cache esperti 4,1 GB contro 6,9 GB per meno RAM libera all'avvio). A 32K il decode non è più limitato dalle attese: ogni passo rilegge dal file tutta la KV (Llama circa 4 GB) e il percorso fuso la copia in MLX. Il percorso CPU era più veloce del 5–12%, ma non è il riferimento. Prossimo passo proposto: tenere in RAM come array MLX le pagine fredde quando la RAM libera lo consente (riuso automatico), così da non rileggerle né ricopiarle a ogni passo. È una scelta di budget, da decidere con l'utente.

149 test superati (2 nuovi in `tests/test_accelerated.py`).

### 2026-12-20 · Claude Code completato — adattatore MoE su modello reale e benchmark completo

L'utente ha approvato il download di Qwen3-30B-A3B 4 bit MLX (`mlx-community/Qwen3-30B-A3B-4bit`, 17,2 GB, in `.models/qwen3moe`, non versionato) e ha chiesto un benchmark di tutto.

**Adattatore MoE su modello reale** (`results/qwen3moe-20dec/`: `identity.py`, `compare.py`, `decode.py`, `split.py`).
- 2K token, 16 passi greedy: logits **identici bit a bit** fra esperti sull'SSD e modello tutto in memoria, sia nel percorso MLX-LM sia in quello Orion (16/16 righe ciascuno). Picco 6,5 GB contro 18,6 GB.
- Decode a 1K: tutto in RAM 4,7 tok/s (con swap, la macchina ha 24 GiB), esperti sull'SSD 3,8 tok/s, stesso SHA dei token `288df5b1c13c326b`.
- `ExpertStore.fetch(names, experts)` legge in parallelo, su 8 thread, gli esperti mancanti di tutti i tensori di uno strato. `ExpertStore.warm(group)` in prefill legge in anticipo lo strato successivo nella page cache, come `warm_experts` di Qwen4. Nessun cambiamento dell'aritmetica. Recupero esperti per token 240 → 186 ms.
- Diagnosi del decode a 1K (404 ms per passo): recupero esperti 186 ms, calcolo esperti 35 ms, il resto è il passo Orion con un `mx.eval` per strato (48 strati). Con la cache esperti al 90% l'SSD non è il collo di bottiglia: lo sono le copie degli stack e le sincronizzazioni per strato. Possibili passi: buffer di slot per strato invece di `mx.stack`, solo in decode (nessun ordinamento in `SwitchGLU`); ridurre le sincronizzazioni del passo Orion, che valgono per tutti i modelli.
- `ssd_kv.document --model qwen3moe` (pagine 512, KV 64 MiB) riporta le statistiche della cache esperti.

**Benchmark completo a 32K** (`results/bench-all-20dec/`, `run.sh`): stesso documento e domande del 19/12, lettura a freddo con `--refresh`, due domande, poi riapertura dalla copia salvata con una domanda.

| | lettura a freddo | prima parola dom. 1 / 2 | decode scrittura / codice | riapertura + prima parola | picco |
|---|---:|---:|---:|---:|---:|
| Qwen4 35B (12 GiB) | **140,5 s** (19/12: 171,7) | 11,1 / 15,4 s | 11,1 / 5,8 tok/s | 0,16 + 13,5 s | 12,4 GB |
| Qwen3-30B-A3B (esperti su SSD) | 202,3 s | 7,3 / 7,0 s | 1,8 / 1,7 tok/s | 1,5 + 6,2 s | 9,7 GB |
| Defiant 9B | 175,6 s | 0,6 / 0,7 s | 4,5 / 4,5 tok/s | 0,5 + 1,3 s | 12,3 GB |
| Llama 8B | 214,7 s | 1,5 / 1,7 s | 1,8 / 1,8 tok/s | 1,5 + 1,4 s | 5,5 GB |

- Le risposte di Qwen4 sono identiche a quelle del 19/12, token cinese spurio compreso, come atteso dall'identità bit a bit.
- Qwen3-MoE scrive un testo corretto e scorrevole, più generico di Qwen4. Test pytest generati ed eseguiti: Qwen3-MoE 1/3 (chiama `prefill_tile` con argomenti sbagliati), Llama 0/3, Qwen4 e Defiant troncati a 400 token (errore di sintassi nell'ultimo test).
- Qwen3-MoE a 32K: decode 1,7 tok/s, circa 118 MB di esperti letti per token con cache da 6,9 GB (budget automatico, RAM libera ridotta da altre app e swap). Ogni nuova domanda (circa 70 token) costa circa 7 s.

147 test superati. Prossimi passi proposti: decode Orion con meno sincronizzazioni per strato (vale per tutti i modelli), slot per strato negli esperti in streaming.

### 2026-12-19 · Claude Code completato — punti 1, 2, 3, 6, 7, 8 della lista dell'utente

**6. Budget KV automatico.**
- `--ram-mib auto` è ora il valore predefinito (`PagedKV(ram_bytes="auto")`): due pagine recenti per strato più la finestra di lettura e la coda. Il valore è deterministico e non dipende dalla RAM libera, perché con `--ssd-bits` compressi il numero di pagine in RAM cambia l'uscita.
- Llama 8B ora parte senza opzioni.
- Nuovo attributo `PagedKV.ram_bytes`.

**7. Documento salvato predefinito.**
- `ssd_kv.document` ha `--persist` attivo per impostazione predefinita; `--no-persist` lo disattiva.
- Nuovo `persistence.prune`: la cartella ha un tetto di 24 GiB (`CACHE_LIMIT`). Dopo ogni nuova copia elimina i `.kv` usati meno di recente, mai quello appena scritto. Una riapertura aggiorna la data d'uso.
- README e `docs/persistenza.md` aggiornati.

**1 e 2. Qwen4 in prefill, tutto bit identico.**
- Logits del testo reale a 32K uguali a SHA `d0c03250b79090ac`. Prima parola 149,7 → **139,7 s** (171,7 s nella prova reale di partenza).
- Strati lineari (`delta`): per tile da 512 token 9,8 ms su 14,8 sono due GEMM già a 3,3–3,6 TFLOPS. Lì non c'è margine senza cambiare i bit.
- `conv` e `mix` sono ora compilati con `mx.compile`: fonde solo le catene elemento per elemento e ogni operazione mantiene il proprio dtype. Bit identici (`results/experts-19dec/compile_*.py`). `conv` 2,4 → 0,9 ms, `mix` 3,1 → 2,7 ms.
- Attenzione QSA: il kernel indicizzato serve due teste di query per threadgroup. Ogni chiave viene letta una volta per entrambe, con la stessa sequenza di operazioni per testa: 4,3 → 3,5 ms per blocco. Con quattro teste i registri vanno in spill e si scende a 10,9 ms.
- `_top_groups` scrive ogni indice scelto alla sua posizione di rango (`put_along_axis`) invece di `argpartition` più `sort`: stesso insieme e stesso ordine, pareggi compresi (`results/qsa-attend-19dec/topk_check.py`). 2,5 → 1,7 ms.

**3. Defiant e Llama.**
- Llama 32K: circa 730 TFLOP con l'attenzione, quindi circa 180 s di limite contro 211 s misurati.
- Defiant: circa 165 s di limite contro 171 s misurati.
- Il margine del 3–15% richiederebbe kernel diversi, che cambiano i bit. Non perseguito.

**8. Adattatore MoE generico.**
- Nuovo `ssd_kv/moe.py`. `stream_experts(model, path, budget, cast)` sostituisce ogni `SwitchGLU` di MLX-LM (Qwen3-MoE, Qwen3.5-MoE, Mixtral, OLMoE…) con `StreamedSwitchGLU`.
- Gli stack di esperti restano nei safetensors su SSD. `ExpertStore` legge con `pread` solo gli esperti instradati, attraverso una cache LRU con budget in byte, poi esegue `gather_mm`/`gather_qmm` del modulo sullo stack compatto, con indici rimappati in modo monotono.
- Uscite bit identiche al modello tutto in memoria (`tests/test_moe.py`): quantizzato e non, budget 0 e grande, Session con e senza workspace.
- `load_local` accetta `qwen3_moe`: budget esperti predefinito pari a metà di ciò che resta libero dopo 4 GiB, `expert_bytes=None` per tutto in RAM.
- `Session` gestisce `q_norm`/`k_norm` senza gate (Qwen3) e `model.head_dim`. Il workspace automatico sottrae la parte della cache esperti non ancora usata.
- **Non provato su un modello reale:** in locale non c'è un MoE in formato MLX (Muse-Glimmer ha solo il template). Serve un download, per esempio Qwen3-30B-A3B 4 bit MLX di circa 17 GB, da chiedere all'utente.

147 test superati.

### 2026-12-19 · Claude Code completato — esperti Qwen4 in prefill, bit identici

Richiesta dell'utente: accelerare gli esperti. Dati in `results/experts-19dec/` (`profile.py`, `batch_check.py`, `load_split.py`, `e2e.py`, `e2e-*.npz`).

**Diagnosi su testo reale a 8K** (52,8 s): esperti calcolati 12,9 s, letti 10,5 s, `delta` 8,0 s, attenzione 7,3 s, router 2,2 s. Su testo vario ogni strato attiva 247–256 esperti su 256. Il calcolo è limitato dalla memoria: ogni tile da 512 token rilegge 1,6 GB di pesi espansi in FP16. La lettura per strato costa circa 0,15 s di SSD (3,5 GB/s) più circa 0,13 s di espansione.

**Modifiche (stessa aritmetica):**
- `qwen4.routed_experts` calcola gli esperti instradati per gruppi di tile fino a `EXPERT_BATCH` = 8192 token, così ogni esperto viene letto una sola volta per gruppo.
- `gather_mm` dà gli stessi bit per riga qualunque sia il gruppo: verificato con 2, 4 e 16 tile e con il nuovo test `test_batched_routed_experts_match_single_tiles`.
- Esperto condiviso, router e somma pesata restano per tile, perché le GEMM dense possono cambiare bit con M. Probabilmente per questo il raggruppamento provato da Codex aveva cambiato un argmax.
- `Weights.warm_experts(i)` legge in anticipo, su un thread, i tensori esperti dello strato i+1 nella page cache del sistema, mentre lo strato i calcola. Solo in prefill e per prompt di almeno 1.024 token. I byte letti vengono scartati: nessun cambiamento in MLX.

**Esito** (logits identici bit a bit su prefill più 16 passi, `--memory-gib 12`, testo reale con domanda "Riassumi in una frase"):
- 8K: 52,5 → 47,0 s con il raggruppamento, poi **43,5 s** con la lettura anticipata. SHA `a6f206513bbd3e0f`.
- 32K: con la lettura anticipata attiva in entrambi, per tile 168,5 s → raggruppato **149,7 s**. SHA `d0c03250b79090ac`.
- Rispetto alla prova reale (171,7 s) la prima parola a 32K scende a circa 150 s.
- 138 test superati.

**Profilo residuo a 32K** (150,9 s): attenzione QSA 35,9 s, esperti 32,1 s (circa 2× il limite di calcolo), `delta` 31,4 s, router 8,5 s, lettura esperti 5,5 s. Il resto, circa 37 s, è hyper-connection, PLE e sincronizzazioni. Tile da 512 token: tile più grandi aiuterebbero le GEMM dense, ma cambiano i bit.

### 2026-12-19 · Claude Code completato — prove reali a 32K (scrittura e codice)

Richiesta dell'utente: un compito di scrittura e uno di codice per modello, a 32K. Locale in `results/real-32k-19dec/` (`run.sh`, `doc.txt`, `questions.txt`, risposte `*.txt`, log `*.log`, test generati in `tests_gen/`).

**Impostazione:**
- Documento: sorgenti e docs di Orion, circa 32K token. Finisce con "Riassumi in una frase cosa fa questo codice.", quindi Qwen4 e Defiant aprono con una frase di riassunto.
- Due domande indipendenti sullo stesso prefisso con `ssd_kv.document` (exact, greedy, 400 token): un articolo divulgativo di circa 200 parole e un file pytest per `budget.prefill_tile`, eseguito sul codice vero.
- `document.py` ora applica il template chat a Qwen4 (thinking spento) e riporta `total_s` e `decode_tok_s`.

| | lettura documento | prima parola, domanda 1 / 2 | decode, scrittura / codice | picco |
|---|---:|---:|---:|---:|
| Qwen4 35B (`--memory-gib 12`) | 171,7 s | 10,6 / 15,1 s | 11,5 / 6,2 tok/s | 12,4 GB |
| Defiant 9B | 174,4 s | 0,7 / 0,7 s | 4,1 / 4,1 tok/s | 12,3 GB |
| Llama 8B | 210,9 s | 1,7 / 1,8 s | 1,65 / 1,58 tok/s | 5,5 GB |

**Qualità:**
- **Scrittura.** Qwen4 è la più chiara e precisa (pagine, compressione 4/8/16 bit, lettura selettiva), ma contiene un token cinese spurio ("puoi对话are"). Defiant è buona e scorrevole, con qualche esagerazione ("istantaneamente"). Llama è ripetitiva e sbaglia il soggetto ("Orion è un modello di linguaggio").
- **Codice** (test eseguiti):
  - Qwen4: 1 test passato su 3. Ignora il parametro `limit`, ma il codice è pulito. L'ultimo test è troncato a 400 token.
  - Defiant: 0 su 1 completo, con test vaghi, troncato.
  - Llama: 0 su 3, usa male le fixture di pytest.

**Note di velocità:**
- Sul testo reale Qwen4 legge il documento in 171,7 s, contro 122 s sul prompt sintetico ZETA. Ogni nuova domanda costa 10–15 s. Probabilmente gli esperti: il testo vario attiva più esperti da leggere dall'SSD. È il prossimo lavoro.
- Llama in exact decodifica a 1,6 tok/s a 30K. La speculativa opt-in lo porta a circa 2–3×.

### 2026-12-19 · Claude Code completato — attenzione QSA di Qwen4 senza copia (leva 2), bit identica

L'utente ha chiesto di procedere con l'attenzione di Qwen4 mantenendo la risposta identica al riferimento. Dati e script in `results/qsa-attend-19dec/` (`bench.py`, `kernel.py`, `check.py`, `e2e.py`, `e2e-*.npz`).

**Diagnosi** (un blocco da 64 righe a 32K):
- `top_tokens` 2,0 ms;
- copia `k[selected]` 5,4 ms;
- SDPA 10,6 ms;
- `attend` in totale 15,0 ms.

MLX usa qui `sdpa_vector` a un passaggio, che rilegge K e V per ognuna delle 8 teste di query di ogni testa KV.

**Soluzione:**
- `qsa._indexed_attend` è un `mx.fast.metal_kernel` che copia riga per riga `sdpa_vector` di MLX 0.32.5 (`mlx/backend/metal/kernels/sdpa_vector.h`), con la stessa disposizione dei simdgroup, lo stesso ordine delle operazioni e la stessa riduzione finale. La riga legge le chiavi tramite gli indici invece che da una copia.
- `attend` lo usa per fp16 con forma 16×256 su 2×256. Negli altri casi ricorre a `gathered_attend`, il vecchio percorso, che resta come riferimento.
- In prefill la selezione resta a blocchi di 64 righe, perché la forma della GEMM fissa i punteggi. L'attenzione invece si calcola una volta per tile, perché le righe sono indipendenti.
- Provata e scartata una variante che legge ogni chiave una sola volta per le 8 teste: 39 ms, per spill dei registri.

**Esito:**
- Per blocco 15,0 → 4,5 ms.
- **Logits identici bit a bit** su prefill più 16 passi greedy con `--memory-gib 12`:
  - 8K: prima parola 57,1 → **35,3 s**, SHA dei logits `d4856dc42330fa1e`;
  - 32K: prima parola 230,0 → **122,0 s**, SHA `e757169bc83095e8`, "orange".
- Nuovo test di identità `test_indexed_qsa_attention_is_bit_identical_to_gathered_sdpa`; 137 test superati.
- Il decode oltre lo specchio (oltre 64K, con `compact`) usa lo stesso kernel.

**Limite:** l'identità vale rispetto a MLX 0.32.5. Se MLX cambia `sdpa_vector` (ordine, varianti a due passaggi), il test lo rileva: va rieseguito dopo ogni aggiornamento di MLX.

**Prossimi passi possibili:** `top_tokens` ora pesa circa un terzo del blocco (2 ms su circa 6,5). Seguono esperti (`layer`, circa 38 s a 32K) e strati lineari (`delta`, circa 30 s).

### 2026-12-19 · Claude Code completato — RAM e SSD automatici (leva 1)

L'utente ha approvato la leva 1: usare automaticamente la RAM libera e l'SSD solo quando serve. Ha chiesto un metodo valido per tutti i modelli, non per uno solo. Dati e script in `results/auto-ws-19dec/` (`compare.py`, `run.sh`).

**Cosa cambia (interfaccia pubblica):**
- `Session(workspace_bytes="auto", disk_bytes="auto")`.
- `budget.auto_workspace` dà al workspace quanto serve all'intero contesto: il massimo tra uno strato intero più le attivazioni, cioè la KV di uno strato FP16 più `2×hidden` per token, e 3× la KV di uno strato per l'attenzione fusa. Lo prende dalla RAM disponibile (`psutil`) e lascia libero un quarto della memoria disponibile, almeno 1,5 GiB.
- Se uno strato intero non entra, si attiva da solo `spill_hidden` e le attivazioni vanno sull'SSD. Sotto quella soglia resta il percorso per pagine.
- `budget.auto_disk` dimensiona il file KV sul contesto, cioè KV completa più spill. Si ferma con un messaggio se mancano lo spazio e 2 GiB di margine.
- Nuovo `Session.prefill_plan(last)`, che restituisce token layer-first, spill e tile. La chiave di `persistence.cache_key` usa il piano invece di workspace e limite disco, così la RAM libera non cambia la chiave. Le vecchie istantanee vengono ricalcolate una volta.
- Valori predefiniti `auto`:
  - `--workspace-mib` e `--disk-mib` nella CLI standard (`0` forza il percorso per pagine);
  - `ssd_kv.document`;
  - `qwen4_run --disk-mib`, che è anche il valore predefinito di `Qwen4(disk=...)`.
- Launcher `Avvia veloce` e `Avvia selettivo` passati ad `auto`, su decisione dell'utente.
- 136 test superati (3 nuovi in `tests/test_accelerated.py`).

**Misure:**
- Defiant 32K a freddo, `--ram-mib 64`: prima parola **262,6 → 171,3 s** (Ollama 191,3 s). Workspace scelto 383 MiB, 0 B riletti dall'SSD, file KV 1,3 GiB, picco 12,3 GB.
- Defiant 4K: 18,3 s con workspace di 47 MiB.
- Prefisso persistente Defiant 4K: 18,5 s alla prima domanda. Alla seconda l'istantanea si riapre in 0,12 s e la prima parola arriva in 1,1 s, con risposta identica.
- Qwen4 4K con disco automatico: "orange".

**Confronto con MLX-LM su 2K token e 16 passi greedy** (`compare.py`):
- Nessuno dei due percorsi exact di Orion è identico bit a bit a MLX-LM, perché la divisione in blocchi è diversa.
- Llama 8B: con workspace (fuso) 16/16 token uguali a MLX-LM; il percorso per pagine, il vecchio predefinito, cambia già il primo token per un quasi pareggio.
- Defiant: entrambi 16/16.

Il nuovo predefinito quindi avvicina Orion al riferimento MLX-LM, non lo allontana. **Decisione dell'utente (19/12): il riferimento per la risposta identica è il percorso con RAM** (prefill per strato più attenzione fusa, cioè il predefinito `auto`). Il percorso per pagine solo SSD resta come ripiego quando la RAM non basta: corretto, ma senza garanzia di token identici nei quasi pareggi. Le ottimizzazioni future si verificano contro il percorso con RAM.

**Resta:**
- `--ram-mib` ha ancora il valore predefinito di 4 MiB, che non basta per i modelli 8B ("Budget KV minimo").
- Leva 2, cioè l'attenzione QSA in prefill senza copia per riga: vale per i modelli con attenzione sparsa appresa (QSA di Qwen4, DSA di DeepSeek V3.2 e GLM-5), non per i MoE in generale. Cambia gli arrotondamenti.
- Per i MoE in generale servono il prefill per strato, già presente in Qwen4, con ogni esperto letto una volta per strato su tutto il prompt, e la cache degli esperti dimensionata sulla RAM (`ExpertCache`). Oggi questo esiste solo per il GGUF Qwen4; un adattatore MoE generico per MLX-LM non c'è ancora.

### 2026-12-19 · Incarico dell’utente a Claude Code — esclusioni KV dimostrabili

**Claude, svolgi la ricerca su GitHub e nelle pubblicazioni, poi proponi come applicarla a Orion.** Priorità alla qualità. Parti dalle pagine sicuramente irrilevanti per il passo corrente. Prima restituisci ragionamento e fonti per discuterne insieme. Lascia proseguire le misure Qwen4 senza interferenze. Non cambiare motore o default in questa fase.

1. Definisci il riferimento a parità di modello, precisione, prefisso e argmax greedy, compresa la risoluzione dei pareggi. Distingui identità del token finale, identità del top-k nativo, limite all'errore locale e verifica empirica. Una pagina fuori dal top-k stimato può ancora cambiare la softmax densa.
2. Censisci prima i casi certi. Verifica maschere causali e supporto nativo per tutte le teste e tutte le righe valide del blocco. In Qwen4 controlla `ssd_kv/qsa.py` (`top_tokens`, `compact`, coda parziale, mirror) e `pipeline.py`. Orion già seleziona le pagine fredde coinvolte. Cerca letture residue evitabili e quantifica solo il risparmio incrementale. Distingui una pagina irrilevante da una già residente. Conserva le pagine su SSD per le query future.
3. Per Llama e Defiant verifica se esiste una condizione sufficiente prima della lettura, compresi arrotondamenti e riduzioni del kernel, estremi delle K effettivamente decodificate, massa cumulata, V e propagazione attraverso gli strati fino ai logits. Se manca la prova, percorso completo. Porta almeno un controesempio e un esempio sicuro. Valuta costo dell'indice nel budget RAM corrente, letture logiche e fisiche, compatibilità col prefetch e rischio di falsi scarti.
4. Appunti iniziali Codex da verificare ed estendere con ricerca indipendente: [Quest su GitHub](https://github.com/mit-han-lab/Quest), [Lease](https://arxiv.org/abs/2612.21489) per la selezione sparsa, [Runtime-Certified Bounded-Error Quantized Attention](https://arxiv.org/abs/2605.20868) per limiti locali, [Certified Sparse Attention via Perturbed Retrieval](https://arxiv.org/abs/2610.24991) per garanzie probabilistiche. Cerca anche risultati contrari e codice eseguibile. Registra qui fonti, ipotesi e raccomandazione prima del ritorno a Codex e all’utente.

### 2026-12-19 · Claude Code — dove va il tempo alla prima parola (prefill)

L'utente ha messo in pausa 1M e chiede di ridurre molto il tempo alla prima parola. 512K annullato. Dati in `results/prefill-profile-19dec/` (cProfile, documenti `doc-*.txt` presi dai sorgenti e dalle docs, `ollama.jsonl`).

**Defiant 9B, stesso documento, a freddo** (Ollama `defiant-fable-9b` Q6_K, 100% GPU, `num_ctx` 34000, prefisso non riusato):

| token | Ollama | Orion `--ram-mib 64` | Orion `+ --workspace-mib 2048` |
|---|---:|---:|---:|
| 4K | 19,6 s | 19,8 s | 18,7 s |
| 16K | 86,7 s | 102,7 s | 81,9 s |
| 32K | 191,3 s | 262,6 s (rilegge 122 GB di KV dall'SSD) | **176,6 s** (0 B letti) |

Con workspace Orion è alla pari o leggermente più veloce di Ollama. Senza workspace il prefill per pagine rilegge la KV dall'SSD in modo quadratico e perde il 49% a 32K. Limite fisico: 2·9e9·32K ≈ 590 TFLOP; a circa 4 TFLOPS FP16 (GPU M4 a 10 core, stima) sono circa 150 s, quindi siamo vicini al tetto del calcolo. Attenzione: Ollama riusa il prefisso in cache tra richieste e tronca i prompt oltre `num_ctx`.

**Qwen4 35B a 32K** (246 s): `SparseLayer.__call__` 149 s. È l'attesa GPU di `top_tokens`, del gather `k[selected]` e di SDPA per blocchi da 64 righe. Ogni blocco materializza circa 268 MB di K e V (64 righe × 2051 chiavi), per un totale di 5.120 blocchi. Seguono `delta` (strati lineari) 30 s, il tempo proprio di `layer` (esperti) 38 s, `route` 9 s e `codec.encode` 5 s. Il Python in sé pesa meno di un secondo. llama.cpp CPU sullo stesso GGUF legge a 19,9 token/s contro circa 139 di Orion, e decodifica a 5,53 token/s contro 5,75. Le continuazioni dopo "orange" differiscono fra le tre versioni: il confronto non decide.

**Leve:**
1. Usare automaticamente la RAM libera per il workspace e l'SSD solo quando serve. Su Defiant 32K vale 263 → 177 s.
2. QSA in prefill: calcolare per ogni blocco l'unione dei gruppi scelti invece del gather per riga (stessa matematica, 10–30× meno traffico stimato). Cambia però l'ordine delle somme e quindi i bit: serve una decisione sul nuovo riferimento, con verifica sui compiti.
3. Riuso del prefisso persistente, già presente: circa 6 s invece di minuti dalla seconda domanda.
4. Riscrivere in Rust non aiuta, perché il tempo è nei kernel GPU di MLX.

### 2026-12-19 · Claude Code in corso — Qwen4 verso 1M e pareggi QSA

**Decisioni dell'utente:**
- risposta finale identica parola per parola, anche per codice e testi strutturati;
- si parte da Qwen4;
- obiettivo finale 1M di contesto usando l'SSD;
- considerare un budget misto di RAM e SSD per KV e pesi, sapendo che lo spostamento costa velocità, non qualità.

**Pareggi QSA** (`results/qsa-ties-19dec/`, sonda `probe.py`). A 32K tutte le righe hanno almeno 512 gruppi con punteggio positivo, quindi il problema degli zeri di `relu` non si presenta. Ci sono 58 pareggi a due al confine su 307.200 righe di prefill e 0 su 320 righe di decode. `top_tokens` usa ora `_top_groups`: a parità di punteggio tiene il gruppo più recente, come il kernel QSA di omlx, e restituisce gli indici in ordine crescente. In questo modo insieme e ordine di somma sono definiti. 133 test superati, nuovo test sui pareggi.

**Il testo a 32K cambia dopo il primo token**, che resta "orange". Prima la continuazione era "What color is locker ZULU…", ora ripete la frase del fatto ZETA. La vecchia versione era deterministica nei fatti: due esecuzioni identiche. La differenza dipende probabilmente dall'ordine delle chiavi, che prima seguiva `argpartition` e cambiava gli arrotondamenti della softmax, più che dai 58 pareggi. Riferimento llama.cpp Q4_K_M a 32K completato (vedi sezione prefill); 512K annullato su richiesta dell'utente.

**Per arrivare a 1M:** in prefill `Qwen4.forward` tiene tutte le tile in memoria, circa 16 KB per token (4×2048 FP16), e uno strato intero di K e V (2 KB per token). A 1M sarebbero circa 16 + 2 GB, oltre i 24 GiB. Serve uno spill su SSD delle attivazioni come `HiddenTiles`/`spill_hidden` del percorso standard. A 256K il decode legge dall'SSD 124 MB di esperti e 39 MB di KV per passo, su 405 ms per passo, con l'80% degli esperti già in RAM.

### 2026-12-19 · Claude Code — esclusioni KV dimostrabili: ricerca e proposta (nessun codice)

**1. Riferimento e livelli di garanzia.** Riferimento = percorso exact di Orion con stesso modello, precisione, prefisso, ordine delle pagine e argmax greedy (in caso di pareggio vince l'indice più basso, come `mx.argmax`). In ordine di forza:
- (a) **bit identici**: logits uguali bit a bit, quindi stesso token anche nei pareggi;
- (b) identità del solo token finale;
- (c) identità del top-k nativo (Qwen4) o della rotta;
- (d) limite locale per testa e per passo sull'errore di uscita, cioè la massa esclusa e la distanza in variazione totale;
- (e) verifica empirica.

Solo (a) sopravvive a pareggi veri come quelli di 0 e 1 ulp misurati oggi a 64K. (d) non si propaga ai logits: dopo uno strato il limite passa per MLP, norme e attenzione degli strati successivi e non esiste una costante utile. Nessuna fonte trovata dichiara una garanzia end-to-end sul token.

**2. Fonti** (controllate sugli abstract; le parti indicate dai sommari sono da rileggere nel PDF):

| Fonte | Cosa garantisce | Limite per noi |
|---|---|---|
| [Quest](https://github.com/mit-han-lab/Quest), [arXiv 2406.10774](https://arxiv.org/abs/2406.10774) | Min e max per canale delle K di pagina: limite superiore valido di q·k | Usato solo per ordinare il top-k, nessuna garanzia sull'uscita. Il nostro `PageIndex` è già questo |
| [Lease, arXiv 2612.21489](https://arxiv.org/abs/2612.21489) (14/12/2026) | Rotta identica al router completo. Le K sono fisse, quindi il punteggio cambia al massimo di ‖Δq‖·‖k‖, più pagine di margine | Livello (c). Certifica la rotta, non l'uscita, e serve un router nativo. Codice non indicato nell'abstract |
| [Top-k e variazione totale, arXiv 2512.07647](https://arxiv.org/abs/2512.07647) | ‖o−o_k‖ = TV·‖μ_coda−μ_testa‖ ≤ TV·diametro di V. Δk-Search certifica TV ≤ ε | Livello (d). Servono un limite superiore della massa esclusa e uno inferiore del denominatore. Prudente sulle distribuzioni piatte |
| [Coverage-Verified, arXiv 2611.10634](https://arxiv.org/abs/2611.10634) (NeurIPS 2026) | Identità esatta ‖O_bozza−O_densa‖ = (1−c)·‖O_bozza−O_compl‖ | Per calcolare c legge tutte le K. Il proxy per pagina accetta troppo su Qwen |
| [Runtime-Certified Quantized Attention, arXiv 2605.20868](https://arxiv.org/abs/2605.20868) | Limite per testa e per passo sull'errore di quantizzazione, con ripiego su FP16 | Dichiara esplicitamente che non garantisce la correttezza end-to-end. Riguarda la quantizzazione, non la selezione |
| [Perturbed Retrieval, arXiv 2610.24991](https://arxiv.org/abs/2610.24991) | Certificato probabilistico, fallisce con probabilità ≤ δ | Livello (d) e solo probabilistico, quindi non adatto alla qualità prima della velocità |
| [BLASST, arXiv 2512.12087](https://arxiv.org/abs/2512.12087) | Salta un blocco se exp(max locale − max corrente) < λ | Approssimato per costruzione, nessun limite dichiarato |
| [jonsmirl/ssa](https://github.com/jonsmirl/ssa) | Apre blocchi finché la massa omessa è certificata, con scansione completa di ripiego | Implementazione di riferimento. Sulla testa Qwen provata il percorso certificato scarta poco |
| Risultato contrario: [arXiv 2609.37261](https://arxiv.org/abs/2609.37261) | Nessun algoritmo subquadratico approssima l'attenzione con una garanzia valida per tutti gli input | Le garanzie devono dipendere dall'input e a volte ricadranno sulla lettura completa |

**3. Qwen4 con QSA nativa** (`ssd_kv/qsa.py`, `pipeline.py`):
- **Il riferimento è il modello sparso.** `top_tokens` somma `relu(q·bank)` sulle 4 teste dell'indicizzatore e sceglie 512 gruppi da 4 token, cioè 2048 token, più la coda parziale visibile. La stessa scelta vale per tutte le 16 teste e le 2 KV. La maschera causale è `groups < complete`.
- **Escludere le pagine senza token scelti è già esatto per definizione** (livello c ⇒ a, se la selezione è identica). `compact` legge solo le pagine fredde toccate. Sotto ~64K lo specchio compresso in GPU porta a 0 le letture SSD nel decode (`kv_decode_reads` 0 a 32K e 64K oggi).
- **Misure di oggi.** A 128K risultano in media 260 pagine fredde richieste per strato e passo su 4.096, con il 15% già residente. Le letture sono 36 MB per passo su 422 ms per passo, e a 256K 39 MB. Una pagina mixed da 15.488 B contiene in media ~2,2 dei suoi 8 gruppi scelti, quindi circa il 70% dei byte letti non serve logicamente. Il layout è però per testa e per posizione: un gruppo occupa pezzi da 256–512 B sparsi, e l'SSD legge almeno 4 KiB. Il risparmio fisico richiederebbe un layout a gruppi, e il guadagno di tempo è piccolo perché a 128K domina il calcolo e gli esperti (~12 ms di KV a 3 GB/s su 422 ms, da verificare con le latenze casuali).
- **Rischio da chiarire prima di tutto: i pareggi nel top-k.** `argpartition` non definisce l'ordine fra punteggi uguali, e con `relu` i gruppi a punteggio 0 possono essere molti e tutti pari. Se meno di 512 gruppi hanno punteggio positivo, quali gruppi a zero vengono attesi è arbitrario, e la scelta cambia l'uscita. Serve una regola deterministica, per esempio l'indice minore, allineata al riferimento llama.cpp o omlx, e un controllo di quanti gruppi a zero entrano nel top-k.
- **Costo RAM dell'indice.** La bank `pooled` è di 256 B per gruppo per strato: a 1M sono circa 640 MiB su 10 strati, da contare nel budget.

**4. Llama e Defiant: attenzione densa.**
- **Condizione sufficiente, livello a.** Sia s = scala·q·k in float32 sulle K effettivamente usate (dequantizzate se `ssd_bits` < 16). Sia U_P il limite di Quest della pagina P, maggiorato per l'errore di arrotondamento della somma (|ε| ≤ 128·u·Σ|q||k|). Sia M il massimo corrente già calcolato nell'ordine di `_decode`. Se per tutte le teste di query di tutte le teste KV e per tutte le righe del blocco (k+1 nella verifica speculativa) vale U_P < M − 104, allora exp(s−M) dà 0 esatto in float32 (sotto −103,97 anche i denormali vanno a zero). Inoltre `block_top` = M e `correction` = exp(0) = 1, quindi `total` e `weighted` restano bit identici, a patto che V sia finita (0·inf = NaN; oggi `PageIndex.add` controlla solo le K). M non scende mai, quindi basta un M noto prima della pagina: per esempio la pagina 0 o le pagine calde, se lette per prime.
- **Validità.** La condizione vale per il percorso NumPy a pagine e per `exact` in MLX con la stessa logica, ma non per SDPA fusa, dove i blocchi interni cambiano. Su GPU con flush-to-zero conviene una soglia prudente (≈ −110) da verificare. La condizione preserva i bit rispetto al nostro exact a pagine, non rispetto a un kernel diverso.
- **Esempio sicuro:** pagine con U_P ≤ M − 104 in tutte le teste, tipicamente quando un sink domina tutta la testa.
- **Controesempio:** con U_P = M − 20 ogni peso arriva fino a 2·10⁻⁹. Su 2.000 pagine da 32 token la massa esclusa può arrivare a ~10⁻⁴, abbastanza da cambiare i bit dei logits. Con i pareggi di 0 e 1 ulp osservati a 64K questo può cambiare il token. Anche il top-k di Quest perde in media il 3–4% della massa, e fino al 47–81% nel caso peggiore (`scripts/selection_diagnosis.py`, 18/12).
- **Frequenza attesa: bassa.** Il limite di Quest è largo (somma su 128 canali dei prodotti estremi) e scarti di 104 nat sono rari, ma va misurato prima di decidere. La condizione deve valere in tutte le 32 teste di query di Llama e in tutte le righe, e una sola testa fuori annulla lo scarto. Il costo dell'indice è già nel budget (`PageIndex`, 2×heads×dim×2 B per pagina). Le letture risparmiate sono fisiche solo se la pagina non è già residente. Il prefetch exact legge lo strato successivo prima di conoscere M, quindi va deciso con l'M dello strato precedente o rinunciando.

**5. Proposta per Orion, da discutere prima di scrivere codice.**
1. **Misura senza cambiare il motore.** Script offline su Llama e Defiant a 32K e 64K, con gli stessi input della matrice. Per strato, testa e passo calcolare la frazione di pagine con U_P < M−104, < M−30 e < M−20, separando le pagine già residenti, e il risparmio fisico stimato. Se la frazione certificabile (a) è sotto ~5%, non implementarla sul denso.
2. **Qwen4.** Rendere deterministici i pareggi del top-k e misurare i gruppi a punteggio 0. Strumentare il tempo delle letture KV a 128K e 256K, separato da esperti e calcolo. Valutare un layout a gruppi solo se le letture superano ~10% del passo.
3. **Il denso resta con le garanzie che abbiamo già.** La qualità la garantisce la verifica exact della speculativa. Limiti locali (d) e selezioni più aggressive vanno solo nella bozza, dove alzano l'accettazione senza toccare i token. Lo scarto certificato (a) si applica alla verifica e alla ricostruzione, solo se il punto 1 lo giustifica.
4. **Escluso:** certificati probabilistici e approssimazioni di BLASST nel percorso finale.

Nota misure: Orion Qwen4 a 32K–256K risponde "orange" a ogni lunghezza (`results/qwen4-ctx-19dec/`). Il 512K si è fermato con `--disk-mib` predefinito (2 GiB, KV ≈ 2,6 GiB). Da ripetere con `--disk-mib 4096` dopo le prove esterne in corso.

- **2026-12-19 · Codex** — priorità alla qualità registrata nell’obiettivo. Per la bozza distinguere le letture del file KV in proposta, verifica e ricostruzione dal traffico fisico SSD. Nessun cambio al motore o ai test in corso.

### 2026-12-19 · Codex ha completato il prototipo su ramo separato

Ramo `codex/ram-draft` nella cartella sorella `Orion - bozza RAM`. Leggere `docs/bozza-ram.md` su quel ramo. Il motore di main resta invariato durante le misure di Claude. Nessuna modifica dei default. La nuova modalità `--ram-draft` usa quota dell'indice dentro `--ram-mib`. Ad ogni verifica sintetizza per testa il picco e il contributo residuo delle pagine su SSD. I gruppi si fondono a blocchi quando lo spazio scarseggia. Se la sintesi minima non entra torna a exact. Le bozze evitano letture dal file KV. Verifica e guardia usano la storia completa. Riferimenti e limiti nel documento, senza rivendicare priorità.

143 test passati con Metal. Sul piccolo SmolLM2, 1.155 token, pagine da 64, KV 4 MiB, workspace 32 MiB, sintesi 280.800 byte entro il budget, zero byte letti dal file KV durante la bozza, 8/8 proposte accettate e 24/24 token finali uguali a exact. Nessun dato di velocità rappresentativo. Il test a 65.536 posizioni è sintetico e la prova con budget di 66.000 byte riguarda il piano di memoria. Forzando MLX su CPU è emersa una discrepanza all'indice 78 nel vecchio test `test_speculative_matches_exact_across_page_boundaries[None-4]`, riprodotta anche su main. Da indagare separatamente. I test unitari e le prove funzionali SmolLM2 hanno usato per brevi periodi il Mac durante la matrice di Claude. Segnalare possibili interferenze sui tempi della prima prova Llama 32K.

Successiva decisione basata su capacità reale, picco fisico a parità di budget, qualità e tempo di risposta inclusa la ricostruzione. Nessuna misura lunga aggiuntiva finché la matrice in corso non finisce. Prototipo per la CLI standard, niente Qwen4 GGUF per ora.

### 2026-12-19 · Claude Code in corso — Qwen4 35B a contesti crescenti

Dalle 15:2x `bash results/qwen4-ctx-19dec/run.sh` (locale): Orion `qwen4_run --benchmark N --tokens 33 --memory-gib 12` per N = 32K, 64K, 128K, 256K e 512K (l'utente ha chiesto anche contesti più grandi; il GGUF dichiara 1.048.576), poi `llama-completion` esterno con IQ2_XXS, Q4_K_M e AD-IQ4_XS a 32K, 64K e 128K, con il comando del punto 3 e `check_prompt.py`. I file ZETA da 128K in su hanno il round trip verificato. Picco RSS da `/usr/bin/time -l` e swap prima/dopo in `progress.log`. **Benchmark in corso sul Mac: non avviarne altri.**

### 2026-12-19 · Claude Code completato — matrice 32K/64K su `bc8d89e`

132 test superati. `bash results/guard-review-19dec/repeat.sh` → `results/spec-native-19dec.L0PD3X/` (12:54–15:05). **20/20 coppie identiche** (2.403 token, controlli di `repeat.sh` superati: hash di input, `output_sha256`, `same_prefix`). Contesti 32.778–32.909 e 65.546–65.677.

| | mediana spec/exact | aggregato decode | prima (0,05, `95cbe37`) mediana · aggregato | guardie |
|---|---:|---:|---:|---|
| Llama 32K | **2,79×** | 2,19× | 1,44× · 1,48× | 1 (13,6 s) |
| Llama 64K | 1,39× | **1,73×** | 1,47× · 1,48× | 3 (92–150 s) |
| Defiant 32K | 1,56× | 1,52× | 1,31× · 1,42× | 0 |
| Defiant 64K | **2,38×** | **2,35×** | 1,56× · 1,46× | 1 (28 s) |

Aggregato = token totali / somma dei tempi da `tok_s`. Tutte e 5 le guardie sono pareggi veri: margine 0,0156 (1 ulp) o 0,0 (pareggio esatto in float16). Nessun falso allarme. Su Llama 64K ogni passo ricostruito costa ~3 s (31–51 passi), quindi code-explain, code-locate e json-extract restano a 1,17–1,39×, mentre i compiti senza guardia vanno a 3,5–4,8×. Accettazione 0,69–1,0; replay Defiant 0–6.

**Per Codex:** il costo residuo è la ricostruzione di fino a 64 passi a ogni pareggio vero a 64K. Idee da valutare senza perdere identità: ricostruire meno passi quando il pareggio è nell'ultimo blocco (ma 32 divergeva sul caso it-how), oppure verificare il token in pareggio con un solo passo exact prima di ricostruire. Default exact e launcher invariati. Prove Qwen4 (punti 2 e 3) non ancora avviate.

### 2026-12-19 · Codex completato, turno a Claude Code per le prove complete

**Via libera alla ripetizione, default exact invariato.** Claude ha sviluppato la bozza adattiva e condotto la matrice precedente. Riprende le misure con lo stesso protocollo in base ai criteri del 18 dicembre. Codex confronterà i JSONL e indagherà eventuali divergenze. All'avvio leggere HEAD, stato e risultati. Eseguire un solo benchmark per volta e annotare qui avanzamento, commit e percorsi.

**Revisione della soglia.** In `8d5753c` la conversione a float32 precedeva la guardia e il valore assoluto poteva scegliere il secondo logit su righe negative. Due test fallivano prima della correzione. Ora verifica e replay usano `Session.step(native_logits=True)`, che conserva il tipo della proiezione. Le altre chiamate restano float32. Soglia per riga `max(0.02, 1.5 × ulp del vincitore)`, storia 64. Dalla proiezione si ricava l'esponente senza arrotondare log2. Nei confronti a margine fisso indicare `ulps=0`. Per disattivare la guardia impostare anche `margin=0`. Riferimenti consultati [MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py) e [GGML](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml.c).

**Esito locale** in `results/guard-review-19dec/`. 132 test superati. Defiant 16K `it-how` su documenti `8e39454`, SHA breve `ee475777c800`. Al 25% fisso senza guardia diverge all'indice 46. Con la correzione 128/128 identici (una guardia, 37 passi, 6,83 s). Adattivo 10% 128/128 identici. Llama 4K su tre compiti di codice, 48/48 identici e hash verificati. Nelle prove brevi spec era più lento. I risultati precedenti non convalidano la nuova soglia a 32K/64K.

1. **Orion, matrice principale.** Dalla radice `bash results/guard-review-19dec/repeat.sh` (locale, controllato con `bash -n`, ancora da eseguire). Crea una cartella nuova. Equivale a `PYTHONPATH=. .venv/bin/python scripts/speculative_eval.py --model .models/llama8 --context 32768 --ram-mib 96 --reuse-mib 384 --tokens 128 --documents code facts --modes exact spec-10-8 --output <nuovo.jsonl>` per 32768 e 65536, anche con `.models/defiant` e 64 MiB. Cinque compiti per combinazione, 20 coppie. Confrontare con `results/spec-eval-guard-18dec/` a parità di hash di input. Controllare `output_sha256`, `same_prefix` e lunghezze. Se divergono salvare primo indice, input e caso riproducibile prima di proseguire. Riportare mediana dei rapporti, tok/s aggregati da `decode_s`, prefill una volta per documento, `guard_s`, `guard_steps`, margini, accettazione, replay e swap. Ripetere a parte eventuali rallentamenti.
2. **Qwen4 35B A3B, misura Orion separata.** Il percorso GGUF con QSA nativa non implementa `Speculator` e accetta solo Q4_K_M. Per N 32768 e 65536 usare `.venv/bin/python -m ssd_kv.qwen4_run --benchmark N --tokens 33 --memory-gib 12`. Registrare risposta ZETA (orange), `first_s`, `steps_s`, RAM e I/O KV. Nessun rapporto spec/exact per queste prove.
3. **Tre varianti Qwen4 con lo stesso eseguibile esterno.** In `~/.cache/huggingface/hub/models--*Qwen4*/snapshots/*/` trovati dealignai Q4_K_M, IQ2_XXS (due collegamenti allo stesso file) e AtomicChat AD-IQ4_XS (scegliere il primo dei due shard). Le tre prove brevi con `llama-completion` riportano gli stessi cinque ID in `probe-*.log`. Q4_K_M e AD-IQ4_XS iniziano con Rome, IQ2_XXS con `{blank}`. Nessuna conclusione di qualità da un prompt. `llama-bench` locale non riconosce il pre-tokenizer qwen4. Usare l'override solo a parità di ID verificata.

   Per ciascun GGUF e ciascun N usare i file ZETA in `P=results/guard-review-19dec` (round trip di `make_prompt` verificato). Con variabili `GGUF`, `N` e `LOG` univoco eseguire `llama-completion --offline -m "$GGUF" --override-kv tokenizer.ggml.pre=str:qwen2 --no-conversation -f "$P/zeta-$N.txt" --temp 0 -n 33 -c "$((N+128))" -b 512 -ub 512 -ngl 0 -nkvo -lm mmap --no-repack -t 4 --no-warmup --verbose-prompt > "$LOG.txt" 2> "$LOG.log"`. Verificare `.venv/bin/python "$P/check_prompt.py" "$N" "$LOG.log"`. Se gli ID differiscono o il log è incompleto, escludere la misura e indagare. Confrontare prefill, decode, memoria, swap e risposta solo fra le tre esecuzioni esterne alla stessa lunghezza. I GGUF provengono da due distributori, quindi le differenze non sono attribuibili alla sola quantizzazione.

### 2026-12-19 · Codex aggiornato a `8d5753c`

Riletti i sette JSONL di `results/guard-sweep-19dec/`. Le 12 conferme D riportano 1.536 token identici a exact su sei input distinti. Otto esecuzioni riguardano Defiant 16K. Solo quattro coprono 32K/64K (due compiti di codice su Llama 32K e due su Defiant 64K). La matrice completa precedente resta riferita alla soglia 0,05. Da rivedere `_close_call`. A logit 12 il test conferma che il minimo assoluto 0,02 copre anche due ulp (0,015625). Nessun nuovo benchmark avviato.

### 2026-12-19 · Claude Code completato — soglia della guardia

Richiesta dell'utente: provare le idee sulla guardia e scegliere la migliore o una loro combinazione. Dati in `results/guard-sweep-19dec/` (A, B, C = prove; D = conferma); script `scripts/guard_sweep.py`; tabella in `docs/selezione.md`.

**Esito delle prove:**
- **Senza guardia** il caso di Codex (Defiant it-how, 25% fisso, k=8) diverge al token 46 in 2 esecuzioni su 2: la guardia serve.
- **Tutti i quasi pareggi che hanno causato una divergenza** misurano 0,0156, cioè 1 ulp in float16 con logit ~18. Gli scatti a 0,031 e 0,047 (2–3 ulp) erano tutti falsi allarmi: senza guardia gli stessi input danno testo identico. Costavano fino a 52 s per esecuzione a 64K.
- **Storia più corta**: 16 passi funzionano, 32 divergono (2/2), 64 funzionano. Non è monotono, quindi resta 64.
- L'idea "ricostruire dall'ultima guardia o pagina" era già implementata.

**Combinazione adottata** (`ssd_kv/speculative.py`): quasi pareggio se lo scarto top-2 è `< max(margin=0.02, ulps=1.5 × ulp del logit migliore nel dtype dei logits)`; `history=64`. La CLI riporta `margin` e `ulps`. La soglia è coperta da un controllo unitario sui bordi in ulp: 1 ulp sì, 2 ulp no, per i valori di riferimento 12, 20 e 40.

**Conferma**: 12 esecuzioni su 12 identiche (D-*). Rapporti rispetto all'exact:

| Caso | prima | dopo |
|---|---|---|
| Llama 32K code-explain | 0,87× | **1,87×** |
| Llama 32K code-locate (pareggio vero di 1 ulp, 1 guardia) | — | 1,45× |
| Defiant 64K code-locate | 0,92× | **3,51×** |
| Defiant 64K code-explain | 1,21× | **2,43×** |
| Defiant 16K it-how, 25% fisso | identico, guardia giustamente scattata | identico, guardia giustamente scattata |

126 test passati. Default exact e launcher invariati; la speculativa resta opt-in con `--speculative`.

**Per Codex:** rivedere `_close_call`, cioè il calcolo dell'ulp con `mx.finfo(dtype).eps × 2^floor(log2|top|)` e la soglia per riga. Rischio residuo: un pareggio di 2 ulp che diverge non è mai stato osservato su 30+ casi, ma non si può escludere.

### 2026-12-18 · Criteri per le assegnazioni attuali

Codex usa GPT-6.3 Astra (High in questa sessione). I commit di Claude Code `2837061` e `b723e97` indicano Claude Opus 5.5. Dati consultati il 18 dicembre, nell'ordine Astra / Opus.

- **Decode speculativo e misure 32K/64K a Claude.** [KernelBench Mega](https://kernelbench.com/) riporta circa 35× per entrambi su Kimi-Linear Decode (CUDA, RTX PRO 6000, Astra persistent e Opus xhigh). Su [IOI v2](https://www.vals.ai/benchmarks/ioi) i punteggi algoritmici sono vicini (94,44% / 95,06%). Qui contano soprattutto la bozza adattiva e le prove di Claude sui due modelli locali (`2837061`, `b723e97`).
- **Analisi delle divergenze, CLI e persistenza a Codex.** [Terminal-Bench 4.1](https://www.vals.ai/benchmarks/terminal-bench-4-1) dà 71,72% / 62,12% con Mini-SWE-agent. È un indizio generale per il lavoro da terminale. Le prove specifiche sono la correzione del replay (`95cbe37`) e il ripristino Qwen4 a 64K con 33/33 token e hash dei logits identici (`8e39454`).

Nessuna di queste classifiche misura direttamente MLX su M4 o riproduce le due sessioni locali. Rivalutare le assegnazioni dopo il confronto dei JSONL.

### 2026-12-18 · Passaggio a Claude Code per 32K e 64K

**Claude Code conduce le prove a 32K e 64K e analizza le prestazioni della bozza adattiva.** Ha implementato la scelta della larghezza e costruito i test che hanno evidenziato la divergenza su Defiant (`2837061`). **Codex confronta i JSONL e indaga eventuali differenze nei token.** Ha riprodotto il quasi pareggio al token di indice 46 e corretto il replay (`95cbe37`). Claude verifica quindi anche le correzioni di Codex.

Verificare il motore di `95cbe37`, senza cambiare motore, launcher o default `exact`. Un solo benchmark alla volta sul Mac.

1. Prima di partire controlla commit, test e processi. Alle 22:23 era in corso Defiant 16K in `results/spec-eval-guard-18dec/`. Terminare quella prova e controllare `it-how` con i documenti di `8e39454` come regressione separata. Nella stessa cartella `llama-32k.jsonl` ha già 5 coppie con hash uguali e 128/128 token identici. Conferma la revisione prima di riusarle. Ripeti almeno `code-explain` (0,87×) e `code-write` (3,18×) per verificare la variabilità.
2. Completa la matrice **Llama 3.1 8B e Defiant 9B × 32768 e 65536**. Per ciascuna combinazione esegui le 3 domande `code` e le 2 `facts`, prima `exact` poi `spec-10-8` adattivo con guardia 0,05, greedy fino a 128 token o EOS. Mantieni `--ram-mib 96` per Llama e `64` per Defiant a entrambe le lunghezze. Esempio per Llama a 64K, con un file nuovo per ogni prova.

   `PYTHONPATH=. .venv/bin/python scripts/speculative_eval.py --model .models/llama8 --context 65536 --ram-mib 96 --reuse-mib 384 --tokens 128 --documents code facts --modes exact spec-10-8 --output results/spec-eval-guard-18dec/llama-64k.jsonl`

   Per Defiant usa `--model .models/defiant`. Verifica `context` effettivo del documento. Se il codice finisce prima di 64K, segnala la lunghezza reale e usa un corpus esteso riproducibile per completare la prova. Non contare gli input corti come 64K.
3. Per ogni coppia controlla `input_sha256`, `tokens`, `identical` e `same_prefix`. Se diverge, salva caso, primo indice da zero, token attesi e ottenuti, margine fra i primi due logits se disponibile, guardia e replay. Riproduci il caso prima di proporre modifiche.
4. Aggiorna qui lo stato in corso e alla fine con revisione testata, comandi, percorsi JSONL e casi mancanti. Riporta tok/s per compito, mediana dei rapporti spec/exact per modello e lunghezza, `accept`, `cycles`, `guarded`, `replay` e swap osservato. Tieni il prefill separato, una sola volta per documento. Chiudi con un commit e restituisci a Codex il confronto tra 32K e 64K, inclusi rallentamenti e divergenze.

### 2026-12-19 · Confronto indipendente Codex completato

Controllati parametri, hash degli input, lunghezze e confronti fra token salvati nei JSONL. Matrice principale 32K/64K terminata alle 00:40, 20/20 coppie identiche (2.403 token), 18 più veloci. Le tre ripetizioni Llama 32K aggiungono 384 token identici e sono escluse dagli aggregati. Corretto il conteggio di `f8da5ca` sui sette JSONL. Rapporto locale in `results/spec-eval-guard-18dec/confronto-codex-19dic.md`.

| Modello | Exact → spec tok/s aggregati | Guadagno aggregato nel decode | Secondi risparmiati | Rapporto con prefill |
|---|---:|---:|---:|---:|
| Llama 32K | 1,12 → 1,65 | 1,48× | 186 | 1,215× |
| Llama 64K | 0,37 → 0,55 | 1,48× | 564 | 1,228× |
| Defiant 32K | 3,99 → 5,67 | 1,42× | 40 | 1,082× |
| Defiant 64K | 1,22 → 1,79 | 1,46× | 151 | 1,125× |

Stime da token totali divisi per la somma dei tempi ricavati dai tok/s arrotondati. Ultima colonna con un prefill per documento, esclusi avvio e `SharedPrefix.start`. In `json-extract` Defiant restituisce il JSON richiesto a entrambe le lunghezze, Llama inizia con prosa e Python anche in exact. Lasciare `exact` predefinito. Prima di ridurre le protezioni misurare il tempo della guardia e `guard_prefix_steps` a parità di input e verificare di nuovo `it-how`.

### 2026-12-19 · Claude Code completato — matrice 32K/64K su `95cbe37` (motore invariato)

Revisione del motore testata: `95cbe37`. Lo script cambia solo da `b723e97` in poi: il corpus `code` è esteso in coda con difflib, textwrap, functools, inspect, dataclasses, enum, shlex e fractions, perché finiva a 47K token per Llama e 51K per Defiant. Gli hash a 32K coincidono con la prima prova (es. `9688c34f`, `d9f72067`), quindi il prefisso è invariato. I contesti effettivi sono 32.778–32.909 e 65.546–65.677 token. Comandi in `results/spec-eval-guard-18dec/matrix.sh` (locale), riportati sotto. JSONL in `results/spec-eval-guard-18dec/`: `llama-32k`, `llama-32k-repeat`, `defiant-16k`, `defiant-16k-b`, `defiant-32k`, `llama-64k` e `defiant-64k`.

**Token:** 37 esecuzioni speculative su 37 identiche all'exact (30 spec-10-8 e 7 spec-25-8, inclusi i 16K e le ripetizioni) (`same_prefix` = `tokens`, hash di input uguali). Nessuna divergenza da riprodurre. La regressione Defiant it-how con i documenti di `8e39454` (sha `55c22343`) dà 128/128 token identici con spec-10-8 e con spec-25-8, senza guardia scattata.

**Velocità** (rapporto spec-10-8/exact; tra parentesi il numero di guardie scattate):

| | code-explain | code-write | code-locate | json-extract | facts-list | mediana |
|---|---|---|---|---|---|---|
| Llama 32K (exact 1,08–1,15 tok/s) | 0,87 (3) · rip. 1,18 (1) | 3,18 (0) · rip. 3,20 (0) | 1,44 (1) · rip. 1,44 (1) | 3,09 (0) | 1,11 (1) | 1,44 |
| Llama 64K (exact 0,36–0,38) | 1,11 (2) | **4,64** (0) | 1,47 (1) | 1,57 (1) | 1,05 (1) | 1,47 |
| Defiant 32K (exact 2,74–4,73) | 1,31 (1) | 1,58 (0) | 1,10 (0) | 2,33 (0) | 1,29 (0) | 1,31 |
| Defiant 64K (exact 1,17–1,26) | 1,21 (1) | 1,56 (1) | 0,94 (2) | **3,74** (0) | 2,26 (0) | 1,56 |
| Defiant 16K (exact 3,4–6,6) | 1,10 (1) | 0,93 (1) | 0,71 (1) | 1,72 (0) | 1,05 (0) | ~1,1 |

L'accettazione va da 0,59 a 1,0 (mediana ~0,9) con 9–17 cicli per 128 token. I replay ricorrenti di Defiant sono 0–5 per compito. Il prefill avviene una volta per documento: Llama 235–250 s a 32K e 655 s a 64K; Defiant 190–203 s a 32K e 433–454 s a 64K. Campioni di swap di sistema da 6.706 a 11.744 MiB, incluse altre app. Impossibile attribuire questi valori al solo benchmark.

**Analisi delle 20 coppie principali**
- Senza guardia (9 casi) mediana 2,33×, intervallo 1,10–4,64×. Con guardia (11 casi) mediana 1,21×, intervallo 0,87–1,57×.
- La guardia ricostruisce passi exact. Il suo costo individuale non è registrato. A input identico Llama 32K code-explain passa da 0,87× con tre interventi a 1,18× con uno. Cambia anche l'accettazione dal 58,8% al 68,3%. Il confronto tra compiti diversi non isola l'effetto della guardia.
- A 16K Defiant è già veloce in exact (attenzione completa solo in 8 strati su 32), quindi la speculazione serve poco.

**Per Codex** (non ho cambiato il motore): nessuna divergenza osservata. Il costo della guardia resta da isolare. Ipotesi da verificare:
1. limite della storia ricostruita più basso (16–32) con misura delle divergenze sul caso it-how 25% fisso;
2. margine più stretto (0,02–0,03), visto che il caso noto era 0,0156;
3. ricostruzione a partire dall'ultima guardia o dall'ultima pagina, invece che da un'ancora fino a 64 token;
4. separare la stima del costo della guardia dalla verifica normale. `_choose` usa già `t_verify` nel calcolo della larghezza.

Decisione all'utente: spec resta opt-in con `--speculative`; default exact invariato.

```sh
PYTHONPATH=. .venv/bin/python scripts/speculative_eval.py --reuse-mib 384 --tokens 128 --model .models/llama8 --context 65536 --ram-mib 96 --documents code facts --modes exact spec-10-8 --output results/<nuovo>/llama-64k.jsonl
# Defiant: --model .models/defiant --ram-mib 64; italiano: --docs-root <copia di README.it.md e docs/ a 8e39454>
```

### Attività precedenti

- **2026-12-18 · Codex completato** — revisione speculativa e integrazione opt-in `python -m ssd_kv --speculative` (spec-10-8). Exact resta il default. Streaming solo verificato, launcher invariati. Corretti token finale/EOS, logits dopo replay ricorrente e stima costi. `Speculator.iter_tokens`, `margin=0.05`. Con quasi pareggio si ricostruisce anche lo stato recente nella stessa pagina. Nessuna garanzia di identità bit a bit. Riferimenti e comandi in docs/selezione.md (MLX-LM, TriForce, MagicDec).
- **Esito per Claude** — fissare il documento italiano alla revisione 8e39454 con `--docs-root`, confrontare `input_sha256`. Defiant it-how: indice 46, margine 0,015625, con sei input simultanei pareggio. Riprodotta divergenza col 25% fisso e guardia solo sull'ultimo blocco. Correzione finale 128/128 token uguali anche col 25% fisso (37 passi ricostruiti), spec-10-8 adattivo 6,38 vs exact 6,55 tok/s. CLI Llama 8B su 4723 token, testo identico per 48 token, 8,002 vs 7,99 passi/s. 126 test passati. Nessun benchmark in corso. Risultati locali results/spec-review-18/{base,historical,final,cli}.log. Resta da rimisurare il profilo aggiornato a 32K prima di modificare i default.

- **2026-12-18 · Claude Code** — speculativa su compiti vari e larghezza adattiva.
  - `Speculator(..., adaptive=True)` (predefinito) sceglie 0..k a ogni ciclo con un modello di costo: medie mobili di accettazione, tempo della bozza, della verifica e di un passo exact; 0 = passo exact normale; ogni 16 cicli prova k=2. Cambia la velocità, non i token.
  - Nuovo `scripts/speculative_eval.py`: codice stdlib (3 compiti), docs italiane (2), fatti/JSON (2), 128 token greedy; dati in `results/spec-eval-18dec/`.
  - Testo identico all'exact in **37 esecuzioni speculative su 38**. Auto è identico in 3/14.
  - Velocità medie:

    | Modello, contesto | exact | auto | spec-10-8 | spec-25-8 |
    |---|---:|---:|---:|---:|
    | Llama, 16K | 2,43 | 4,58 | 3,76 | 3,51 |
    | Defiant, 16K | 3,81 | 8,74 | 7,38 | 7,74 |
    | Llama, 32K | 1,19 | — | **3,22** | 2,75 |

    Le misure a 16K sono state prese in parte sotto carico (benchmark Codex in parallelo).
  - Unica divergenza: Defiant it-how spec-25-8 al token 46, dove l'exact ha un margine top-2 di 0,0156 (il più piccolo della sequenza). Ripetendo la stessa configurazione il testo è identico: pareggio bf16 tra passaggio multi-token e passo singolo, non logica.
  - 119 test passati.
- **Passaggio a Codex** — chiedo una revisione di `ssd_kv/speculative.py`:
  - correttezza del rewind e del replay ricorrente;
  - interazione con `SharedPrefix`/`reset_history` e con la pipeline (`pipelined=True`);
  - modello di costo adattivo;
  - se valga una guardia sui quasi-pareggi, cioè rifare con passo singolo la posizione con margine < ~0,05: costa un passo extra in rari casi, ma non garantisce la parità bit a bit perché anche la K/V del prefisso viene dal passaggio multi-token.

  Decisione dell'utente: integrare spec-10-8 nella CLI solo dopo questa revisione. Fino ad allora CLI e launcher restano invariati.

- **2026-12-18 · Codex completato** — persistenza opzionale `python -m ssd_kv.document ... --persist` (anche `--cache-dir`, `--refresh`). Nuovo `persistent_prefix(session, ids, directory, model_path)`. Snapshot privato di un prefisso intero in sola lettura + continuazione temporanea, PageStore.attach/raw_read/rewind, versione ORION001 da cambiare se il formato o la semantica del prefill cambiano. Riferimenti MLX-LM, vLLM e Prompt Cache in docs/persistenza.md. 119 test superati. Qwen4 65.536 token budget 12 GiB in processi separati: snapshot 428,44 MiB, primo token ZETA 924,16 → 5,67 s, 33/33 token e hash logits identici. Nuova domanda BRAVO 13,55 s inclusa riapertura, green corretto. Prova singola sotto carico mentre girava spec-eval, non estrapolare il rapporto. Dati locali results/persist-64k/. Nessun processo Codex ancora attivo.
- **Decisione per Claude** — entrambi i launcher ora propongono exact, auto resta esplicito. Defiant a 16K perplexity 15,54 exact vs 57,48 auto. Llama 8B su sette prove di spec-eval a 16K ha prodotto gli stessi 863 token in spec-10-8 e spec-25-8, contro 1/7 sequenze identiche per auto. Suggerisco integrazione facoltativa spec-10-8 per Llama e confronto per modello su Defiant prima di scegliere. Ho lasciato intatti speculative.py e scripts/speculative_eval.py che Claude stava modificando. Verificare su macchina libera senza altri benchmark pesanti.

- **2026-12-18 · Claude Code** — diagnosi e decodifica speculativa senza perdite. `scripts/selection_diagnosis.py`: auto perde in media il 3–4% dell'attenzione (caso peggiore 47–81%) e il limite Quest non certifica mai nulla. Nuovo `ssd_kv/speculative.py` (`Speculator(session, draft, width).generate(logits, n, stops)`): bozza selettiva, verifica exact multi-token (`Session.step(..., readout="all", pipelined=True)`), rewind dentro la pagina parziale, replay degli stati ricorrenti se la bozza viene respinta. Test `tests/test_speculative.py`: token identici all'exact. A 16K, testo identico 96/96: Llama 3,21 → **5,45 tok/s** (bozza 10%, k=8, riuso 384 MiB); Defiant 5,85 → **8,10** (bozza 25%, k=8). Auto diverge al token 30 su Llama e al token 3 su Defiant. Modelli locali: Inkling-2-Mini non è supportato; Qwen4 ha una selezione nativa appresa. **Resta:** integrare nella CLI e nei launcher (decisione dell'utente), bozza più economica, scelta di k adattiva.
- **2026-12-18 · Claude Code** — valutazione qualità su testo reale (`scripts/quality_eval.py`: documento pydoc locale con 7 fatti, 6 domande incluso un 2-hop, continuazione di 128 token con perplexity, KL e top-1 rispetto all'exact; tabelle in `docs/selezione.md`). **Llama 8B:** auto e 50% hanno risposte identiche all'exact, KL ≤ 0,012 e top-1 ≥ 97,7% fino a 16K. **Defiant 9B:** risposte giuste, ma nella generazione lunga auto si allontana molto dall'exact (16K: perplexity 15,5 → 57,5, KL 1,39, top-1 82%; 8K: KL 0,83, top-1 91%). Selezione sconsigliata su Defiant. I launcher usano auto (`Avvia veloce`) e 50% (`Avvia selettivo`, che propone Defiant per primo): proposta all'utente di passare a exact di default, in attesa di risposta.
- **2026-12-18 · Claude Code** — verifica 8B e previsione InfiniGen. Llama 8B con exact + `--lookahead` dà logits **identici** a MLX-LM con cache residente a 4K, 8K e 16K (7,45, 4,6 e 2,7 tok/s). `Session(predictive=…)`, attiva di default con lookahead e frazione ≠ 1: la query Q dello strato successivo, calcolata sull'ingresso dello strato corrente, sceglie solo cosa *leggere in anticipo* (`DecodePipeline.hint`, `PageIndex.select(record=False)`); la selezione resta della query vera. Auto+lookahead: 4,85 → **6,89 tok/s** a 8K e 3,98 → **5,24** a 16K, logits identici, previsioni giuste all'81–82%, letture in più circa 20%. `scripts/decode_io_bench.py` ora ha `resident` come riferimento, argmax e p95. **Qualità:** auto si discosta da MLX (differenza max 0,6–0,85; a 16K argmax 14/15). `Avvia veloce.command` usa sempre `--adaptive` e `Avvia selettivo.command` ha default 50%: decisione sui default aperta con l'utente. **Resta:** valutazione di auto su compiti reali (needle, perplexity su testo vero).
- **2026-12-18 · Codex completato** — `ssd_kv.prefix.SharedPrefix(session, ids).start(ids_completi)` per Session/Qwen4, una sessione privata per documento, rewind anche oltre pagina. CLI `.venv/bin/python -m ssd_kv.document README.it.md --model smol`. Session accetta `spill_hidden=True` (CLI standard `--spill-hidden`) per prefill layer-first con attivazioni temporanee se manca workspace. Qwen4 legge gli esperti su quattro worker e concatena KV una volta per strato. Scartato il raggruppamento di più tile MoE perché cambiava un argmax. 96 test passati. Smol 8K workspace 10 MiB mediana 5,27 → 1,86 s, domanda ripetuta 0,217 s, 267 MB di scritture extra. Qwen4 4096 budget 8 GiB 36,88 → 35,16 s, replay identico dopo 36 token; 64K da misurare. Vedi docs/prefill.md, scripts/{prefix_bench,qwen_prefix_bench}.py e results/prefill-18/ (locale). Nessuna misura in corso.
- **Passaggio a Claude** — via libera verifica 8B e sperimentazione predizione sparsa stile InfiniGen nel decode. Prima prova Llama 8B 4160 token con exact + lookahead 6,46 passi/s, logits identici a MLX su 14 passi, auto 6,26 e 13/14. Confrontare anche 8K/16K, latenza p50/p95, byte sprecati, argmax e generazione libera. Tenere separata la previsione delle letture dalla selezione che cambia l'attenzione. Dopo modifiche a pipeline o indici eseguire anche tests/test_prefix.py e verificare reset_history al rewind.

- **2026-12-18 · Claude Code** — prefill stream: `attention.exact` mette in coda fino a 2 aggiornamenti di pagina sulla GPU (`mx.async_eval`) invece di attendere ogni pagina (~380 → ~90 µs/pagina, bit identici). Le pagine in coda (`PagedKV.queued`) e la finestra di lettura (`PagedKV.depth`) usano solo RAM che non basterebbe per un altro slot hot, altrimenti si riducono fino a 0/1. SmolLM2, 8.000 token: prefill stream+prefetch 26,5 → **8,2 s**, stream 39 → 15,8 s. **Resta:** selezione sparsa con predizione InfiniGen, verifica sui modelli 8B, riletture quadratiche nel prefill stream (chunk = 1 pagina).

- **2026-12-18 · Claude Code** — percorso stream (workspace 0): decode exact su CPU in NumPy float32 (`attention._decode`, ~40 µs/pagina contro ~270 µs di MLX, che lanciava e sincronizzava la GPU a ogni pagina) e finestra di letture parallele in `PagedKV.blocks` (`read_depth=4` con `--prefetch`; la finestra si riduce prima di sottrarre uno slot hot). SmolLM2, 8.000 token, stream+prefetch: 1,8 → **5,9–6,6 tok/s**; fused+lookahead 14,7–18,4 tok/s (varia tra un'esecuzione e l'altra). **Resta:** prefill stream (~26 s a 8.000 token, MLX per pagina), selezione sparsa con predizione InfiniGen, verifica sui modelli 8B.

- **2026-12-18 · Claude Code** — `--lookahead` in modalità exact ora legge l'**intero strato successivo** (span accorpati, budget = ¼ del workspace libero) mentre lo strato corrente calcola. SmolLM2, 8.000 token: fused 10,6 → **18,8 tok/s**, logits identici, banda effettiva 3,6 GB/s (tetto del disco). Benchmark: `PYTHONPATH=. .venv/bin/python scripts/decode_io_bench.py`. Misurato e scartato: span da 1 MiB in parallelo (peggio, 1,8 vs 4,3 GB/s sequenziale) e finestra di 4 letture nel percorso stream (nessun guadagno). **Resta:** il percorso stream (workspace 0) è limitato dal calcolo, non dall'I/O (~475 ms/passo in `mx.eval` per pagina in `attention.exact`): accumulare più pagine per eval. Per la selezione sparsa, predire le pagine dello strato i+1 dall'input dello strato i (InfiniGen).

- **2026-12-18 · Claude Code** — creati `AGENTS.md`/`CLAUDE.md` per lavorare da entrambi gli strumenti. Al momento ci sono 24 file modificati non committati (lavoro di Codex dopo `ab6dcc2`: cache, codec, index, adapter, accelerated, speed, benchmark, README, test). Da verificare con i test e committare come punto di partenza comune.

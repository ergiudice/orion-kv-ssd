# Orion KV-SSD — note condivise per gli agenti

Questo progetto viene sviluppato in parallelo da **Codex** e da **Claude Code**.
Codex legge questo file direttamente; Claude Code lo legge tramite `CLAUDE.md`.
Tieni qui solo ciò che serve a entrambi.

## Obiettivo di progetto concordato con l’utente

Rendere utilizzabili in locale modelli e contesti che non entrerebbero nella VRAM o memoria unificata disponibile, sfruttando lo spazio su SSD. A parità di memoria disponibile deve crescere ciò che si può fare. La KV completa e, dove supportato, i pesi e gli esperti restano accessibili su SSD. La memoria veloce serve alla parte attiva e a strutture compatte con un limite esplicito.

**Priorità concordata con l’utente il 19 dicembre 2026. La qualità della risposta viene prima della velocità.** A parità di modello, input e budget di memoria, verificare prima correttezza, completezza, uso dei dettagli lontani e rispetto delle istruzioni. Misurare separatamente la fedeltà a `exact`. Una risposta identica al riferimento può contenere gli stessi errori. Solo fra soluzioni che preservano la qualità scegliere la più veloce. Indagare regressioni e divergenze prima di cambiare i default.

Per ogni innovazione indicare quale limite sposta, cosa risiede su SSD, quanto resta in memoria e come si comporta quando lo spazio finisce. Distinguere il budget KV dal picco del processo, dal workspace e dallo swap. Valutare fedeltà, latenza iniziale, fluidità della risposta e traffico SSD su un uso concreto. Le misure servono a scegliere lo sviluppo. Un guadagno ottenuto semplicemente concedendo più memoria non dimostra progressi verso l’obiettivo.

## Progetto

KV cache attiva su SSD per inferenza MLX su Mac Apple Silicon (M4, 24 GiB).
Pacchetto Python in `ssd_kv/`, test in `tests/`, documentazione in `docs/`, misure in `results/`.
Dossier di partenza: "MLX SSD-backed KV Cache v2.0" (16/12/2026). Scelte di progetto in `docs/scelte.md`.

- Ambiente: `.venv/` (MLX 0.32.5, MLX-LM 0.32.2). Usa sempre `.venv/bin/python`.
- Test: `.venv/bin/python -m pytest tests -q`
- CLI: `.venv/bin/python -m ssd_kv --help`
- Modelli e riferimenti locali in `.models/` e `.refs/` (non versionati).

## Regole di coordinamento

- Richiesta utente: prima di iniziare rileggere Stato, commit e test disponibili. Prima di aggiungere funzionalità cercare riferimenti utili su GitHub o nelle pubblicazioni, annotare le scelte e aggiornare Stato durante il lavoro e alla fine.

1. **Un agente alla volta sugli stessi file, con il registro dei turni.** Ogni sessione ha un nome (oggi **Pri** e **Stu**, due sessioni di Claude Code; Codex usa **Cod**). Prima di modificare o misurare: `python3 scripts/turni.py` mostra chi ha cosa, `prendi NOME "lavoro" file…` prenota, `lascia NOME file…` libera.
   - Se `prendi` rifiuta, non toccare quel file: scrivi a chi lo ha o lascia una `nota`. Non liberare i turni altrui, salvo che lo chieda l'utente.
   - `misure` è una risorsa come i file: serve a chi carica modelli, misura tempi o lancia la suite completa. Lasciala appena la prova finisce.
   - `AGENTS.md` si prende per pochi minuti, si committa e si lascia subito.
   - **Tre agenti:** Pri e Stu si scrivono con i messaggi fra sessioni, che a Cod (Codex) non arrivano. Con Cod si usa `python3 scripts/turni.py nota NOME "a Cod: …"`, e Cod risponde allo stesso modo con "a Stu: …" o "a tutti: …". `prendi` e `lascia` mostrano a ciascuno le note nuove per lui. Prima di iniziare e prima di chiudere un lavoro: `python3 scripts/turni.py leggi NOME`.
   - Per committare solo i tuoi file: `git commit -m "…" -- file…`. Niente `git add -A`, `stash`, `restore` o cambi di ramo in questa cartella: toccano anche il lavoro dell'altro.
   - Modifiche non committate e non prenotate da nessuno: chiedi all'utente prima di toccarle.
   - **Delega** (voluta dall'utente il 26 dicembre): Pri, Stu e Cod possono affidarsi compiti a vicenda con un messaggio che dice cosa fare, quali file, come si capisce che è finito. Chi riceve accetta o rifiuta, prenota i file e risponde con esito e verifiche. Chi affida controlla il risultato prima di darlo per buono. Niente compiti fuori dal piano concordato. Download, GitHub e tutto ciò che richiede il sì dell'utente si chiedono all'utente, non all'altra sessione.
   - La GPU è una sola: le misure restano in fila. In parallelo vanno revisione, test leggeri, documentazione e file diversi.
2. **Chiudi ogni sessione con un commit locale** (o lascia scritto qui sotto perché non l'hai fatto), così l'altro agente parte da uno stato pulito. Il commit locale non richiede il sì dell'utente, **l'invio su GitHub sì, ogni volta**. Includi solo le tue modifiche.
3. **Aggiorna questo file ogni volta che fai qualcosa**, non solo a fine sessione: chi legge deve sapere **cosa** è cambiato, **come** e **perché**, cosa resta e quali misure sono in corso. Vale anche per prove scartate e lavori a metà.
4. Non riscrivere il lavoro dell'altro agente senza motivo; se cambi un'interfaccia pubblica di `ssd_kv/`, annotalo nello Stato.
5. Benchmark lunghi: scrivi in `results/<nome>/` (ignorato da git salvo fixture pubblicate) e citane il percorso nello Stato.
6. Documentazione utente in italiano (`README.it.md`, `docs/`) e inglese (`README.md`): tienile allineate.
7. **Per assegnare un compito incrocia i benchmark pubblici dei modelli effettivi con le competenze dimostrate nel progetto.** Verifica le versioni e cerca online prove pertinenti e comparabili. Nello Stato cita fonte, data, limiti, commit o misure locali e motiva la scelta. Aggiorna il confronto al cambio di modello o di tipo di lavoro. Se il benchmark è indiretto o il divario è minimo, pesa di più la correttezza e la prestazione riproducibile sul nostro hardware. Se mancano dati, dichiaralo e usa una prova locale breve a parità di condizioni.

## Decisioni dell'utente ancora valide

- La risposta finale deve essere **identica** token per token, anche per codice e testi strutturati. Riferimento: il percorso con RAM (prefill per strato e attenzione fusa, il predefinito `auto`). Le approssimazioni restano facoltative e spente.
- L'SSD si usa solo quando serve. Metodi validi per più modelli, non per uno solo.
- Obiettivo finale 1M di contesto, in pausa. Riscrittura in Rust esclusa.
- Dal 22 dicembre 2026: ottimizzare e completare ciò che esiste, senza funzioni nuove fuori dal piano concordato (affidabilità, velocità con gli agenti, Glimmer in chat e server, consegna).
- Chiedere prima di scaricare modelli. Non toccare le configurazioni personali dell'utente.

## Stato

Qui solo le voci recenti: gli agenti locali leggono questo file a ogni sessione. Quando ne aggiungi una, sposta le più vecchie in [docs/storico.md](docs/storico.md).

### Studi da non perdere

- **Modelli ausiliari per Qwen4** (studio di Codex, 21 dicembre, [storico](docs/storico.md)): DFlash-2 è integrato. MTP da 3,8 GB, già sul Mac, [studiata e non integrata](docs/qwen4-mtp.md).
- **Recupero di turni e indici** (Codex): [QSA e DFly2](docs/qwen4-indice.md), [esperti e HeadMem](docs/qwen4-esperti-headmem.md), [cache globale](docs/qwen4-cache-globale.md). Conclusione comune: tenere lo storico completo.

### 2026-12-27 · Claude Code (Stu) — solo gli esperti giusti in RAM, nessuna modifica al motore

- **Perché:** l'utente chiede se convenga tenere in RAM solo gli esperti che servono, e vuole un sistema usabile. [Studio, misure e progetti letti](docs/prossimi-passi.md#tenere-in-ram-solo-gli-esperti-giusti-27-dicembre-2026).
- **Risposta:** Orion lo fa già, circa 4 GiB coprono l'80% delle richieste. Da 8 a 12 GiB le letture calano di molto e la velocità no: il disco è un quarto del tempo, il resto è GPU e attese fra gli strati.
- **Scartati:** GPU tenuta sveglia, letture raggruppate per esperto, strati calcolati in anticipo. Non rifarli.
- **Pista aperta per Qwen4:** fondere le operazioni di ogni strato in meno nuclei, stessi bit. Guadagno non misurato.
- **Trappola di misura:** ripetere `verify` senza `commit` cambia gli stati ricorrenti. Vanno salvati e ripristinati (`soffitto.py`).

### 2026-12-26 · Cod — accettazione su testo nuovo
Cod ha integrato ExactLookup._agreement in speculative.py e tests/test_accetta.py. Solo la lunghezza di verifica cambia. [Risultati](docs/qwen4.md#accordo-tra-bozze-successive-di-qwen4) in `results/accetta-26dec/`. Due sessioni Hermes, 1.115 token identici ai rispettivi replay, 71,27 → 74,05% diretti, 439 → 431 accettati, velocità invariata. Scartata la variante più aggressiva (hermes2). Suite su copia congiunta delle 20:06, 402 passati e 2 saltati. Successivi lavori di Stu su Glimmer esclusi. Commit locale fatto da Stu il 27 dicembre, con il sì dell'utente, dopo rilettura, 55 test mirati e la suite del 26 insieme alle modifiche di Glimmer (405 passati, 2 saltati).

### 2026-12-26 · Claude Code (Stu) — Glimmer legge uno strato in un colpo solo

Codice in `6f4d1dc`. [Misure e scarti](docs/glimmer.md#uno-strato-una-lettura-26-dicembre-2026), script in `results/glimmer-26dec/`.

- **Perché:** l'utente vuole un modello di dimensione simile ma più capace, e Glimmer è più forte di Qwen4 nei punteggi pubblicati da Meta. **Tiene il file AtomicChat attuale: niente download di quello ufficiale, non riproporlo.**
- **Come:** `_entries` legge ogni strato in un blocco di memoria riusato (`_span`, `_memory`, `Layer.block`), 2,3 → 3,1 GiB/s. Niente doppia copia da NumPy, 1,3 GiB in meno. `rows` sceglie da 8 a 48 righe dal tempo di lettura misurato, `qmm(…, group=8)`.
- **Esito, prove alternate:** +10, +18 e +28% su tre domande, prima parola 6,7 → 5,75 s, token identici. Il 1,3 → 2,0 tok/s visto all'inizio veniva da prove con memoria libera diversa: non citarlo.
- **Interfaccia:** le matrici lette da un altro thread sono viste create sul flusso di chi calcola (`self.lane`). Senza, MLX dà «There is no Stream».
- **Scartati:** margine di memoria ridotto (swap), nessuna cache dei file, un solo blocco di riserva, matrice finale a gruppi di 8, altra temperatura dell'albero, copia ridotta in RAM.
- **Limite rimasto:** la RAM libera. Ogni passaggio rilegge ancora circa 7,8 GiB.
- **Trappola di misura:** una prova del server senza `--chats` e `--memory` usa le cartelle vere dell'utente. Questa volta non vi ha scritto nulla. Usare `--no-chats --no-memory` o cartelle di prova.
- **Suite:** 405 superati, 2 saltati, con le modifiche aperte di Cod in `speculative.py`.

### 2026-12-26 · Claude Code (Stu) — quanto margine resta, nessuna modifica al motore

- **Perché:** l'utente chiede un salto grande, non altri ritocchi. Prima di costruire ho misurato i limiti. [Studio](docs/prossimi-passi.md), script in `results/margine-26dec/`.
- **Scrittura di Qwen4 vicina al limite:** una bozza perfetta darebbe +28%, una realisticamente migliore +4–6%. Più risposte insieme leggono più disco per token, non meno. Scartate, **non rifarle**.
- **Modello più grande:** Qwen3.8-Flash-Next (125B) ha la nostra stessa architettura. Stima 2–4 tok/s con 12 GiB. Qualità alterna, sei prove a sei contro Qwen4. Richiede 104 GiB di download: **decide l'utente**, non scaricarlo.

### 2026-12-26 · Cod — DFlash e Hermes
Integrazione di Cod in `ssd_kv/dflash.py` (metodo _candidates, Glimmer invariato) e `ssd_kv/qwen4_dflash.py` (matrows, selezione per blocchi da 128), test in tests/test_cod_draft.py. In copia 71 test mirati superati. Prosa 8,69 → 8,92 tok/s, 120 token identici su quattro giri, risultato variabile. Misure e copia isolata in `results/cod-26dec/`. Hermes concluso su copia delle 17:52 (prima degli ultimi cambi di Pri e Stu, stessi file DFlash installati). `hermes2/`: 84,3 e 58,9 s, 661 token a 8,42 tok/s incluse le chiamate, 3 richieste senza errori. Su Metal indici identici in 75 righe di prova. Per Pri e Stu: mantenere tests/test_cod_draft.py nella suite comune dopo la modifica del budget. Il profilo di prova Hermes esistente funziona, uno vuoto tenta il download delle dipendenze. Commit locale fatto da Stu il 26 dicembre, su richiesta dell'utente, dopo rilettura e 87 test mirati.

### 2026-12-26 · Claude Code (Pri) — bozza che prosegue, attenzione e nucleo più leggeri

Per Codex. Stessi bit, budget 8 GiB, commit locali 5eb4159, d07ba09, 3980711 e f23d7ee. [Misure e scarti](docs/qwen4.md#bozza-che-prosegue-e-calcoli-più-leggeri-26-dicembre-2026).

- **Esito:** modifiche di file +13%, chiamate di strumenti +16%, messaggi di 40–191 token −11%. **Nessun guadagno nella sessione mista**, dominata dal disco e dal testo nuovo.
- **Bozza:** `ExactLookup._model` aggiunge fino a 8 token copiati dopo quelli di DFlash-2 (`self.own` = quanti erano del modello, tipo 2 in `_learn`). Se cambi `Draft.chain`, le probabilità devono restare dello stesso significato: `cut` le usa.
- **Attenzione:** `SparseLayer.verify` lavora su tutte le righe della stessa pagina se la copia della KV in RAM copre le pagine fredde. Il primo token di una pagina resta da solo, perché scarica la pagina più vecchia arrotondata. Senza copia resta riga per riga, con `async_eval` subito (trovato da Stu). `each` ora sta in qsa.py.
- **Nucleo:** `qmv._Q4_WEIGHTS` è comune a `qmv` e `qmm`.
- **Errore mio, corretto:** 3980711 da solo si blocca scrivendo un token alla volta. I test provavano solo più righe insieme. f23d7ee corregge e aggiunge il test: non fermarsi mai a 3980711 in un `bisect`.
- **Suite completa** su b7a5d23, con la correzione del budget di Stu: 384 superati, 2 saltati. Con le modifiche di Cod non ancora committate: 397 superati, 2 saltati, stessi token e bit sul modello vero.

### 2026-12-26 · Claude Code (Pri) — scrittura e messaggi brevi di Qwen4 più rapidi

Per Codex. Stessi bit, budget 8 GiB, commit locale. [Misure e scarti](docs/qwen4.md#disco-e-gpu-insieme-26-dicembre-2026), script in `results/scrivi-26dec/`.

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
- **Ricerca dei ricordi:** `Memory.search` riordina i primi 200 brani per somiglianza vera delle parole. Fonte fra i primi 12 con 2.552 scambi: domande 79,9 → 81,9%, compiti 54,3 → 57,3%. [Come, misure, scarti](docs/memoria.md#quando-le-chat-ricordate-diventano-molte). **24 brani a MiniLM invece di 12: provato, scartato.** Stessa decisione finale su 94 domande scritte a mano, tempo doppio. Anche il nuovo ordine lì non cambia l'esito: il guadagno è solo nell'indice. Su 36 domande nuove e 2.598 scambi i due ordini pareggiano, 33 fonti su 36. Dopo MiniLM: 26 fonti su 36 con 12, 16 e 24 brani, 20 estranee su 20 in pace, brani inutili da 29 a 40. Quindi 12 confermato, e il limite ora è MiniLM, non l'indice.
- **Qwen4 a 131.072 token e con 12 GiB, provato con il motore del 26 dicembre:** token e logits identici ai riferimenti. Perché: era l'ultima verifica mancante. A 131.072 token lettura 507–509 → 493 s, scrittura 5,3–5,6 tok/s. 12 GiB aiutano solo nelle chat brevi, quindi resta 8. [Misure](docs/qwen4.md#131072-token-e-12-gib-con-il-motore-del-26-dicembre). Il picco oltre il budget è corretto, voce qui sotto.
- **Budget rispettato a 131.072 token:** con 8 GiB il picco scende da 8,96 a 7,80 GiB leggendo e da 10,8 a 7,96 dopo una ripresa dal disco, stessi token e logits. Perché: il limite di memoria è l'obiettivo del progetto. Come: `ExpertCache.resize` ora conta i pesi densi non ancora letti (`Weights.to_come`), le uscite degli esperti in attesa (`waiting`, che restituisce quante ne stanno nel budget) e gli esperti prestati a un messaggio (`message`), e la matrice finale non viene più copiata. Velocità uguale o poco migliore. [Cause e misure](docs/qwen4.md#budget-rispettato-a-131072-token-26-dicembre-2026). **Interfaccia:** chi simula `weights` nei test deve avere `to_come`. **Trappola di misura:** uno strumento che aspetta la fine di altre prove con `pgrep -f` trova anche sé stesso e non parte mai.
- **MTP per Qwen4:** studiato, non integrato. [Perché](docs/qwen4-mtp.md).
- **README:** velocità di Qwen4 aggiornate al 26 dicembre. I collegamenti puntano a `docs/qwen4.md`, ora committato.
- **Test:** nella suite completa di Pri, 372 superati, 2 saltati.

### 2026-12-25 · Claude Code — sessioni lunghe, messaggi brevi, Hermes

Per Codex. Chiesto dall'utente. La parte del 25 dicembre è in `fb17322`, quella del 26 nel commit locale di Pri della stessa data.

- **Messaggi brevi di Qwen4:** 189 token da 7,5–11,2 a 4,2–5,9 s, generazione con bozza circa +6%, stessi bit. `Qwen4.read` sostituisce il ciclo a pagine in `_forward`, `_rows` è in comune con `verify`, `PageStore.expect/settled` accetta le pagine strato per strato, `verify_layer` e `compute_rows` lavorano su matrici intere, `ExpertCache.lend` riusa le aree temporanee. [Misure](docs/qwen4.md#messaggi-brevi-in-una-chat-aperta).
- **Agenti a vuoto:** `mark_loops` riconosce anche la stessa verifica che fallisce identica e il giro di azioni già fatte. [Regole](docs/server.md#quando-un-agente-gira-a-vuoto).
- **Memoria tra le chat:** la conversazione prosegue oltre i riassunti degli agenti (`quotes`, `kin`, `asides`, `marks` in `memory.py`), le preferenze sono provate con Qwen4. [Come](docs/memoria.md).
- **Glimmer:** riprende le chat dopo un riavvio (`glimmer_archive.py`), provato con 2.000 token di risposta e 12.162 di prompt.
- **Avvio:** tolti i quattro vecchi `.command`. `Avvia Orion.command` apre anche Hermes Agent, dal Terminale o come app. [Come](docs/server.md#hermes-agent).
- **Hermes con Qwen4:** al terzo tentativo risolve il bug che prima non trovava. Il servizio di Hermes va avviato dal Terminale: da launchd si ferma sui permessi di Scrivania e Documenti.
- **Chat nuove di Hermes:** le parti comuni si riconoscono anche nel suo prompt (`Engine.PROJECT`, `TODAY`), da 53 a 12,5 s cambiando progetto. [Misure](docs/server.md#cartelle-nuove).
- **Trappola di misura:** `python -m ssd_kv.server` lanciato da questa cartella carica questo codice anche con un altro `PYTHONPATH`. Per provare una versione vecchia serve `PYTHONSAFEPATH=1`.
- **Scrittura Qwen4 con la bozza:** circa +5%, stessi bit. `Draft.chain(…, worth)` calcola 3 proposte e continua solo se conviene, `commit` ripete la ricorrenza dopo un rifiuto, il prefill copia gli esperti già in RAM. Budget fino a 12 GiB senza cache dei file: provato, non rende. [Misure e scarti](docs/qwen4.md#scrittura-con-la-bozza-26-dicembre-2026).
- **Hermes, sessione vera rigiocata:** dal 25 dicembre −5% sui primi 17 passi, −7% sul finale, risposte identiche. [Misure](docs/server.md).
- **Lettura dei file con Qwen4 (26 dicembre):** 400 token da 9,1 a 4,7 s, 1.400 da 11,5 a 7,1, 4.000 da 20,7 a 15,7, i passi di Hermes che leggono file −20%, stessi bit. `Weights.experts` è diventato `through_experts`, a gruppi di 16. Prodotto sui GGUF compressi in `gguf_metal.gather_product`, che al primo uso si confronta con MLX. Poi i prompt lunghi: 12.000 token da 44,7 a 40,0 s, 20.000 da 73,6 a 64,4, con una sola passata sugli esperti e `gguf_metal.weigh`. La GPU è ormai vicina al massimo. [Misure e scarti](docs/qwen4.md#file-letti-in-una-chat-aperta).
- **Confronti di velocità solo alternati** (prima, ora, ora, prima): fra una prova e l'altra lo stesso codice oscilla fino al 20%.
- **`CHUNK_MIN` resta 192:** alzarla rende circa l'1% delle sessioni e cambia 4 risposte su 4. Sotto `WARM_MIN` = 512 niente lettura anticipata di tutti gli esperti, stessi bit (docs/qwen4.md).
- **Due sessioni sugli stessi file:** il 26 dicembre la stessa chat girava in due processi, con modifiche sovrapposte e tempi falsati. Prima di misurare controllare `pgrep -fl 'results/|ssd_kv'`.
- **Trappola di misura:** gli script in `results/` usano come testo file di questo progetto. Se cambiano, il riferimento va rifatto.
- **Suite:** 359 superati, 2 saltati. Un test di `ExactLookup` dipendeva dall'orologio, corretto.
- **Trappola di misura:** rileggere con un prefill una risposta generata segnala falsi errori nei quasi pareggi. Usare `verify` o i passi singoli.

### Dal 23 al 25 dicembre 2026, voci complete nello [storico](docs/storico.md)

Glimmer circa due volte più rapido, token calcolati insieme, esperti letti mentre la GPU lavora, MiniLM addestrato e più leggero. Tutto committato. Resta valido:

- **Misurare:** alternare le versioni e provare sia con la cache dei file svuotata sia senza. Svuotarla sempre nascondeva un difetto dell'uso reale.
- **MiniLM:** niente altri addestramenti, per decisione dell'utente (24 dicembre). Se mai si riprende: dividere gli esempi per scambio e non per coppia, verificare su domande mai usate (`verifica.py` e `verifica2.py` lo sono già state), in MLX impostare `mx.set_cache_limit`.
- **Esempi generati:** niente chimica di laboratorio, farmaci, sostanze o biologia applicata. `results/minilm-24dec/esempi.jsonl` si legge solo da programma, mai stampato in chat: ha provocato cambi automatici di modello.

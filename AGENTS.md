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

### 2026-12-27 · Claude Code (Stu) — copie lunghe, agenti che si ripetono, pezzi di Strata e Magnitude

Per tutti. [Misure e scarti](docs/qwen4.md#copie-lunghe-e-pezzi-di-strata-27-dicembre-2026), [agenti](docs/server.md#quando-un-agente-gira-a-vuoto), script in `results/copia-27dec/`.

- **Perché:** l'utente ha chiesto di provare i tre miglioramenti della voce qui sotto, poi di leggere il codice di Strata e Magnitude e prendere ciò che serve.
- **Copie:** fino a 96 token per passaggio (`Qwen4.copy` e `keep`, `ExactLookup._wide`), file ripuliti dai numeri di riga (`server.plain_files`, `Conversation.sources`), scelta del punto da copiare con tre regole di Strata (`Repeats`, licenza in `docs/licenze/strata.txt`).
- **Esito, stessi token:** riscrivere un file 23,0 → 30,4 tok/s, letto da un agente 18,2 → 33,5. Testo nuovo invariato. Il testo copiato arriva a blocchi, pause fino a 3,6 s.
- **Limiti da non togliere:** blocchi da 192 sforano gli 8 GiB già a 16.000 token (8,14–8,37). Oltre 51.200 token (`COPY_MAX`) le copie larghe sono spente: a 131.072 fermavano il testo 19 s.
- **Agenti:** `mark_loops` interviene alla seconda modifica identica. Il secondo valore ora è `"think"`, `"act"` o `None`: `"act"` spegne il ragionamento quando è ricopiato, caso trovato oggi (undici volte di fila).
- **Hermes dal vivo:** errore difficile risolto in 1.482 s con il ragionamento acceso, correzione di una parola. Una prova sola, e la regola `"act"` lì non è scattata. Per i compiti semplici resta meglio `-nothink`.
- **Interfacce:** `Repeats.follow/after` guardano 32 posti e lasciano in `agreed` quante parole concordano. Con una bozza servono 6 token uguali, non 3. `copy` va sempre seguito da `keep`, mai da `commit`.
- **Scartati, non rifarli:** esperti in un pezzo solo su disco (18 GiB per nulla), letture urgenti davanti, ipotesi più larghe, cache di Magnitude, parole in più per passaggio.
- **Trappola di misura:** 1–3% fra due versioni può essere rumore. Una mia modifica che non faceva nulla dava +3%. Contare passaggi e proposte (`conta1.py`). La memoria si guarda sul processo (`footprint`), non con MLX.
- **Suite:** 419 superati, 2 saltati.

### 2026-12-27 · Claude Code (Stu) — ricerca su GitHub e pubblicazioni, nessuna modifica al motore

- **Perché:** l'utente chiede cosa si può ancora fare. [Studio e misure](docs/prossimi-passi.md#cosa-resta-da-fare-ricerca-della-sera-del-27-dicembre-2026), script in `results/copia-27dec/`.
- **Agenti, il margine più grande sono i giri a vuoto:** circa 920 s su 1.353 nel compito dal vivo. `mark_loops` è scattato al terzo test uguale. Regola candidata, non integrata: intervenire alla seconda modifica identica. Due cicli veri trovati, nessun falso allarme nelle sessioni registrate.
- **Copie, stessi bit, non integrate:** file ripuliti da numeri di riga e JSON (stima −4% di scrittura nella sessione, +20–24% alla prima riscrittura), 192 token per passaggio invece di 32 (misurato 29 → 45 tok/s nel caso migliore, manca il ritorno indietro).
- **Scartato:** proseguire la copia dopo una parola cambiata. **Non rifarlo.**
- **Bozza Inco AI:** cancellata dal Mac con il sì dell'utente.

### 2026-12-27 · Claude Code (Stu) — bozza Inco AI, passaggi larghi e Hermes, nessuna modifica al motore

- **Perché:** l'utente ha chiesto di scaricare la bozza riaddestrata e confrontarla, provare Hermes, e togliere le fermate della GPU anche oltre 3 token solo se rende. Script e dati in `results/bozza-27dec/`.
- **Bozza `incoai/Qwen4-35B-A3B-DFlash2`:** pari alla nostra, non adottata. Prima proposta giusta 83,7 contro 84,7% su 4.597 posizioni, stessi tempi con Hermes. [Misure](docs/qwen4.md#la-bozza-riaddestrata-da-inco-ai-provata-e-scartata). Cancellata dal Mac.
- **Addestrare una bozza nostra:** non conviene, stima +1–3% togliendo il 20% degli errori.
- **Oltre 3 token senza fermate:** da −11 a +9%, più lento a 6 e 8, stessi bit. Scartato, `ROWS` resta 3. [Tabella](docs/qwen4.md#oltre-tre-token-insieme-provato-e-scartato). **Non rifarlo.**
- **Hermes, motore del 27 dicembre:** risposte identiche a quello del 26, scrittura circa +10% nei passi brevi, nessun guadagno misurabile oltre 44.000 token. **Non citare il +38–50% per gli agenti:** vale per le chat. [Misure](docs/server.md#hermes-agent).
- **Hermes dal vivo:** due compiti risolti in 150 e 1.353 s. Qwen4 ha lasciato tre copie di un metodo nel file: succede identico col motore del 26.
- **Trappola di misura:** rigiocare una sessione da metà cambia il testo, perché il prompt si legge in un pezzo solo. Per confrontare con il vivo si parte dalla prima richiesta.

### 2026-12-27 · Claude Code (Stu) — Qwen4: la GPU non si ferma più a ogni strato

Per tutti. Codice in `b9303ac`, turni in `db58534`. [Come, misure, scarti, trappole](docs/qwen4.md#gpu-senza-fermate-27-dicembre-2026), script in `results/margine-26dec/`.

- **Perché:** l'utente ha chiesto altre 10 ottimizzazioni e di cercare progetti utili. Metà di ogni passaggio era attesa fra GPU e CPU. Idea presa da dotori (MIT, licenza in `docs/licenze/`).
- **Come:** `ssd_kv/flow.py` (nuovo). La GPU riceve tutti gli strati e chiede gli esperti in memoria condivisa. Esperti in blocchi (`Banks`), memoria agganciata solo mentre si scrive (`ExpertCache.hold`), ipotesi sullo strato dopo (`expect`), operazioni fuse.
- **Esito a 8 GiB, token identici:** chat 10,3 → 14,2, tre domande brevi 8,4 → 12,7 tok/s. **Invariati:** riscrittura di file (oltre 3 token insieme si usa ancora `_staggered`) e 131.072 token (picco 7,87 GiB, logits identici).
- **Regola nuova per chi tocca Qwen4:** fra `Flow.ask` e la risposta mai un `mx.eval` né la prima lettura di un peso senza prima `flow.serve()`. GPU e CPU si aspetterebbero a vicenda fino alla rinuncia (0,8 s).
- **Interfacce:** `ExpertCache(banks=True)` solo per Qwen4 senza `--global-experts`. `_slot(i, expert, …)` ha un argomento in più. Chi simula `Qwen4` nei test deve avere `m.shared`.
- **12 GiB:** con il motore vecchio 8,7 contro 10,2 tok/s a 8 (sei prove alternate). Col nuovo 13,8 contro 12,7, una prova, con 2 GiB di swap in più. Resta 8.
- **Turni:** `misure` ora rifiuta anche lo stesso nome, perché due mie prove si erano sovrapposte.
- **Aperto:** attenzione senza fermate nei contesti lunghi. Più di 3 token e bozza Inco AI: provati e scartati, voce qui sopra.
- **Suite:** 413 superati, 2 saltati. **Server vero**, prove alternate: stesse risposte, due turni da 15,0–16,9 a 12,1–13,5 s, resta vivo se il client chiude a metà. Chat ripresa dopo un riavvio e `--global-experts`: token identici. Hermes: voce qui sopra.

### 2026-12-27 · Claude Code (Stu) — solo gli esperti giusti in RAM, nessuna modifica al motore

- **Perché:** l'utente chiede se convenga tenere in RAM solo gli esperti che servono, e vuole un sistema usabile. [Studio, misure e progetti letti](docs/prossimi-passi.md#tenere-in-ram-solo-gli-esperti-giusti-27-dicembre-2026).
- **Risposta:** Orion lo fa già, circa 4 GiB coprono l'80% delle richieste. Da 8 a 12 GiB le letture calano di molto e la velocità no: il disco è un quarto del tempo, il resto è GPU e attese fra gli strati.
- **Scartati:** GPU tenuta sveglia, letture raggruppate per esperto, strati calcolati in anticipo. Non rifarli.
- **Superato in giornata** dalla voce qui sopra: tolte le attese, la velocità sale davvero.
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

### 2026-12-26 · Claude Code (Pri) — bozza che prosegue, attenzione e nucleo più leggeri

Per Codex. Stessi bit, budget 8 GiB, commit locali 5eb4159, d07ba09, 3980711 e f23d7ee. [Misure e scarti](docs/qwen4.md#bozza-che-prosegue-e-calcoli-più-leggeri-26-dicembre-2026).

- **Esito:** modifiche di file +13%, chiamate di strumenti +16%, messaggi di 40–191 token −11%. **Nessun guadagno nella sessione mista**, dominata dal disco e dal testo nuovo.
- **Bozza:** `ExactLookup._model` aggiunge fino a 8 token copiati dopo quelli di DFlash-2 (`self.own` = quanti erano del modello, tipo 2 in `_learn`). Se cambi `Draft.chain`, le probabilità devono restare dello stesso significato: `cut` le usa.
- **Attenzione:** `SparseLayer.verify` lavora su tutte le righe della stessa pagina se la copia della KV in RAM copre le pagine fredde. Il primo token di una pagina resta da solo, perché scarica la pagina più vecchia arrotondata. Senza copia resta riga per riga, con `async_eval` subito (trovato da Stu). `each` ora sta in qsa.py.
- **Nucleo:** `qmv._Q4_WEIGHTS` è comune a `qmv` e `qmm`.
- **Errore mio, corretto:** 3980711 da solo si blocca scrivendo un token alla volta. I test provavano solo più righe insieme. f23d7ee corregge e aggiunge il test: non fermarsi mai a 3980711 in un `bisect`.
- **Suite completa** su b7a5d23, con la correzione del budget di Stu: 384 superati, 2 saltati. Con le modifiche di Cod non ancora committate: 397 superati, 2 saltati, stessi token e bit sul modello vero.

### Dal 23 al 25 dicembre 2026, voci complete nello [storico](docs/storico.md)

Glimmer circa due volte più rapido, token calcolati insieme, esperti letti mentre la GPU lavora, MiniLM addestrato e più leggero. Tutto committato. Resta valido:

- **Trappole di misura:** `python -m ssd_kv.server` lanciato da qui carica questo codice anche con un altro `PYTHONPATH`, salvo `PYTHONSAFEPATH=1`. Fra una prova e l'altra lo stesso codice oscilla fino al 20%. Rileggere con un prefill una risposta generata segnala falsi errori: usare `verify` o i passi singoli.
- **Misurare:** alternare le versioni e provare sia con la cache dei file svuotata sia senza. Svuotarla sempre nascondeva un difetto dell'uso reale.
- **MiniLM:** niente altri addestramenti, per decisione dell'utente (24 dicembre). Se mai si riprende: dividere gli esempi per scambio e non per coppia, verificare su domande mai usate (`verifica.py` e `verifica2.py` lo sono già state), in MLX impostare `mx.set_cache_limit`.
- **Esempi generati:** niente chimica di laboratorio, farmaci, sostanze o biologia applicata. `results/minilm-24dec/esempi.jsonl` si legge solo da programma, mai stampato in chat: ha provocato cambi automatici di modello.

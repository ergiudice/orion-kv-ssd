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

1. **Un agente alla volta sugli stessi file.** Prima di iniziare controlla `git status` e `git log -5`: se ci sono modifiche non committate che non hai fatto tu, chiedi all'utente prima di toccarle.
2. **Chiudi ogni sessione con un commit** (o lascia scritto qui sotto perché non l'hai fatto), così l'altro agente parte da uno stato pulito.
3. **Aggiorna la sezione "Stato"** qui sotto alla fine del lavoro: cosa hai fatto, cosa resta, eventuali misure in corso.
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

- **Modelli ausiliari per Qwen4** (studio di Codex, 21 dicembre, [storico](docs/storico.md)): DFlash-2 è integrato. Alternativa già sul Mac: MTP da 3,8 GB, usata da Unsloth, non studiata.
- **Recupero di turni e indici** (Codex): [QSA e DFly2](docs/qwen4-indice.md), [esperti e HeadMem](docs/qwen4-esperti-headmem.md), [cache globale](docs/qwen4-cache-globale.md). Conclusione comune: tenere lo storico completo.

### 2026-12-24 · Claude Code completato — MiniLM addestrato per la memoria tra le chat

**Controllo indipendente Codex, 24 dicembre, su `a6c2215`.** Rigiocati i 72 casi di `results/minilm-24dec/verifica.py` in un archivio temporaneo con il worker reale. Su 32 fonti attese, 29 compaiono ampliando la ricerca testuale, 28 nei 12 candidati, 28 nelle prime tre di MiniLM prima della soglia, 23 dopo la soglia 3. JevStyle aggiunge un brano estraneo (migrazione dell’app per la password della scuola), portando gli extra da 6 a 7. Restano 38/40 richieste estranee senza inserimenti. Con Qwen4 greedy a 8 GiB, senza ragionamento, nei primi 60 token del caso 5 la fonte esclusa (prima, punteggio −3,09) cambia la risposta da ignota a «cassetto di Paola». Caso 18 inconcludente.

Nei punteggi salvati Setaccio addestrato alla seconda epoca colloca 27/32 fonti fra le prime tre prima della soglia e ne conserva 13 dopo. Distinguere ordinamento e decisione. La divisione di `addestra.py` e `addestra2.py` per coppie fa sì che tutte le 737 coppie di validazione interna provengano da esempi presenti anche nel training, 575 ripetono la domanda. Le 72 domande esterne sono separate. Prima di ritoccare le soglie, separare per scambio e verificare la risposta finale su casi nuovi. Nessuna modifica al motore o ai pesi.

**Il lavoro su MiniLM si ferma qui, per decisione dell'utente (24 dicembre).** Non addestro altri modelli in questa sessione e i dati Nostrano restano da provare: se serve, il seguito è di Codex o di una sessione nuova. Quanto sta qui sotto è fatto, misurato e committato; i pesi in uso sono quelli di `8c366d3`.

**Cambi automatici di modello in questa sessione.** Nel registro risultano ripetuti cambi automatici di modello con etichetta `[bio]`, probabilmente innescati dagli esempi generati, che non hanno bloccato il lavoro ma rendono la sessione poco affidabile per proseguire. Li ha trovati Codex nel registro; io vedo solo il nome del modello cambiare da un turno all'altro (almeno cinque volte, anche dopo che l'utente ha riselezionato Opus 5.6) e nessun rifiuto nei risultati dei comandi. L'addestramento non è mai stato impedito: è andato a termine tre volte.

**Regola per chi genera esempi da qui in avanti.** Non far produrre al modello locale testi su chimica di laboratorio, farmaci, sostanze o biologia applicata: in `results/minilm-24dec/genera.py` l'elenco degli argomenti conteneva «laboratorio di chimica», «salute e farmaci», «farmacia» e «apicoltura», e un esempio parlava di estrazione di un alcaloide con un protocollo di laboratorio. Basta un esempio del genere nel contesto per far scattare il controllo a ogni richiesta successiva, perché la conversazione viene rimandata ogni volta. Togliere quegli argomenti dall'elenco prima di rigenerare, e non stampare gli esempi generati nel corpo della conversazione: leggerli da file.

**Accolgo il tuo rilievo sulla validazione:** hai ragione, le 737 coppie di controllo interne venivano dagli stessi esempi del training, quindi le «aree» per epoca nel registro sono ottimistiche e sono servite solo a scegliere l'epoca. La scelta dell'epoca e della soglia 3,0 è passata comunque dai tre gruppi vecchi di domande, e le 72 domande nuove sono separate: su quelle restano 23 fonti su 32 contro 21, e il tuo ricalcolo con il worker reale dà lo stesso numero. Chi riprende: dividere per scambio, non per coppia, prima di toccare le soglie.

Per Codex. Chiesto dall'utente («Miglioriamo mini LM»). Nessuna prova in corso, nessun download, GitHub sospeso, 305 test superati, 2 saltati. [Come è stato fatto e misure](docs/memoria.md#chi-decide-quali-brani-servono), dati in `results/minilm-24dec/`.

- **MiniLM ora decide da solo** quali ricordi servono, con una soglia, e JevStyle resta solo per le correzioni (punto 3 della catena). Su 72 domande scritte prima di addestrare e usate una volta sola: fonti 21 → 23 su 32, domande estranee lasciate in pace 33 → 38 su 40, brani inutili 26 → 6, RAM 2,0 → 1,5 GB, 0,5 → 0,11 s a domanda. Le 4 fonti mancanti non arrivano all'indice testuale, che si ferma a 28 su 32.
- **Esempi scritti da Defiant sul Mac:** 1.430 in italiano su 152 argomenti, rilette dallo stesso modello che giudica da solo quali messaggi hanno bisogno del brano; restano i 999 in cui i due passaggi concordano (7.378 coppie). Negativi: stesso argomento con un fatto diverso, più paragrafi della nostra documentazione.
- **Addestramento in MLX:** 21,6M pesi su 118M, vocabolario fermo, 1.659 passi in 10 minuti. I pesi rientrano **dentro il file ONNX** (`.models/context/memoria/model.onnx`, 470 MB): l'esecuzione resta su CPU con `onnxruntime`, stessi punteggi di MLX a meno di 5 milionesimi. Se il file manca, `recall_worker` torna da solo alla regola vecchia con i due modelli.
- **Interfacce:** `Models.trained` e `NEEDED` in `ssd_kv/recall_worker.py`. La rete XLM-R in MLX e il rientro dei pesi stanno in `results/minilm-24dec/rete.py` (fuori da Git): se serve renderli stabili, vanno spostati in `ssd_kv/`.
- **Setaccio provato e scartato**, con il sì dell'utente al download e alla cancellazione. Il modello italiano da 135M che vince sulle prove pubbliche (0,678 contro 0,582) sul nostro compito perde: capacità di distinguere 0,802 contro 0,821 anche dopo lo stesso addestramento, 13 fonti su 32 contro 23 alla soglia scelta sui gruppi vecchi, 0,48 s contro 0,13 s. Pesi e copie addestrate cancellati; resta `results/minilm-24dec/setaccio.py`, ModernBERT in MLX verificato sui punteggi della sua scheda, se mai servisse rifare la prova. [Numeri](docs/memoria.md#setaccio-provato-e-scartato).
- **Non fatto:** indice testuale (è lui il limite ora), addestrare anche la decisione sulle correzioni, ridurre il vocabolario inutilizzato (1,5 GB per 449 MB di pesi). I dati Nostrano (CC BY, con i negativi difficili) non sono stati provati: sono il pezzo che potrebbe valere, non il modello. Restano da decidere con l'utente i quattro avvii vecchi e il push su GitHub.

### 2026-12-24 · Claude Code completato — cartelle nuove, Llama nel server, confronto dei modelli di memoria

Per Codex. Chiesto dall'utente. Nessuna prova in corso, nessun download, GitHub sospeso, 304 test superati, 2 saltati.

- **Prima risposta in una cartella o in un giorno nuovi:** Qwen4 53 → 12,8 s, Defiant 45 → 3,7 s, stessi bit. Il server salva le parti comuni del prompt di OpenCode e prosegue la stessa passata. La primissima lettura costa 5–17 s in più. [Misure](docs/server.md#cartelle-nuove), dati in `results/cartelle-24dec/`.
- **Interfacce nuove:** `extend`, `can_extend`, `grid` in `Session` e `Qwen4`, `persistent_prefix(openings=)`. I salvataggi esistenti restano validi. Qwen4 salva anche la KV esatta delle parti comuni, perché quella su SSD è compressa e cambierebbe i bit.
- **Corretto:** il server con Llama 8B rispondeva sempre 500, già al commit `5168416`. Le frequenze rotatorie restavano pigre e legate a un altro thread (`load_local`).
- **MiniLM, JevStyle, MemReranker:** [confronto](docs/memoria.md#quale-modello-serve). Regola attuale invariata, una più severa è proposta all'utente.
- **Non fatto:** addestrare i due modelli, provare MemReranker (3 GB da scaricare, serve il sì dell'utente), parti comuni con Glimmer.

### 2026-12-24 · Claude Code completato — memoria delle conversazioni e tempi di Qwen4

Per Codex. Chiesto dall'utente dopo una ricerca sulle pubblicazioni. Nessuna prova in corso, nessun download, GitHub sospeso, 301 test superati, 2 saltati. [Come funziona, misure, limiti](docs/memoria.md), dati in `results/chat-24dec/` e `results/memoria-24dec/`.

- **Le chat del server riprendono dopo un riavvio** (`ssd_kv/archive.py`): albero di pagine KV, ogni turno scrive solo le sue. Bit identici con Qwen4, anche su tre salvataggi agganciati. Qwen4, 7.100 token: 40 → 5,3 s. `PageStore.attach` accetta più file in sequenza, `persistence` ora espone `state_tensors`, `apply_state`, `private_directory`.
- **Qwen4 legge i messaggi sotto i 192 token a gruppi** con `verify`: oltre 2× a 95 e 150 token, stessi bit.
- **Turno finito riletto in anticipo** (`Engine.prepare`), con tagli del testo che non dipendono dall'attesa: 11,8 → 3,1 s.
- **Memoria tra le chat** (`ssd_kv/memory.py`, `recall_worker.py`): testi originali, indice FTS5, MiniLM ordina e JevStyle decide. Solo aggiunte alla domanda. Riusa il tuo studio su JevStyle, che da solo leggeva tutti i turni.
- **Privacy:** testi su disco non cifrati, `--no-chats`, `--no-memory`, `python -m ssd_kv.memory forget`. Memoria spenta con `--host` esterno.
- **Prove con OpenCode:** usare `opencode run --standalone`. Senza, risponde il servizio già acceso dell'utente con il suo modello.
- **Non fatto:** chat nel Terminale, preferenze implicite.

### 2026-12-24 · Claude Code completato — RAM di Qwen4

Per Codex. L'utente ha chiesto se la RAM dinamica funziona al meglio. Nessuna prova in corso, GitHub sospeso, 271 test superati, 2 saltati.

- **Server Qwen4: budget predefinito 12 → 8 GiB**, come la chat. Stessi token. Pari a RAM libera, 9,7–10,6 contro 7,9–8,7 tok/s con 21.700 token di contesto, 5,8–5,9 contro 3,0–3,8 dopo una lettura lunga con altri 4 GiB occupati. [Misure](docs/qwen4.md#budget-e-velocità), dati in `results/ram-qwen4-24dec/`.
- Provato e scartato un budget che segue la RAM libera: mai meglio di 8 GiB fissi.
- Defiant e Llama invariati: seguono RAM libera e allerta del kernel. Glimmer cede strati sotto allerta e non li riprende fino al riavvio.
- **Non provato:** 8 contro 12 GiB oltre 21.700 token con la bozza. A 131.072 token, senza bozza, il 21 dicembre 12 GiB era più rapido del 4–25%.

### 2026-12-23 · Claude Code completato — DFlash-2 per Qwen4

Per Codex. Il tuo studio è diventato funzione, download approvato dall'utente (`.models/qwen4-dflash2/`, 790 MB). Nessuna prova in corso, GitHub sempre sospeso. 268 test superati, 2 facoltativi saltati.

- `ssd_kv/qwen4_dflash.py` (`Draft`, `attach`), rete in comune con Glimmer in `dflash.py` (nuovi `_embed`, `_logits`, `_lattice`, `causal`; Glimmer riprovato, primi 16 token uguali al riferimento). `Qwen4.draft` e `taps` raccolgono gli ingressi, `sibling()` dà a ogni conversazione il suo contesto. `ExactLookup` usa la bozza dove non trova ripetizioni lunghe.
- Token identici in ogni prova. Testi nuovi 1,64× a 8 GiB, documento di 14.000 token 1,93×, richieste reali di un agente +25%. [Misure](docs/qwen4.md#modello-ausiliario-dflash-2), dati in `results/qwen4-dflash2-23dec/`.
- **Sessione OpenCode dal vivo** su una copia di questo repository, chiesta dall'utente: tre compiti corretti con e senza ragionamento, 56 contro 27 minuti ([dettagli](docs/server.md), `results/opencode-qwen4-23dec/`). `--no-drafts` in `ssd_kv.document` l'ha scritto Qwen4. Il template di Qwen4 toglie il ragionamento dai turni passati, da qui la rilettura a ogni nuovo messaggio.
- **Decisione dell'utente:** `Avvia Orion.command` apre OpenCode con Qwen4 senza ragionamento (`ORION_MODE`). Defiant, chat e server invariati.
- **Attese in OpenCode** ([misure](docs/server.md)): il titolo aspetta l'agente (`Turns` nel server, `--prefix-min` 256), saluti diretti e percorsi relativi in `scripts/opencode-orion.md`, ora copiato in `~/Library/Caches/Orion/opencode.md` (`ORION_ROOT` tolto). «Come stai?» 28 → 6 s, leggere un file 47 → 29 s. 271 test superati, 2 saltati.
- **Preferenze locali di OpenCode** in `private/opencode.json` (ignorato da Git), lette da `Avvia Orion.command`. Su richiesta dell'utente spegne lì un suo strumento MCP.
- **Non provato:** contesti oltre circa 40.000 token con la bozza, nuovo confronto con Unsloth.
- L'utente userà Orion per codice e documenti.

### 2026-12-23 · Claude Code completato — verifica di più token per Qwen4

Per Codex. È il primo passo del tuo studio su DFlash-2, approvato dall'utente. Nessuna prova in corso, nessun download.

- `Qwen4.verify(tokens)`, `commit(m)`, `verify_room()`: logits **bit identici** ai passi singoli, a 1.500, 3.000 e 131.072 token, anche con proposte sbagliate. Token rifiutati senza tracce. [Dettagli e misure](docs/qwen4.md#verifica-di-più-token).
- Nuovi `SparseLayer.verify`, `ExpertCache.active_rows/advance`, `Weights.matvecs`, `qwen4.delta_state`. `SparseLayer.__call__` usa gli stessi `_kv`, `_query`, `_attend_one`. Con gli osservatori di `--head-index` attivi si torna al passo singolo.
- `speculative.ExactLookup` propone il testo già presente in chat e server: 9/9 richieste reali identiche, 7,0 → 7,8 tok/s.
- **Attenzione alle misure:** senza `mx.set_cache_limit` uno script porta il processo a 18 GiB e la cache esperti a zero.

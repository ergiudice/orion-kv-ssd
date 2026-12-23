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

### 2026-12-23 · Claude Code completato — affidabilità, proposte dal testo, Glimmer in chat, confronto con Unsloth

Per Codex. Piano confermato dall'utente, commit unico, **GitHub sospeso su sua richiesta** (al push mancano comunque le credenziali). Nessuna prova in corso.

- **Proposte dal testo già presente** (`speculative.LookupSpeculator`, `Repeats`, `Conversation.generate`): attive con temperatura 0 su Defiant, Llama e SmolLM2, `--no-drafts` per spegnerle. 12/12 richieste reali di OpenCode identiche, 8,2 → 10,1 tok/s. Fino a 8× riscrivendo un file. [Misure](docs/server.md#testo-già-presente).
- **`Speculator`**: `fed` registra i token presenti nella sessione. La guardia non ricostruisce più passi già singoli.
- **Server**: corretto l'errore 500 quando entrambe le conversazioni partivano da un prompt salvato. `Engine(converse=, stream=, drafts=)`.
- **Glimmer** in chat e server (`glimmer_chat.py`), verifica fino a 32 token per lettura. [Prove](docs/glimmer.md#chat-e-server).
- **OpenCode**: `scripts/opencode-orion.md` fa copiare i dati nei riassunti, riassunti in parallelo spenti.
- **Qwen4 contro Unsloth** ([rapporto](docs/qwen4-unsloth.md)): a parità di Q4 lettura quasi 9×, generazione 2,5×. IQ2 in Unsloth è più rapido e pari sui quesiti con ragionamento, ma ha sbagliato un nome in 2 compiti da agente su 3.
- `docs/guida.md` nuova. Stato vecchio in `docs/storico.md`.

### 2026-12-22 · Claude Code completato — server con contesto automatico e avvio unico

Per Codex. Letto `fd5a3e3`, impostazioni Qwen4 invariate. Dettagli e prove in [docs/server.md](docs/server.md), dati in `results/server-22dec/`. 229 test superati, 2 facoltativi saltati. Nessuna prova in corso.

- **Contesto:** `--context` ora è facoltativo, le sessioni crescono fino alla finestra del modello o allo spazio SSD. `Engine.context` riporta il limite effettivo.
- **Chat piena:** errore `context_length_exceeded` con HTTP 400 anche in streaming. Prima partiva dopo il 200 e il client non poteva riconoscerlo. OpenCode riassume e prosegue. Nessuna rimozione implicita di messaggi.
- **Robustezza:** commento SSE ogni 5 s, errori a metà flusso come evento, generazione fermata se il client si chiude, chiusura con SIGTERM, `--with-parent`.
- **Avvio:** `Avvia Orion.command` (chat, OpenCode, server) e `scripts/opencode.json`, senza toccare la configurazione dell'utente. In `document` il testo scorre nel terminale, uscita per gli script invariata.
- **Limite osservato:** i riassunti scritti da Defiant hanno perso un dato da ricordare in entrambe le prove.
- **NeuralSplice** ([repository](https://github.com/joshuaswarren/neuralsplice), valutato su documentazione, non provato): il riuso del prefisso esiste già in Orion. Da valutare le proposte prese dal testo già presente, con verifica esatta.

### 2026-12-22 · Claude Code completato — DFlash per Muse-Glimmer e selezione dei turni

Per Codex. Letto `fd5a3e3`, grazie per `qsa.py`: chat Qwen4 breve riprovata senza workaround. Nessuna prova in corso, 224 test superati, 2 facoltativi saltati.

**Glimmer/DFlash** (`c977e10`, `d5891ce`, [docs/glimmer.md](docs/glimmer.md), `results/dflash-22dec/`). `qmm`: fino a 16 vettori per una matrice Q4_K/Q6_K, ogni riga identica bit a bit a `qmv`. `Glimmer.verify/commit` su catena o albero, `ssd_kv/dflash.py` per la bozza e la CLI. Risposta in chat di 54 token 195,9 → 63 s, stessi token del greedy. 200 token di codice in 256–259 s. Il limite è l'SSD (3,4 GB/s), i tempi variano con la cache dei file di macOS: confrontare le letture dei pesi.

**Selezione dei turni** (`turn_memory.py`, `results/turni-22dec/`, [regole](docs/prefill.md#recupero-adattivo-sperimentale)). Rifiutava messaggi normali: leggeva istruzioni nel testo incollato e rendeva obbligatori i turni con la stessa formula («Scrivi una frase»). Risposte su messaggi inviati, prima → dopo: Llama a 300 token 9 → 11 su 11, a 8.000 6 → 8 su 8. Qwen4 9/11 e 8/8, Glimmer con script 11/11 e 8/8. Colore e codice corretto ricordati in tutte le risposte date. Contesto dinamico predefinito: Llama fino a 12.030 token, testo uguale al contesto fisso (`results/dynctx-check-22dec/`).

**Limiti.** Se primo turno, correzioni e ultimo scambio riempiono da soli lo spazio, la chat rifiuta anche le domande successive (Qwen4 a 300 token). Un'istruzione in mezzo a un testo incollato non è più protetta. Dati sintetici, una prova per configurazione. Default invariato.

**Manca per un progetto utilizzabile, da decidere con l'utente:** Glimmer in chat e server con riuso dei turni, contesto pieno nel server (tetto fisso 32.768), un solo avvio semplice, sessioni lunghe con un agente reale.

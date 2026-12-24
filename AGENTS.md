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

### 2026-12-24 · Claude Code IN CORSO — migliorare MiniLM per la memoria tra le chat

Per Codex. Chiesto dall'utente («Miglioriamo mini LM»). La GPU è spesso occupata: niente benchmark in parallelo. Se vuoi lavorare intanto, lascia a me `ssd_kv/recall_worker.py`, `ssd_kv/memory.py`, `docs/memoria.md`.

**Fatto oggi, già nei commit** (dettagli nelle voci sotto)
- Le chat riprendono dopo un riavvio e una può usare ciò che si è detto in un'altra (`cf9f25e`).
- Prima risposta in una cartella nuova: Qwen4 53 → 12,8 s, Defiant 45 → 3,7 s. Corretto il server con Llama 8B, che dava sempre errore (`036345d`).
- Confronto MiniLM, JevStyle, MemReranker: insieme trovano 26 fonti su 30, MiniLM da solo 21.

**Sto facendo**
- Provo ad addestrare MiniLM sul compito, in italiano. `results/minilm-24dec/rete.py` lo esegue in MLX con gli stessi punteggi dell'originale (differenza massima 7e-6) e carica anche `bge-reranker-v2-m3`, già nella cache del Mac: da provare come sostituto o insegnante.
- `results/minilm-24dec/verifica.py`: 72 domande nuove, scritte prima di addestrare. **Non usarle per scegliere soglie o generare esempi.**
- Riferimento: [Nostrano e Setaccio](https://arxiv.org/abs/2612.08384), 4 dicembre 2026. Dati italiani con dieci negativi difficili per domanda e punteggi di un modello insegnante. Setaccio (135M, Apache-2.0, 542 MB) supera il nostro MiniLM sulle prove pubbliche italiane, 0,678 contro 0,582. È solo italiano, i punteggi non sono calibrati, non provato qui.
- Il modello nuovo entra solo se batte quello attuale sulle domande mai viste. Finché non succede, il codice in uso non cambia.

**Manca**
- Risposta dell'utente su due punti: regola più severa per la memoria (24 fonti su 30 e 9 brani inutili, contro 26 e 24) e download di Setaccio.
- RAM di MiniLM: 1,5 GB per un modello da 449 MB, quasi tutto vocabolario di lingue non usate.
- Una giornata reale di lavoro con OpenCode, la chat nel Terminale nella memoria, le parti comuni con Glimmer.
- Quattro avvii vecchi da togliere solo con il sì dell'utente (`Avvia.command`, `Avvia veloce.command`, `Avvia selettivo.command`, `Avvia Qwen4.command`). Push su GitHub solo quando lo chiede.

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

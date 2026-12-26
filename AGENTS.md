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

1. **Un agente alla volta sugli stessi file, con il registro dei turni.** Ogni sessione ha un nome (oggi **Pri** e **Stu**, due sessioni di Claude Code; Codex usa il suo). Prima di modificare o misurare: `python3 scripts/turni.py` mostra chi ha cosa, `prendi NOME "lavoro" file…` prenota, `lascia NOME file…` libera.
   - Se `prendi` rifiuta, non toccare quel file: scrivi a chi lo ha o lascia una `nota`. Non liberare i turni altrui, salvo che lo chieda l'utente.
   - `misure` è una risorsa come i file: serve a chi carica modelli, misura tempi o lancia la suite completa. Lasciala appena la prova finisce.
   - `AGENTS.md` si prende per pochi minuti, si committa e si lascia subito.
   - Per committare solo i tuoi file: `git commit -m "…" -- file…`. Niente `git add -A`, `stash`, `restore` o cambi di ramo in questa cartella: toccano anche il lavoro dell'altro.
   - Modifiche non committate e non prenotate da nessuno: chiedi all'utente prima di toccarle.
   - **Delega** (voluta dall'utente il 26 dicembre): Pri e Stu possono affidarsi compiti a vicenda con un messaggio che dice cosa fare, quali file, come si capisce che è finito. Chi riceve accetta o rifiuta, prenota i file e risponde con esito e verifiche. Chi affida controlla il risultato prima di darlo per buono. Niente compiti fuori dal piano concordato. Download, GitHub e tutto ciò che richiede il sì dell'utente si chiedono all'utente, non all'altra sessione.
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

### 2026-12-26 · Claude Code (Stu) — turni, ricerca dei ricordi, studio MTP

- **Turni fra sessioni:** `scripts/turni.py`, regole al punto 1. Perché: Pri e Stu lavorano insieme nella stessa cartella. Pri ha confermato.
- **Revisione di Qwen4:** con `--global-experts` e poco spazio un messaggio con molti esperti mancanti chiudeva la sessione (`KeyError` in `ExpertCache._make_room`). Trovato da Stu, corretto da Pri con un test. Il resto letto non ha dato altri errori.
- **Ricerca dei ricordi:** `Memory.search` riordina i primi 200 brani per somiglianza vera delle parole. Fonte fra i primi 12 con 2.552 scambi: domande 79,9 → 81,9%, compiti 54,3 → 57,3%. [Come, misure, scarti](docs/memoria.md#quando-le-chat-ricordate-diventano-molte). **24 brani a MiniLM invece di 12: provato, scartato.** Stessa decisione finale su 94 domande scritte a mano, tempo doppio. Anche il nuovo ordine lì non cambia l'esito: il guadagno è solo nell'indice. Su 36 domande nuove e 2.598 scambi i due ordini pareggiano, 33 fonti su 36. **Resta:** la decisione di MiniLM su queste, `.models/context/env/bin/python results/indice-26dec/giudica.py results/indice-26dec/coppie-nuove.json`, con il turno `misure`.
- **MTP per Qwen4:** studiato, non integrato. [Perché](docs/qwen4-mtp.md).
- **README:** velocità di Qwen4 aggiornate al 26 dicembre. I collegamenti puntano a parti di `docs/qwen4.md` che Pri non ha ancora committato.
- **Test:** eseguiti solo quelli dei file toccati. La suite completa va rifatta quando `misure` è libera.

### 2026-12-26 · Claude Code — regole su commit e note, nessuna modifica al motore

- **Cosa:** cambiate le regole 2 e 3 qui sopra e tolte dallo Stato le indicazioni superate su Git.
- **Perché:** l'utente ha chiarito che il suo sì serve per GitHub e non per i commit locali, e vuole che ogni lavoro sia spiegato qui. Le note davano per non committati i lavori del 24 e 25 dicembre, che sono in `fb17322`, su GitHub dal 25 alle 18:39.
- **Come:** commit locale delle sole righe di questa voce. Le altre modifiche aperte sono di un'altra sessione e non sono state toccate.
- **In corso in un'altra sessione (visto alle 15:38):** verifica di Qwen4 in due gruppi sfalsati (`_staggered` e `CUTS` in `ssd_kv/qwen4.py`, `begin_rows` in `experts.py`), prove in `results/scrivi-26dec/`. Esito da scrivere a cura di chi la conduce. La suite da 359 superati è precedente.

### 2026-12-25 · Claude Code — sessioni lunghe, messaggi brevi, Hermes, **modifiche non committate**

Per Codex. Chiesto dall'utente. La parte del 25 dicembre è in `fb17322`, le modifiche successive non sono ancora committate.

- **Messaggi brevi di Qwen4:** 189 token da 7,5–9,9 a 4,9–7,5 s, stessi bit. `Qwen4.read` sostituisce il ciclo a pagine in `_forward`, `_rows` è in comune con `verify`, `PageStore.expect/settled` accetta le pagine strato per strato. [Misure](docs/qwen4.md#messaggi-brevi-in-una-chat-aperta).
- **Agenti a vuoto:** `mark_loops` riconosce anche la stessa verifica che fallisce identica e il giro di azioni già fatte. [Regole](docs/server.md#quando-un-agente-gira-a-vuoto).
- **Memoria tra le chat:** la conversazione prosegue oltre i riassunti degli agenti (`quotes`, `kin`, `asides`, `marks` in `memory.py`), le preferenze sono provate con Qwen4. [Come](docs/memoria.md).
- **Glimmer:** riprende le chat dopo un riavvio (`glimmer_archive.py`), provato con 2.000 token di risposta e 12.162 di prompt.
- **Avvio:** tolti i quattro vecchi `.command`. `Avvia Orion.command` apre anche Hermes Agent, dal Terminale o come app. [Come](docs/server.md#hermes-agent).
- **Hermes con Qwen4:** al terzo tentativo risolve il bug che prima non trovava. Il servizio di Hermes va avviato dal Terminale: da launchd si ferma sui permessi di Scrivania e Documenti.
- **Suite:** 344 superati, 2 saltati.
- **Trappola di misura:** rileggere con un prefill una risposta generata segnala falsi errori nei quasi pareggi. Usare `verify` o i passi singoli.

### Dal 23 al 25 dicembre 2026, voci complete nello [storico](docs/storico.md)

Glimmer circa due volte più rapido, token calcolati insieme, esperti letti mentre la GPU lavora, MiniLM addestrato e più leggero. Tutto committato. Resta valido:

- **Misurare:** alternare le versioni e provare sia con la cache dei file svuotata sia senza. Svuotarla sempre nascondeva un difetto dell'uso reale.
- **Qwen4 a 131.072 token e con 12 GiB:** non provato con il motore nuovo.
- **MiniLM:** niente altri addestramenti, per decisione dell'utente (24 dicembre). Se mai si riprende: dividere gli esempi per scambio e non per coppia, verificare su domande mai usate (`verifica.py` e `verifica2.py` lo sono già state), in MLX impostare `mx.set_cache_limit`.
- **Esempi generati:** niente chimica di laboratorio, farmaci, sostanze o biologia applicata. `results/minilm-24dec/esempi.jsonl` si legge solo da programma, mai stampato in chat: ha provocato cambi automatici di modello.

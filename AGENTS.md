# Orion KV-SSD: note per gli agenti

Regole tecniche del progetto, per chiunque ci lavori con un agente. Codex legge questo file direttamente, Claude Code tramite `CLAUDE.md`.

**Se esiste `private/DIARIO.md`, leggilo prima di iniziare:** contiene coordinamento, decisioni e stato del lavoro. Resta solo sul computer di chi sviluppa e non va mai pubblicato. Va aggiornato in locale a ogni lavoro. Questo file va aggiornato appena cambia qualcosa di ciò che contiene.

## Obiettivo

Rendere utilizzabili in locale modelli e contesti che non entrerebbero nella VRAM o memoria unificata disponibile, sfruttando lo spazio su SSD. A parità di memoria disponibile deve crescere ciò che si può fare. La KV completa e, dove supportato, i pesi e gli esperti restano accessibili su SSD. La memoria veloce serve alla parte attiva e a strutture compatte con un limite esplicito.

**La qualità della risposta viene prima della velocità.** A parità di modello, input e budget di memoria, verificare prima correttezza, completezza, uso dei dettagli lontani e rispetto delle istruzioni. Misurare separatamente la fedeltà a `exact`. Una risposta identica al riferimento può contenere gli stessi errori. Fra soluzioni che preservano la qualità scegliere la più veloce. Per i piccoli compromessi vale la regola «Compromessi ammessi». Indagare regressioni e divergenze prima di cambiare i default.

Per ogni innovazione indicare quale limite sposta, cosa risiede su SSD, quanto resta in memoria e come si comporta quando lo spazio finisce. Distinguere il budget KV dal picco del processo, dal workspace e dallo swap. Valutare fedeltà, latenza iniziale, fluidità della risposta e traffico SSD su un uso concreto. Le misure servono a scegliere lo sviluppo. Un guadagno ottenuto semplicemente concedendo più memoria non dimostra progressi verso l’obiettivo.

## Progetto

KV cache attiva su SSD per inferenza MLX su Mac Apple Silicon (M4, 24 GiB).
Pacchetto Python in `ssd_kv/`, test in `tests/`, documentazione in `docs/`, misure in `results/`.
Dossier di partenza: "MLX SSD-backed KV Cache v2.0" (16/12/2026). Scelte di progetto in `docs/scelte.md`.

- Ambiente: `.venv/` (MLX 0.32.5, MLX-LM 0.32.2). Usa sempre `.venv/bin/python`.
- Test: `.venv/bin/python -m pytest tests -q`
- CLI: `.venv/bin/python -m ssd_kv --help`
- Server: `ssd_kv/server.py` parla il formato di OpenAI. `ssd_kv/dialects.py` traduce quelli di Claude Code (`/v1/messages`) e Codex (`/v1/responses`): una modifica al server va provata con tutti e tre (`tests/test_dialects.py`).
- Misura da condividere: `.venv/bin/python -m ssd_kv.bench`. La tabella non deve contenere dati personali.
- Installazione guidata: `Installa Orion.command` e `Install Orion.command` chiamano `scripts/install.sh`. I modelli si scaricano con `scripts/models.py`, da revisioni fisse e con impronta SHA-256: cambiando un file vanno cambiate entrambe.
- Lingua dei menu e della chat: `ORION_LANG=en` per l’inglese. Un testo nuovo per l’utente si scrive con `say(italiano, inglese)` di `ssd_kv/lang.py`, o con `d` negli script. `Start Orion.command` esegue `Avvia Orion.command`.
- Modelli e riferimenti locali in `.models/` e `.refs/` (non versionati).

## Regole tecniche

- **Risposte identiche.** A temperatura 0 il testo finale resta identico token per token al percorso con RAM (il predefinito `auto`), anche per codice e testi strutturati. Le nuove approssimazioni sono facoltative e spente, salvo la regola seguente.
- **Compromessi ammessi.** Una piccola perdita di precisione è accettabile solo in cambio di un aumento importante di velocità, misurato e documentato con gli errori che introduce. Un sistema troppo lento non è usabile. Per questo restano predefinite la KV compressa di Qwen4 (`mixed`: a 524.288 token 7,6–8,1 contro 2,8 tok/s, dal 1 gennaio 2027 18 dati giusti su 18 come la KV esatta) e la temperatura 0. L'identità token per token si misura a parità di formato della KV.
- **SSD solo quando serve.** Preferire metodi validi per più modelli.
- **Prima di aggiungere una funzione** cercare riferimenti su GitHub e nelle pubblicazioni. Se si prende del codice, indicarne l'origine e aggiungere la licenza in `docs/licenze/`.
- **Verifica Qwen4.** Quattro righe da otto esperti occupano tutte le 32 parole di ciascuna sezione in `flow.py`. Per usarle servono 32 posti per strato. Le letture anticipate devono lasciare spazio alle scelte effettive. In `active_rows` avviare le letture certe prima di attendere le previsioni richieste. Ogni previsione ha già un posto riservato. Pubblicarlo solo dopo che tutte le sue letture sono finite. Prima di aumentare `ROWS` rivedere la disposizione della memoria e verificare anche gli scarti parziali.
- **Formato di chat di Qwen4.** `ssd_kv/qwen4_chat.py`, non il template in `.models/qwen-tokenizer`, che è di Qwen3.5. Il testo va convertito a pezzi: `ChatTokenizer.encode`, mai una stringa intera ricodificata. Predefinito `low` (`EFFORT` in `server.py`).
- **Varianti di Qwen4.** `--variant FILE` legge un GGUF con le sole matrici diverse sopra quello di base, che fornisce gli esperti ([come](docs/qwen4.md#varianti-che-condividono-gli-esperti)). Se il modello di base ha modifiche proprie, per esempio una versione senza rifiuti, le matrici della variante le cancellano: confrontare i pesi e riportarle prima di misurare. Una variante cambiata va riprovata da capo.
- **Bozza Qwen4.** In `Draft.chain` il primo calcolo ridotto richiede una rete causale. Il verificatore decide sempre ogni token. Con `Draft.flush` le proiezioni KV di Qwen4 partono in asincrono. La dipendenza fra gli array MLX assicura che siano pronte prima del loro uso. Glimmer mantiene l’attesa. In DFlash riusare la maschera solo a parità di posizioni e lunghezza del contesto, anche dopo un riavvolgimento. La convoluzione compilata di Qwen4 vale solo per due coefficienti e almeno due righe. [Controllo su Hermes senza bozza](docs/qwen4.md#costo-di-dflash-nelle-chat-lunghe-2-gennaio-2027). Confrontare gli ID generati e misurare separatamente scrittura di testo nuovo, copie e proposte dirette accettate, indicando anche il totale proposto. Distinguere il confronto a numero fisso di proposte dalla generazione adattiva. [Prova del selettore](docs/qwen4.md#ricalibrazione-del-selettore-dflash-1-gennaio-2027).
- **Nuclei fusi di Qwen4** (`ssd_kv/fuse.py`). Ogni riga deve dare gli stessi bit con qualunque numero di righe, altrimenti la bozza cambia il testo. Un nucleo nuovo va aggiunto a `fuse.warm`: la prima compilazione non deve avvenire mentre la GPU aspetta la CPU. Se cambiano i numeri dei pesi cambiare anche `cache_key` in `persistence.py`.
- **Misure di velocità.** Alternare le versioni nella stessa serie. Differenze dell'1–3% possono essere rumore: contare anche passaggi, proposte e letture. Una sola misura alla volta, la GPU è una.
- **Memoria.** Guardare il picco dell'intero processo (`footprint` in `ssd_kv/experts.py`), non solo quello contato da MLX. Il budget predefinito di Qwen4 è 8 GiB. Gli script di misura vanno lanciati con `MallocLargeCache=0`, che server e chat impostano da soli (`ssd_kv/budget.py`).
- **Registro delle prove.** Prima di ogni misura cercarla in [docs/prove.md](docs/prove.md): se c'è già, si usa il risultato, salvo che valga la colonna «Rifare se». Aggiungere la riga prima di lanciare la prova e completarla alla fine, anche se scartata o interrotta. I numeri completi vanno nella documentazione.
- **Confronto fra modelli.** Contano i lavori veri (siti, programmi, testi, analisi), con lo stesso motore e le stesse impostazioni. I controlli automatici non bastano: aprire e provare il risultato, dare il voto senza sapere di chi è e scrivere la regola di scelta prima dei risultati.
- **Benchmark lunghi** in `results/<nome>/`, ignorata da Git salvo le prove pubblicate.
- **Documentazione** in italiano (`README.it.md`, `docs/`) e inglese (`README.md`, `docs/en/`), allineata. Le guide in `docs/en/` sono riassunti d’uso: le misure complete restano in italiano.
- **Interfacce.** Le note per chi tocca Qwen4 sono in [docs/qwen4.md](docs/qwen4.md). Le funzioni in `ssd_kv/` hanno commenti sul perché: aggiornarli con il codice.
- **Permessi.** Chiedere prima di scaricare modelli, pubblicare o toccare configurazioni personali. Mai pubblicare prompt, conversazioni, chiavi o percorsi personali.

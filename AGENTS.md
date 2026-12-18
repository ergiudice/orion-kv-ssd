# Orion KV-SSD — note condivise per gli agenti

Questo progetto viene sviluppato in parallelo da **Codex** e da **Claude Code**.
Codex legge questo file direttamente; Claude Code lo legge tramite `CLAUDE.md`.
Tieni qui solo ciò che serve a entrambi.

## Progetto

KV cache attiva su SSD per inferenza MLX su Mac Apple Silicon (M4, 24 GiB).
Pacchetto Python in `ssd_kv/`, test in `tests/`, documentazione in `docs/`, misure in `results/`.
Dossier di partenza: "MLX SSD-backed KV Cache v2.0" (16/12/2026). Scelte di progetto in `docs/scelte.md`.

- Ambiente: `.venv/` (MLX 0.32.5, MLX-LM 0.32.2). Usa sempre `.venv/bin/python`.
- Test: `.venv/bin/python -m pytest tests -q`
- CLI: `.venv/bin/python -m ssd_kv --help`
- Modelli e riferimenti locali in `.models/` e `.refs/` (non versionati).

## Regole di coordinamento

1. **Un agente alla volta sugli stessi file.** Prima di iniziare controlla `git status` e `git log -5`: se ci sono modifiche non committate che non hai fatto tu, chiedi all'utente prima di toccarle.
2. **Chiudi ogni sessione con un commit** (o lascia scritto qui sotto perché non l'hai fatto), così l'altro agente parte da uno stato pulito.
3. **Aggiorna la sezione "Stato"** qui sotto alla fine del lavoro: cosa hai fatto, cosa resta, eventuali misure in corso.
4. Non riscrivere il lavoro dell'altro agente senza motivo; se cambi un'interfaccia pubblica di `ssd_kv/`, annotalo nello Stato.
5. Benchmark lunghi: scrivi in `results/<nome>/` (ignorato da git salvo fixture pubblicate) e citane il percorso nello Stato.
6. Documentazione utente in italiano (`README.it.md`, `docs/`) e inglese (`README.md`): tienile allineate.

## Stato

<!-- Aggiungi in cima: data, agente, cosa è cambiato, cosa resta. -->

- **2026-12-18 · Claude Code** — creati `AGENTS.md`/`CLAUDE.md` per lavorare da entrambi gli strumenti. Al momento ci sono 24 file modificati non committati (lavoro di Codex dopo `ab6dcc2`: cache, codec, index, adapter, accelerated, speed, benchmark, README, test). Da verificare con i test e committare come punto di partenza comune.

# Guida breve

[English](en/guide.md)

## Installazione

Apri **Installa Orion.command** dal Finder. Prepara Python e le librerie dentro la cartella del progetto, controlla la GPU e chiede quali modelli scaricare. Ogni file viene confrontato con la sua impronta. Se lo scaricamento si interrompe, riaprendolo riprende da dove era. Per aggiungere un modello in seguito: `.venv/bin/python scripts/models.py`. Per Qwen4 scarica il file Q4_K_M di [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF), fatto dal modello originale e [provato con Orion](qwen4.md#il-file-scaricato-dallinstallazione-1-gennaio-2027) il 1 gennaio 2027. Le misure complete vengono da una versione della comunità con la stessa struttura, quindi le risposte possono essere diverse.

## Avvio

Apri **Avvia Orion.command** dal Finder. Compaiono solo i modelli presenti sul Mac. Scegli il modello, poi:

1. **Chat nel Terminale.** Una domanda per riga, `esci` per chiudere. Orion ricorda la conversazione finché resta aperta.
2. **OpenCode su una cartella.** Trascina la cartella del progetto nella finestra. La tua configurazione di OpenCode non viene modificata. Le preferenze valide solo con Orion, come gli [strumenti da spegnere](server.md), stanno in `private/opencode.json`.
3. **Server per altre app.** Compaiono indirizzo e nome del modello da inserire nell'app. Ctrl-C per chiudere.
4. **Hermes Agent su una cartella.** Solo con Qwen4 e Defiant, se Hermes è installato: [come si installa](server.md#hermes-agent).
5. **Hermes Agent, app desktop.** Con Qwen4 e Defiant, se `Hermes Agent.app` è in Applicazioni. Lascia aperta la finestra del Terminale mentre la usi.

**Claude Code e Codex** funzionano con il server di Orion aperto: [i due comandi](server.md#claude-code-e-codex).

**Per Hermes sul desktop apri Avvia Hermes.command:** nessuna domanda, il modello si sceglie e si cambia [dentro l'app](server.md#hermes-agent).

## Quale modello

Mac M4 con 24 GiB. I tempi variano con la memoria occupata dalle altre app.

| Modello | Per cosa | Velocità indicativa | Dove deve stare |
|---|---|---|---|
| Defiant 9B | Agenti e uso quotidiano | circa 10 token/s, 4 con 30.000 token di conversazione, 30–80 quando riscrive testo già presente | `.models/defiant`, [note](selezione.md) |
| Qwen4 35B | Risposte più curate | 3–12 token/s, circa 4–8 s per messaggi nuovi da 300 a 1.400 token, 16 s per 4.000 | dall'installazione guidata, oppure un GGUF Q4_K_M già nella cache di Hugging Face |
| Llama 3.1 8B | Chat | 13–18 token/s su conversazioni brevi | dall'installazione guidata |
| Qwen3 30B MoE | Prove | 2–7 token/s | `.models/qwen3moe` |
| Muse-Glimmer 1.5 30B | Domande singole senza fretta | circa 0,4–0,8 s per token | GGUF Q4_K_M e bozza DFlash Q4_0 nella cache di Hugging Face o in Download, [dettagli](glimmer.md) |
| SmolLM2 135M | Solo provare l'installazione | — | dall'installazione guidata |

Funzionano sia modelli densi sia MoE, ma solo di queste famiglie: Llama, Qwen3 MoE, Qwen3.5 denso convertito, Qwen4 e Muse-Glimmer. Gemma, Mistral, DeepSeek e altre richiedono un adattatore.

## Da sapere

- **Qwen4 con OpenCode.** Dal 23 dicembre 2026 l'avvio lo apre senza ragionamento: nella [prova su un progetto reale](server.md) ha impiegato da un terzo a due terzi del tempo, con risultati corretti. Per i problemi difficili scegli «Qwen4 35B (Orion)» con `/models`.
- **Memoria.** Chiudi le app pesanti: più RAM libera significa meno letture dall'SSD, soprattutto con Qwen4 e Muse-Glimmer.
- **Prima volta con OpenCode.** Il primo messaggio in assoluto richiede circa un minuto, poi le istruzioni iniziali arrivano dal disco. In una cartella nuova la prima parola arriva in circa 4 s con Defiant e 13 s con Qwen4, 9 e 27 s se il progetto ha un proprio `AGENTS.md`. Se cambiano gli strumenti di OpenCode, il minuto si ripaga una volta.
- **Conversazioni lunghe.** OpenCode riassume da solo quando lo spazio finisce. Orion gli chiede di copiare parola per parola dati, codici e correzioni, ma il riassunto lo scrive il modello: metti in un file ciò che non deve andare perso.
- **Dopo un riavvio** le conversazioni di OpenCode e del server riprendono da dove erano. Una chat può usare anche ciò che hai detto in un'altra. Per decidere quali ricordi servono c'è un modello piccolo addestrato apposta, circa 0,5 GB mentre lavora e circa un decimo di secondo a domanda. [Come funziona, privacy e come dimenticare](memoria.md). La chat nel Terminale riparte invece da capo.
- **`AGENTS.md` molto lunghi** rallentano ogni sessione: l'agente li legge per intero.
- **Spazio.** Le copie per ripartire in fretta stanno in `~/Library/Caches/Orion/prefixes`, non cifrate, fino a 24 GiB. Puoi cancellare la cartella quando Orion è chiuso.

Qwen4 è anche in Unsloth: [confronto sullo stesso Mac](qwen4-unsloth.md), con velocità, contesto e qualità.

Altri dettagli: [server e agenti](server.md), [chat e documenti](prefill.md), [Qwen4](qwen4.md).

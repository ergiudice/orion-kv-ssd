<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rlg-software-dark.svg">
    <img src="assets/rlg-software-light.svg" alt="rlg.software" width="260">
  </picture>
</p>

<h1 align="center">Orion KV-SSD</h1>

<p align="center"><b>Fa funzionare modelli AI e conversazioni che non entrano nella memoria del tuo Mac.</b></p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#risultati-misurati">Risultati</a> ·
  <a href="#installazione">Installazione</a> ·
  <a href="docs/riferimento.md">Riferimento tecnico</a> ·
  <a href="#contatti">Contatti</a>
</p>

Orion è un motore che esegue modelli di intelligenza artificiale in locale sui Mac con chip Apple, costruito su [MLX](https://github.com/ml-explore/mlx). Tiene sull'SSD quello che il modello non sta usando in quel momento, e in memoria solo la parte attiva.

Su un Mac con chip M4 e 24 GB di memoria, Orion fa funzionare **Qwen4 35B, un modello da 37 GB, con un budget di 8 GiB di memoria** e conversazioni fino a **524.288 token**. Tutto resta sul tuo computer.

> Orion è un prototipo di ricerca. I numeri qui sotto vengono da un solo Mac e descrivono ciò che abbiamo misurato lì, compreso ciò che ancora non funziona bene.

## Che cosa sa fare

- **Modelli grandi in poca memoria.** I modelli a esperti, come Qwen4, leggono dall'SSD solo gli esperti che servono a ogni parola.
- **Conversazioni lunghissime.** La memoria della conversazione (KV cache) sta sull'SSD in forma compressa. I messaggi nuovi non fanno rileggere quello che viene prima.
- **Contesto che cresce da solo.** Non c'è una finestra da scegliere prima: la conversazione cresce sull'SSD e la memoria resta nel limite. Da 131.072 a 524.288 token il picco passa da 7,66 a 7,96 GiB.
- **Proposte veloci, tutte controllate.** Un modello piccolo propone le parole successive e quello grande le verifica una per una. A temperatura 0 il testo resta lo stesso, token per token.
- **Agenti per programmare.** Un server locale compatibile con le API di OpenAI, con testo in tempo reale, strumenti e ragionamento separato. Usato con [OpenCode](docs/server.md) e Hermes Agent. Parla anche i formati di [Claude Code e Codex](docs/server.md#claude-code-e-codex).
- **Hermes Agent, dalla sua app.** [Collegato una volta](docs/server.md#hermes-agent), scegli il modello di Orion dal menu di Hermes: Orion lo carica al messaggio successivo e libera la memoria dopo 30 minuti senza richieste.
- **Ripresa dopo un riavvio.** Una conversazione salvata da 7.100 token riprende in 5 secondi invece di 40.
- **Immagini.** Con Qwen4 il server legge schermate, foto e documenti. La parte per la vista si carica solo quando arriva un'immagine.
- **Protezione dai giri a vuoto.** Orion chiude un ragionamento che gira in tondo e il turno di un agente che ripete sempre la stessa azione.

## Risultati misurati

Mac con chip M4 e 24 GB di memoria, Qwen4 35B A3B in Q4_K_M, budget di 8 GiB, temperatura 0. Misure fra il 27 dicembre 2026 e il 1 gennaio 2027.

### Conversazioni lunghe

| Conversazione | Prima lettura | Prima parola di una domanda nuova | Scrittura | Picco di memoria | Spazio su SSD |
|---:|---:|---:|---:|---:|---:|
| 131.072 token | 7 min 26 s | 3,5–7,1 s | 12,7–14,1 tok/s | 7,66 GiB | 0,6 GiB |
| 262.144 token | 16 min 23 s | 5,1–9,0 s | 8,7–9,7 tok/s | 7,77 GiB | 1,25 GiB |
| 524.288 token | 37 min 51 s | 7,3–10,2 s | 7,6–8,1 tok/s | 7,96 GiB | 2,5 GiB |

La prima lettura lunga si fa una volta sola: poi la conversazione resta salvata. A 524.288 token Orion ha ritrovato 18 dati su 18 nella nostra prova artificiale. I picchi valgono per una conversazione alla volta. [Metodo e limiti](docs/qwen4.md#contesti-fino-a-524288-token-28-dicembre-2026)

### Stesso testo, meno attesa

| Uso | Prima | Ora |
|---|---:|---:|
| Chat su un file | 10,3–10,4 tok/s | **14,2 tok/s** |
| Scrittura in una conversazione da 131.072 token | 4,9–5,8 tok/s | **11,5–12,9 tok/s** |
| Riscrivere un file letto da un agente | 18,2 tok/s | **33,5 tok/s** |
| Prima parola dopo un messaggio da 380 token, chat da 524.288 | 11,8 s | **6,0 s** |

Ogni riga confronta due versioni di Orion sullo stesso lavoro, con token identici. Sono miglioramenti separati, fatti in giorni diversi, e non si sommano. [Tutte le misure](docs/qwen4.md)

### Qualità

| Prova | Risultato |
|---|---:|
| 160 domande di cultura, matematica, codice e istruzioni | 146 giuste |
| 24 compiti semplici da agente con strumenti veri | 22 risolti |
| 12 compiti difficili da agente | 6 risolti |
| 8 lavori veri (siti, un programma, testi, analisi), voti alla cieca | 50 su 80 |

Questi risultati descrivono il modello usato dentro Orion, una versione di Qwen4 modificata dalla comunità, con una prova per compito. I lavori veri li ha giudicati un altro modello AI senza sapere l'autore. Nei lavori veri dà una buona prima versione, che **va ancora riletta**. Il [registro delle prove](docs/prove.md) elenca anche le idee che non hanno funzionato.

## Modelli supportati

| Modello | Adatto a | Velocità di scrittura |
|---|---|---:|
| Qwen4 35B A3B | Le risposte migliori, agenti, conversazioni lunghissime | 8–15 tok/s |
| Defiant 9B | Uso quotidiano e agenti | circa 10 tok/s, fino a 83 quando riscrive testo |
| [Dory2.0 4B](docs/dory.md) | Risposte brevi più veloci, qualità ancora in misura | 20–26 tok/s |
| Llama 3.1 8B | Chat | 13–18 tok/s |
| Qwen3 30B A3B | Prove: picco di 6,5 GB invece di 18,6 | 2–7 tok/s |
| [Muse-Glimmer 1.5 30B](docs/glimmer.md) | Domande singole senza fretta | 1–2,5 tok/s |

Le altre famiglie richiedono un adattatore. I pesi dei modelli non sono inclusi e mantengono le loro licenze.

## Come funziona

1. **Esperti sull'SSD.** Per ogni parola Qwen4 usa pochi dei suoi 256 esperti per strato. I più usati restano in memoria, gli altri si leggono mentre la GPU sta già lavorando.
2. **Conversazione sull'SSD.** Chiavi e valori sono scritti in un file, in pagine compresse. Un indice in memoria sceglie le parti che contano per ogni parola.
3. **Proposte e verifica.** Un modello piccolo, DFlash-2, propone più parole. Quello grande le controlla insieme in un solo passaggio e tiene solo quelle giuste.
4. **Un budget vero.** La memoria si misura sull'intero processo. Quando lo spazio finisce, Orion legge di più dall'SSD invece di crescere.

## Installazione

Serve un Mac con chip Apple. Scarica il progetto:

```sh
git clone https://github.com/ergiudice/orion-kv-ssd.git
```

1. Apri **Installa Orion.command** dal Finder. Prepara tutto dentro la cartella del progetto e chiede quali modelli scaricare: da 0,3 GB, solo per provare, a circa 37 GB per Qwen4.
2. Apri **Avvia Orion.command** per la chat nel Terminale, OpenCode, Hermes Agent o il server.

[Guida breve](docs/guida.md)

Per collegare un programma compatibile con le API di OpenAI, avvia il server e usa `http://127.0.0.1:8080/v1`:

```sh
.venv/bin/python -m ssd_kv.server --model qwen4
```

## Limiti

- Funziona solo sui Mac con chip Apple ed è stato misurato su un solo M4. **Misura Orion.command** misura il tuo in circa tre minuti e prepara una tabella da condividere. Non invia nulla.
- Gestisce una richiesta alla volta.
- La prima lettura di un testo lunghissimo richiede minuti.
- I risultati di Qwen4 vengono da una versione del modello fatta dalla comunità. L'installazione scarica l'originale. In una [prova più breve](docs/qwen4.md#il-file-scaricato-dallinstallazione-1-gennaio-2027) è andato quasi alla stessa velocità e nella stessa memoria, fino a 131.072 token. I compiti più difficili non sono stati ripetuti con quel file.
- La conversazione compressa è una piccola approssimazione, scelta perché molto più veloce. C'è anche una modalità esatta: 2,8 tok/s a 524.288 token.
- Con due conversazioni lunghe aperte insieme, una sessione da agente è arrivata a 9,2 GiB.
- Le conversazioni salvate restano sul Mac **non cifrate**. `--no-chats` e `--no-memory` le disattivano.

## Documentazione

[Riferimento tecnico](docs/riferimento.md) · [Qwen4](docs/qwen4.md) · [Server e agenti](docs/server.md) · [Memoria delle conversazioni](docs/memoria.md) · [Registro delle prove](docs/prove.md) · [Che cosa stiamo studiando](docs/prossimi-passi.md)

## Contatti

Orion è realizzato da **rlg.software**. Se lo stai valutando in azienda o vuoi inserirlo in un prodotto, scrivici: lunghezza dei contesti, limiti di memoria e usi reali sono le informazioni più utili.

- Email: [roberto.logiudice@hotmail.it](mailto:roberto.logiudice@hotmail.it)
- Domande, problemi e idee: [apri una segnalazione](https://github.com/ergiudice/orion-kv-ssd/issues/new). Le segnalazioni sono pubbliche, quindi evita informazioni riservate.

Se Orion ti è utile, una stella su GitHub aiuta altre persone a trovarlo.

## Licenza

Copyright 2026 ergiudice. Distribuito con [licenza Apache 2.0](LICENSE), che consente l'uso commerciale. Vedi [NOTICE](NOTICE) e le [licenze di terzi](docs/licenze).

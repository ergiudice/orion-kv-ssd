# Dory2.0 4B

[Nemotron-Labs-Dory2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) di NVIDIA è un modello da 4 miliardi di parametri che ripassa i suoi 24 strati centrali da 1 a 4 volte per ogni token. Più giri danno risposte migliori e richiedono più tempo. È addestrato soprattutto per inglese e codice.

**Stato, 31 dicembre 2026:** calcoli verificati con i pesi veri contro un'altra implementazione. Velocità e memoria misurate, qualità e uso come agente in corso di misura.

| Scrittura, media di sei testi | Un token alla volta | Con la bozza |
|---|---|---|
| 2 giri, chat breve | 17,0 tok/s | **26,2 tok/s** |
| 4 giri, chat breve | 10,9 tok/s | **20,5 tok/s** |
| 2 giri, 8.150 token di conversazione, un testo | 16,0 tok/s | **29,4 tok/s** |
| 2 giri, 32.726 token di conversazione, un testo | 13,4 tok/s | **20,5 tok/s** |

M4 24 GiB, pesi a 8 bit, temperatura 0, versioni alternate. Lettura circa 280 token al secondo a 2 giri, l'84% del massimo che questa GPU può dare con quei pesi. Picco dell'intero processo con la bozza: 6,7 GiB nelle chat brevi, 7,5 a 8.150 token, 8,1 a 32.726.

## Bozza a un giro

Dory con un giro solo e pesi a 4 bit propone le parole successive, Dory intero le verifica tutte in un passaggio: 8 parole insieme costano circa 81 ms, una sola 62. L'idea è di [SelfDraft](https://huggingface.co/jayyun98/Nemotron-Labs-Dory2.0-4B-SelfDraft). In Orion la bozza non ha memoria propria: a ogni proposta parte dagli stati e dalla KV dell'ultimo giro del modello intero. Così non rilegge la chat, non occupa RAM per la conversazione e indovina di più che con stati suoi.

| Parole indovinate, 2 giri | Stati propri | Stati dell'ultimo giro |
|---|---|---|
| Ragionamento, matematica | 95% | 96% |
| Ragionamento, codice | 89% | 93% |
| Codice | 98% | 99% |
| Pagina HTML | 96% | 98% |
| Italiano | 79% | 81% |
| Inglese | 83% | 86% |

Si ferma quando la probabilità complessiva delle proposte scende sotto 0,5 (0,35 e 0,65 danno lo stesso risultato). Se una parola è sbagliata si ricalcolano solo gli stati ricorrenti (`Dory.cut`), non il passaggio. Se non conviene va in pausa da sola.

**Differenze di testo.** Più parole insieme arrotondano in modo un po' diverso da una alla volta. A 2 giri cinque testi su sei sono identici, il sesto cambia in un pareggio esatto fra due colori (distacco 0,0000 fra i primi due punteggi). `--no-drafts` scrive un token alla volta.

## Come funziona in Orion

`ssd_kv/dory.py` trasforma ogni giro in strati veri che condividono i pesi. Lettura, KV su SSD, ripresa delle chat, archivio e copie funzionano quindi come per gli altri modelli. Ogni giro conserva la propria KV, la scelta più fedele all'originale:

| Giri | Strati con KV | KV per token | Con 262.144 token |
|---|---|---|---|
| 1 | 6 | 24 KB | 6 GiB |
| 2, predefinito | 9 | 36 KB | 9 GiB |
| 4 | 15 | 60 KB | 15 GiB |

Sono valori calcolati dalle dimensioni del modello. In RAM resta la parte che ci sta, il resto è sull'SSD.

## Preparazione

```bash
.venv/bin/python -m ssd_kv.dory CARTELLA_DEI_PESI --dest .models/dory --bits 8
```

La cartella deve contenere i pesi in formato safetensors con i nomi di NVIDIA. A 8 bit occupano 4,2 GB, a 4 bit 2,3 GB. Per la bozza serve anche la versione a 4 bit accanto, con lo stesso nome più `-4bit`. Orion la usa da solo se la trova:

```bash
.venv/bin/python -m ssd_kv.dory CARTELLA_DEI_PESI --dest .models/dory-4bit --bits 4
```

```bash
.venv/bin/python -m ssd_kv.server --model dory --loops 2
```

Il numero di giri vale per tutto il server: una chat iniziata con 2 giri non può proseguire con 4. Con Hermes il modello compare come `orion-dory`.

## Confronto pubblicato con Qwen4

NVIDIA confronta Dory con Qwen3.6 35B-A3B, non con Qwen4. L'unica prova presente sia nella [scheda di Dory](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) sia in quella di [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) è GPQA. Un terzo, il gruppo di [Agent-Venus](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B), dà a Qwen4 85,4 in Terminal-Bench 2.1: autori e condizioni diversi, quindi solo indicativo.

| Prova, letta il 31 dicembre 2026 | Dory 2 giri | Dory 4 giri | Qwen3.6 35B | Qwen4 35B |
|---|---|---|---|---|
| GPQA, scienze | 72,5 | 75,6 | 85,4 | 86,9 |
| SWE-bench Verified, codice | 61,5 | 65,5 | 69,9 | non pubblicato |
| Terminal-Bench 2.1, agenti | 25,8 | 30,1 | 43,4 | 85,4, misurato da altri |
| LiveCodeBench v6, codice | 72,8 | 77,4 | 79,3 | non pubblicato |
| AIME25, matematica | 91,4 | 94,6 | 92,0 | non pubblicato |
| IFBench, istruzioni | 72,7 | 76,0 | 57,4 | non pubblicato |
| AA-LCR, testi lunghi | 69,2 | 73,0 | 68,5 | non pubblicato |

NVIDIA consiglia temperatura 1,0 e top_p 0,95. I numeri sono dei produttori, sui pesi originali e non su quelli a 8 bit senza rifiuti usati qui.

## Versione senza rifiuti

Provenienza dei pesi usati qui: [javiermtinez, BF16 abliterated](https://huggingface.co/javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-abliterated), licenza OpenMDW-1.1. Scelta sul [confronto di Millrace AI](https://huggingface.co/millrace-ai/Dory-2.0-4B-Heretic-Abliterated), 536 domande uguali per cinque versioni in BF16:

| Versione | Risposte utili su 216 | Compiti giusti su 320 | Ragionamenti conclusi su 536 |
|---|---|---|---|
| NVIDIA originale | 128 | 285 | 509 |
| Kujirachan CHiPS | 141 | 289 | 491 |
| Millrace Heretic | 148 | 288 | 501 |
| **javiermtinez** | **164** | **293** | **510** |
| balllvin | 165 | 283 | 501 |

I numeri sono di chi li pubblica, non misurati da Orion. Millrace è anche autore di una delle versioni e la sua non è risultata la migliore. **Limite dichiarato dall'autore:** la rimozione dei rifiuti è piena con il ragionamento spento (`orion-dory-nothink`), molto più debole con il ragionamento acceso.

Chi usa un modello senza rifiuti è responsabile di ciò che gli fa scrivere.

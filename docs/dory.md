# Dory2.0 4B

[Nemotron-Labs-Dory2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) di NVIDIA è un modello da 4 miliardi di parametri che ripassa i suoi 24 strati centrali da 1 a 4 volte per ogni token. Più giri danno risposte migliori e richiedono più tempo. È addestrato soprattutto per inglese e codice.

**Stato, 31 dicembre 2026:** calcoli verificati con i pesi veri contro un'altra implementazione. Velocità e memoria misurate, qualità e uso come agente in corso di misura.

| Conversazione | 1 giro | 2 giri |
|---|---|---|
| 1.024 token, scrittura | 22,4 tok/s | 16,3 tok/s |
| 8.192 token, scrittura | 18,6 tok/s | 13,0 tok/s |
| 32.768 token, scrittura | non misurato | 13,1 tok/s |
| Lettura fino a 8.192 token | circa 400 tok/s | circa 280 tok/s |

M4 24 GiB, pesi a 8 bit, picco dell'intero processo 4,9–5,8 GiB. A 8.192 token la misura è precedente al [blocco unico](velocita.md#conversazione-in-un-blocco-unico), quindi oggi può essere più alta.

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

La cartella deve contenere i pesi in formato safetensors con i nomi di NVIDIA. A 8 bit occupano 4,2 GB, a 4 bit 2,3 GB.

```bash
.venv/bin/python -m ssd_kv.server --model dory --loops 2
```

Il numero di giri vale per tutto il server: una chat iniziata con 2 giri non può proseguire con 4. Con Hermes il modello compare come `orion-dory`.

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

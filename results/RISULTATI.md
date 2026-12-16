# Misure su Apple M4

Mediane tra esecuzioni per velocità, TTFT e letture del sistema. Per i picchi e l’errore si riporta il massimo. Il minimo accordo greedy confronta cinque posizioni dello stesso prompt per contesto.

| Token | File | Modo | Prove | TTFT ms | Token/s | KV allocata MiB¹ | Picco MLX MiB | RSS campionato MiB | Δ max logits | Accordo |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | — | fp16 | 5 | 75.1 | 177.69 | 16.88 | 350.97 | 428.8 | 0.0000 | 100% |
| 512 | — | q8 | 5 | 83.2 | 138.29 | 8.96 | 323.66 | 428.8 | 0.2969 | 100% |
| 512 | — | q4 | 5 | 84.4 | 141.23 | 4.75 | 320.45 | 428.8 | 7.7549 | 80% |
| 512 | F_NOCACHE | exact | 5 | 279.4 | 9.02 | 3.20 | 262.75 | 428.8 | 0.0781 | 100% |
| 512 | cache OS | exact | 5 | 267.5 | 8.12 | 3.20 | 262.75 | 419.5 | 0.0781 | 100% |
| 2048 | — | fp16 | 5 | 273.1 | 148.69 | 50.62 | 390.77 | 417.2 | 0.0000 | 100% |
| 2048 | — | q8 | 5 | 334.9 | 129.38 | 26.89 | 382.54 | 417.3 | 0.3281 | 100% |
| 2048 | — | q4 | 5 | 335.5 | 131.21 | 14.24 | 371.05 | 417.2 | 3.0781 | 80% |
| 2048 | F_NOCACHE | exact | 5 | 3291.5 | 3.77 | 3.20 | 263.55 | 417.1 | 0.0625 | 100% |
| 8187 | — | fp16 | 1 | 1923.3 | 106.55 | 180.00 | 598.94 | 414.2 | 0.0000 | 100% |
| 8187 | — | q8 | 1 | 2941.7 | 116.60 | 95.62 | 608.31 | 416.4 | 0.6113 | 100% |
| 8187 | — | q4 | 1 | 2887.5 | 119.08 | 50.62 | 566.80 | 386.3 | 3.4297 | 60% |
| 8187 | F_NOCACHE | exact | 1 | 33268.9 | 1.68 | 3.20 | 263.85 | 415.3 | 0.0669 | 100% |

¹ Capacità allocata da MLX-LM incluse le pagine di crescita, oppure pool NumPy più riserva per il trasferimento in modalità exact. I picchi MLX includono il modello e non includono il pool NumPy. Le metriche si sovrappongono e non vanno sommate. Per la ripetizione con cache OS sono mostrate solo le misure exact.

## Traffico della modalità exact

| Token | Politica | Letture prompt MB | Letture MB/passo | Scritture totali MB | Letture sistema MB | Massima variazione assoluta swap MB |
|---:|---|---:|---:|---:|---:|---:|
| 512 | F_NOCACHE | 9.22 | 11.52 | 12.29 | 39.44 | 0.00 |
| 512 | cache OS | 9.22 | 11.52 | 12.29 | 0.20 | 0.00 |
| 2048 | F_NOCACHE | 322.56 | 48.38 | 49.15 | 505.85 | 0.00 |
| 8187 | F_NOCACHE | 5999.62 | 193.54 | 193.54 | 7417.50 | 0.00 |

Le prime tre colonne di traffico misurano byte richiesti dall’applicazione. I contatori di sistema coprono l’intero Mac per tutta la prova, incluse altre applicazioni.

## Letture posizionali su file da 64 MiB

Mediane di cinque prove, in MB/s. F_NOCACHE richiesto. I thread sono worker software. Queste prove brevi non stimano la banda sostenuta del dispositivo.

| Blocco KiB | Sequenziale 1 thread | Sequenziale 4 | Casuale 1 | Casuale 4 |
|---:|---:|---:|---:|---:|
| 64 | 517 | 1623 | 513 | 1631 |
| 512 | 1348 | 3356 | 1364 | 3274 |
| 1024 | 1782 | 3411 | 1763 | 3385 |

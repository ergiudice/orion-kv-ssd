# Qwen4 35B: Orion e Unsloth sullo stesso Mac

Prove del 22 dicembre 2026, Mac M4 con 24 GiB, app abituali aperte. La domanda: il lavoro su Orion serve davvero, rispetto a uno strumento pronto?

- **Orion**, GGUF Q4_K_M da 37,4 GB, obiettivo 12 GiB.
- **Unsloth Studio**, il suo `llama-server` (build 13171), avviato con le impostazioni lette nei registri dell'app: `-fit on`, margine 2.452 MiB, attenzione flash, proposte `ngram-mod` e MTP a due token. Provati Q4_K_M e IQ2_XXS (22,4 GB). Il proiettore visivo, che l'app carica, qui è escluso: un piccolo vantaggio per Unsloth.
- Stessi token in ingresso, temperatura 0. Fra i due file cambia soprattutto la precisione degli esperti: 19,5 GB in Q4, 8,4 GB in IQ2.

## Velocità e memoria

| 8.028 token di prompt, poi un racconto | Orion Q4 | Unsloth Q4 | Unsloth IQ2 |
|---|---:|---:|---:|
| Prima parola | **33,3 s** | 288,9 s | 27,4 s |
| Lettura | **241 tok/s** | 27,8 tok/s | 293 tok/s |
| Generazione | **10,3 tok/s** | 4,1 tok/s | 20,5 tok/s su soli 20 token |
| RAM disponibile, minimo | **5,9 GiB** | 0,8 GiB | 1,1 GiB |

Le 430 richieste Qwen4 già presenti nei registri di Unsloth danno valori coerenti. Fra 20.000 e 60.000 token, Q4 legge a 19 tok/s e genera a 2,4. IQ2 legge a 239–243 e genera a 28–30. La lettura Q4 più lunga è di 30.777 token in 1.582 s. Orion a 32.834 token impiega 132 s e genera a 5,8 tok/s ([misure](qwen4-contesto.md)).

## Contesto

La KV di Qwen4 occupa circa 2 KB per token in Unsloth, quindi **la RAM non è il limite principale del contesto**. Lo è il tempo di lettura.

| 131.138 token | Orion Q4 | Unsloth IQ2 | Unsloth Q4 |
|---|---:|---:|---:|
| Prima parola | 614 s, 507 s dal 25 dicembre | 637 s | quasi 2 ore, stima a 19 tok/s |
| Generazione | 2,0 tok/s, 2,9 con `--packed-reuse`, circa 3,7 dal 25 dicembre | 22–23 tok/s | non provata |

Orion rende praticabili con Q4 contesti che Unsloth accetta ma legge troppo lentamente. Provato fino a 256K con un solo dato da ritrovare. Con IQ2 Unsloth arriva a 128K negli stessi tempi e genera molto più in fretta.

## Qualità

| | Orion Q4 | Unsloth Q4 | Unsloth IQ2 |
|---|---:|---:|---:|
| 12 funzioni Python, senza ragionamento | 11 | 11 | 9 |
| 12 quesiti brevi, senza ragionamento | 9 | 10 | 5 |
| 12 funzioni Python, con ragionamento | 11 in 1.931 s | — | 11 in 187 s |
| 12 quesiti brevi, con ragionamento | 12 in 892 s | — | 12 in 40 s |
| Dati ritrovati a 32K | 6/7 | — | 4/7 |
| Dati ritrovati a 128K | 6/7 | — | 6/7 |
| Compito da agente, tre passaggi, controlli nascosti | 3 riusciti su 3, 1125–1440 s | — | 1 riuscito su 3, 235–307 s |

- A parità di file i due motori hanno punteggi simili: la differenza senza ragionamento viene dalla compressione.
- Sui quesiti brevi il ragionamento annulla lo svantaggio di IQ2.
- Nel compito da agente IQ2 ha scritto due volte `sotto_sorta` al posto di `sotto_scorta`. I suoi test usavano lo stesso nome sbagliato e passavano. Un errore così arriva all'utente senza avviso.

## Quando usare cosa

- **Codice, agenti, nomi e codici da riportare con esattezza:** Orion con Q4.
- **Domande e chat, con ragionamento attivo:** Unsloth con IQ2, molto più rapido.
- **Unsloth con Q4:** sconsigliato su questo Mac.

## Limiti

Pochi esercizi, una prova per caso salvo il compito da agente. Le differenze di uno o due punti non sono significative. La correzione è automatica e severa sul formato. Gli errori di IQ2 sui nomi sono stati osservati in un solo compito. Script in `results/qwen4-unsloth-22dec/` e `results/agente-22dec/`, non versionati.

## Dopo il confronto

Le tabelle qui sopra precedono due aggiunte del 23 dicembre: la [verifica di più token](qwen4.md#verifica-di-più-token) e il [modello ausiliario DFlash-2](qwen4.md#modello-ausiliario-dflash-2). Misurato rispetto a Orion stesso: 1,64× su testi nuovi, 1,93× su un documento di 14.000 token, +25% con richieste reali di un agente, sempre con gli stessi token. Il confronto con Unsloth non è stato ripetuto.

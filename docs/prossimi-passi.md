# Quanto margine resta, e dove (26 dicembre 2026)

Studio di Stu chiesto dall'utente: cercare un salto grande, non altri ritocchi. Nessun peso scaricato, nessuna modifica al motore. Script in `results/margine-26dec/`. Le stime usano tracce vere di Qwen4 e i tempi misurati, ma restano stime.

## Con Qwen4-35B la velocità di scrittura è vicina al limite

| Idea | Risultato | Esito |
|---|---|---|
| Comprimere i pesi senza perdite | al massimo circa il 6% ([misura del 24 dicembre](qwen4.md#token-calcolati-insieme-e-il-limite-che-resta)) | scartata |
| Cache degli esperti perfetta | meno di 1,5 volte, e servirebbe conoscere il futuro | scartata |
| Più risposte che avanzano insieme, per dividere le letture | letture per token in aumento: 119 MiB da sola, 130 e 141 con 2 e 4 sullo stesso argomento, 150–198 con 2–5 diverse. Una risposta riusa già bene i propri esperti. Resterebbe il risparmio di GPU, non misurato | scartata per la velocità |
| Bozza che impara dalle risposte di Qwen4 | con il 20–30% di errori in meno +4–6%. Con una bozza **perfetta**, sempre 7 proposte al massimo, +28% | scartata |

Il principio della bozza che si adatta è pubblicato: [Test-Time Speculation](https://arxiv.org/html/2605.09329), [EDA](https://arxiv.org/html/2603.09527v1), [OnlineSpec](https://arxiv.org/html/2603.12617v1). Da noi rende poco perché la prima proposta è già giusta nel 77% dei casi e ogni token in più costa comunque GPU e disco.

## Un modello più grande nella stessa memoria

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) usa la stessa architettura `qwen4exp` che Orion già esegue, con altre dimensioni:

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---:|---:|
| Parametri, attivi per token | 35B, 3B | 125B, 6B |
| Strati, esperti per strato, scelti | 40, 256, 8 | 48, 512, 10 |
| Dimensione interna | 2.048 | 2.560 |
| Esperti a circa 4 bit | 18,2 GiB | 71,7 GiB (UD-Q4_K_XL, 104 GiB in tutto) |
| Pesi sempre in RAM | 2,2 GiB | circa 4,5 GiB |

**Velocità, stima:** con 12 GiB resterebbero 6–7 GiB per gli esperti, circa il 9%. Mancherebbe circa metà degli esperti richiesti, 0,5 GiB di letture per token. Attesi 2–4 tok/s contro 9. Ipotesi principale: esperti riusati come in Qwen4. Lo stesso calcolo per Qwen4 dà 115 MiB per token contro circa 130 misurati.

**Qualità: non è un miglioramento netto.** Nella [tabella ufficiale di Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) (dodici prove, letta il 26 dicembre) ognuno vince sei volte:

| Meglio Flash-Next | Meglio Qwen4-35B |
|---|---|
| FrontierCode-AA 27,1 contro 16,1 | DeepSWE 61,8 contro 58,7 |
| Terminal Bench 24,2 contro 21,2 | NL2Repo 51,7 contro 48,1 |
| GPQA 91,7 contro 86,9 | AutomationBench 57,9 contro 55,9 |
| AA-Briefcase 1567 contro 1486 | HealthBench Professional 47,4 contro 34,8 |
| APEX Agents 61,0 contro 59,0 | Chartography 27,8 contro 24,6 |
| Work360 43,7 contro 42,9 | VideoIndex 52,9 contro 51,4 |

I punteggi valgono per i pesi originali, non per le versioni a 4 bit.

**Lavoro necessario:** dimensioni lette dal file invece che scritte nel codice (nel motore sono fisse in molti punti), GGUF in più parti, matrici separate che nel nostro file sono unite, formati Q5_1, Q5_K, Q8_0 e IQ4_NL. Esiste una bozza [DFlash-2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2). La [licenza](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/LICENSE) permette l'uso interno e chiede un accordo a parte per offrire il modello, o assistenti di lavoro basati su di esso, a terzi.

Altri visti: Kolibri-1 (78B, 3,5B attivi) ha architettura diversa e pochi punteggi confrontabili. Qwen3.5-122B e MiniMax M2.7 attivano 10B per token, quindi sarebbero ancora più lenti.

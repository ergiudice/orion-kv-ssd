# MTP per Qwen4: studiato, non integrato

26 dicembre 2026. Domanda: la bozza MTP già sul Mac può sostituire o affiancare [DFlash-2](qwen4.md#modello-ausiliario-dflash-2)? **Per ora no.** Nessun codice e nessuna prova di velocità: solo intestazione del file, registri già salvati e pubblicazioni.

**Cos'è.** `mtp-Qwen4-35B-A3B-BF16.gguf`, 3,76 GB: uno strato in più del modello (`blk.40`), che propone un token alla volta partendo dallo stato finale di quello principale.

| Parte | Dimensione BF16 | Nota |
|---|---:|---|
| 256 esperti | 1.536 MiB | otto per token |
| Matrice finale ed embedding | 1.940 MiB | stesse forme di quelle del modello principale, forse riusabili (non verificato) |
| Attenzione, mix, router, resto | circa 100 MiB | attenzione con indice, come gli altri strati sparsi |

**Quanto indovina.** Token per passaggio, compreso quello sicuro. Testi e modi diversi, quindi confronto solo indicativo:

| Fonte | MTP | DFlash-2 |
|---|---:|---:|
| Registri di Unsloth sul nostro Mac, Q4_K_M, 24 richieste, due proposte (`results/qwen4-unsloth-22dec/`) | 2,61 | |
| Orion, quattro testi, tutte le 7 proposte (`results/qwen4-dflash2-23dec/accept.log`) | | 3,3–4,6 |
| [DFlash](https://arxiv.org/abs/2602.06036), Qwen3.5-35B-A3B, tre prove | 5,2–7,1 | 5,4–7,9 (DFlash) |
| [DMTP](https://arxiv.org/abs/2611.37561), Qwen3.6-35B-A3B, nove prove | 3,0–4,2 | 2,7–4,5 (DFlash) |

La [scheda di DFlash-2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) non riporta confronti con MTP.

**Perché no, adesso.**

- MTP calcola uno strato e la matrice finale **per ogni** proposta, una dopo l'altra. DFlash-2 passa una volta per tutto il blocco. In Orion la matrice finale costa già più della rete della bozza.
- Aggiunge uno strato MoE ai pesi da tenere in RAM o leggere dall'SSD. A 8 GiB quello spazio lo cede la cache degli esperti.
- Le pubblicazioni non danno un vincitore netto sulla qualità delle proposte: DFlash vince nella prima, MTP in sette prove su nove nella seconda.

**La strada che potrebbe valere** è DMTP: MTP propone il primo token e DFlash gli altri sei, +11–28% di token accettati rispetto a DFlash. Richiede però una bozza addestrata apposta, circa 250.000 sequenze, e per Qwen4 non ne abbiamo trovata una. Da riaprire se viene pubblicata.

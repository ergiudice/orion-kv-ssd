# Muse-Glimmer 1.5 con DFlash

Orion esegue il GGUF Muse-Glimmer 1.5 30B (AtomicChat Uncensored, Q4_K_M, circa 17 GB) su un Mac da 24 GiB, leggendo dall'SSD i pesi che non entrano in RAM. Le bozze DFlash-2 vengono verificate in modo esatto. **Il testo resta identico, token per token, al decode greedy un token alla volta.**

```sh
PYTHONPATH=. .venv/bin/python -m ssd_kv.dflash <glimmer-Q4_K_M.gguf> <dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf> "Quanto fa 17 per 3?" --tokens 512
```

Il tokenizzatore è in `.models/glimmer-tokenizer/` (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` di `meta-models/Muse-Glimmer-1.5-30B`). Gli ID coincidono con `llama-tokenize`. Riferimenti: llama.cpp b1b770d90, `src/models/muse-glimmer.cpp`, `src/models/dflash.cpp`, `common/speculative.cpp`.

## Come funziona

- **Modello principale** (`ssd_kv/glimmer.py`):
  - prefill strato per strato con pesi espansi in FP16;
  - decode sui blocchi Q4_K/Q6_K originali (`qmv`);
  - i pesi residenti sono distribuiti in modo uniforme fra gli strati e il resto si legge dall'SSD;
  - un thread legge gli strati non residenti in ordine, ciclicamente, fino a due strati avanti, quindi l'SSD lavora anche fra un passaggio e l'altro;
  - sotto allerta di memoria del kernel restituisce metà degli strati residenti, sotto pressione critica tre quarti.
- **Verifica** (`Glimmer.verify` / `commit`): fino a 16 token in una sola lettura dei pesi.
  - `qmm` moltiplica fino a 16 vettori per una matrice compressa. La riga n è identica bit a bit a `qmv(x[n])`: stesse operazioni, stesso accumulo per lane, stessa `simd_sum`.
  - L'attenzione di ogni riga usa le stesse chiavi, la stessa forma e la stessa maschera di un passo di decode. Lo stesso vale per la RoPE, applicata una posizione alla volta.
  - Le righe possono formare un albero: ogni riga vede i propri antenati.
- **Bozza DFlash-2** (`ssd_kv/dflash.py`, 2,8B, 5 strati non causali, Q4_0 convertito in formato MLX a 4 bit, circa 1,8 GB in RAM, sottratti al budget dei pesi residenti):
  - per ogni posizione accettata entrano nella cache scorrevole (2.048 posizioni) i K/V di `fc([h_2, h_14, h_26, h_38, h_50])`, cioè gli ingressi di cinque strati del modello;
  - un solo passaggio sul blocco `[ultimo token, MASK × 15]`, con una convoluzione dinamica a gruppi (kernel 2) intorno ad attenzione e FFN;
  - il selettore assegna i punteggi a 16 candidati per posizione, in coppia con i candidati della posizione precedente;
  - si percorre il reticolo con il cammino migliore e si aggiungono due rami con il secondo candidato: alla prima posizione (3 token) e alla seconda (2 token).

## Misure (M4, 24 GiB, `results/dflash-22dec/`)

| Prova | Token | Normale | DFlash | Token per lettura dei pesi |
|---|---:|---:|---:|---:|
| 16 righe, verifica contro decode sequenziale | 16 | 56–59 s | 3,4–4,1 s | — (logits identici bit a bit) |
| Chat "Quanto fa 17 per 3?" (reasoning low) | 54 | 195,9 s | 63,0 s senza rami, 37,6–51,6 s con i rami | 13 → 11 letture (4,1 → 4,8 token) |
| Funzione palindroma con due test | 200 | circa 700 s (3,5 s per token, stima) | 256,3 s senza rami, 257,4 s un ramo, 259,3 s due rami | 68 → 66 → 64 letture (2,9 → 3,1 token) |

- I token di tutte le prove DFlash coincidono con il decode normale (`chat-plain.log` contro `chat-spec*.log`, `code-*.log`).
- La quantità di GGUF trattenuta da macOS nella cache dei file varia da una prova all'altra e sposta molto i tempi. Per confrontare le varianti fa fede il numero di letture dei pesi.
- Il limite è l'SSD: circa 3,4 GB/s con qualunque numero di thread e con o senza `F_NOCACHE` (`readbench.py`). Con circa 4–6 GB di pesi residenti un passaggio legge circa 11–13 GB.
- RoPE della bozza: il layout NeoX accetta più token dell'interleaved (3,9 contro 3,1 token per lettura). Ingressi degli strati indicati: 3,9 contro 3,1 con le uscite.
- Con il solo argmax della bozza si accettano gli stessi token che con il selettore (40 su 195 nella chat). Nei rifiuti il token scelto dal modello è il secondo candidato del selettore 6 volte su 12. Da qui vengono i rami. Riducono le letture del 3–15% con tempi entro il rumore: ogni passaggio resta limitato dall'SSD (circa 3,5 s), e la verifica di 16 righe costa quanto un passo di decode.

## Limiti

- Solo greedy, una conversazione alla volta, KV del modello in RAM: circa 13 KB per token nei 13 strati globali. Non c'è ancora il collegamento al server OpenAI né il formato a destinatari (`to=self`, `commentary`, `user`).
- Il prefill rilegge ed espande tutti i pesi, circa 8–10 s anche per un prompt breve.
- L'identità vale rispetto al decode di Orion. Rispetto a llama.cpp coincidono 16 token greedy su 16 nella prova di riferimento (`results/glimmer-21dec/`).

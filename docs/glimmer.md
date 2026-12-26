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
  - i pesi residenti sono distribuiti in modo uniforme fra gli strati e il resto si legge dall'SSD, in parte passando dalla [cache dei file](#la-ram-usata-tutta);
  - un thread legge gli strati non residenti in ordine, ciclicamente, fino a due strati avanti, quindi l'SSD lavora anche fra un passaggio e l'altro;
  - sotto allerta di memoria del kernel restituisce un quarto degli strati residenti, sotto pressione critica tre quarti. Passata l'allerta li riprende pochi alla volta, restando sotto il punto in cui era arrivata.
- **Verifica** (`Glimmer.verify` / `commit`): fino a 128 token in una sola lettura dei pesi.
  - `qmm` moltiplica fino a 16 vettori alla volta per una matrice compressa: oltre, la GPU esaurisce i registri e 32 insieme costano una volta e mezza due gruppi da 16. La riga n è identica bit a bit a `qmv(x[n])`: stesse operazioni, stesso accumulo per lane, stessa `simd_sum`.
  - L'attenzione di ogni riga usa le stesse chiavi, la stessa forma e la stessa maschera di un passo di decode. Lo stesso vale per la RoPE, applicata una posizione alla volta.
  - Le righe possono formare un albero: ogni riga vede i propri antenati.
- **Bozza DFlash-2** (`ssd_kv/dflash.py`, 2,8B, 5 strati non causali, Q4_0 convertito in formato MLX a 4 bit, circa 1,8 GB in RAM, sottratti al budget dei pesi residenti):
  - per ogni posizione accettata entrano nella cache scorrevole (2.048 posizioni) i K/V di `fc([h_2, h_14, h_26, h_38, h_50])`, cioè gli ingressi di cinque strati del modello;
  - un solo passaggio sul blocco `[ultimo token, MASK × 15]`, con una convoluzione dinamica a gruppi (kernel 2) intorno ad attenzione e FFN;
  - il selettore assegna i punteggi a 16 candidati per posizione, in coppia con i candidati della posizione precedente;
  - l'albero cresce sempre dalla continuazione più probabile (`grow`), da 8 righe con tutto in RAM a 48 quando un giro di letture dall'SSD supera 2,2 s (`Glimmer.rows`). Le probabilità del selettore sono troppo sicure: si dividono i punteggi per 1,5.

## La RAM usata tutta

Dal 24 dicembre una risposta richiede circa metà del tempo. Le risposte sono le stesse, token per token.

- **Pesi residenti bloccati** (`_wire`). Tra un passaggio e l'altro macOS li credeva inutilizzati e provava a comprimerli: tempo perso, perché non si comprimono. Da fermo il blocco si scioglie da solo in pochi secondi (da 13,8 a 2,7 GiB) e le altre app hanno la memoria.
- **Cache dei file solo per gli strati che ci stanno** (`_keep`). Gli strati si rileggono in cerchio: una cache che tiene gli ultimi li perde sempre poco prima che servano. Ora le letture la evitano, tranne quelle di alcuni strati, scelti a ogni passaggio fra quelli che macOS trattiene davvero (`mincore`, 4 ms).
- **Pagine del modello rimaste da un avvio precedente:** contavano come memoria occupata e lasciavano 8 strati residenti invece di 23. All'avvio si tolgono.
- **Memoria riutilizzata** per gli strati letti, invece di nuove copie.
- **Avvio:** l'intestazione dei GGUF si legge in 0,04 s invece di 5 (`read_header`, confrontato con il lettore ufficiale su tre file) e la bozza si converte dentro MLX. Prima ne restava una copia inutile da circa 1,5 GiB.

| Prova alla pari, cache dei file svuotata, 36 token | Prima | Ora |
|---|---:|---:|
| Funzione Python con spiegazione | 0,74 tok/s | 1,25–1,43 tok/s |
| Testo per un cliente | 0,97 tok/s | 2,36–2,61 tok/s |
| Racconto in inglese | 0,99 tok/s | 1,77–1,88 tok/s |
| Spiegazione lunga, 300 token | 0,64 tok/s | 1,62 tok/s |
| Caricamento | 26 s | 1,4 s |
| Chat con due domande, tutto compreso | 190 s | 82 s |

I token delle quattro domande coincidono con quelli del motore di prima, come i 110 della funzione palindroma (1,80 tok/s). Le righe di un albero restano bit identiche ai passi singoli. Script in `results/glimmer-24dec/` (`pari.py`, `chat.py`, `righe.py`, `profilo.py`).

### La prima lettura

Prima il disco e la GPU lavoravano a turno, e gli strati da tenere in RAM si rileggevano al secondo token. Ora un thread legge in anticipo mentre la GPU espande e calcola, e quegli strati restano subito. Dal caricamento in poi, mentre l'utente scrive, si leggono già in sottofondo (`preload`): se la domanda arriva prima, il passaggio riprende da dove erano arrivati.

| Prompt | Prima | Ora | Ora, 5 s dopo l'avvio |
|---|---:|---:|---:|
| 60 token, lettura | 8,3–9,3 s | 6,5 s | 3,7 s |
| passo successivo | 5,4–5,8 s | 2,3–2,7 s | 1,0 s |
| 1.500 token, lettura | 29,8 s | 25,8 s | — |
| 4.162 token, lettura | 73,2 s | 68,8 s | — |

Logits e KV hanno gli stessi bit di prima a 60 e 1.500 token. Sui prompt lunghi il limite è la GPU: circa 16 ms per token, già vicino al suo massimo. Con il documento da 4.162 token la risposta passa da 1,07 a 1,91 tok/s, 40 token identici.

**Una lettura sola per domanda.** Chat e server salvano un punto di ripresa poco prima della fine della domanda, e per farlo leggevano due volte tutti i pesi. Ora ogni strato calcola le due parti una dopo l'altra (`forward(tail=)`, `verify_tail`), con gli stessi calcoli: 922 matrici fra logits, KV e punti salvati bit identiche (`unica.py`). Con 168 token la lettura scende da 7,8 a 4,5 s.

Dal server, domanda subito dopo l'avvio e tre risposte da 60 token (`server.py`), testi identici in tutte:

| Dal server | Prima | Ora |
|---|---:|---:|
| Prima parola, domanda da 168 token | 20,3 s | 9,5 s |
| Prima parola, secondo messaggio | 19,7 s | 7,4 s |
| Prima risposta completa | 107,8 s | 66,6 s |
| Seconda risposta completa | 101,5 s | 53,1 s |
| Server pronto | 29 s | 3 s |

La velocità dipende dalla RAM libera: in questa prova c'era posto per 16–19 strati, contro i 23 e più delle misure qui sopra.

**Con un'altra app che prende 4 GiB durante la risposta** (`affollato.py`): Orion scende da 28 a 8 strati in RAM, i passaggi arrivano a 5,5 s, poi risale in circa 25 s. Token identici, 0,03 GiB in swap. L'altra app può avere rallentamenti di un paio di secondi.

**Scartati con misure:** alberi da 32–128 righe (scartati il 24 dicembre, ripresi fino a 48 il 26 con i [gruppi da 8](#uno-strato-una-lettura-26-dicembre-2026); più token per passaggio, 4,7 contro 3,6, ma passaggi più lunghi: meno token al secondo), numero di righe regolato sull'attesa dell'SSD, nessuna cache dei file, cache per più strati di quanti ne entrano (si scacciano a vicenda).

**Sessioni lunghe**, 25 dicembre 2026, una prova per riga:

| Prompt | Prima parola | Risposta | Velocità | Picco MLX |
|---|---:|---:|---:|---:|
| 4.186 token | 72,7 s | 2.000 token | 1,24 tok/s, 3,57 per lettura dei pesi | 11,7 GiB |
| 12.162 token | 208 s | 415 token | 0,80 tok/s, 2,67 per lettura dei pesi | 10,3 GiB |

I primi 1.703 token della risposta lunga coincidono con il decode senza bozza (`passi.py`). Per rileggere una risposta non basta un prefill: nei quasi pareggi arrotonda in modo diverso e ha segnalato 3 token su 2.416, tutti con un distacco sotto 0,01. I due della risposta lunga sono giusti, quello della seconda non è stato ricontrollato.

**Non provati:** contesti oltre 12.200 token.

## Uno strato, una lettura (26 dicembre 2026)

Un passaggio durava circa 4,4 s, il doppio della stima. Il lettore leggeva ogni strato in otto matrici separate, ognuna nella sua memoria, e dava 2,3 GiB/s su un SSD che ne regge 3,1. Gli array nati da NumPy tenevano inoltre una seconda copia in memoria.

- **Un blocco per strato** (`_entries`, `_span`): le matrici di uno strato sono contigue nel file. Si leggono pagine intere in un blocco già usato, le matrici ne sono viste.
- **Nessuna doppia copia** (`_memory`): la memoria nasce in MLX. A parità di strati residenti il processo passa da 8,5 a 7,2 GiB. Anche le tabelle della bozza si espandono in MLX, stessi bit, 0,4 GiB in meno.
- **Più righe per passaggio** (`rows`): da 8 a 48 secondo quanto dura la lettura misurata di un giro. Oltre 16 righe `qmm` lavora a gruppi di 8, bit uguali: 32 righe costano 1,50 s invece di 2,29.

| Confronto alternato, cache dei file svuotata, 15 GiB liberi | Prima | Ora |
|---|---:|---:|
| Funzione Python, 36 token | 0,93–0,94 tok/s | 1,16–1,23 tok/s |
| Racconto in inglese, 36 token | 1,30–1,32 tok/s | 1,52–1,57 tok/s |
| Spiegazione lunga, 60 token | 1,54–1,55 tok/s | 1,61–1,79 tok/s |
| Prima parola | 6,6–6,9 s | 5,7–5,8 s |

Due prove per versione e domanda, token identici ai riferimenti in tutte. "Prima" è `6dc8116`.

**Con un'altra app che prende 4 GiB** per 25 secondi: gli strati residenti scendono da 14 a 10, l'allerta dura un solo passaggio, 0,01 GiB scritti in swap, token identici.

**Dal server**, 40 token a richiesta, una sola prova per versione (prima, poi ora): due turni della stessa chat 48,9 → 36,2 s e 36,8 → 26,9 s, domanda nuova 38,6 → 34,7 s, risposte identiche. Suite completa con le modifiche aperte di Cod: 405 superati, 2 saltati.

**Scartati, non rifarli senza motivi nuovi:**

| Prova | Esito |
|---|---|
| Lasciare 3,5 GiB alle altre app invece di 8 | 1,28 → 1,43 tok/s, ma allerta di memoria e 0,44 GiB di swap |
| Margine di 7 GiB, con la lettura nuova | 1,88 contro 1,90 tok/s |
| Niente cache dei file | 1,28 → 1,08 tok/s |
| Un blocco di riserva invece di due | 1,86 contro 1,90 tok/s |
| Solo più lettori, senza blocco unico | 3,02 → 3,13 GiB/s a GPU ferma |
| Attenzione su più righe insieme | non scritta: attenzione e resto valgono al massimo 0,2 s con 32 righe e 2.000 token di storia |
| Matrice finale a gruppi di 8 | 0,111 contro 0,099 s |
| Temperatura dell'albero da 1 a 2,5, anche variabile con la profondità | al massimo +1% di token per passaggio, su un solo testo |
| Copia ridotta in RAM (3 o 2 bit) e bit mancanti dall'SSD | a 3 bit accordo 89–90% ma 10,3–10,7 GiB, a 2 bit 61–68% |

Script in `results/glimmer-26dec/`.

## Misure precedenti (M4, 24 GiB, `results/dflash-22dec/`)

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

## Chat e server

```sh
.venv/bin/python -m ssd_kv.glimmer_chat
.venv/bin/python -m ssd_kv.server --model glimmer
```

`GlimmerConversation` riprende dal punto già letto e legge solo i messaggi nuovi. Fino a 64 token usa la verifica, in una sola lettura dei pesi, invece del prefill. Due conversazioni possono alternarsi sugli stessi pesi. `GlimmerStream` separa i messaggi per destinatario: `self` è ragionamento, `user` e `commentary` risposta, gli altri nomi chiamate di strumenti.

| Prova del 22 dicembre (`results/glimmer-chat-22dec/`) | Esito |
|---|---|
| Seconda domanda di una chat | 175 token riusati su 200, dati ricordati |
| Conversazioni alternate e chiamata di uno strumento | corrette |
| Messaggio breve in una chat aperta | prima parola da 12–13 s a 4,3 s con una sola lettura dei pesi |
| Copiare un testo già presente | **0,26 s per token** contro 4,26, 48 token in 3 letture, 24 token confrontati identici |

L'ultimo caso è favorevole per costruzione. Sulle risposte nuove servono circa 0,4–0,8 s per token. Il ragionamento predefinito è `low`: quello del modello, `xhigh`, richiederebbe decine di minuti.

**Dopo un riavvio** il server riprende la chat dal disco (`ssd_kv/glimmer_archive.py`), come con [Qwen4 e Defiant](memoria.md). Con 1.371 token di conversazione la prima parola arriva in 9,9 s invece di 28,2, con 2 token da leggere e lo stesso testo di una rilettura completa. La copia occupa 102 MB. Senza riavvio servono 6,5 s. Una prova, 25 dicembre 2026 (`results/lunga-25dec/riavvio.py`). La chat nel Terminale riparte invece da capo.

## Limiti

- KV del modello in RAM: circa 13 KB per token nei 13 strati globali, 0,4 GB a 32.768 token, il limite predefinito. A questa scala spostarla su SSD non conviene.
- Con OpenCode il primo messaggio, circa 9.000 token, richiederebbe minuti: l'avvio non lo propone.
- Il prefill legge ed espande tutti i pesi: 4–7 s anche per un prompt breve.
- L'identità vale rispetto al decode di Orion. Rispetto a llama.cpp coincidono 16 token greedy su 16 nella prova di riferimento (`results/glimmer-21dec/`).

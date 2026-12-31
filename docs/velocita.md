# Inferenza veloce su Apple Silicon

Avvia una sessione dal terminale nella cartella del progetto. Ogni domanda usa una nuova cache KV privata. Il modello si carica una sola volta e rimane in memoria finché scrivi `esci` o chiudi il programma. La modalità interattiva legge una riga per domanda. Per un documento su più righe togli `--interactive` e passa il file su stdin.

```sh
.venv/bin/python -m ssd_kv --model .models/smol --page 128 --ram-mib 4 \
  --workspace-mib 32 --reuse-mib 6 --lookahead --ssd-bits 16 --fraction 1 --stream --interactive --tokens 96
```

Per Llama 8B e Defiant 9B parti da `--page 512` e da `--ram-mib` 96 e 32, con `--workspace-mib auto --disk-mib auto`. `--fraction 1` legge tutte le pagine. Per sperimentare la selezione approssimata usa `--adaptive`.

## Riuso e letture anticipate

Durante la generazione, il motore conserva una copia delle pagine lette più spesso, separata dall’anello delle pagine recenti. I dati rimangono nel file temporaneo. Le copie in memoria contengono i valori FP16 ricostruiti dal record verificato, incluse le approssimazioni a 4 o 8 bit. Quando la precisione è la stessa, la scelta delle pagine e il loro ordine restano invariati.

- `--reuse-mib auto` (predefinito nella CLI e in `ssd_kv.document`) tiene in RAM le pagine lette e ne adatta il numero a ogni passo alla RAM libera, fuori dallo spazio di lavoro. Cresce solo oltre 256 MiB di margine e si riduce quando la RAM libera scende sotto il margine di sistema o quando il kernel di macOS segnala pressione (`kern.memorystatus_vm_pressure_level`: metà delle pagine con un'allerta, tutte con pressione critica), così piccole oscillazioni non causano riletture. Un numero invece riserva fino a metà di `--workspace-mib` durante la generazione. Il limite viene arrotondato per difetto a pagine intere per ogni strato di attenzione completa. Due pagine da 512 token per strato occupano 128 MiB con Llama e 32 MiB con Defiant. Il prefisso iniziale può usare l’intero spazio temporaneo prima che inizi il riuso.
- La prima pagina ha precedenza. Per gli altri posti, ogni strato conta le richieste e dimezza i conteggi ogni otto passi. In caso di parità mantiene le pagine già presenti. L’indice delle frequenze ha dimensione limitata.
- `--lookahead` abilita anche `--prefetch`. Un solo worker prepara una pagina dello strato di attenzione completo successivo durante il calcolo MLX. Se manca la prima pagina, prepara quella. In modalità selettiva usa altrimenti le richieste comuni agli ultimi due passi dello strato. Dopo un errore di previsione sospende le letture speculative di quello strato per quattro passi. In modalità completa può anticipare qualunque pagina mancante.
- Una pagina prevista entra nel calcolo solo dopo la selezione effettiva. Ogni lettura su file verifica intestazione e CRC. Un errore di lettura interrompe la sessione. Le prove con ripristino del prefisso azzerano la cronologia di riuso prima di ogni tentativo.

Il JSON espone `pipeline.requests` per il totale delle richieste di pagine archiviate e `hits` per quelle soddisfatte dalla memoria. `prefetched` conta le letture anticipate, `useful` quelle effettivamente richieste e `ready` quelle utili già pronte al controllo. `wasted_bytes` comprende le letture anticipate non utilizzate. I byte logici riportati includono questo costo. Il contatore delle letture pronte non misura direttamente la durata della sovrapposizione sulla GPU.

Per ripetere una prova senza riuso e previsione, ometti `--reuse-mib` e `--lookahead` e mantieni `--prefetch`. Il percorso di riferimento del comando `ssd_kv.speed` disabilita automaticamente le tre ottimizzazioni. Le misure SmolLM2 nelle sezioni successive precedono questa modifica.

## Confronto con MLX-LM in RAM

Con `--native`, il benchmark aggiunge una prova che usa `model.make_cache()` senza il limite di memoria imposto da Orion. Usa gli stessi pesi, il medesimo input e la stessa scelta greedy. Servono risorse sufficienti per la cache intera. Il profilo `0` è il percorso paginato FP16 del codice corrente. Per il confronto con una revisione storica serve eseguire anche quella revisione.

```sh
.venv/bin/python -m ssd_kv.speed --model .models/llama8 --page 512 \
  --ram-mib 96 --disk-mib 2304 --workspace-mib 256 --reuse-mib 128 --lookahead \
  --context 4352 --repeat 3 --generate 32 --profiles 0 16 8 4 --native

.venv/bin/python -m ssd_kv.speed --model .models/defiant --page 512 \
  --ram-mib 32 --disk-mib 2304 --workspace-mib 256 --reuse-mib 32 --lookahead \
  --context 4352 --repeat 3 --generate 32 --profiles 0 16 8 4 --native
```

Questo comando ripete la stessa domanda sintetica ruotando i profili. `question_steps_s` misura i passi sui token della domanda, `free_steps_s` quelli della risposta dopo il primo token fino al limite richiesto o al fine testo. Se il modello termina subito, il secondo valore è nullo. `generation_reads` riporta i byte logici aggiuntivi letti in questa fase. La cache MLX-LM in RAM ha zero letture del file KV.

## Scelta della precisione

- `--ssd-bits 16` conserva i dati FP16 delle pagine su file. Per consultare ogni pagina usa `--fraction 1` al posto di `--adaptive`. Il percorso MLX fuso può arrotondare diversamente dall’accumulo FP32 per pagine.
- `--ssd-bits 8` quantizza chiavi e valori per token in gruppi di 64 componenti. È la prima opzione da provare se i trasferimenti limitano la velocità.
- `--ssd-bits 4` è sperimentale. Con pagine multiple di 64, le chiavi sono raggruppate su 64 token adiacenti dello stesso canale. Per le altre pagine e per i valori i gruppi sono per token. La continuazione e il momento di arresto possono cambiare.

Entrambi i formati compressi richiedono una dimensione della testa multipla di 64. La quantizzazione affine memorizza anche scale e bias FP16. Ogni record include intestazione, CRC32 e allineamento a 4 KiB. L’indice usa gli estremi delle chiavi prima della compressione. La selezione adattiva resta approssimata anche con pagine FP16.

## Memoria e percorso dei dati

Il budget `--ram-mib` copre le pagine recenti FP16, l’indice e la riserva di trasferimento. Per i formati compressi la riserva comprende due pagine FP16 in più. Il limite `--disk-mib` riguarda il file temporaneo. I pesi del modello sono usati a ogni passo e restano caricati, insieme agli stati ricorrenti di Defiant.

Con `--workspace-mib` positivo o `auto` (predefinito, calcolato dalla RAM libera), il prefisso iniziale passa attraverso uno strato alla volta. Orion conserva le attivazioni del prefisso e la KV di un solo strato, con blocchi di calcolo da 1.024 token. Il costo stimato per token è `2 × hidden_size + 4 × teste_KV × dimensione_testa` byte. Se il prompt supera lo spazio disponibile, Orion elabora così il massimo prefisso allineato alla pagina e continua in modalità paginata. `layer_first_tokens` indica la parte elaborata con questo metodo.

Le pagine del prefisso sono contigue per strato. Durante la generazione il motore raggruppa le letture adiacenti fino a 8 MiB senza includere le pagine saltate. Se tre volte la dimensione FP16 degli input KV selezionati entra nello spazio temporaneo, usa l’attenzione fusa di MLX. Altrimenti accumula una pagina alla volta. Il valore predefinito da terminale, zero, mantiene il percorso paginato.

Lo spazio temporaneo è aggiuntivo rispetto al budget KV. Il limite riguarda i dati trattenuti per il calcolo. Pesi, cache dell’allocatore, oggetti Python e temporanei delle operazioni MLX richiedono altra memoria. Il picco MLX non include la memoria del pool NumPy.

## Confronto riproducibile

```sh
.venv/bin/python -m ssd_kv.speed --context 4160 --repeat 3 --generate 8
```

SmolLM2 135M, Apple M4, una pagina recente da 128 token per strato, budget KV di 4 MiB e selezione adattiva per tutti i profili. Il percorso veloce ha un limite aggiuntivo di 256 MiB e usa lo spazio necessario. Misure mediane di tre ripetizioni con ordine dei profili a rotazione, sullo stesso prefisso sintetico. La domanda di 16 token arriva dopo il prefisso. I byte sono letture logiche del file temporaneo. I tempi escludono il caricamento dei pesi.

| Percorso | Prefill | Letture prefill | Passi/s domanda | MB letti per passo | Picco MLX |
|---|---:|---:|---:|---:|---:|
| Paginato FP16 | 13,855 s | 1.523,7 MB | 4,75 | 26,93 | 264 MiB |
| Veloce FP16 | 1,604 s | 0 MB | 9,00 | 26,93 | 297 MiB |
| Veloce 8 bit | 1,048 s | 0 MB | 10,33 | 14,03 | 290 MiB |
| Veloce 4 bit | 1,145 s | 0 MB | 10,09 | 7,54 | 298 MiB |

I quattro profili hanno risposto “orange” in tutte le ripetizioni dello stesso caso. A 4 bit il modello ha proseguito oltre il punto in cui gli altri profili si sono fermati. Le prove misurano il recupero di un solo fatto, con carico di sistema variabile. Il percorso paginato è quello della stessa versione del codice con spazio aggiuntivo disattivato.

## Generazione libera

Prova separata, una sola esecuzione per profilo. Il prompt narrativo di 1.148 token ha prodotto 65 token. I passi/s coprono i 64 passi dopo il primo token. I profili veloci usavano 32 MiB di spazio aggiuntivo e output progressivo, il riferimento usava output finale. Le sequenze generate possono divergere e quindi comportare diverse scelte di pagine.

| Percorso | Primo token | Passi/s generazione | Letture generazione |
|---|---:|---:|---:|
| Paginato FP16 | 1,179 s | 9,04 | 644,9 MB |
| Veloce FP16 | 0,297 s | 16,99 | 648,8 MB |
| Veloce 8 bit | 0,362 s | 17,20 | 335,4 MB |
| Veloce 4 bit | 0,537 s | 32,34 | 180,7 MB |

Per ripetere il caso a 8 bit usa il comando seguente. Per il riferimento ometti `--stream`, `--workspace-mib` e `--ssd-bits`.

```sh
.venv/bin/python -c 'print("The lighthouse keeper had a brass key and a chart. The morning was cold. The fog hid the ships. "*49+"\nWrite a detailed story of at least 300 words about the lighthouse keeper. Describe the island, the ships, the keeper\x27s daily life and a mysterious letter arriving in the fog.", end="")' \
  | .venv/bin/python -m ssd_kv --adaptive --tokens 65 --prefetch --stream --workspace-mib 32 --ssd-bits 8
```

Il testo a 8 bit coincideva con il riferimento in questa prova. Il percorso veloce FP16 e quello a 4 bit hanno prodotto continuazioni diverse. Per valutare la qualità su un’applicazione reale servono esempi più vari e contesti rappresentativi.

## Conversazione in un blocco unico

Con lettura completa e RAM sufficiente, Orion tiene tutta la conversazione di uno strato in un solo blocco e a ogni token scrive solo le righe nuove. Prima le riuniva ogni volta, quindi copiava l'intera conversazione: 1,2 GB per token con Dory a 32.768 token.

| Dory2.0, 2 giri, 32.768 token, 31 dicembre 2026 | Scrittura | Picco |
|---|---|---|
| Pagine riunite a ogni token | 7,65 tok/s | 5,82 GiB |
| Blocco unico | **13,1 tok/s** | 5,66 GiB |

Stessi valori nella stessa forma, quindi stessi bit. Vale per Dory, Defiant e Llama con `reuse_bytes="auto"`, il predefinito del server. Se la RAM non basta per tutte le pagine, o viene ripresa dal sistema, si torna al metodo precedente. Codice in `DecodePipeline.glued` (`ssd_kv/pipeline.py`).

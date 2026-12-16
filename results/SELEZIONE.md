# Selezione delle pagine su Apple M4

Per ogni modello, cinque prompt sintetici di 1.088 token e 12 passi di decode per prompt. Le pagine contengono 128 token. Il prefill è completo, anche con la selezione attiva. Le velocità sono mediane sui cinque casi, escluso il prefill. L’accordo misura le scelte greedy su un prefisso comune imposto dalla baseline residente, escludendo il primo logit che deriva dal prefill. La divergenza KL media è in nat.

## Llama 3.1 8B Instruct · pesi MLX 4 bit

32 strati paginati su 32. Budget pagine, buffer e indice di 24 MiB.

| Modalità | MB letti per passo | Risparmio decode | Token/s | Scelte uguali a exact | KL rispetto a exact | TTFT s |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 0.00 | — | 21.79 | — | — | 4.78 |
| exact | 135.27 | 0% | 4.35 | 60/60 | 0.00000 | 6.04 |
| sparse-50 | 67.63 | 50% | 5.10 | 60/60 | 0.00239 | 6.22 |
| sparse-25 | 33.82 | 75% | 4.83 | 60/60 | 0.00845 | 6.10 |

Exact coincide con la baseline residente in 60/60 scelte. Per prompt, il prefill richiede 473.43 MB di letture in ogni variante su file. Indice in modalità selettiva di 1.00 MiB. [Dati grezzi](llama8-selection/runs.jsonl) · [Manifest](llama8-selection/manifest.json)

## Defiant Fable 9B · copia MLX 8 bit

8 strati paginati su 32. Budget pagine, buffer e indice di 8 MiB.

| Modalità | MB letti per passo | Risparmio decode | Token/s | Scelte uguali a exact | KL rispetto a exact | TTFT s |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 0.00 | — | 11.24 | — | — | 5.15 |
| exact | 33.82 | 0% | 7.26 | 60/60 | 0.00000 | 5.20 |
| sparse-50 | 16.91 | 50% | 8.43 | 60/60 | 0.00024 | 5.56 |
| sparse-25 | 8.45 | 75% | 9.03 | 58/60 | 0.02949 | 5.42 |

Exact coincide con la baseline residente in 60/60 scelte. Per prompt, il prefill richiede 118.36 MB di letture in ogni variante su file. Indice in modalità selettiva di 0.25 MiB. [Dati grezzi](defiant-selection/runs.jsonl) · [Manifest](defiant-selection/manifest.json)

I byte sono richieste logiche di lettura sul file temporaneo, incluso il padding. F_NOCACHE è attivo. I contatori fisici nel JSONL riguardano il Mac intero. I prompt differiscono per colore da recuperare e posizione. La risposta inizia già nel prefill. L’accordo nei passi successivi non dimostra l’accuratezza del recupero con selezione attiva.

## Recupero con domanda ritardata

Qui anche la domanda viene elaborata un token alla volta dopo il prefill. Il modello genera autonomamente fino a cinque token. Si considera corretta la prima parola se corrisponde al colore richiesto. I tre prefissi da 1.088 token contengono distrattori e il dato utile alle posizioni 430, 72 e 884. Il campione è indicativo e non stima la qualità generale.

| Modello | Lettura | Colori corretti | Risposte complete identiche a exact |
|---|---:|---:|---:|
| [Llama 8B](llama8-selection/recall.jsonl) | 100% | 3/3 | 3/3 |
| [Llama 8B](llama8-selection/recall.jsonl) | 50% | 3/3 | 1/3 |
| [Llama 8B](llama8-selection/recall.jsonl) | 25% | 3/3 | 0/3 |
| [Defiant 9B](defiant-selection/recall.jsonl) | 100% | 3/3 | 3/3 |
| [Defiant 9B](defiant-selection/recall.jsonl) | 50% | 3/3 | 2/3 |
| [Defiant 9B](defiant-selection/recall.jsonl) | 25% | 2/3 | 1/3 |

## Memoria e limiti

I pesi di Defiant sono stati ricodificati da GGUF a MLX 8 bit. I suoi 24 stati ricorrenti rimangono residenti. I limiti di 8 e 24 MiB riguardano il pool KV, i buffer e l’indice. Lo swap globale del Mac era circa 2,7 GiB con Llama caricato, 7,3 GiB con Defiant caricato e 7,0 GiB alla fine della serie Defiant. I contatori sono acquisiti dopo il caricamento dei pesi e includono gli altri processi. Non isolano la causa della variazione. Le prove usano un limite KV imposto. Non dimostrano un superamento della RAM fisica.

## Controllo sul GGUF originale

Il primo prompt è stato inviato anche a Ollama locale in modalità raw con temperatura zero. Token di input 1088, token generati 13. Nel singolo caso provato il testo coincide con il controllo MLX residente. Questa verifica non misura la selezione su Ollama. [Risultato del confronto](defiant-selection/ollama.json)

# Qwen4 a 128K con 8 e 12 GiB, esperti MoE e recupero delle fonti

Studio del 21 dicembre 2026 sul motore del commit `113c2a2`. Le sonde lavorano su dati sintetici. Nessuna modifica alle scelte del modello o ai valori predefiniti.

## Risultati sul Mac

**Qualità.** Tutte le configurazioni danno gli stessi 178 e 166 token, comprese le due terminazioni EOS. Coincidono le impronte SHA-256 dei 344 vettori completi dei logits di risposta e le sequenze di esperti scelti durante le domande e le risposte. Il passaggio di consegne riporta correttamente le dieci voci, incluse vecchia e nuova scadenza TR91. Anche gli otto dati principali della tabella sono corretti. Nel test breve il modello attribuiva Leo al custode. Nella nuova richiesta, che separa i due animali e prescrive «ignoto», Leo è della vicina e il nome del gatto del custode è ignoto. La nuova formulazione impedisce di attribuire il miglioramento alla cache.

| Obiettivo e cache | Primo token A / B | Generazione | Totale A + B | Picco fisico | Letture KV | Letture GGUF |
|---|---:|---:|---:|---:|---:|---:|
| 8 GiB FP16 | 59,76 / 48,44 s | 2,38 tok/s | 252,12 s | 7,67 GiB | 21,94 GiB | 57,26 GiB |
| 8 GiB compressa | 47,89 / 39,17 s | 2,91 tok/s | 204,49 s | 7,72 GiB | 12,80 GiB | 62,48 GiB |
| 12 GiB compressa | 47,13 / 36,22 s | 3,03 tok/s | 196,06 s | 11,72 GiB | 12,80 GiB | 22,27 GiB |
| 12 GiB FP16 | 56,05 / 44,88 s | 2,45 tok/s | 240,40 s | 11,62 GiB | 21,94 GiB | 22,29 GiB |

A 8 GiB il riuso compresso guadagna il 22,6% di velocità in generazione e riduce il tempo totale del 18,9%. A 12 GiB i valori sono +23,7% e −18,4%. Il picco fisico aumenta di circa 48 e 104 MiB rispettivamente. Le letture KV diminuiscono del 41,7% in entrambi i casi. A 8 GiB aumentano però le letture GGUF, quindi il risparmio sui byte complessivi richiesti ai due file si riduce a circa il 5%.

Una sola esecuzione per configurazione, nell'ordine della tabella. Lo swap di sistema è passato da 7,51 a 6,49 GiB durante le prove a 8 GiB e da 6,49 a 8,35 GiB durante quelle a 12 GiB. Sono misure del Mac intero, influenzate anche da altri processi. Non isolano una causa. Con 8 GiB e cache compressa si risparmiano circa 4 GiB di picco rispetto a 12 GiB compressi e si attendono in tutto 8,44 s in più sulle due risposte, con più traffico sui pesi.

## Metodo per le risposte lunghe

Qwen4-35B-A3B Uncensored Q4_K_M di dealignai su Apple M4 con 24 GiB. La stessa storia di 1.198 turni e 131.072 token del [test breve](qwen4-riuso-128k.md) viene recuperata da un'istantanea verificata. Per ogni configurazione un nuovo processo con un file KV privato in modalità `F_NOCACHE`. Il tempo parte dalla domanda, dopo il ripristino. La prova non misura la costruzione del prefisso a 8 GiB. I due budget sono obiettivi del processo, non limiti rigidi né quantità di RAM fisicamente installata.

A parità di budget, 32 MiB sono destinati al riuso delle pagine KV. Il riferimento le tiene in FP16 e l'opzione `--packed-reuse` conserva le pagine miste compresse. Il file è identico. Il confronto include il costo delle impronte dei logits e della registrazione degli otto ID scelti per livello e passo. Per la seconda domanda si torna al prefisso comune. I pesi già caricati possono rimanere in memoria.

Le richieste sono un passaggio di consegne in dieci frasi e una tabella con otto voci. Si verificano le fonti della storia, il rispetto del formato e la gestione delle informazioni assenti. Il numero di token include EOS. La velocità aggregata è il numero di passi successivi al primo token diviso per la somma delle durate di generazione. Le letture sono byte richiesti ai file, non una misura del traffico fisico del controller SSD.

## Come carica gli esperti Orion

In [ExpertCache](../ssd_kv/experts.py) il router richiede 8 esperti su 256 per ciascuno dei 40 livelli. Su questo GGUF un esperto contiene 1.769.472 o 2.039.808 byte. Senza riuso servirebbero 581,25 MiB di pesi degli esperti per passo. Le tre proiezioni gate, up e down sono distanti nel file e vengono richieste con letture posizionali su quattro thread. Il calcolo usa i pesi compressi.

La capacità varia con la memoria disponibile e l'impronta fisica. Il motore divide i byte in parti uguali fra i livelli, dimezza i contatori ogni otto passi e sceglie la vittima meno frequente fra gli otto elementi meno recenti. In parallelo può anticipare fino a tre esperti del livello successivo basandosi su corrispondenze con gli ultimi 1.024 token del prefisso. Il file delle rotte salvato nell'istantanea aiuta questa previsione. I pesi degli esperti vengono caricati dal GGUF.

### Misure degli esperti nella sola generazione

Per ogni configurazione sono 342 passi × 40 livelli × 8 esperti, cioè 109.440 richieste. Questi byte sono già compresi nelle letture GGUF sopra. La colonna dei pesi residenti si riferisce alla fine della seconda risposta.

| Profilo | Richieste servite dalla cache | Pesi residenti | Letture esperti | Anticipi utili / tentati | Letture anticipate inutili |
|---|---:|---:|---:|---:|---:|
| 8 GiB FP16 | 84,70% | 4,02 GiB | 30,50 GiB | 72/401 | 618 MiB |
| 8 GiB compressa | 82,83% | 3,67 GiB | 34,12 GiB | 86/400 | 591 MiB |
| 12 GiB compressa | 96,50% | 8,37 GiB | 7,28 GiB | 11/227 | 408 MiB |
| 12 GiB FP16 | 96,50% | 8,37 GiB | 7,27 GiB | 11/227 | 408 MiB |

Con 8 GiB e riuso compresso la disponibilità media misurata per gli esperti scende da 4,01 a 3,67 GiB. La gestione dinamica può assorbire parte del guadagno della KV. Occorre isolare la causa con misure di memoria temporanea prima di modificare le riserve. A 12 GiB solo il 4,8% degli anticipi è utile. Un anticipo inutile costa anche banda e tempo dei thread. Il solo tasso di successo non dimostra che disattivare la previsione riduca la latenza.

### Riscontri su GitHub e nelle pubblicazioni

| Fonte | Idea da verificare in Orion |
|---|---|
| [Palm-Infra](https://github.com/TencentYoutuResearch/Palm-Infra/blob/main/docs/ssd-offload.md) | Cache condivisa tra livelli e letture anticipate a bassa priorità. Il confronto pubblicato cambia più di una variabile e usa un altro Mac. |
| [Swiftlet](https://github.com/leonickson1/Swiftlet) | Pesi di ciascun esperto contigui per poterli leggere con una sola chiamata. La conversione richiederebbe spazio e tempo. |
| [oMLX](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md) | Letture mirate e caricamento degli esperti mancanti. Mantenere sempre tutti gli esperti scelti dal router e il loro ordine. |
| [MoE-Infinity, articolo](https://arxiv.org/abs/2401.14361) e [implementazione](https://github.com/EfficientMoE/MoE-Infinity) | Usare tracce di attivazione per decidere residenza e anticipo. Le frequenze osservate dipendono dalla richiesta. |
| [FlashMoE](https://arxiv.org/abs/2601.17063) | Bilanciare frequenza e recenza. Prima di addestrare un predittore conviene verificare quanto otteniamo con contatori semplici. |
| [MoE-CORE](https://arxiv.org/abs/2610.01950) | Capacità non uniforme tra livelli. Consideriamo solo il percorso fedele al router. La sostituzione di esperti cambia il calcolo. |
| [ProMoE](https://arxiv.org/abs/2410.22134) | Predire usando stati intermedi. Valutare letture pronte, letture inutili e tempo di attesa separatamente. |
| [Discussione llama.cpp su Qwen4 e Mac M4](https://github.com/ggml-org/llama.cpp/discussions/34818) | Sovrapporre letture e calcolo nel prefill. È una prova dell'autore su prompt da 4K e 16K. Orion già anticipa gli esperti del livello successivo durante il prefill lungo. Il confronto qui parte invece da un prefisso ripristinato. |

## Confronto delle politiche di riuso

[La simulazione](../scripts/qwen_moe_replay.py) legge gli otto ID e le capacità registrate per ogni passo dei 40 livelli. Parte a cache vuota, la popola anche durante le domande, conserva le righe valide fra le due richieste e misura solo la generazione. Usa le dimensioni effettive degli esperti. Tutte le varianti vedono solo le richieste passate e quella corrente. Nessuna può sostituire un esperto o ignorare una mancanza.

Il limite istantaneo di ciascuna traccia è identico fra le politiche. La cache globale può riassegnare spazio inutilizzato fra livelli, quindi l'occupazione effettiva può differire. Il confronto esclude l'anticipo delle letture. Stima i byte necessari agli esperti richiesti, senza prevedere velocità, effetti sulla memoria del processo o cache del filesystem. Le quattro tracce riusano lo stesso testo e costituiscono un solo caso d'uso.

- `orion` riproduce le quote per livello e la scelta della vittima del motore. `lru` conserva semplicemente gli ultimi esperti usati.
- `global_lru` usa una sola coda di esperti indicizzati da livello e ID, facendo spazio in byte. `global8` e `global32` scelgono la vittima meno frequente fra gli otto più vecchi nella coda comune, dimezzando i contatori rispettivamente ogni 8 o 32 passi.
- `age32` allunga il periodo a 32 passi mantenendo le quote originali. `admit8` e `admit32` evitano anche di conservare un esperto appena letto se ha un conteggio inferiore alla vittima. Il suo calcolo avviene comunque.

### GiB di letture stimate degli esperti durante la generazione

| Profilo | Orion | LRU per livello | LRU globale | Globale 8 | Globale 32 | Periodo 32 | Ammissione 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 GiB FP16 | 29,897 | 30,151 | 27,121 | 27,117 | 26,960 | 28,107 | 27,702 |
| 8 GiB compressa | 33,547 | 34,140 | 31,396 | 31,380 | 31,276 | 31,601 | 31,175 |
| 12 GiB compressa | 6,880 | 6,880 | 6,047 | 6,047 | 6,049 | 6,850 | 6,850 |
| 12 GiB FP16 | 6,876 | 6,876 | 6,042 | 6,042 | 6,044 | 6,861 | 6,861 |

La simulazione della politica attuale riproduce i conteggi di hit del motore. Con riuso compresso a 8 GiB i singoli livelli vanno dal 65,7% al 92,9% di hit. La coda LRU globale riduce i byte su richiesta del 6,4% a 8 GiB e del 12,1% a 12 GiB. L'occupazione media stimata passa rispettivamente da 3,671 a 3,670 GiB e da 8,320 a 8,366 GiB. A 8 GiB la variante con ammissione a periodo 32 risparmia il 7,1%, ma quasi nulla a 12 GiB. Preferirei provare prima la coda globale semplice, poi confrontare l'anticipo attuale con l'anticipo disattivato. Tenere invariati gli otto ID, l'ordine e i pesi di ogni esperto. Nessuno di questi risparmi simulati è una misura di accelerazione.

## Quanto costa leggere un esperto

La [prova SSD isolata](../scripts/qwen_expert_io.py) usa due file temporanei sintetici con gli stessi dati Q4_K e con `F_NOCACHE`. Un file dispone le tre matrici in regioni separate, l'altro le raggruppa per esperto. Sono 256 esperti da 1.769.472 byte, letture casuali di 128 esperti distinti per ripetizione, quattro thread, quattro ripetizioni per formato a ordine alternato. I valori sono le mediane delle durate medie per gruppo di richieste. È escluso il calcolo MLX.

| Esperti richiesti insieme | Tre letture per esperto | Una lettura per esperto | Tempo risparmiato |
|---:|---:|---:|---:|
| 1 | 0,838 ms | 0,655 ms | 21,8% |
| 2 | 1,407 ms | 0,937 ms | 33,4% |
| 4 | 2,686 ms | 1,756 ms | 34,6% |

Una lettura contigua per esperto è promettente. Non si può trasferire questo guadagno percentuale ai token/s. I file sono molto più piccoli del modello e il lettore GGUF reale può beneficiare della cache del sistema. Copiare tutti gli esperti una seconda volta costerebbe circa 18,16 GiB su SSD, più metadati. Prima di proporlo come default serve un confronto reale, mantenendo il GGUF originale intatto. Un file opzionale indicizzato per revisione e livello può conservare le tre matrici già quantizzate senza alterarle. Se manca spazio, si continua dal GGUF. Confrontare i byte delle matrici e i logits con il riferimento.

## HeadMem e memoria della conversazione

[HeadMem, sezioni 3 e 4](https://arxiv.org/html/2611.41395v1) identifica le teste dell'attenzione che, leggendo solo la domanda, assegnano massa alle posizioni della risposta. Gli autori usano chiavi e query prima della rotazione posizionale (RoPE), una normalizzazione softmax per testa e token della domanda, e codici compressi per le sole chiavi selezionate. Il modello rilegge i passaggi proposti. Le prove su Llama 3.1 e Qwen2.5 non stabiliscono il risultato per Qwen4.

Questo segnale è diverso sia dal router MoE, che sceglie quali pesi usare, sia dai voti dell'[indice sparso QSA](qwen4-indice.md), che sceglie gruppi di token per l'attenzione. HeadMem può proporre fonti archiviate. Non autorizza a omettere pagine richieste dal modello o esperti scelti dal router.

### Adattamento esplorativo

La [sonda](../scripts/qwen_head_probe.py) usa le 160 teste query dei dieci livelli sparsi. Le query vengono da un messaggio isolato con un solo token iniziale, prima di RoPE. Per evitare un secondo prefill dello storico si recuperano le chiavi dal prefisso a 128K e si applica la rotazione inversa. La quantizzazione K4 delle pagine fredde è già avvenuta e la rotazione inversa non ripristina la precisione perduta. Le chiavi provengono da una storia continua. Il lavoro originale invece indicizza blocchi indipendenti da 4.096 token e usa la quantizzazione di prodotto. Questa prova non replica il metodo completo.

Si scelgono 16 teste sulla massa softmax assegnata agli esatti token delle risposte a quattro domande di calibrazione (OR24, TR19, macchina da cucire, Milano). Sei domande su fatti diversi valutano la posizione della fonte. Altre due sono controlli negativi. Si somma la massa sul solo testo utente del turno, escludendo separatori e risposte «OK». Il confronto usa tutte le teste, le 16 selezionate, la ricerca lessicale di Orion e l'unione dei primi quattro turni lessicali e dei primi quattro delle teste selezionate. La calibrazione e la verifica riguardano la stessa storia sintetica. La sonda misura reperibilità delle fonti, senza generare una risposta dal contesto ridotto.

### Posizione della fonte fra 1.198 turni

| Dato richiesto | Ricerca lessicale | Tutte le 160 teste | 16 teste selezionate |
|---|---:|---:|---:|
| Vettura parcheggiata | assente | 4 | 3 |
| Chiavi del laboratorio | 1 | 5 | 2 |
| Rettifica TR91 | 1 | 3 | 3 |
| Piano del laboratorio | 1 | 4 | 3 |
| Chiave OR42 | 1 | 3 | 1 |
| Torino | 2 | 3 | 1 |
| **Fonti nei primi tre turni** | **5/6** | **3/6** | **6/6** |

Anche l'unione dei due gruppi di quattro candidati contiene 6/6 fonti, con un limite più generoso. Per le sei domande positive, nessuna delle altre cinque fonti corrette compare nei primi tre turni delle 16 teste. La selezione distingue dunque gli argomenti in questo campione. Rimangono problemi importanti.

- La vecchia scadenza TR91 precede la rettifica. Per il gatto del custode compare al secondo posto il turno che parla del gatto della vicina. Per il Wi-Fi, che non è mai stato citato, compare persino il turno della chiave OR42. L'indice trova candidati anche quando non c'è una risposta.
- Quindici delle sedici teste appartengono ai livelli 3, 7 e 11. La sedicesima è nel livello 23. In totale condividono sei teste KV. Un eventuale indice da 32 byte per testa KV e token a 128K occuperebbe 24 MiB più metadati. È un'ipotesi, la precisione di questa compressione su Qwen4 non è stata provata.
- La sonda diagnostica usa tutte le teste per il confronto. Ha letto 669.122.560 byte KV dal file del prefisso una volta per l'intero gruppo. Il passaggio isolato di una domanda attraverso il modello intero ha richiesto in media 2,33 s su dodici domande. Il calcolo dei punteggi per tutte e dodici, incluse lettura e decodifica, ha richiesto altri 5,11 s. Non è il tempo di una ricerca interattiva con un indice già pronto.

**Decisione.** Per una conversazione attiva continuare con il prefisso esatto. Quando occorre interrogare un archivio, sperimentare la cattura delle chiavi prima di RoPE durante il normale prefill. Misurare se fermare il passaggio della domanda al livello 23 è sufficiente. Unire i candidati alle corrispondenze lessicali, proteggere le rettifiche e verificare la titolarità dei fatti. Tenere MiniLM e JevStyle come confronti finché non si misurano risposte finali su nuove conversazioni, anche con distrattori di pari lunghezza e fatti assenti. Nessuna delle prove giustifica lo scarto definitivo delle fonti.

## Riproduzione

Usare una cartella nuova per i risultati. Il primo comando serve solo se manca l'istantanea del test breve. Le prove sul Mac usano la directory locale `results/qwen4-long-21dec/`, esclusa da Git. Nessun peso viene scaricato.

```sh
PYTHONPATH=. .venv/bin/python scripts/qwen_packed_eval.py results/qwen4-packed-21dec --worker prepare
PYTHONPATH=. .venv/bin/python scripts/qwen_long_eval.py results/long --cache results/qwen4-packed-21dec/cache
.venv/bin/python scripts/qwen_moe_replay.py results/long
.venv/bin/python scripts/qwen_expert_io.py
PYTHONPATH=. .venv/bin/python scripts/qwen_head_probe.py results/qwen4-packed-21dec/cache results/long/heads.npz
```

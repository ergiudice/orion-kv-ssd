# Memoria delle conversazioni

Dal 24 dicembre 2026 il server ha due memorie distinte, attive da sole e solo su questo Mac.

## Le chat riprendono da dove erano

Dopo dieci secondi di quiete, quando una chat lascia il posto a un'altra e alla chiusura, Orion salva lo stato interno della conversazione in `~/Library/Caches/Orion/chats`. Alla richiesta successiva, anche dopo un riavvio, riprende dal punto salvato più lungo che coincide. I bit sono gli stessi di un server mai chiuso.

I salvataggi formano un albero (`ssd_kv/archive.py`): ogni turno scrive solo le proprie pagine, e le chat con lo stesso prompt di sistema ne condividono il tronco. Lo stato dei layer ricorrenti non si può tagliare, quindi sta in un file a parte, come in [HiState](https://arxiv.org/abs/2610.41508). Di ogni chat restano gli ultimi due stati. Un file danneggiato viene scartato e la chat riletta. Limite 24 GiB, si eliminano per prime le chat usate meno di recente, e non si salva con meno di 10 GiB liberi.

Mentre leggi una risposta, Orion rilegge il turno appena finito nella forma in cui il client lo rimanderà. Il testo viene tagliato negli stessi punti anche se rispondi subito, quindi il risultato non dipende dall'attesa.

| Prima parola, chat di circa 7.100 token, M4 24 GiB | Qwen4 | Defiant |
|---|---:|---:|
| Prima lettura, o ripresa senza salvataggio | 39,8 s | 32,5–33,6 s |
| Dopo un riavvio | 5,3 s | 1,4–2,6 s |
| Messaggio successivo, dopo aver letto la risposta | 3,1 s | 0,6 s |
| Messaggio successivo, subito | 8,6 s | 0,5 s |

Prima di queste modifiche il messaggio successivo con Qwen4 richiedeva 11,8 s. Testi identici in ogni confronto. Il ripristino in sé dura circa 0,1 s, il resto è il modello che torna in RAM. Spazio per 7.100 token: 113 MB con Qwen4, 288 MB con Defiant. Il file del modello era ancora nella cache di macOS: dopo un riavvio del Mac i tempi saranno più alti, non misurati. Dati in `results/chat-24dec/`.

## Una chat può usare ciò che hai detto in un'altra

Orion conserva domande e risposte finali così come sono, con data e cartella del progetto, in `~/Library/Caches/Orion/memory` (`ssd_kv/memory.py`). A ogni nuova domanda:

1. un indice testuale trova fino a 12 brani di **altre** chat, in pochi millisecondi
2. MiniLM li ordina e JevStyle decide quali servono, in un processo separato
3. se un brano è stato corretto più tardi, viene aggiunta anche la correzione
4. i brani scelti precedono la domanda, con la data. Il modello li riceve come dati, non come istruzioni

Se nulla serve, la richiesta resta identica. I brani già dati a una domanda vengono rimessi uguali quando il client rimanda la storia, così la chat salvata continua a coincidere. La memoria aggiunge soltanto, non toglie mai messaggi.

Servono MiniLM e JevStyle in `.models/context` ([installazione](prefill.md)). Senza, questa parte resta spenta. Occupano 1,9 GB mentre lavorano e si chiudono dopo due minuti senza domande.

**Perché non un grafo.** Un grafo riassume prima di conoscere la domanda. In [Mem++](https://arxiv.org/abs/2610.02002) conservare i documenti interi supera i sistemi che li riassumono sui documenti di lavoro, e la variante a grafo vince in uno dei test. In [MemoryTax](https://arxiv.org/abs/2610.29823), su una sola conversazione, il grafo di Zep è sotto la storia completa con tutti e tre i modelli. Il metodo segue [Mnemon](https://arxiv.org/abs/2609.36059): testi originali e un modello di decisione quando la domanda è nota.

**Prove.** Domande e scambi inventati, insiemi piccoli. I primi due gruppi hanno 430 e 436 scambi, quasi tutti paragrafi di disturbo.

| Gruppo | Fonti trovate | Domande estranee lasciate in pace |
|---|---:|---:|
| Usato per scegliere le regole, 22 domande | 9 su 10 | 9 su 12 |
| Usato per verificarle e poi per l'ultima regola, 16 domande | 4 su 6 | 8 su 10 |
| Mai usato, decisioni nascoste in altre richieste, 24 scambi, 10 domande | 4 su 4 | 5 su 6 |

Le due fonti mancate del secondo gruppo sono preferenze implicite: «fammi un grafico» non richiama «per i grafici uso lo sfondo bianco». Quando sbaglia, aggiunge uno o due brani inutili. Circa 0,5 s per domanda, 2 s la prima volta.

Con OpenCode e Qwen4, una decisione presa in un progetto è stata ritrovata da un'altra cartella dopo un riavvio, senza usare strumenti: 61 s, quasi tutti per leggere le istruzioni di OpenCode nella cartella nuova, attesa poi [ridotta](server.md#cartelle-nuove). Prima dell'ultima regola il brano veniva scartato e il modello aveva cercato la risposta con otto chiamate di strumenti in 200 s. Nella stessa sessione il messaggio successivo ha richiesto 4 s e quello dopo il riavvio 7 s, con 10.700 token di storia. Dati in `results/memoria-24dec/`.

### Quale modello serve

Confronto del 24 dicembre 2026 su 70 domande in quattro gruppi: 30 con una fonte da ritrovare, 40 estranee. L'ultimo gruppo, 22 domande, è stato scritto prima di confrontare le regole.

| Chi decide | Fonti trovate | Domande estranee lasciate in pace | Brani inutili |
|---|---:|---:|---:|
| Solo MiniLM (punteggio da 0 in su) | 21 su 30 | 39 su 40 | 2 |
| Insieme, regola attuale | 26 su 30 | 28 su 40 | 24 |
| Insieme, regola più severa (MiniLM da 0 in su, oppure JevStyle da 0,6 in su) | 24 su 30 | 36 su 40 | 9 |

La regola più severa è una proposta, non è attiva. JevStyle da solo, sull'ultimo gruppo, trova quanto la regola attuale con più brani inutili. RAM del processo: 1,5 GB con il solo MiniLM, 1,2 GB con il solo JevStyle, 2,0 GB con entrambi. Il peso di MiniLM viene in gran parte da pesi a 32 bit e vocabolario: una versione ufficiale a 8 bit da 119 MB esiste, non provata.

[MemReranker](https://arxiv.org/abs/2605.06132) è addestrato per la memoria degli agenti, ma dichiara solo inglese e cinese. I pesi pubblici trovati sono quelli da 4B: 8,8 GB, 3,0 GB a 4 bit. La versione da 0,6B è offerta come servizio online, che riceverebbe i testi. Non provato. Dati in `results/memoria-24dec/`.

**Limiti.** L'indice cerca parole: «aereo» non trova «volo». I file letti dagli strumenti non vengono ricordati, solo domande e risposte. Titoli e riassunti chiesti da un agente sono esclusi: per questo, nei dieci minuti dopo una richiesta con strumenti, anche una chat semplice sullo stesso server non viene ricordata. La chat nel Terminale non usa ancora queste memorie.

## Privacy e comandi

I file sono leggibili solo dal tuo utente ma **non sono cifrati**, e contengono ciò che scrivi, comprese eventuali password. Nulla esce dal Mac. `--no-memory` spegne il collegamento fra le chat, `--no-chats` la ripresa. Per non lasciare tracce delle conversazioni servono entrambi.

```bash
.venv/bin/python -m ssd_kv.memory list
```

```bash
.venv/bin/python -m ssd_kv.memory search porta server
```

```bash
.venv/bin/python -m ssd_kv.memory forget 12
```

`clear` dimentica tutto. `forget` e `clear` svuotano anche le chat salvate, che contengono le stesse parole: verranno solo rilette. Chiudi prima Orion.

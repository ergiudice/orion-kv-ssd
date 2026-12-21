# Qwen4 a 32K, 64K e 128K con e senza recupero semantico

**Mantenere lo storico completo come impostazione predefinita.** Il recupero semantico ha ridotto il tempo della prima risposta, ma ha perso l'indirizzo in tutte le prove e ha aumentato il picco di memoria. Cambiando argomento, il contesto completo già elaborato ha risposto prima in tutti e tre i casi.

## Risultati

Ogni riga riporta due domande indipendenti sulla stessa storia. La qualità conta i campi corretti su sette, compreso un dato volutamente assente. I tempi di attesa si riferiscono al primo token.

| Storia | Modalità | Qualità | Picco complessivo GiB | Prima domanda | Cambio argomento | Generazione tok/s prima / seconda |
|---|---|---:|---:|---:|---:|---:|
| 32K | Completa | 6/7 | 11,57 | 131,95 s | 9,74 s | 5,84 / 5,69 |
| 32K | Semantica | 5/7 | 13,57 | 43,25 s | 39,66 s | 5,56 / 6,25 |
| 64K | Completa | 5/7 | 11,56 | 275,11 s | 10,05 s | 5,22 / 5,85 |
| 64K | Semantica | 5/7 | 12,95 | 60,26 s | 55,67 s | 5,89 / 5,50 |
| 128K | Completa | 6/7 | 12,78 | 613,82 s | 31,28 s | 2,05 / 1,97 |
| 128K | Semantica | 5/7 | 13,01 | 81,64 s | 70,10 s | 6,11 / 5,99 |

| Storia | Modalità | Token presentati 1 / 2 | Tempo di selezione 1 / 2 (s) | Risposta completa 1 / 2 (s) | File KV 1 / 2 (MiB) |
|---|---|---:|---:|---:|---:|
| 32K | Completa | 32.834 / 32.825 | — | 134,69 / 11,85 | 158,59 / 158,59 |
| 32K | Semantica | 2.055 / 2.067 | 17,46 / 15,41 | 45,23 / 41,42 | 8,28 / 8,28 |
| 64K | Completa | 65.602 / 65.593 | — | 277,22 / 11,93 | 318,59 / 318,59 |
| 64K | Semantica | 2.063 / 2.076 | 33,11 / 29,82 | 62,13 / 57,67 | 8,28 / 8,44 |
| 128K | Completa | 131.138 / 131.129 | — | 621,64 / 36,85 | 638,59 / 638,59 |
| 128K | Semantica | 2.006 / 2.015 | 56,85 / 47,32 | 83,44 / 71,94 | 8,13 / 8,13 |

### Cosa è successo

- **Qualità.** Tutte le esecuzioni hanno recuperato Martina, la rettifica al 7 maggio, il terzo piano, l'azzurro e le 18:25. Tutte hanno risposto «Leo» al posto di «ignoto». L'indirizzo è stato recuperato con lo storico completo a 32K e 128K. A 64K Qwen4 ha risposto «ignoto» pur avendo la fonte nel prompt. Nella selezione semantica i turni con l'indirizzo (23, 44 e 85) non sono mai entrati nel prompt.
- **Tempi.** Al cambio di argomento la modalità completa ha riutilizzato tutti i token della storia. Quella semantica ha cambiato l'insieme dei turni, perso il punto di ripresa e rielaborato tutto il sottoinsieme. A 128K, su 70,10 s di attesa della seconda domanda, 47,32 s sono andati alla ricerca. Il costo di caricamento iniziale e preparazione, escluso dalle tabelle, è stato di circa 4–5 s per processo.
- **Memoria.** In modalità semantica il processo principale ha toccato circa 11,4–11,5 GiB. La ricerca successiva ha aggiunto un processo con un picco di circa 2,2 GiB mentre Qwen4 era già carico. Il file KV su SSD si è ridotto, ma il selettore non ha un budget condiviso con la cache degli esperti. A 128K il contesto completo supera la soglia di 384 MiB per lo specchio KV compresso in RAM. In questo caso il motore legge le pagine dal file durante la generazione.

### Diagnosi dell'indirizzo

Ho ripetuto solo il ranking MiniLM sullo stesso archivio sintetico. Le posizioni della fonte corretta sono uguali per tutte e tre le lunghezze.

| Prima sottodomanda valutata | Posizione dell'indirizzo |
|---|---|
| Scrivi solo i quattro valori richiesti separati da … in ordine. Dove ho lasciato la vettura | Fuori dai primi quattro |
| Dove ho lasciato la vettura | Seconda, dopo il treno per Torino |
| Dove ho lasciato la vettura? | Seconda, dopo il treno per Torino |
| Dove ho lasciato la macchina? | Prima |

La selezione protegge un solo risultato per sottodomanda. In questa prova la richiesta di formato ha penalizzato il recupero. Anche togliendola, la fonte corretta sarebbe rimasta seconda con «vettura». Prima di intervenire sul motore, verificherei su altri casi la separazione fra formato e domanda e la protezione dei primi due risultati per parte. Questo controllo non ha cambiato le risposte misurate e non dimostra l'efficacia di una nuova politica.

## Metodo e limiti

Prova del 21 dicembre 2026 su Mac M4 con 24 GiB. Orion `a0cd762`, Qwen4 35B A3B Q4_K_M di dealignai, revisione locale `0f8c356`. Un processo nuovo per ogni combinazione, prima completo e poi semantico, senza attività di benchmark concorrenti avviate da questo script. Stesso obiettivo di memoria di 12 GiB per Qwen4, KV mista, generazione greedy fino a EOS o 48 token. Nessuna speculazione. I 12 GiB sono un obiettivo adattivo del processo principale. Il selettore ha un costo separato.

Le tre cronologie sintetiche contengono 307, 604 e 1.198 scambi in italiano. Le risposte storiche sono «OK». I fatti sono distribuiti tra verbali di sopralluogo ripetitivi con dettagli variabili. I conteggi 32K, 64K e 128K indicano 32.768, 65.536 e 131.072 token di storia, prima di aggiungere 66 o 57 token di domanda e template. Per ogni lunghezza si confrontano gli stessi scambi e token, verificati tramite SHA-256. Le due domande ripartono dalla stessa cronologia. La seconda non contiene la risposta della prima.

1. **Riapertura senza KV salvata.** La prima domanda chiede indirizzo dell'auto, custode delle chiavi, data corretta di una fattura e piano del laboratorio. Valori attesi «via Glicine 38», «Martina», «7 maggio» e «terzo piano». Ai fini del punteggio conta il significato di ogni campo, indipendentemente da maiuscole e formato.
2. **Cambio di argomento.** La seconda domanda chiede colore della chiave OR42, partenza per Torino e nome del gatto del custode. Valori attesi «azzurra», «18:25» e «ignoto». Il custode ha un cane di nome Bruno. Leo è il gatto della vicina. La prova verifica anche se il modello si astiene quando la fonte manca.

Lo script usa `TurnMemory.select` e `Conversation.prompt` con un punto di ripresa alla fine della storia. Simula il ripristino di una chat già tokenizzata. Non genera uno alla volta tutti i turni intermedi. In modalità semantica il tetto di 8.192 token include la domanda e la riserva per l'output. Serve a far intervenire il selettore a tutte e tre le lunghezze. Senza questo limite artificiale la modalità semantica conserva tutto finché c'è spazio. Il selettore lascia margine per i turni successivi, quindi può usare molto meno del tetto.

Il tempo al primo token parte dalla domanda e include, se necessaria, l'esecuzione di MiniLM e JevStyle. Esclude l'inizializzazione della sessione e la costruzione dell'archivio. I token/s di generazione escludono il primo token e includono lo stop. Le risposte brevi rendono questa velocità indicativa. Il file KV è misurato alla fine di ciascuna risposta, senza includere i pesi o l'archivio SQLite.

La memoria indicata è l'impronta fisica macOS (`proc_pid_rusage`, `rusage_info_v4`). Si sommano le impronte simultanee del processo Qwen4 e dei suoi processi figli con una pausa di 50 ms tra campioni. Si usa il maggiore fra il massimo osservato e il picco di vita del processo principale. Il campionamento può perdere picchi brevi dei figli. Non si aggiungono i contatori MLX alla memoria fisica, per evitare di contare due volte le stesse allocazioni. Il sistema operativo, il supervisore e le altre applicazioni restano fuori. Lo swap di sistema e la cache dei file possono influenzare i tempi.

Una sola esecuzione per combinazione. Le tre lunghezze ripetono gli stessi fatti e gli stessi quesiti. Il punteggio confronta questi casi e non stima l'accuratezza generale. La prova non misura una chat che cresce da zero o una riapertura da una copia persistente della KV.

## Riproduzione

Preparare i [modelli del selettore](prefill.md#minilm-e-jevstyle) e [Qwen4](qwen4.md), poi usare una nuova directory di risultati dalla radice del progetto.

```sh
PYTHONPATH=. .venv/bin/python scripts/qwen_context_eval.py results/qwen4-semantic-replica
```

[Script e dati sintetici](../scripts/qwen_context_eval.py). I file `.jsonl` riportano le risposte, gli identificativi dei turni inclusi, i tempi e la dimensione del file KV. I file `.memory.json` riportano i picchi in byte e il numero di campioni.

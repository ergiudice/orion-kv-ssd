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
2. MiniLM, addestrato su questo compito, dà un punteggio a ciascuno e tiene quelli sopra la soglia, in un processo separato
3. se un brano è stato corretto più tardi, viene aggiunta anche la correzione
4. i brani scelti precedono la domanda, con la data. Il modello li riceve come dati, non come istruzioni

Se nulla serve, la richiesta resta identica. I brani già dati a una domanda vengono rimessi uguali quando il client rimanda la storia, così la chat salvata continua a coincidere. La memoria aggiunge soltanto, non toglie mai messaggi.

Serve MiniLM in `.models/context` ([installazione](prefill.md)). Senza, questa parte resta spenta. Occupa 0,46 GB mentre lavora, più i pesi che macOS tiene in cache finché c'è posto, e si chiude dopo due minuti senza domande. JevStyle serve solo al punto 3, quando c'è già un brano da completare.

**Perché non un grafo.** Un grafo riassume prima di conoscere la domanda. In [Mem++](https://arxiv.org/abs/2610.02002) conservare i documenti interi supera i sistemi che li riassumono sui documenti di lavoro, e la variante a grafo vince in uno dei test. In [MemoryTax](https://arxiv.org/abs/2610.29823), su una sola conversazione, il grafo di Zep è sotto la storia completa con tutti e tre i modelli. Il metodo segue [Mnemon](https://arxiv.org/abs/2609.36059): testi originali e un modello di decisione quando la domanda è nota.

**Prove.** Domande e scambi inventati, insiemi piccoli. I primi due gruppi hanno 430 e 436 scambi, quasi tutti paragrafi di disturbo.

| Gruppo | Fonti trovate | Domande estranee lasciate in pace |
|---|---:|---:|
| Usato per scegliere le regole, 22 domande | 9 su 10 | 9 su 12 |
| Usato per verificarle e poi per l'ultima regola, 16 domande | 4 su 6 | 8 su 10 |
| Mai usato, decisioni nascoste in altre richieste, 24 scambi, 10 domande | 4 su 4 | 5 su 6 |

Le due fonti mancate del secondo gruppo sono preferenze implicite: «fammi un grafico» non richiama «per i grafici uso lo sfondo bianco». Quando sbaglia, aggiunge uno o due brani inutili. Circa 0,5 s per domanda, 2 s la prima volta.

Con OpenCode e Qwen4, una decisione presa in un progetto è stata ritrovata da un'altra cartella dopo un riavvio, senza usare strumenti: 61 s, quasi tutti per leggere le istruzioni di OpenCode nella cartella nuova, attesa poi [ridotta](server.md#cartelle-nuove). Prima dell'ultima regola il brano veniva scartato e il modello aveva cercato la risposta con otto chiamate di strumenti in 200 s. Nella stessa sessione il messaggio successivo ha richiesto 4 s e quello dopo il riavvio 7 s, con 10.700 token di storia. Dati in `results/memoria-24dec/`.

### Preferenze valide sempre

«Nelle tabelle voglio i numeri a destra» non ha parole in comune con «metti i prezzi in una tabella», quindi l'indice non la trova. Nemmeno i modelli piccoli la riconoscono: sulle domande già usate MiniLM le dà −5,96, e JevStyle confonde le preferenze utili con quelle estranee (area 0,88).

Dal 25 dicembre 2026 Orion riconosce queste frasi mentre salva lo scambio («d'ora in poi…», «preferisco…», «usa sempre…», «nelle tabelle voglio…»). Le ultime sei aprono ogni chat nuova come breve elenco datato, e il modello principale applica quelle che riguardano la richiesta. Una preferenza detta lavorando in un progetto vale solo in quel progetto. Nei messaggi oltre 1.000 caratteri non si cercano, perché di solito contengono testo incollato. `forget` toglie anche queste.

Con Qwen4 vero, tre preferenze dette in altre chat e cinque domande nuove: prezzi allineati a destra nella tabella, type hint nella classe Python, nessun cenno alle preferenze nelle altre tre risposte. Circa 6–7,5 s per la prima parola (`results/lunga-25dec/riavvio.py`).

Restano fuori le frasi senza un segnale di durata, come «non mangio carne da tre anni».

**Provato e scartato:** cercare anche con parole di significato vicino, dal vocabolario di macOS («aereo» trova «volo»). Una fonte in più su 57 nelle domande già usate, nessuna sulle 32 delle domande sigillate. Prove in `results/memoria-25dec/`.

### Quando un agente riassume la conversazione

Con il contesto pieno, OpenCode e Hermes chiedono un riassunto e ripartono da quello. Per la memoria sembrava una chat nuova: in una sessione di prova Orion ha rimesso accanto al riassunto, giusto, un vecchio messaggio della stessa conversazione, e Qwen4 ha risposto con un codice già corretto dall'utente.

Dal 25 dicembre 2026 la conversazione è riconosciuta dal riassunto stesso, perché ricompare nei suoi messaggi, senza dipendere dal programma usato. Da lì in poi:

- i suoi scambi precedenti non le vengono ripresentati, ma restano disponibili per le altre chat
- la richiesta di riassunto non viene ricordata, e di ogni conversazione resta cercabile un solo riassunto, il più recente
- il riassunto e la richiesta di farlo non ricevono appunti da altre chat. La prima richiesta in assoluto di un programma nuovo può ancora riceverne

Se l'agente chiede il riassunto senza strumenti, Orion ne conserva il testo (gli ultimi 200) solo per riconoscere il seguito. `forget` lo toglie insieme agli scambi da cui nasce.

Rigiocando la sessione di 65 richieste, nessuna riceve più appunti estranei. Chiedendo il codice da una chat nuova arrivano sia il vecchio messaggio sia la correzione. Prova in `results/lunga-25dec/rigioca.py`.

### Chi decide quali brani servono

Tre gruppi di domande inventate hanno scelto le regole fino al 24 dicembre 2026 mattina; un quarto gruppo di 72 domande (32 con una fonte da ritrovare, 40 estranee) è stato scritto prima di addestrare qualsiasi cosa e usato una volta sola, alla fine. Le soglie vengono sempre dai gruppi vecchi.

| Chi decide | Fonti trovate | Domande estranee lasciate in pace | Brani inutili | RAM | Per domanda |
|---|---:|---:|---:|---:|---:|
| MiniLM originale, soglia | 18 su 32 | 36 su 40 | 6 | 1,5 GB | 0,13 s |
| MiniLM originale e JevStyle (fino al 24 dicembre) | 21 su 32 | 33 su 40 | 26 | 2,0 GB | 0,5 s |
| Regola più severa con gli stessi due modelli | 18 su 32 | 39 su 40 | 5 | 2,0 GB | 0,5 s |
| **MiniLM addestrato, da solo** | **23 su 32** | **38 su 40** | **6** | **1,5 GB** | **0,11 s** |
| MiniLM addestrato e JevStyle | 25 su 32 | 38 su 40 | 10 | 2,0 GB | 0,5 s |

Le quattro fonti mai trovate non arrivano nemmeno all'indice testuale: il limite lì è 28 su 32. L'ultima riga trova due fonti in più, ma sui gruppi vecchi era peggiore della riga in grassetto, quindi la scelta è caduta sul modello da solo. Misure dal vivo in `results/minilm-24dec/`.

#### Come è stato addestrato MiniLM

Il modello pubblico ordina risultati di ricerca generici; la nostra domanda è un'altra: «questo brano contiene qualcosa che serve a rispondere?».

- **Esempi:** 1.430 scritti da Defiant sul Mac, in italiano, su 152 argomenti, con un secondo passaggio dello stesso modello che rilegge ogni esempio e giudica da solo quali messaggi hanno bisogno del brano. Restano i 999 in cui i due passaggi concordano, cioè 7.378 coppie domanda-brano, un quarto positive. Fra i negativi ci sono brani sullo stesso argomento con un fatto diverso e paragrafi della nostra documentazione, che è ciò che l'indice restituisce quasi sempre.
- **Addestramento:** 21,6 milioni di pesi su 118 milioni (restano fermi i 384 MB di vocabolario), in MLX, 1.659 passi in 10 minuti sul Mac. Tre epoche salvate, scelta la seconda sui gruppi vecchi.
- **Rientro:** i pesi addestrati vengono riscritti dentro il file ONNX, che resta la via usata dal programma. Gli stessi punteggi in MLX e in `onnxruntime`, differenza massima 5 milionesimi. Il file nuovo sta in `.models/context/memoria/`; se manca, il programma torna da solo alle due regole vecchie con i due modelli.
- **Limite:** gli esempi li ha scritti un modello locale e sono stati giudicati dallo stesso modello, quindi contengono errori; i 72 quesiti di controllo sono inventati da noi. I punteggi non sono probabilità: la soglia 3,0 vale per questo compito, non altrove.

#### Meno memoria, stessi punteggi

Dal 24 dicembre 2026 i pesi stanno in un file a parte (`.models/context/memoria/mappa-…`, 449 MB in più su disco), creato da solo al primo uso. macOS lo mappa invece di copiarlo: il processo scende da 1.521 a 461 MB, 360 dei quali sono quasi tutti del tokenizzatore. Punteggi uguali bit per bit su 24 domande, stesse decisioni del modello precedente su 71 domande su 71, stesso tempo (0,11 s). La RAM della tabella qui sopra è quella di prima. Se la copia manca o è rovinata si usa il file originale.

#### Terzo addestramento, non adottato

Il controllo interno del secondo divideva le coppie e non gli scambi, quindi ripeteva brani già visti ([rilievo di Codex](storico.md)). Rifatto dividendo per scambio, 900 per addestrare e 99 di controllo, anche con varianti costruite dagli stessi esempi: fatto nascosto in un'altra richiesta, risposta brevissima, stesso argomento con un fatto diverso. Confronto sulle 142 domande vecchie, 62 con una fonte. La soglia di ciascuno è scelta sulle stesse domande.

| Modello | Capacità di distinguere | Fonti | Estranee lasciate in pace, su 80 | Brani inutili |
|---|---:|---:|---:|---:|
| **In uso** (soglia 3,0) | **0,864** | **47** | **76** | 13 |
| Stessi esempi, divisi per scambio | 0,847 | 44 | 77 | 10 |
| Con le varianti, migliore di quattro | 0,859 | 42 | 78 | 7 |
| Media dei pesi di tre modelli | 0,868 | 45 | 76 | 12 |

Nessuno supera quello in uso, che resta. Il confronto lo favorisce un poco, perché la sua epoca era stata scelta su metà di quelle domande. Allargare l'indice da 12 a 16 brani aggiungerebbe una fonte su 32: le altre tre non hanno parole in comune con la domanda.

`results/minilm-24dec/verifica2.py` contiene 72 domande nuove, scritte prima di questo addestramento. Nessun candidato meritava di aprirle. Sono state usate una sola volta, il 25 dicembre 2026, per la prova sulle parole di significato vicino: 23 fonti su 32 e 37 estranee su 40 in pace, con e senza. Per un prossimo tentativo ne servono altre.

#### Setaccio, provato e scartato

[Setaccio](https://huggingface.co/enricollen/setaccio-reranker-base) (135M, solo italiano, Apache-2.0) supera MiniLM sulle prove pubbliche italiane, 0,678 contro 0,582, e nasce da [Nostrano](https://arxiv.org/abs/2612.08384), dati italiani nativi con dieci negativi difficili per domanda. Sul nostro compito perde. Scaricato, eseguito in MLX (`results/minilm-24dec/setaccio.py`, riproduce i tre punteggi della sua scheda) e poi cancellato.

| Sulle 72 domande mai viste | Capacità di distinguere | Fonti alla soglia scelta sui gruppi vecchi | Tempo per domanda |
|---|---:|---:|---:|
| MiniLM originale | 0,739 | 18 su 32 | 0,13 s |
| Setaccio così com'è | 0,717 | 19 su 32 | 0,40 s |
| Setaccio addestrato come il nostro | 0,802 | 13 su 32 | 0,48 s |
| **Il nostro MiniLM addestrato** | **0,821** | **23 su 32** | **0,13 s** |

Addestrarlo non basta: 110 milioni di pesi contro 21 e mezz'ora invece di dieci minuti, per una capacità di distinguere più bassa. Soprattutto, la sua soglia non si sposta dai gruppi vecchi a quelli nuovi, e alla soglia scelta trova dieci fonti in meno. È un buon modello per cercare leggi e voci di enciclopedia, non per decidere se un ricordo serve a una richiesta; il nostro compito è un altro, e i suoi dati non lo coprono.

[MemReranker](https://arxiv.org/abs/2605.06132) è addestrato per la memoria degli agenti, ma dichiara solo inglese e cinese. I pesi pubblici trovati sono quelli da 4B: 8,8 GB, 3,0 GB a 4 bit. La versione da 0,6B è offerta come servizio online, che riceverebbe i testi. Non provato. Dati in `results/memoria-24dec/`.

### Quando le chat ricordate diventano molte

26 dicembre 2026. L'indice trova i brani in pochi millisecondi, ma MiniLM ne legge solo 12. Con un archivio di 2.552 scambi la fonte giusta spesso c'è, solo più in basso. SQLite scambia inoltre per la parola cercata ogni parola con lo stesso inizio: «conto» trova «contorno». Ora `Memory.search` riordina i primi 200 brani: conta di più la parola identica o quasi (`likeness`), meno i testi lunghi, che contengono di tutto per caso.

| Fonte fra i primi 12, argomenti tenuti da parte | Prima | Ora |
|---|---:|---:|
| Domande dirette | 79,9% | 81,9% |
| Compiti («scrivi…», «prepara…») | 54,3% | 57,3% |
| Domande scritte a mano, 32 fonti | 28 | 28 |

Costa circa 3 ms a domanda. Le domande sono i 999 esempi di `esempi.jsonl` con giudizi concordi, divisi per argomento: una metà per scegliere, l'altra per verificare. La misura riguarda solo l'indice, non la decisione finale di MiniLM, che è stato addestrato su quegli stessi esempi. Script in `results/indice-26dec/`.

**Provato e scartato:** togliere altre parole vuote, un solo brano per scambio, ignorare i verbi di richiesta (meno di un punto); riordinare senza contare la lunghezza, che sugli scambi brevi guadagnava fino a 6 punti ma faceva scendere le domande scritte a mano da 28 a 25.

**MiniLM resta a 12 brani, provato.** Nell'indice 24 brani portano le domande all'85,5% e i compiti al 63,3%, ma sulle 94 domande scritte a mano la decisione finale è identica con 12, 16 e 24: 32 fonti su 42, 49 domande estranee su 52 lasciate in pace, 10 brani inutili. Il tempo invece raddoppierebbe, da circa 0,12 a 0,24 s a domanda. Anche il nuovo ordine dà lì lo stesso risultato di prima: il vantaggio è misurato solo nell'indice, con archivi grandi. 

**Domande nuove su un archivio grande.** 36 richieste scritte prima di ogni prova, in un archivio di 2.598 scambi: 33 fonti fra i primi 12 brani, sia con l'ordine vecchio sia con il nuovo. Le altre 3 sono oltre il 24° posto. Quindi il vantaggio del nuovo ordine si vede solo sugli esempi generati, dove gli argomenti si somigliano di più. Dopo MiniLM, con altre 20 domande estranee (`domande26.py`, `giudica.py`):

| Brani letti da MiniLM, ordine nuovo | Fonti, su 36 | Estranee lasciate in pace, su 20 | Brani inutili |
|---|---:|---:|---:|
| **12** | 26 | 20 | 29 |
| 16 | 26 | 20 | 37 |
| 24 | 26 | 20 | 40 |

Con l'ordine vecchio e 12 brani: 26, 20 e 28. Ora il limite è la decisione di MiniLM, che scarta 7 fonti trovate dall'indice. I brani inutili sono più che nelle altre prove, perché l'archivio contiene molti scambi su argomenti simili.

**Limiti.** L'indice cerca parole: «aereo» non trova «volo». I file letti dagli strumenti non vengono ricordati, solo domande e risposte. Titoli e richieste secondarie di un agente sono esclusi: per questo, nei dieci minuti dopo una richiesta con strumenti, anche una chat semplice sullo stesso server non viene ricordata. La chat nel Terminale non usa ancora queste memorie.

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

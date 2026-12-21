# Qwen4 come indice della conversazione

Studio Orion del 21 dicembre 2026, percorso MLX di `bd128f0`. La priorità è conservare la qualità, compreso il riconoscimento delle informazioni mancanti.

**Decisione.** Usare per prima cosa i segnali interni per tenere disponibili le pagine richieste più spesso. Il conteggio degli accessi QSA da solo distingue male gli argomenti. Conservare il contesto completo come impostazione predefinita e MiniLM e JevStyle come opzione. Nessuna modifica al motore.

## Quale costo possiamo evitare

Nel [confronto precedente](qwen4-contesto.md), a 128K la prima ricerca semantica ha impiegato 56,85 s su 81,64 s di attesa. Il cross-encoder valuta assieme domanda e testo dei turni. Un indice costruito mentre Qwen4 elabora lo storico potrebbe restringere i candidati prima di quel passaggio. Per una storia mai elaborata da Qwen4 resta il costo della prima lettura. Su un prefisso già attivo che entra nel budget, Orion prosegue direttamente senza eseguire il recupero semantico.

## Precedenti su GitHub e nelle pubblicazioni

| Fonte | Idea utile | Limite per Orion |
|---|---|---|
| [HeadMem](https://arxiv.org/abs/2611.41395) | Identifica teste utili per modello e conserva chiavi compresse. La domanda da sola individua testi da rileggere. È il precedente più vicino alla memoria d'archivio. | Esperimenti su Llama 3.1 e Qwen2.5. Le teste di attenzione del lavoro e l'indicizzatore QSA sono segnali diversi. |
| [InfLLM](https://arxiv.org/abs/2402.04617) e [implementazione](https://github.com/thunlp/InfLLM) | Rappresentanti di blocchi lontani e limite alle unità residenti. | La selezione per l'attenzione non garantisce la copertura di interi turni o rettifiche. |
| [RetrievalAttention](https://arxiv.org/abs/2409.10516) e [codice Microsoft](https://github.com/microsoft/RetrievalAttention) | Indice sui vettori KV. Query e chiavi hanno distribuzioni diverse. Conviene verificare prima il punteggio nativo. | Un indice approssimato può perdere fonti. Le misure CPU/GPU non si trasferiscono al Mac. |
| [Transformers, Qwen4-Exp](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/qwen4_exp.md) e [SGLang, QSA](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/qsa/qsa_indexer.py) | Selezione a gruppi già appresa. Orion espone chiavi e punteggi. | L'obiettivo originale è selezionare token nel prefisso attivo. |
| [DFly2, §§3–4](https://arxiv.org/html/2611.34776v1) e [Tencent AngelSpec](https://github.com/Tencent/AngelSpec) | Il modello ausiliario di generazione usa la KV e gli indici già scelti dai livelli sparsi del modello principale. Evita una propria cache del prefisso e un nuovo passaggio di selezione. | Tra i target documentati figurano Hy4, Hy4 flash, DeepSeek-V4.1-Flash e GLM-5.3-Flash. Non ho trovato un drafter DFly2 pronto per il Qwen4 di Orion. È una linea distinta da DFlash-2. |

DFly2 misura su DeepSeek-V4.1-Flash circa il 90% della **massa dei punteggi** del top-512, su 158.638 blocchi. Il denominatore è la massa della migliore selezione della riga futura. Il dato non indica la frazione di pagine identiche, l'accettazione dei token o la precisione semantica. Il modello principale verifica le proposte. Per Orion il principio trasferibile è usare una previsione per preparare i dati, conservando la selezione definitiva di Qwen4.

## Cosa c'è già in Orion

- [Qwen4](../ssd_kv/qwen4.py) alterna 30 livelli ricorrenti e 10 QSA (3, 7, …, 39). In [SparseLayer.index](../ssd_kv/qsa.py) ogni gruppo completo di quattro token produce una chiave di 128 componenti, mediata, normalizzata e ruotata secondo la posizione. Restano fino a tre proiezioni in attesa. Le quattro teste dell'indicizzatore sommano i prodotti scalari positivi. Oltre 2.048 token, il selettore conserva fino a 512 gruppi completi per riga e la coda visibile.
- [SharedPrefix](../ssd_kv/prefix.py) mantiene `bank` e `tail` dei livelli sparsi. [La persistenza](../ssd_kv/persistence.py) li salva e li ricarica insieme allo stato del prefisso. La cache degli esperti `Qwen4.bank` ha tutt'altra funzione. I punteggi dipendono dalla domanda e sono transitori.
- A 32.768 token ho osservato **10 matrici FP16 da 8.192 × 128**, 2 MiB ciascuna. In totale 640 byte per token sui gruppi completi. A parità di formato sono 20, 40 e 80 MiB per 32K, 64K e 128K. Sono già presenti per il contesto attivo. Sono dimensioni dei tensori, escluse KV, code, copie, pesi, metadati e spazio di lavoro.
- Un gruppo può attraversare due turni. In produzione andrebbero conservati entrambi gli intervalli di origine. Gli ID top-k sono restituiti in ordine di posizione. Il primo ID non è necessariamente quello col punteggio più alto.

## Prova locale su 32.768 token

GGUF dealignai Qwen4-35B-A3B Uncensored Q4_K_M di Orion, diverso dall'AtomicChat IQ4_XS. Stessa storia sintetica italiana di [qwen_context_eval.py](../scripts/qwen_context_eval.py), seme 20261221, 307 turni, due domande indipendenti. La raccolta forza sincronizzazioni e copie verso la CPU. I tempi delle sonde non sono misure di prestazione.

### Con la conversazione attiva

Ho osservato gli ID selezionati da `_top_groups` su tutti e dieci i livelli durante la lettura delle domande, con budget modello di 12 GiB. La classifica conta quante volte un gruppo dello storico viene selezionato, dividendo per numero di gruppi del turno, livelli e token della domanda. Include il testo delle istruzioni di formato, esclude delimitatori, risposta e token successivi. Per assegnare un gruppo a un turno ho usato il secondo dei quattro token. A parità di voto precede il turno meno recente. La posizione 1 è la migliore.

| Domanda | Fonti corrette e posizione | Falso indizio |
|---|---|---|
| A | Indirizzo 4, Martina 5, scadenza corretta 3, piano 7 | Il turno sul gatto della vicina è 2° |
| B | Colore della chiave 7, treno per Torino 12 | Il gatto della vicina è ancora 2°. Il nome del gatto del custode è assente |

**Gli otto turni in testa sono esattamente gli stessi per entrambe le domande**, in ordine diverso. L'indirizzo era già settimo usando solo i cinque token di separazione prima del testo della domanda A. Il recupero di cinque fonti su sei nei primi otto può dipendere dai turni brevi e atipici in mezzo a verbali ripetitivi. Con lo storico completo Qwen4 ha dato le stesse risposte della prova precedente, compreso l'errore «Leo», quindi 6/7. Non ho generato queste risposte da un contesto ridotto.

### Senza dare lo storico alla nuova domanda

La domanda su un prefisso attivo risente già dell'attenzione, della ricorrenza e dello stato PLE. Per simulare la ricerca prima di recuperare le fonti ho quindi ricostruito la banca una volta in un processo separato con budget modello di 8 GiB. Per ognuna delle dieci domande ho usato una sessione nuova con i soli token del messaggio e i delimitatori. Ho calcolato le proiezioni query dell'indicizzatore, normalmente omesse sotto i 2.048 token, applicando alla sola query QSA la rotazione alla posizione di fine storico. Ho valutato i punteggi sulle chiavi archiviate e contato i gruppi top-512 come sopra. È una proiezione sperimentale, con un costo per la nuova domanda e una scansione delle chiavi. Le KV storiche non hanno partecipato alla lettura del messaggio.

- Domanda A, posizioni 3, 11, 7, 9. Domanda B, posizioni 5 e 12. Copertura delle sei fonti nei primi otto turni **3/6**.
- Con le sei sottodomande positive inviate individualmente, posizioni 3, 8, 4, 7, 6, 8. Questo 6/6 è esplorativo. Sulla domanda del treno per Torino il treno per Milano è 6°, davanti alla fonte corretta.
- Controlli negativi sul gatto e sul codice Wi-Fi inesistente. **L'indirizzo è terzo in tutte e dieci le prove**, anche sul Wi-Fi. Le due domande multiple e quella sul Wi-Fi hanno gli stessi otto turni in testa, in ordine diverso. Il punteggio grezzo non sa quando astenersi.

## L'idea di DFly2 applicata alla residenza delle pagine

Per ogni livello e risposta, dall'ultimo token del prompt fino all'ultimo token elaborato, ho confrontato la selezione di un passo con quella di un passo futuro. Per i gruppi uso l'intersezione divisa per 512. Per le pagine raggruppo gli ID a otto gruppi per pagina da 32 token e divido l'intersezione per le pagine distinte future, limitatamente ai 32K dello storico. Escludo la coda parziale. Le medie attribuiscono lo stesso peso a ciascuna coppia di righe dello stesso livello.

| Distanza in token | Coppie livello/passo | Gruppi ancora scelti | Pagine future già toccate |
|---:|---:|---:|---:|
| 1 | 280 | 67,57% | 71,80% |
| 3 | 240 | 60,95% | 66,39% |
| 7 | 160 | 56,49% | 61,17% |

Sono appena 28 transizioni adiacenti su due risposte brevi, ripetute sui dieci livelli. Sono accessi logici, inclusi quelli servibili dalla memoria. Le percentuali non misurano il traffico SSD e non sono direttamente confrontabili con la massa dei punteggi di DFly2. Saltare pagine sulla base di questa ripetizione lascerebbe già al passo successivo molte richieste scoperte.

### Simulazione a parità di 32 MiB per i dati delle pagine

Nel test a 32K il [mirror](../ssd_kv/qsa_mirror.py) contiene già le pagine fredde in formato misto. La simulazione riguarda il caso in cui lo storico superi la capacità del mirror, ad esempio 128K con le stesse opzioni. Ho riprodotto gli accessi osservati a **32K** in un'ipotetica cache limitata, senza misurare il disco a 128K.

Ho usato [DecodePipeline._rank](../ssd_kv/pipeline.py), che privilegia la pagina zero e le pagine frequenti, con invecchiamento dei contatori. Cache vuota all'inizio di ogni domanda, poi conservata durante la risposta. Per ogni livello e passo deduplico le pagine dei gruppi scelti ed escludo le pagine calde secondo [cold_count](../ssd_kv/cache.py), con 12 slot caldi per livello. Stesso algoritmo e stesso limite sui dati residenti. Sono esclusi metadati, buffer di passaggio, formati temporanei e costi di decompressione.

| Formato residente | Byte per pagina | Pagine per livello | Richieste mancanti durante le domande su 317.299 | Durante la generazione su 69.386 |
|---|---:|---:|---:|---:|
| FP16 dopo la decodifica della pagina | 65.536 | 51 | 263.175 | 56.949 |
| Payload misto già prodotto per SSD | 15.488 | 216 | 114.678 | 25.036 |

**Il 56,0% in meno di richieste mancanti durante la generazione è un risultato simulato.** Non equivale a un'accelerazione del 56% o ad altrettante letture fisiche in meno. Dando la precedenza alle pagine con più gruppi scelti nell'ultimo passo, a parità di formato misto, le mancanze salgono a 25.591. Su queste tracce il formato ha inciso più del cambio di criterio.

## Prossime decisioni

1. **Residenza.** Provare una cache parziale dei payload misti già esistenti a 128K. Il file resta autorevole. Un errore di previsione costa una lettura, ogni pagina richiesta continua a essere fornita nell'ordine originario. Verificare prima integrità, logits e token greedy, riavvolgimenti e cambi di argomento. Poi confrontare byte SSD, picco fisico complessivo, swap, tempo al primo token e token al secondo, a parità di budget. Non occorre addestrare un drafter per questa prova.
2. **Recupero.** Conservare su SSD testo, token e riferimenti a posizione, modello, tokenizer, template e ramo. Provare chiavi di teste che cambiano selezione quando cambia la domanda, calibrate su dati separati. Due livelli con quattro chiavi FP16 da 128 componenti ciascuno costerebbero 2 KiB per turno, circa 19,5 MiB per diecimila turni più metadati. È un'ipotesi di dimensionamento. Leggere a blocchi senza duplicare la banca del prefisso attivo. Se lo spazio finisce, interrompere le aggiunte opzionali senza perdere le fonti.
3. **Qualità.** Usare i segnali per aggiungere candidati al recupero lessicale, proteggendo istruzioni, rettifiche e ordine. Confrontare con MiniLM, JevStyle e contesto completo su nuove storie a 32K, 64K e 128K, con distrattori di pari lunghezza, sinonimi e dati mancanti. Valutare copertura e risposte a parità di token. In caso di ambiguità usare tutto lo storico quando entra, altrimenti ampliare la ricerca e segnalare i limiti.
4. **Riuso esatto.** Ripartire dal più lungo punto salvato con lo stesso prefisso e stato compatibile. Quando cambia una parte precedente, ricalcolare il suffisso interessato. Le chiavi conservate per la ricerca non autorizzano a concatenare KV provenienti da posizioni o rami diversi. Dopo un riavvolgimento isolare i riferimenti superati e rispettare la cancellazione delle fonti.

### Riproduzione locale

In `results/qsa-21dec/`, esclusa da Git, ci sono sonde e dati. Dalla radice del progetto usare `PYTHONPATH=. .venv/bin/python results/qsa-21dec/<nome>.py`, nell'ordine `probe` (tracce con il prefisso), `offline` (nuove domande isolate), `analyze` e `control` (classifiche), `replay` (simulazione). Le prime due richiedono il modello locale e Metal. Nessun nuovo peso scaricato.

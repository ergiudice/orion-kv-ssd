# Bozza dal contenuto dell’SSD a memoria fissata

La CLI standard offre l’opzione sperimentale `--ram-draft`. Lo storico completo delle chiavi e dei valori resta disponibile sul file KV, nella precisione scelta. Ogni volta che il verificatore legge quelle pagine, il motore ne ricava una sintesi temporanea. La usa con i token recenti per proporre fino a otto token senza chiedere altre pagine al file. La verifica consulta tutta la storia e decide quali token accettare.

```sh
.venv/bin/python -m ssd_kv --model .models/llama8 --ram-draft \
    --ram-mib 96 --disk-mib 12288 --workspace-mib 768 --lookahead \
    --tokens 128 --stream < documento.txt
```

Il comando richiede un modello MLX locale e un documento di testo. È un esempio per Llama 8B. Si può rinunciare al workspace per eseguire il percorso a pagine. La modalità è alternativa a `--speculative`, `--fraction` e `--adaptive`. Il motore GGUF Qwen4 ha una gestione diversa di QSA, esperti e stati ricorrenti.

## Dove si risparmia

In una bozza selettiva classica una sequenza di otto tentativi può richiedere otto consultazioni distinte dell’SSD, oltre alla verifica. Qui la prima valutazione ordinaria costruisce una memoria di lavoro. Le verifiche successive la sostituiscono usando le pagine che stanno già attraversando il motore. Non viene effettuata una seconda lettura per costruire la sintesi. La parte recente resta nel buffer circolare. Dopo un’espulsione il motore ricostruisce la sintesi prima della prossima bozza. A ogni nuova generazione riparte senza sintesi. Le scritture dello storico avvengono fuori dalla bozza.

Orion riserva alla sintesi al massimo lo spazio che avrebbe richiesto l’indice di selezione e al massimo metà di `--ram-mib`. Resta spazio per almeno un giro di pagine recenti e per i trasferimenti minimi. Quando tutto il contesto entra nel buffer o manca spazio per un gruppo, la generazione rimane ordinaria. La modalità evita di conservare un indice proporzionale alla lunghezza del documento. Sono comunque necessari un modello supportato, spazio su SSD e una finestra di contesto nativa sufficiente.

Un gruppo su tutti gli strati di attenzione costa `strati × teste_query × 2 × (4 × dimensione_testa + 4)` byte. Si conservano due coppie K/V FP16 con una correzione FP32 ciascuna per testa. Con budget invariato crescono le pagine rappresentate da ogni gruppo. I gruppi più lunghi vengono ridotti a blocchi. I blocchi si combinano conservando il massimo globale e incorporando i massimi perdenti nel resto. Il motore può quindi trattare un gruppo più grande della sua memoria di lavoro.

Il limite vale per i tensori KV persistenti in RAM e la riserva di trasferimento della cache. Il workspace, l'eventuale riuso di pagine, i pesi, gli stati ricorrenti, gli array temporanei e l'allocatore MLX incidono sul picco reale del processo. La riduzione lavora su blocchi di al massimo 2.048 token o una pagina se più grande. Il limite della KV non garantisce assenza di swap.

## Cosa calcola il motore

Per ogni testa e gruppo il punto di riferimento è la query del primo token del blocco da verificare. I token successivi potrebbero essere respinti. La coppia K/V col punteggio massimo viene conservata. Per i restanti token, con punteggi `sᵢ = scala × q₀·kᵢ`, il motore calcola

- `L = log Σ exp(sᵢ)` e `wᵢ = exp(sᵢ − L)`,
- `K = Σ wᵢ kᵢ` e `V = Σ wᵢ vᵢ`,
- `b = L − scala × q₀·K` usando la chiave già arrotondata per la memorizzazione.

Durante la bozza il punteggio della sintesi è `scala × q·K + b`. Alla query originale la sintesi ricostruisce la massa del gruppo residuo e il suo contributo pesato, a meno degli arrotondamenti. I punteggi del massimo, del residuo e della parte recente confluiscono nella stessa softmax. Con query diverse il risultato è approssimato. Una sequenza di proposte respinte o una sintesi costosa può annullare il vantaggio. La verifica e la guardia sui quasi pareggi restano attive. Il calcolo a blocchi può ancora differire dalla decodifica seriale.

## Come leggere la prova

`speculative.draft_read_bytes` deve restare zero durante le proposte. `decode_read_bytes` comprende i passi ordinari, la verifica e le ricostruzioni. Sono byte logici richiesti al file KV. `draft_budget` indica la quota riservata dentro il budget KV. `speculative.ram_bytes` misura il massimo dei tensori di sintesi conservati e `refreshes` conta le ricostruzioni. Controllare anche `drafted`, `accepted` e `cycles` per distinguere una bozza operativa dal ritorno a exact.

Il test sintetico di 65.536 posizioni usa una sola testa e verifica il contributo di molti token deboli. Non equivale a una generazione a 64K su un modello completo. In una prova funzionale SmolLM2 135M con 1.155 token, pagine da 64 e budget KV di 4 MiB, il verificatore ha accettato otto proposte e la sequenza finale di 24 token era identica a exact. Nessun dato di velocità a 32K o 64K per questa versione.

## Riferimenti e distinzione

[Vegas](https://arxiv.org/abs/2602.07223) usa la verifica per selezionare le voci utili alla bozza. [ResKV](https://arxiv.org/abs/2607.29591) conserva il contributo residuo nella normalizzazione dell’attenzione. [Attention Matching](https://arxiv.org/abs/2602.16284) affronta la conservazione di massa e uscita con una KV compatta. L’esperimento di Orion combina il massimo e il residuo calibrati su una sola query, elaborati durante la lettura delle pagine su SSD, per le sole proposte. Nessuna rivendicazione di priorità scientifica.

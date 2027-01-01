# Server compatibile OpenAI

Orion espone un modello locale con le stesse API di OpenAI. OpenCode, Unsloth Studio, l'SDK OpenAI e gli altri client che accettano un indirizzo personalizzato possono usarlo come qualsiasi altro provider.

```sh
.venv/bin/python -m ssd_kv.server --model defiant
```

Dal Finder apri `Avvia Orion.command`: scegli il modello, poi la chat nel Terminale, OpenCode o Hermes Agent su una cartella, oppure il server per altre app. Se c'è l'app desktop di Hermes, apre anche quella. L'avvio cerca una porta libera a partire dalla 8080 e chiude il server all'uscita.

Indirizzo predefinito: `http://127.0.0.1:8080/v1` (`--port` per cambiarlo). Modelli: `defiant`, `qwen3moe`, `llama8`, `smol` e `qwen4`.

## Cosa offre

- `GET /v1/models` e `GET /health`.
- `POST /v1/chat/completions`:
  - risposta intera o in streaming (`stream`, `stream_options.include_usage`);
  - chiamate di strumenti (`tools`): il formato si riconosce dal template del modello con i parser di MLX-LM. Funziona con Defiant, Qwen3-MoE e Qwen4, non con Llama 8B e SmolLM2;
  - ragionamento separato dalla risposta (`reasoning_content`);
  - `max_tokens`, `stop`, `temperature`, `top_p`, `top_k`, `min_p`, `seed` e `chat_template_kwargs`.
  - `thinking_token_budget`, come in vLLM: quanti token di ragionamento concedere, poi Orion lo chiude e il modello risponde.
- Per i modelli che ragionano, `/v1/models` elenca anche `orion-<modello>-nothink`. È lo stesso modello con il ragionamento spento, utile per i compiti brevi come i titoli.
- Con `temperature` 0, il valore predefinito, la stessa richiesta dà la stessa risposta token per token.
- Sopra 0 bozza e copie restano accese: ogni token è estratto dalle probabilità del modello intero, con un caso che dipende solo dal seme e dalla posizione, e una proposta vale solo se è il token estratto (`speculative.Drawn`). Con lo stesso `seed` Qwen4 dà la stessa risposta con e senza proposte. Con gli altri modelli un arrotondamento può cambiare un'estrazione quasi pari.

## Contesto e chat piena

La conversazione cresce fino alla finestra del modello (262.144 token per Defiant, 1.048.576 per Qwen4) o allo spazio libero sull'SSD, meno 2 GiB di margine. `--context N` imposta un limite inferiore. `/v1/models` riporta il limite effettivo in `context_length`.

Oltre il limite la richiesta riceve HTTP 400 con il codice `context_length_exceeded` e il testo inglese di OpenAI, anche se chiede lo streaming. OpenCode riconosce questo codice, riassume la conversazione e prosegue. Orion non toglie messaggi da solo: il client sa quali strumenti e istruzioni servono ancora. Il riassunto lo scrive il modello e può perdere dettagli, quindi conviene tenere in un file del progetto i dati da non dimenticare.

Durante la lettura di un prompt lungo lo streaming manda un commento SSE ogni 5 secondi, che i client ignorano. Se il client si chiude, la risposta si interrompe. Una lettura già iniziata arriva in fondo e resta riutilizzabile, perché fermarla a metà costringerebbe a buttare la conversazione. Un errore durante lo streaming arriva come evento `error`.

## Riuso tra le richieste

Gli agenti rimandano tutta la conversazione a ogni richiesta. Il server tiene aperte fino a `--slots` conversazioni (2 per impostazione predefinita; con Qwen4 le conversazioni condividono pesi e cache esperti, ognuna con la sua KV) e manda ogni richiesta a quella che ha già il prefisso più lungo. Così la parte già vista non viene ricalcolata (`ssd_kv/conversation.py`). Le richieste non collegate, come il titolo di una sessione, vanno in un'altra conversazione e non cancellano quella dell'agente.

Il server lavora su una richiesta alla volta, in ordine d'arrivo, con un'eccezione (`Turns` in `ssd_kv/server.py`): una richiesta breve senza strumenti, come il titolo di OpenCode, lascia passare l'agente. Parte 3 secondi dopo una risposta finale, oppure se l'agente tace per 60 secondi dopo una chiamata di strumento, e comunque entro 240 secondi. I riassunti della conversazione sono lunghi e non aspettano. Se il client si chiude mentre attende, il posto si libera.

I template riscrivono l'apertura della risposta, per esempio `<think>`, quando la risposta diventa storia. Per questo il server salva un punto di ripresa anche alla fine dei messaggi, prima dell'apertura. Un altro punto sta alla fine dei turni conclusi, così il server può leggerli in anticipo. `usage.prompt_tokens_details.cached_tokens` riporta i token riusati. Restano in memoria solo l'ultimo punto e quello da cui la richiesta dopo riparte di solito, gli altri aspettano in un file temporaneo sul disco.

**Un passaggio per messaggio.** Fino al 30 dicembre 2026 il server attraversava il modello due volte: prima la storia, poi l'apertura della risposta. Con il formato ufficiale di Qwen4 l'apertura resta uguale nella storia, quindi ora legge tutto insieme (`Engine._stop_at`). A 131.072 token, con messaggi da 312 token, l'attesa mediana della prima parola scende da 6,05 a 5,63 s, otto prove alternate. Con messaggi da 72 token il secondo passaggio valeva 0,5 s su 3. I messaggi oltre 4.096 token mantengono il punto prima dell'apertura, perché rileggerli costerebbe molto se il client chiude prima della risposta. Il testo può cambiare in qualche parola rispetto a prima, perché la lettura in un pezzo arrotonda diversamente da quella in due: ora coincide con il riferimento.

**Lavoro fuori dal modello.** Un agente rimanda tutta la storia a ogni passo. Per Qwen4 il server conserva i token dei pezzi già convertiti (`ChatTokenizer`, al massimo 4 milioni di caratteri), i file già ripuliti per le copie e l'ultimo esame dei giri a vuoto. Tempo per messaggio, stessi token:

| Token nella chat | Prima | Ora |
|---|---|---|
| 49.000 | 0,12 s | 0,03 s |
| 137.000 | 0,35 s | 0,08 s |
| 483.000 | 1,30 s | 0,25 s |

I punti di ripresa ora condividono i numeri dei token, che arrivavano nuovi a ogni richiesta: a 480.000 token circa 70 MiB in meno per una chat con sette punti. Misure in `results/ottimizza-30dec/`.

**Fermare una chat durante la lettura.** Fino al 1 gennaio 2027 una lettura già iniziata arrivava sempre in fondo, anche se premevi stop: con una chat da 479.000 token avrebbe tenuto in coda le altre per circa mezz'ora. Ora con Qwen4 si ferma entro lo strato in corso, pochi secondi, quando un'altra chat aspetta. Se non aspetta nessuno prosegue per 30 secondi, perché gli agenti ripetono la stessa richiesta dopo un errore e così ritrovano il lavoro fatto. Le letture sotto 16.384 token finiscono comunque, e anche quelle in una chat che ha già in memoria più di quanto le resta da leggere: fermarle farebbe perdere di più.

## Quando un agente gira a vuoto

Con temperatura 0 un modello che riceve lo stesso risultato può riscrivere la stessa azione all'infinito. In una sessione di OpenCode, Qwen4 senza ragionamento ha eseguito 26 volte lo stesso script di prova, cambiando solo il numero nel nome del file, finché non è scaduto il tempo.

Nella ripetizione della prova ogni script era il precedente con una riga in più. Dalla terza azione di fila quasi uguale con un esito quasi uguale (almeno l'80% delle parole in comune in entrambi), senza messaggi dell'utente in mezzo, Orion aggiunge una riga in fondo al risultato (`mark_loops` in `ssd_kv/server.py`) e accende il ragionamento per quel passo, anche con `-nothink`. Per il confronto ignora le cifre nel comando e le durate nel risultato. Nelle sessioni registrate le altre azioni consecutive arrivano al massimo al 64%. Nel caso registrato la sola riga non bastava. Con il ragionamento il modello ha individuato la causa giusta. 
Con Hermes il ciclo era un altro: quattro modifiche diverse allo stesso file, e lo stesso test fallito ogni volta nello stesso identico modo. Per questo Orion interviene anche alla terza volta che lo stesso comando fallisce con lo stesso esito, qualunque cosa ci sia in mezzo, e suggerisce di annullare le modifiche e seguire il caso riga per riga. Durate, indirizzi di memoria e percorsi non contano. Un comando riuscito, rilanciato dopo una modifica, non fa scattare nulla.

Nella ripetizione Qwen4 rileggeva a turno gli stessi tre pezzi di un file, poi uno solo per 81 volte. Orion interviene anche quando, dalla terza volta, le ultime azioni sono tutte già fatte con gli stessi esiti. Le note che Hermes aggiunge da solo, con un contatore che cambia, non contano nel confronto.

Dal 27 dicembre 2026 interviene anche alla seconda volta che la **stessa identica modifica** di un file viene chiesta senza messaggi dell'utente in mezzo. Hermes aveva aggiunto tre volte lo stesso metodo. Ripreso da quel punto, ora Qwen4 dice che lo strumento sta creando copie e rilegge il file.

Con il ragionamento sempre acceso il ciclo è opposto. Qwen4 aveva già trovato la causa giusta, poi ha ricopiato lo stesso ragionamento di 1.446 token prima di ciascuno di altri undici file, quasi due minuti ogni volta. Una nota da sola non lo ferma: lo riscrive uguale. Senza ragionamento sceglie la stessa azione con 61 token. Quando un ragionamento di almeno 60 parole ne ripete l'80% del precedente, Orion lo spegne fino al prossimo messaggio dell'utente. Lo riaccende se poi si ripetono le azioni. Nelle sette sessioni registrate scatta solo in quella col difetto, gli altri ragionamenti arrivano al 59%.

Dal 29 dicembre 2026, **se le note non bastano Orion chiude il turno**. In una sessione vera di Hermes con Qwen4 senza ragionamento, la stessa ricerca è ripartita per quattro ore e mezza: 110 richieste, da 8.000 a 470.000 token. Le note sono scattate 24 volte e il passo di ragionamento ogni volta, ma il ragionamento era sempre lo stesso, parola per parola. Ora, alla quarta segnalazione della stessa azione, la nota chiede di scrivere all'utente cosa si è trovato e cosa manca. Se il modello prova ancora a usare uno strumento, la chiamata non parte e la risposta finisce con una riga che lo spiega. Basta un messaggio dell'utente per ripartire.

- **Perché quattro:** nelle sessioni registrate in cui l'agente ne è uscito da solo le segnalazioni sulla stessa azione sono al massimo tre, nei cicli veri da 5 a 92. Rigiocate tutte, il turno si chiude solo nei quattro cicli veri. In quello del 29 dicembre al messaggio 49 di 247.
- **Cosa non conta:** un test che continua a fallire mentre l'agente cambia il codice riceve la nota ma non chiude mai il turno.
- **Durata e numero di esecuzione** che Hermes scrive in ogni risultato ora sono ignorati nel confronto. Prima bastavano a far sembrare nuovo un risultato identico.

Dal 31 dicembre 2026 Orion riconosce anche le **verifiche che vanno tutte bene e non finiscono mai**. Finito un sito, Qwen4 lo aveva esaminato 48 volte in 20 minuti, ogni volta in modo un po' diverso, senza cambiare nulla. Ora ogni 8 verifiche superate dopo l'ultima modifica di un file il risultato lo dice, e alla ventiquattresima il turno si chiude con il resoconto. Non contano le verifiche fallite, né quelle prima di qualunque modifica. Un comando che scrive file fa ripartire il conto.

Dal 1° gennaio 2027 riconosce anche **lo stesso programma riscritto con il numero successivo nel nome**. In un'analisi di vendite Qwen4 aveva già scritto i suoi numeri, sbagliati perché contava anche ordini annullati e resi, poi ha scritto, eseguito e cercato lo stesso script da `debug3.py` a `debug19.py`, fino al limite di 70 passi, senza scrivere la relazione. Le tre azioni si alternavano e il nome cambiava sempre, quindi nessuna risultava già fatta. Ora il numero in fondo a un nome non conta. I numeri da soli, come le righe da leggere, contano ancora. Rifatto dal vivo, lo stesso lavoro si chiude dopo 32 passi e 532 secondi invece di 70 e 844, con un resoconto che avverte che due conteggi non coincidono e che la relazione manca. L'errore nei conti resta: il controllo ferma il giro a vuoto, non corregge il ragionamento. Su 346 sessioni registrate cambiano solo quella e un'altra, anche lei un giro a vuoto.

### Controllare una pagina senza vederla

Il modello, come lo usa Orion, non vede le immagini. Se un programma ne manda una, l'errore indica il comando da usare:

```bash
python3 ssd_kv/look.py PAGINA.html
```

Apre la pagina in Chrome nascosto, da computer e da telefono, in chiaro e in scuro, e in circa 3 secondi dice a parole che cosa non va: testo poco leggibile, elementi attaccati o sovrapposti, stili persi, pagina più larga dello schermo, titoli coperti, immagini deformate, errori dello script. Poi elenca che cosa c'è e dove. Accetta anche un indirizzo web. Serve Chrome, Chromium, Edge o Brave. **Misura, non giudica:** non sa dire se la pagina è bella.

Tutto dipende solo dalla cronologia, quindi la conversazione salvata resta riutilizzabile. Le altre richieste non cambiano.

## Immagini

Con Qwen4 il server accetta immagini nei messaggi (`image_url`), se in `.models/qwen4-vision/` c'è il file per la vista: [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), 614 MB, Apache 2.0. Senza quel file risponde con un errore, come prima.

- **Si carica solo quando serve.** L'immagine diventa una serie di vettori, uno ogni 32×32 pixel e al massimo 1.536, poi il pezzo per la vista esce dalla memoria. Codice e riferimenti in `ssd_kv/sight.py`.
- **La chat prosegue come sempre.** Ogni pezzo d'immagine ha un numero ricavato dai pixel, quindi il riuso funziona anche qui: una seconda domanda sulla stessa schermata ha richiesto 1,0 s.
- **Niente scaricamenti.** L'immagine deve stare nel messaggio (`data:image/...;base64,...`). Gli indirizzi web vengono rifiutati.
- **Limite.** Le chat con immagini riprese dal disco conservano la lettura già fatta. Se però serve rileggere un'immagine che il server non ha più, il client deve rimandarla.

| Prova del 31 dicembre 2026, M4 24 GiB | Esito |
|---|---|
| 12 domande su forme, tabelle, testo piccolo, grafico, errore a schermo, due immagini | 12 contenuti giusti, uno scritto in francese |
| Prima parola, immagine da 364–1.232 pezzi | 4–10 s |
| Prima parola, immagine da 1.496 pezzi | 12,3 s |
| Picco dell'intero processo | 7,44 GiB |
| Chat di sole parole | stessi bit di prima |

## Qwen4: formato di chat e quanto ragiona

Dal 30 dicembre 2026 Qwen4 riceve i messaggi nel formato con cui è stato addestrato (`ssd_kv/qwen4_chat.py`, regole di `encoding_qwen4.py` di Qwen). Prima Orion usava quello di Qwen3.5. [Confronto e fonti](qwen4-formato.md#esito-del-30-dicembre-2026).

| Il programma chiede (`reasoning_effort`) | Qwen4 riceve |
|---|---|
| niente, `low`, `minimal`, `medium` | `low`, il predefinito di Orion |
| `high` | `high` |
| `xhigh`, `max` | `xhigh` |
| `off`, `none`, oppure `orion-qwen4-nothink` | `off` |

Qwen4 non ha un livello intermedio. `medium` è il valore che Hermes manda se nessuno lo cambia, per questo segue il predefinito di Orion. Il predefinito di Qwen è `high`.

I ragionamenti dei turni passati restano nella conversazione se il programma li rimanda, come fanno Hermes e OpenCode. Un nuovo messaggio quindi non fa più rileggere il turno prima. Le conversazioni salvate con il vecchio formato si rileggono una volta.

Un file che contiene `</parameter>` ora viene scritto intero. Prima il testo si fermava lì, senza avviso.

**Argomenti con il tipo giusto (1 gennaio 2027).** Molti strumenti, compresi quelli MCP, dichiarano un parametro come «numero oppure vuoto» (`anyOf`, `$ref`, elenchi di valori). Prima il numero arrivava all'agente come testo, e poteva essere rifiutato. Ora `_typed` in `server.py` ricava il tipo. Se il modello scrive un valore sbagliato, per esempio «dieci» dove serve un numero, la chiamata arriva lo stesso com'è scritta: l'agente la rifiuta e il modello può correggersi. Prima spariva e il turno finiva senza spiegazioni. Su 1.602 chiamate registrate nelle nostre prove non cambia nulla.

## Ragionamenti che non finiscono

Con il ragionamento acceso Qwen4 a volte ricontrolla la stessa bozza fino al limite di token, e la risposta non arriva. Dal 30 dicembre 2026 Orion chiude il ragionamento (`ssd_kv/brake.py`) in due casi:

- **si ripete:** almeno il 70% degli ultimi 512 token era già stato scritto, in sequenze di 16;
- **resta solo lo spazio per la risposta:** un quarto del limite, al massimo 4.096 token.

**Se il programma non indica un limite**, come fa Hermes, la risposta può arrivare a 16.384 token, di cui al massimo 2.048 di ragionamento, 4.096 se chiede «high» o «xhigh». Fino al 30 dicembre 2026 erano 4.096 in tutto: un file oltre circa 12 KB restava a metà. `max_tokens` e `thinking_token_budget` valgono come prima.

Scrive soltanto `</think>` e il modello risponde con ciò che ha pensato. **Un ragionamento che finisce da solo non viene toccato**: stessi token di prima. `--no-brake` lo spegne. Vale per Qwen4, l'unico modello su cui è stato misurato; con gli altri si usa `thinking_token_budget`.

Prova su 160 domande mai usate prima (40 ciascuna da MMLU-Pro, GSM8K, HumanEval e IFEval), con regole scritte prima dei risultati e lo stesso limite di token con e senza:

| Formato di chat e ragionamento | Giuste senza freno | Giuste con il freno | Perse | Volte in cui scatta |
|---|---|---|---|---|
| di Qwen3.5, usato fino al 30 dicembre | 133 | 146 | 0 | 25 |
| **ufficiale, «low», predefinito** | 144 | 146 | 0 | 4 |
| ufficiale, «high» | 146 | 150 | 0 | 5 |
| ufficiale, «xhigh» | 145 | 149 | 0 | 7 |

- **Chiusura scelta su altre domande:** il solo `</think>` ne ha recuperate più della frase consigliata da Qwen per Qwen3 («Considering the limited time by the user…»), 25 giuste contro 23 su 35.
- **Agenti:** nei 24 compiti con strumenti, limite di 8.192 token, con il vecchio formato sarebbe scattato in un ragionamento su 148, che aveva esaurito il limite senza dare una risposta. Con il formato ufficiale mai.
- **Risposte incomplete:** nessuna delle 41 ottenute con il freno si ferma a metà. Con «low» 2 delle 4 sono giuste, con il vecchio formato 20 su 25. Le altre sono complete ma sbagliate, e senza freno erano sbagliate comunque.

## Testo già presente

Con temperatura 0, quando le ultime parole generate compaiono già nella conversazione, Orion propone ciò che le seguiva e lo verifica in un solo passaggio (`Conversation.generate`, `LookupSpeculator`). I token restano quelli della generazione normale. Attivo con Defiant, Llama 8B, SmolLM2 e [Qwen4](qwen4.md#verifica-di-più-token), e con Muse-Glimmer insieme a DFlash. `--no-drafts` lo spegne, anche nella chat `ssd_kv.document`. Non è attivo con Qwen3 30B, non misurato.

| Prova del 22 dicembre 2026, M4 24 GiB | Normale | Con proposte | Token identici |
|---|---:|---:|---|
| Defiant, riscrivere un file, 963 token di prompt | 10,3 tok/s | 82,8 | 200/200 |
| Defiant, riscrivere un file, 30.963 token di prompt | 4,6 | 33,5 | 150/150 |
| Llama 8B, riscrivere un file | 18,1 | 122,3 | 200/200 |
| Llama 8B, citare un documento | 13,4 | 51,8 | 200/200 |
| Defiant, racconto nuovo, circa 20.000 token | 7,4 | 7,7 | 60/60 |
| Defiant, 12 richieste reali di OpenCode rieseguite | 8,2 | 10,1 | 12/12 richieste |
| Qwen4, riscrivere un file | 6,2 | 13,3 | 120/120 |
| Qwen4, 9 richieste reali di OpenCode rieseguite | 7,0 | 7,8 | 9/9 richieste |
| Le stesse con il [modello ausiliario DFlash-2](qwen4.md#modello-ausiliario-dflash-2) | 6,8–7,0 | 8,6–8,8 | 9/9 richieste |

I primi casi sono favorevoli per costruzione. Il guadagno atteso con un agente è quello delle richieste reali. Dati in `results/lookup-22dec/` e `results/agente-22dec/`.

## Prompt di sistema su disco

Il prompt di sistema di un agente, con la descrizione degli strumenti, è uguale in ogni sessione: per OpenCode circa 9.300 token. Il server lo salva su disco la prima volta e alle sessioni successive lo rilegge, anche dopo un riavvio, invece di ricalcolarlo. Usa le stesse istantanee dei documenti salvati (`ssd_kv/persistence.py`).

- Il confine è la fine dei messaggi di sistema e degli strumenti, ricavata dal template: si rende il prompt di sistema seguito da un messaggio utente segnaposto e si prende il testo fino al segnaposto. Se quei token non sono l'inizio esatto del prompt, non si salva nulla.
- Si salvano solo prompt di sistema di almeno `--prefix-min` token (256, prima 1.024): così anche le istruzioni per il titolo si leggono una volta sola. Le richieste senza prompt di sistema non cambiano.
- Con il salvataggio attivo il prompt viene sempre elaborato in due pezzi (il primo può a sua volta riprendere da una parte comune, vedi sotto), il prompt di sistema e il resto, sia quando l'istantanea esiste sia quando va creata. Per questo la risposta con il prompt riletto dal disco è identica bit a bit a quella con il prompt calcolato. Rispetto a un unico prefill possono cambiare gli ultimi bit, come per i documenti salvati.
- La cartella predefinita è `~/Library/Caches/Orion/prefixes` (privata, 0700), condivisa con `ssd_kv.document` e limitata a 24 GiB: oltre si eliminano le copie usate meno di recente. `--prefix-cache CARTELLA` la cambia, `--no-prefix-cache` spegne il salvataggio.
- La chiave comprende i token, il modello e la configurazione della KV. Se cambia uno dei tre, si crea una nuova copia.
- Nelle statistiche, `prefix` vale `created` alla prima lettura, `hit` quando il prompt arriva dal disco e `shared` quando ne arriva solo la parte comune.

### Cartelle nuove

Il prompt di OpenCode cambia tra una cartella e l'altra solo verso la fine: le istruzioni del progetto (`Instructions from:`), poi cartella e data. Dal 24 dicembre 2026 Orion salva anche le parti comuni prima di quei punti (`_openings` in `ssd_kv/server.py`) e in una cartella nuova, o in un giorno nuovo, legge solo il resto. La lettura prosegue la stessa passata da un confine di blocco (`extend`, `can_extend`, `grid` in `Session` e `Qwen4`), quindi i bit sono quelli di una lettura unica: verificato su logits, stato e 12 passi successivi con Defiant e Qwen4, sui logits e i passi successivi con Llama 8B e Qwen3 30B.

| Prima parola, prompt di circa 9.480 token, una prova per caso | Qwen4 | Defiant |
|---|---:|---:|
| Senza parti comuni | 53,0 s | 45,0 s |
| Prima volta in assoluto, con il salvataggio | 68,6–69,8 s | 48,9–50,3 s |
| Altra cartella | 12,8 s | 3,7 s |
| Progetto con un proprio `AGENTS.md` | 27,0 s | 9,3 s |
| Stessa cartella | 4,2 s | 1,8 s |

I primi 60 token (27 con Qwen4, risposta completa) sono identici nelle prove con lo stesso prompt. Le tre cartelle insieme occupano 1,2 GB con Qwen4 e 2,0 GB con Defiant, entro il limite di 24 GiB. Dati in `results/cartelle-24dec/`.

Dal 25 dicembre 2026 vale anche per Hermes Agent, che intesta le stesse parti in altro modo (`# Project Context`, `Conversation started:`). Le istruzioni arrivano al modello intere. Qwen4, server riavviato a ogni caso, risposta completa, una prova per caso, risposte identiche:

| Chat nuova di Hermes, in ordine | Prima | Ora |
|---|---:|---:|
| Progetto con istruzioni, prima volta in assoluto, 16.449 token | 70,7 s | 78,9 s |
| Istruzioni del progetto cambiate in fondo | 15,8 s | 15,5 s |
| Altro progetto, 16.488 token | 70,4 s | 36,9 s |
| Cartella senza istruzioni, 11.661 token | 53,2 s | 12,5 s |

Una chat nuova nella stessa cartella e nello stesso giorno risponde in 3,7 s, in un'altra cartella o in un altro giorno in circa 12, come prima. La prima volta costa circa 8 s in più, per salvare le parti comuni. Script in `results/brevi-25dec/` (`hermes_nuove.py`).

## OpenCode

`Avvia Orion.command` usa la configurazione [scripts/opencode.json](../scripts/opencode.json) tramite `OPENCODE_CONFIG`, senza modificare quella personale. Con Qwen4 parte dal modello senza ragionamento (`ORION_MODE=-nothink`). Le istruzioni aggiuntive si leggono da `~/Library/Caches/Orion/opencode.md`, che l'avvio copia ogni volta: a mano serve prima `cp scripts/opencode-orion.md ~/Library/Caches/Orion/opencode.md`. Con il server sulla porta 8080:

```sh
ORION_PORT=8080 ORION_MODEL=orion-defiant OPENCODE_CONFIG="$PWD/scripts/opencode.json" opencode CARTELLA
```

Lì il limite dichiarato è 65.536 token: OpenCode riassume prima di raggiungerlo. Un valore più alto rimanda il riassunto ma rallenta ogni parola generata. Per usare Orion in modo stabile aggiungi il provider in `~/.config/opencode/opencode.json` oppure in un `opencode.json` di progetto:

```json
{
  "small_model": "orion/orion-defiant-nothink",
  "provider": {
    "orion": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Orion (locale)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "orion-defiant": { "name": "Defiant 9B via Orion", "tool_call": true, "reasoning": true,
                           "limit": { "context": 32768, "output": 4096 } },
        "orion-defiant-nothink": { "name": "Defiant 9B senza ragionamento", "tool_call": true,
                                   "limit": { "context": 32768, "output": 4096 } }
      }
    }
  }
}
```

Poi `opencode run -m orion/orion-defiant "..."` oppure scegli il modello nell'interfaccia.

`small_model` serve per i titoli delle sessioni. Senza, OpenCode li chiede al modello principale con il ragionamento acceso: nella prima prova Defiant ha ragionato per 3.399 token (318 s) su un titolo.

## Hermes Agent

[Hermes Agent](https://hermes-agent.nousresearch.com/docs/integrations/providers) di Nous Research accetta un server compatibile con OpenAI. Chiede almeno 64.000 token di contesto: vanno bene Qwen4 e Defiant, non Muse-Glimmer.

Installazione dallo script ufficiale, senza browser automatico, controllo del computer e servizio in background (3,2 GB in `~/.hermes`):

```sh
curl -fsSL https://hermesagent.com/install.sh | bash -s -- --skip-browser --skip-computer-use --no-gateway-service --skip-setup
```

Poi apri `Avvia Orion.command`, scegli Qwen4 o Defiant e la voce «Hermes Agent su una cartella». Per usare `hermes` da un Terminale qualsiasi, con il server di Orion già aperto sulla porta 8080, in `~/.hermes/config.yaml`:

```yaml
model:
  provider: custom
  base_url: http://127.0.0.1:8080/v1
  default: orion-qwen4-nothink   # oppure orion-qwen4, orion-defiant
auth:
  adopt_external_logins: false   # non usa gli accessi di Codex e Claude Code
```

**App desktop, con tutti i modelli.** Apri `Avvia Hermes.command`: apre l'app e un solo indirizzo di Orion che elenca Qwen4 e Defiant, con e senza ragionamento. Scegli il modello dentro Hermes, il cambio avviene al messaggio successivo (`ssd_kv/hub.py`, 28 dicembre 2026).

- In memoria c'è un modello alla volta. Il server precedente salva le conversazioni e si chiude prima che parta l'altro.
- Una risposta in corso non viene mai interrotta. Se un agente sta usando uno strumento, l'altro modello aspetta fino a 60 secondi, e comunque non più di 240 più la risposta in corso.
- Dopo 30 minuti senza richieste la memoria del modello si libera (`--unload-minutes`, 0 = mai). Al messaggio successivo si ricarica.
- Llama 8B non usa strumenti, Qwen3 MoE (40.960 token) e Muse-Glimmer (32.768) non arrivano al minimo di Hermes: per questo non compaiono.
- Hermes conserva l'elenco fino a un'ora: se mancano dei modelli, aggiornalo dal selettore.

Provato con server finti: elenco, cambio, attese, chiusura (`tests/test_hub.py`). Provato anche con i modelli veri il 30 dicembre 2026, Qwen4 → Defiant → Qwen4 con un testo di circa 550 token: 10–13 s dalla richiesta alla risposta finita, caricamento compreso. Mai due modelli in memoria insieme, e al ritorno la chat riprende con 582 token su 615 già letti. Il selettore dentro l'app di Hermes non è stato provato. Senza Hermes: `.venv/bin/python -m ssd_kv.hub`.

**Installare l'app desktop.** Il pacchetto per Mac con Apple Silicon è su [hermesagent.com/desktop](https://hermesagent.com/desktop): apri il DMG e copia `Hermes Agent.app` in Applicazioni (2,4 GB). Usa la stessa configurazione, le stesse conversazioni e la stessa memoria del Terminale, quindi basta il file qui sopra. La voce «Hermes Agent, app desktop» di `Avvia Orion.command` apre il server sulla porta 8080, imposta il modello scelto e apre l'app. Se Hermes è collegato a un altro fornitore, l'avvio non lo cambia. Provata con l'app 1.1.1 e Qwen4: due domande passate dal servizio condiviso con l'app, compresa la lettura di un file sulla Scrivania. La finestra dell'app non è stata usata a mano.

**Due versioni di Hermes.** L'app contiene una sua copia di Hermes e si aggiorna da sola, separata dal comando del Terminale. Se trova acceso il servizio di un'altra versione lo chiude e prova a riavviarlo, e può restare ferma su «loading». Dal 1 gennaio 2027 `Avvia Hermes.command` usa la versione dell'app. A ogni apertura confronta la versione del servizio acceso con quella dell'app e, se l'app si è aggiornata, lo sostituisce. Mentre la finestra del Terminale è aperta, se il servizio sparisce per più di mezzo minuto lo rimette.

Se apri l'app da sola, macOS può tenere in attesa il suo servizio e la finestra resta su «loading». Anche quando parte, deve chiedere un permesso per le cartelle in Scrivania, Documenti e Download: finché nessuno risponde, la chat resta ferma senza errori. `Avvia Orion.command` avvia il servizio con i permessi del Terminale, sostituendo quello dell'app se è già aperta, e lo chiude con quella finestra.

**Con Qwen4 su una copia di questo progetto**, 25 dicembre 2026, una prova per versione (`results/lunga-25dec/hermes*`):

| Compito | Prima e seconda prova | Terza, dopo le correzioni |
|---|---|---|
| Trovare un bug nel codice partendo dai test falliti | non risolto in 1.800 e 2.700 s, 41 e 137 richieste | risolto in 2.223 s, la modifica giusta di una riga |
| Scrivere uno script con i suoi test | non provato | 210 s, 4 test superati, più un'opzione non richiesta |

Tutte le richieste sono arrivate in fondo, fino a 80.000 token. Fra la seconda e la terza prova sono cambiati il riconoscimento dei [giri a vuoto](#quando-un-agente-gira-a-vuoto) e la lettura dei [messaggi brevi](qwen4.md#messaggi-brevi-in-una-chat-aperta). Una sola riuscita non garantisce le successive. La prima lettura delle istruzioni di Hermes richiede circa un minuto, [le chat successive molto meno](#cartelle-nuove).

Hermes manda 19 strumenti e circa 48.000 caratteri di istruzioni. Il contesto lo legge da `/v1/models`.

**Con le ottimizzazioni del 25 e 26 dicembre**, stessi due compiti dal vivo: 192 e 1.065 s, codice corretto. Il secondo non si confronta con i 2.223 s di prima, perché Hermes ha preso una strada più corta (33 richieste invece di 41, metà del testo). Il confronto vero rigioca le stesse richieste con il codice del 25 dicembre, prima dei messaggi brevi, e con quello nuovo (`results/scrittura-26dec/rigioca.py`, dati in `results/lunga-25dec/hermes4/`):

| Stesse richieste, risposte identiche fra le versioni | Prima | Ora |
|---|---:|---:|
| Passi 1–17, due prove alternate | 444 e 444 s | 424 e 422 s (−5%) |
| di cui 2–5, messaggi brevi e scrittura | 97 e 97 s | 82 e 81 s (−16%) |
| di cui 8–17, file da 1.400–6.200 token | 225 e 226 s | 226 e 226 s |
| Passi 25–33, molta scrittura, una prova | 667 s | 621 s (−7%) |

Con la [lettura dei file](qwen4.md#file-letti-in-una-chat-aperta) del 26 dicembre anche i passi 8–17 scendono, da 232 a 185 s (−20%): 12–29 s l'uno invece di 16–33, stesse risposte. Una prova per versione, ripartendo dal passo 7 (`results/file-26dec/rigioca.py`). Gli altri passi non sono stati rigiocati. I passi 25–33 ripartono da una lettura unica di 49.498 token, quindi il testo può differire da quello dal vivo: gli ultimi bit dipendono da come il prompt è diviso.

**Con la [GPU senza fermate](qwen4.md#gpu-senza-fermate-27-dicembre-2026) del 27 dicembre**, richieste registrate, risposte identiche fra le versioni, prima lettura esclusa (`results/bozza-27dec/rigioca.py`):

| | 26 dicembre | 27 dicembre | 27 dicembre, [bozza Inco AI](qwen4.md#la-bozza-riaddestrata-da-inco-ai-provata-e-scartata) |
|---|---:|---:|---:|
| Passi 2–7, due prove per versione | 93 e 94 s | 94 e 85 s | 97 e 86 s |
| Passi 1–7, scrittura | 14,6 e 14,5 tok/s | 15,0 e 16,8 | 14,9 e 16,7 |
| Passi 19–21, contesto oltre 44.000 token | 113 s, una prova | 107 e 109 s | 107 e 111 s |
| Passi 18–21, scrittura | 13,3 tok/s | 13,6 e 12,9 | 13,8 e 13,3 |

Il guadagno è molto più piccolo che nelle chat: circa il 10% in scrittura nei passi brevi, nessuno misurabile in quelli lunghi. Hermes riscrive molto testo già presente, e lì Orion verifica più di tre token insieme.

Dal vivo, stessi due compiti: 150 e 1.353 s, 34 richieste senza errori fino a 60.109 token, 13.797 token scritti a 14,5 al secondo. L'errore è trovato e corretto, i 14 test dei due compiti passano. Due difetti nel lavoro di Qwen4: ha lasciato nel file tre copie inutili di un metodo, e non ha detto che nella suite completa 3 test fallivano (almeno due perché la copia di prova non ha i modelli). Non dipendono dalla versione del motore: rifacendo le prime 23 richieste dall'inizio con quello del 26 dicembre, ogni risposta ha lo stesso numero di token di quella dal vivo, e i passi con le copie, rigiocati con entrambi, danno lo stesso testo.

Con macOS 27 e il Mac sotto carico, `hermes` da solo può fermarsi con «Gateway starting: deadline»: launchd rimanda l'avvio del suo processo di servizio. L'avvio di Orion lo fa partire direttamente, anche per l'app desktop. Dal Terminale basta aprire prima `hermes gateway run --quiet --idle-exit --sessions-only` in un'altra finestra.

### Ragionamento spento o acceso, 27 dicembre 2026

Stessi due compiti dal vivo, limite di 25 minuti per compito. Hermes può prendere strade diverse a ogni prova, e qui c'è una prova per riga.

| Prova | Script con test | Correggere un errore |
|---|---:|---|
| Mattina, senza ragionamento | 150 s | 1.353 s, corretto, tre copie inutili di un metodo |
| Senza ragionamento, regola sulle modifiche ripetute | 150 s | non finito: ha letto quasi tutto il progetto, la regola non è scattata |
| Ragionamento acceso | 448 s | non finito: ragionamento ricopiato undici volte |
| Ragionamento acceso, tutte le modifiche del giorno | 544 s | 1.482 s, corretto: una parola cambiata, nessuna copia inutile |

L'ultima è la correzione più pulita, ma la regola sul ragionamento ricopiato lì non è scattata: **non si può dire che il merito sia suo**. Con il ragionamento il compito facile dura circa tre volte tanto. Consiglio: `-nothink` per i compiti semplici, ragionamento per gli errori difficili.

### Testo nuovo in una chat di 50.000 token, 27 dicembre 2026

Hermes Agent in locale, Qwen4 con DFlash-2, M4 da 24 GiB e budget di 8 GiB. Una chat di tre turni con cinque documenti interi e 19 strumenti disponibili, senza chiamate agli strumenti. Le stesse richieste sono state riprodotte sul motore precedente e con tutte le modifiche attive. Il tempo di scrittura esclude la lettura del contesto.

| Token in ingresso | Token scritti | Prima (token/s) | Dopo (token/s) |
|---:|---:|---:|---:|
| 50.054 | 277 | 12,21 | 13,10 |
| 50.395 | 277 | 12,91 | 13,06 |
| 50.718 | 205 | 12,83 | 13,14 |
| Totale | 759 | 12,62 | 13,10 |

Tutti i 759 token coincidono. DFlash-2 calcola prima tre posizioni oltre al token iniziale. Se conviene proseguire, ricalcola il blocco causale completo e valuta la coda. Qwen4 verifica ogni proposta. Insieme alla nuova gestione della memoria e dei punti di ripresa, la scrittura ha richiesto 57,96 s contro 60,13 s. Le proposte dirette accettate sono passate da 224 su 327 a 227 su 333 (68,50% → 68,17%). Una singola sessione non basta per generalizzare il guadagno. Il primo turno, inclusa la lettura a freddo, ha richiesto 198,5 s contro 203,2 s sul server.

## Claude Code e Codex

Dal 1 gennaio 2027 il server parla anche i loro formati (`ssd_kv/dialects.py`): `POST /v1/messages` per Claude Code e `POST /v1/responses` per Codex. Motore, conversazioni salvate e controlli sono gli stessi. Apri il server da `Avvia Orion.command`, oppure `.venv/bin/python -m ssd_kv.hub`, poi dal Terminale, nella cartella del progetto:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=orion ANTHROPIC_MODEL=orion-qwen4 \
  CLAUDE_CODE_EFFORT_LEVEL=low claude
```

```sh
codex -m orion-qwen4 -c model_provider=orion \
  -c 'model_providers.orion={name="Orion",base_url="http://127.0.0.1:8080/v1",wire_api="responses"}'
```

Valgono solo per quel comando: le tue impostazioni non cambiano.

- **Ragionamento.** Claude Code chiede da solo un livello alto. `CLAUDE_CODE_EFFORT_LEVEL=low` è il livello che abbiamo misurato con Qwen4. Il ragionamento torna a Orion con la richiesta dopo, altrimenti ogni turno andrebbe riletto.
- **Limite.** I due formati hanno sempre un limite di parole, scelto dal programma. Con Qwen4 il ragionamento si ferma comunque a 2.048 token (4.096 con «high»).
- **Titoli e riassunti.** Claude Code li chiede a un modello più piccolo di Anthropic: il centralino li fa scrivere al modello già in memoria.
- **Provati con Qwen4** il 1 gennaio 2027, Claude Code 2.1.358 e Codex 0.180.0-alpha.5.1, impostazioni separate, un progetto di due file con due difetti. Una prova ciascuno:

| | Claude Code | Codex |
|---|---:|---:|
| Istruzioni iniziali del programma | 11.873 token | 9.198 token |
| Difetti trovati e corretti, controlli nascosti | 5 su 5, in 132 s | 5 su 5, in 75 s |
| Prima richiesta, istruzioni mai lette | 48 s | 38 s |
| Prima richiesta di una sessione dopo | 16 s | 9 s |
| Passi successivi | 7–30 s | 6–20 s |

Non provati: progetti grandi, sottoagenti, immagini.

- **Non disponibili:** ricerca sul web e altri strumenti che girano sui server di Anthropic e OpenAI, il conteggio dei token (`count_tokens`, facoltativo) e `previous_response_id`.

## Unsloth Studio

Da Impostazioni → Connections → Add Provider scegli un endpoint compatibile OpenAI, con indirizzo `http://127.0.0.1:8080/v1` e una chiave qualsiasi (vedi la [guida di Unsloth](https://unsloth.ai/docs/integrations/connections)). Questo passaggio non è stato provato nell'app.

## Sicurezza

Il server ascolta solo su `127.0.0.1`. Per aprirlo ad altri dispositivi servono `--host` e `--api-key` insieme, e i client devono mandare `Authorization: Bearer CHIAVE`. Dal 24 dicembre 2026 le conversazioni restano in due cartelle private di questo Mac, non cifrate, per riprenderle e collegarle: [cosa contengono, come spegnerle e dimenticare](memoria.md). Con un `--host` aperto ad altri dispositivi il collegamento fra le chat è spento, perché mescolerebbe quelle di persone diverse. I log non contengono testi: `--stats` scrive su stderr una riga per richiesta con soli numeri: token del prompt, token riusati, token generati, secondi e numero di chiamate di strumenti.

## Misure (20/12/2026, Defiant 9B, M4 24 GiB)

OpenCode 2.2 in un progetto di prova, con il compito "Leggi il file frutta.txt e dimmi quante righe contiene e qual è l'ultima". La risposta è corretta: 4 righe, l'ultima è kiwi.

| | prima versione | con conversazioni separate, punto prima dell'apertura e `small_model` |
|---|---:|---:|
| titolo | 318,5 s (3.399 token di ragionamento) | 3,1 s |
| richiesta dell'agente (9–12K token di prompt) | 63,9 s | 48,7 s |
| richiesta con il risultato dello strumento | 64,6 s, 0 token riusati | 18,1 s, 9.279 riusati su 11.726 |
| **totale** | **7 min 30 s** | **1 min 10 s** |

Chiamata di strumento diretta (meteo con un parametro): Defiant 3,9 s, Qwen3-MoE 12,1 s, Qwen4 16,2 s. La risposta dopo il risultato riusa tutto il prompt precedente.

**Qwen4 35B (21/12/2026, `--memory-gib 12`)**, stesso compito, risposta corretta. Dati in `results/server-20dec/stats-qwen4-oc*.log`.

| | una conversazione, un token alla volta | due conversazioni, continuazione a blocchi |
|---|---:|---:|
| richiesta dell'agente (9.287 token) | 68,8 s | 66,4 s |
| titolo (`small_model` `-nothink`) | 12,4 s, cancella la conversazione dell'agente | 12,4 s, in un'altra conversazione |
| risultato dello strumento (11.729 token) | 76,3 s, rilettura da zero | **39,2 s**, 9.282 riusati |
| **totale** | **2 min 38 s** | **1 min 59 s** |

Con un token alla volta i 2.447 token nuovi sarebbero costati circa 8 minuti (0,2 s per token).

**Prompt di sistema su disco (21/12/2026, Qwen4)**: stesso compito, server riavviato fra le prove. Dati in `results/prefix-21dec/` (`run.sh`, `stats-*.log`, `answer-*.txt`). Istantanea di 119 MiB per 9.259 token.

| | prima sessione (`created`) | dopo il riavvio (`hit`) |
|---|---:|---:|
| richiesta dell'agente (9.281 token) | 66,8 s / 71,6 s | **20,5 s** |
| titolo | 14,8 s / 13,9 s | 13,9 s |
| risultato dello strumento (11.713 token, 508 generati) | 209,7 s / 80,4 s | 120,7 s |

**Defiant 9B**, stessa prova (`run-defiant.sh`, `defiant-*`), istantanea di 355 MiB:

| | prima sessione (`created`) | dopo il riavvio (`hit`) |
|---|---:|---:|
| richiesta dell'agente (9.282 token) | 52,5 s | **7,6 s** |
| titolo | 3,3 s | 3,2 s |
| risultato dello strumento (11.724 token) | 18,3 s | 18,2 s |
| **totale OpenCode** | 1 min 15 s | **30 s** |

Con Qwen4 le tre risposte di OpenCode sono identiche byte per byte ("4 righe, l'ultima è kiwi"), con gli stessi token generati in ogni richiesta; con Defiant anche le due risposte sono identiche byte per byte. I tempi dell'ultima richiesta variano molto fra prove uguali (80–210 s), con 8–10 GB di swap in uso sul Mac. Con i due pezzi la risposta finale ragiona più a lungo che nella prova precedente (508 token contro 143): sono arrotondamenti diversi, con la stessa risposta.

Dopo il primo prompt Qwen4 elabora il testo nuovo come la prima lettura, a blocchi, rileggendo dalla cache la KV già scritta. Ogni passata espande in FP16 quasi tutti gli esperti di ogni strato: circa 35 s fissi a qualunque lunghezza (`results/qwen4-chunk-21dec/sizes.log`). Sotto i 192 token (`CHUNK_MIN`) si usano in automatico le operazioni del passo singolo, [uno strato alla volta](qwen4.md#messaggi-brevi-in-una-chat-aperta). La stessa continuazione ripetuta dà gli stessi bit, e due conversazioni alternate danno gli stessi bit delle esecuzioni separate (`check.py`, `siblings.py`). Un unico prefill di tutta la storia usa altri confini e può differire negli ultimi bit, come già per i documenti salvati.

## Prove del 22 dicembre 2026

Defiant 9B con OpenCode 2.2, M4 24 GiB, 10,8 GB di swap già in uso alla fine della prova lunga (`results/server-22dec/`). Una prova per caso.

- **Sessione lunga:** correzione di un programma, test eseguito, cinque documenti letti, contesto fino a 54.354 token. Un documento in 75–143 s, salvo l'ultimo (371 s, compreso il riassunto di OpenCode). Dopo il riassunto la sessione è proseguita da circa 11.000 token.
- **Contesto pieno** (`--context 16000`, limite più alto dichiarato a OpenCode): due errori `context_length_exceeded`, due riassunti automatici, tutte le richieste completate.
- **Client chiuso durante la lettura:** il server ha risposto correttamente alla richiesta successiva.
- **Richieste insieme, server ucciso, memoria occupata** (`results/affidabilita-22dec/stress.py`): quattro richieste simultanee corrette, stessa risposta dopo `kill -9` e riavvio, stesso testo con altri 4 GiB occupati da un programma attivo.
- **Compito di programmazione** in tre passaggi con OpenCode, sei controlli nascosti all'agente: 6/6 con Defiant (circa 8–13 minuti) e con Qwen4 (circa 19).
- **Progetto reale con Qwen4 e DFlash-2** (23 dicembre 2026, 12 GiB, `results/opencode-qwen4-23dec/`): OpenCode su una copia di questo repository, fino a 40.387 token di prompt, nessun errore del server. Una prova per caso, esiti controllati a mano.

  | Compito | `orion-qwen4` | `orion-qwen4-nothink` |
  |---|---:|---:|
  | Aggiungere `--no-drafts` alla chat, eseguire i test | 24 min 43 s, corretto | 7 min 34 s, corretto |
  | Aggiornare la documentazione, test, resoconto | 6 min 6 s, corretto | 3 min 30 s, corretto |
  | Otto domande e risposte da due documenti | 24 min 55 s, numeri tutti presenti nelle fonti | 16 min 16 s, numeri tutti presenti nelle fonti |

  Il tempo dipende da quanto il modello scrive. Nel terzo compito con ragionamento 16 minuti sono andati in una richiesta che si è ripetuta fino al limite di 8.192 token. La modifica alla chat scritta dall'agente è quella ora nel progetto.
- **Tempi dei messaggi semplici** con `orion-qwen4-nothink` (23 dicembre 2026, `opencode run`, cartella con un solo file, una prova per caso, `results/avvio-23dec/`). Server pronto in 6 s.

  | Messaggio | Cartella nuova, prima → dopo | Cartella già usata, prima → dopo |
  |---|---:|---:|
  | «ciao» | 57 → 52 s | 10 → 5 s |
  | «Come stai?» | 28 → 6 s | 27 → 7 s |
  | «Leggi note.txt e dimmi di che colore è il progetto» | 47 → 29 s | 46 → 30 s |

  Contano il titolo servito dopo l'agente e le istruzioni di [scripts/opencode-orion.md](../scripts/opencode-orion.md): risposta diretta ai saluti e percorsi relativi. Vietare a Qwen4 ogni frase introduttiva era più veloce ma peggiore: cercava i file in cartelle inventate. L'avvio copia le istruzioni in `~/Library/Caches/Orion/opencode.md`, perché OpenCode ne mostra il percorso al modello e Qwen4 cercava lì i file dell'utente. Con le due correzioni, 11 prime mosse su 11 nella cartella giusta. Sui file, prima, 1 su 5 era sbagliata.
- **Strumenti MCP lenti a partire:** se un server MCP si collega dopo il primo messaggio, OpenCode manda al modello il nuovo catalogo. Con uno da 170 funzioni sono circa 2.400 token in più per sessione, circa 15 s con Qwen4. Per spegnerne uno solo con Orion crea `private/opencode.json`, ignorato da Git, che `Avvia Orion.command` aggiunge alla configurazione. Serve la voce completa, con solo `disabled` OpenCode 2.2 la ignora: `{"mcp": {"servers": {"NOME": {"type": "local", "command": ["true"], "disabled": true}}}}`.
- **Dato perso:** «Ricorda: il codice del progetto è K7431» non compare in nessuno dei riassunti scritti da Defiant, che riportano «Requirements: (none)». Con le istruzioni di [scripts/opencode-orion.md](../scripts/opencode-orion.md), ora incluse nell'avvio, codice e data sono stati copiati parola per parola in 2 prove su 2.
- **Elenco strumenti che cambia:** se i server MCP si collegano dopo il primo messaggio, OpenCode aggiorna le istruzioni iniziali al primo riassunto e Orion le rilegge una volta, circa un minuto con Defiant. Poi entrambe le versioni arrivano dal disco.

## Limiti

- Una richiesta alla volta: le altre aspettano in coda.
- Qwen4 legge un messaggio sotto i 192 token uno strato alla volta, [in due gruppi sfalsati](qwen4.md#disco-e-gpu-insieme-26-dicembre-2026) (150 token: circa 4 s), quelli più lunghi [come un file](qwen4.md#file-letti-in-una-chat-aperta) (400 token: circa 5 s). Defiant resta il più rapido per gli agenti.
- Con Qwen4 fino al 30 dicembre 2026 ogni nuovo messaggio dell'utente faceva rileggere il turno precedente (38–129 s nelle prove), perché il formato di Qwen3.5 toglieva i ragionamenti passati. Con il formato ufficiale restano. Succede ancora se il programma non li rimanda.
- Il primo prompt di un agente viene letto per intero solo la prima volta (per OpenCode circa 9.480 token: 50 s con Defiant, 70 s con Qwen4). Poi arriva dal disco, e nelle [cartelle nuove](#cartelle-nuove) si legge solo ciò che cambia.
- Solo contenuti di testo, niente immagini.

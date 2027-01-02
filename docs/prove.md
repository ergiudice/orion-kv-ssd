# Registro delle prove

Una riga per prova: che cosa si è già misurato, com'è andata, quando ha senso rifarla. I numeri completi sono nei documenti collegati.

**Come si usa**

1. Prima di una misura cercare qui. Se la prova c'è e la colonna «Rifare se» non è vera, usare il risultato.
2. Prima di lanciarla aggiungere la riga con esito «in corso» e la regola di accettazione.
3. Alla fine scrivere esito, data e motore usato. Vale anche per le prove fallite o interrotte.

**Che cosa rende vecchia una misura di Qwen4:** quelle di velocità precedenti al 27 dicembre 2026 sono state fatte quando la GPU si fermava a ogni strato ([GPU senza fermate](qwen4.md#gpu-senza-fermate-27-dicembre-2026)). Quelle di qualità precedenti al 30 dicembre usavano un altro [formato di chat](qwen4-formato.md).

## Memoria di Qwen4

| Prova | Data | Esito | Rifare se |
|---|---|---|---|
| [Quanta RAM coprono gli esperti](prossimi-passi.md#tenere-in-ram-solo-gli-esperti-giusti-27-dicembre-2026) | 27 dic | 2,9–4,1 GiB l'80% delle richieste, 4,3–5,9 il 90%, 7,8–9,9 il 99% | cambia il modello |
| [8, 12 e 16 GiB, chat brevi](qwen4.md#budget-e-velocità) | 24 dic | 8,7, 7,4–8,3 e 9,8 tok/s. A 16 GiB swap +3,7 GiB | superata dal 27 dic |
| 8 e 12 GiB con un'altra app che usa 4 GiB | 24 dic | 5,8–5,9 contro 3,0–3,8 tok/s: la RAM presa a forza rallenta | rifatto il 30 dic |
| 11 e 14 GiB, risposte brevi | 24 dic | 11,2 e 11,4 tok/s, swap +1,5 GiB | no |
| Budget automatico da 8 a 12 GiB | 26 dic | letture dimezzate, 12,5 contro 12,2 tok/s | rifatto il 30 dic |
| [12 GiB a 131.072 token](qwen4.md#131072-token-e-12-gib-con-il-motore-del-26-dicembre) | 26 dic | nessun vantaggio in scrittura | rifatto il 30 dic |
| 12 GiB senza fermate, chat breve | 27 dic | 13,8 contro 12,7 tok/s, una prova, swap +2 GiB | ripetuta il 30 dic |
| 8 e 12 GiB fissi, due risposte, token identici | 30 dic | 3.000 token: 15,6 → 17,8 tok/s (+15%, la seconda risposta +25%). 131.072: 14,7 → 14,6. 524.288: 9,9 → 10,5 (+6%). Nessuno swap, ma restavano 2,6 GiB liberi e una volta macOS ha segnalato poca memoria. **Regola non superata:** serviva +10% in due lunghezze su tre (`budget.py`) | cambia il motore |
| [Budget dinamico da 8 a 12 GiB](qwen4.md#budget-dinamico-provato-il-30-dicembre-2026), chat di quattro turni | 30 dic | token identici, +7% a 3.000 token e +6% a 49.152 con 2–4 GiB in più. Con un'altra app +6% ma 1,1–1,6 GiB di swap. **Regola non superata** (+10%), non integrato | si trova un uso migliore di quella RAM |
| Margine da 480 a 128 MiB | 26 dic | letture −7%, stessa velocità | no |
| Più esperti in RAM mentre si legge un testo | 26 dic | lettura più lenta del 3% | no |
| [Due chat da 262.144 token aperte insieme](server.md) | 30 dic | 7,55–7,65 GiB, nessuna crescita. In lettura 8,39–8,42 | cambia la gestione delle chat |
| [Picco in lettura dopo una chat breve](qwen4.md#budget-rispettato-a-131072-token-26-dicembre-2026) | 30 dic | corretto, 8,44 → 7,67 GiB con 32.768 token, logits identici, stessa velocità | |
| Picco leggendo oltre 32.768 token | 30 dic | con la correzione sopra 262.144 token passano da 8,42 a 8,24 GiB. **Scartato:** esperti che fanno posto anche alla storia dell'attenzione, 8,16 (`picco3.py`), e meno memoria di riserva a MLX, nessun effetto. **Causa, misurata con `picco4.py`:** dopo il calcolo del budget uno strato aggiunge 1,55 GiB, il margine ne contava 1,41. **Corretto** con il margine da 416 a 704 MiB: 7,96 GiB, massimo istantaneo 8,03 | |

## Velocità di Qwen4

| Prova | Data | Esito | Rifare se |
|---|---|---|---|
| [Bozza riaddestrata Inco AI](qwen4.md#la-bozza-riaddestrata-da-inco-ai-provata-e-scartata) | 27 dic | pari: 83,7 contro 84,7% | esce una versione nuova |
| Addestrare una bozza nostra | 27 dic | stima +1–3%, con una perfetta +14% | no |
| Bozza ridotta (65.536 e 98.304 parole) | 27 e 28 dic | al massimo +3–4%, solo in inglese | no |
| MTP al posto di DFlash-2 | 26 dic | [studiata, non integrata](qwen4-mtp.md) | esce una bozza MTP migliore |
| [Quattro token insieme](qwen4.md#verifica-di-quattro-token-28-dicembre-2026) | 28 dic | integrata | |
| Più di quattro senza fermate | 27 dic | più lento a 6 e 8 | cambia `flow.py` |
| Copie da 96 token | 27 dic | integrate, 23,0 → 30,4 tok/s | |
| Copie da 192 | 27 dic | 34 tok/s ma oltre 8 GiB (8,14–8,37) | il budget può crescere |
| Copie larghe oltre 51.200 token | 27 dic | fermano il testo 19 s a 131.072 | il budget può crescere |
| Copie larghe oltre 51.200, con la copia della KV in RAM | 31 dic | **restano spente** per la regola scritta prima (almeno +15%, picco entro 8,0 GiB, nessuna pausa sopra 5 s). A 131.072 22,5 → 24,9 tok/s, +10%. A 524.288 14,0 → 17,7, +26%, picco 7,98, ma una pausa di 5,1 s. Token identici (`copie.txt`) | passate più corte, che accorcino la pausa |
| Le stesse con passate più corte, a 524.288 | 31 dic | **integrate da 80 token, da 393.216 in su** (`COPY_AGAIN`): 14,1 → 17,6 tok/s, +24%, pausa 4,2 s, picco 7,86 GiB, token identici (`copie3.txt`). Da 64: +14%, 3,8 s. Da 48: +8%, 3,1 s. La soglia 393.216 è interpolata | |
| Nota dopo 8 verifiche superate senza modifiche, chiusura a 24 (`CHECKS`) | 31 dic | integrata. Rigiocata su 171 sessioni registrate scatta solo nella prova del sito. Prima di una nuova modifica si erano viste al massimo 5 verifiche superate di fila (`results/criterio-31dec/`) | |
| Controllo delle pagine a parole, `ssd_kv/look.py` | 31 dic | in circa 3 s trova i 6 difetti del primo sito, 2 piccoli nella versione di confronto. **Scritto conoscendo quei difetti:** la prova vera è un sito nuovo, `piano-terzo.md` | |
| Sito da zero con queste novità | 31 dic | **Migliore ma non più rapido.** Difetti visibili 6 → 3 (link illeggibile sul tema scuro, pulsante attaccato all'elenco, nome in maiuscole), fatti tutti giusti. Tempo 2.433 → 2.882 s, verifiche dopo l'ultima modifica 48 → 30: le soglie erano 2.433 e 24. `look.py` usato 13 volte. Una prova sola | Se cambia il riconoscimento delle verifiche |
| Vista per Qwen4 (`ssd_kv/sight.py`), 12 domande su immagini con risposta certa | 31 dic | **Integrata.** 12 contenuti giusti su 12. Il correttore ne segna 11 perché una risposta è in francese («Cercle rouge»). Stessi token con e senza proposte (200), sole parole: logits identici a prima. Picco 7,44 GiB, immagine da 1.496 pezzi letta in 12,3 s. [Numeri](server.md#immagini) | Se cambiano posizioni o lettura |
| Dory2.0 4B, calcoli con i pesi veri contro l'implementazione di NetProjects | 31 dic | **coincidono.** KL 0,00001–0,00004 a 16 bit, 0,0002–0,0009 a 8 bit, 0,03–0,16 a 4 bit con fino al 21% di parole diverse: si resta a 8 bit. Scrittura contro rilettura 64/64. [Numeri](dory.md) | Se cambia `dory.py` |
| Dory2.0 4B, 40 domande e 24 compiti da agente | 31 dic | a temperatura 0, con un difetto di Orion nel leggere le chiamate poi corretto: agenti 15 su 24 senza ragionamento, 14 su 19 con (interrotta). Si rifà a temperatura 1,0 come consiglia NVIDIA, 2 e 4 giri, due semi: in corso, regole in `results/dory-31dec/piano.md` | |
| Lavori veri (sito, programma, modifica di un progetto, scrittura, analisi) con Qwen4, Agent-Venus e Dory | 1 gen | voti su 50, dati senza sapere l'autore salvo nell'analisi: Agent-Venus 34, Qwen4 30, Dory 13. Tempo 102, 57 e 126 minuti. Qwen4 perde nell'analisi (1 contro 6) per un giro a vuoto, che ora Orion riconosce. Agent-Venus scrive il 70% in più, alla stessa velocità per token. Dory non è usabile da solo per questi lavori (`results/reali-31dec/esito.md`) | Un giro solo per modello: con un'altra versione o un'altra richiesta |
| Giro a vuoto con il numero nel nome del file (`debug3.py`…`debug19.py`) | 1 gen | **integrato** in `mark_loops`. 346 sessioni registrate, 24 di uso vero: cambia solo quella, chiusa al messaggio 62 di 143, e un'altra, giro a vuoto anche lei (`results/reali-31dec/cicli.py`). Dal vivo sullo stesso lavoro: chiuso in 532 s e 32 passaggi invece di 844 e 70, con un resoconto che dice quali numeri non tornano e che cosa manca. Il lavoro resta sbagliato, 3 controlli su 8 come prima | |
| KV mista senza la media di ogni pagina, canale per canale (idea di SealKV), stesso spazio | 1 gen | **integrata.** Distanza dalla KV esatta: −38% a 524.288 token, 18 dati giusti su 18 contro 17; −32% (−37, −26) a 131.072 su codice e documenti veri, 23 richieste migliorate su 24. La prima prova a 131.072, su verbali artificiali, dava −15,6% (−36, +14), sotto la soglia di −25%: rifatta una sola volta, più grande. Stessa velocità ([misure](qwen4.md#kv-compressa-più-precisa-1-gennaio-2027)) | Se cambia il formato |
| Quali esperti tenere in RAM: scelta fra più vecchi, contatori che dimezzano, posti diversi per strato (idee di Seppia) | 31 dic | **scartate**, simulate su otto risposte vere. Il simulatore dà le letture del motore (61,4 contro 61,5 per passaggio). Scelta fra 16 e contatori dimezzati: −3,7% sui testi usati per sceglierli, −0,7% su altri. Posti per strato: −1,5% e −0,2%. Contare per parola lo facciamo già. Chi conoscesse il futuro farebbe −35% (`esperti.py`, `esperti2.py`) | testi molto diversi |
| Saltare la bozza quando la prima parola è poco sicura (`c0` di Seppia) | 31 dic | **non serve**: `ExactLookup._model` confronta già il guadagno atteso di ogni parola con il costo del passaggio, prima compresa, e mette la bozza in pausa se non rende | |
| Agent-Venus 35B Heretic-max al posto di Qwen4 | 31 dic–1 gen | **escluso**: lavori veri 34 punti su 50 contro 30, ma 102 minuti contro 57; 12 compiti difficili 5 contro 6, 93 minuti contro 53. File tolto il 1 gennaio su richiesta dell'utente. «xhigh» non provato | esce una versione più rapida |
| Qwen4 con ragionamento «xhigh» sui 12 compiti difficili | 1 gen | fermata a 8 su 12: 3 giusti in 9.648 s, contro 4 in 1.979 s con «low» sugli stessi 8. Anche vincendo i 4 rimasti arriverebbe a 7 contro 6, a circa cinque volte il tempo. Resta «low». Non è un punteggio completo | cambia il modello o il motore diventa molto più veloce |
| Dory, bozza a un giro a 4 bit con gli stati dell'ultimo giro del modello intero | 31 dic | **integrata, predefinita.** 2 giri 17,0 → 26,2 tok/s, 4 giri 10,9 → 20,5, a 32.726 token 13,4 → 20,5, nessun testo più lento, picco 6,7–8,1 GiB. Regola: almeno +20%. [Come e differenze](dory.md#bozza-a-un-giro) | Se cambiano i pesi della bozza |
| Bozza e copie anche sopra temperatura 0 (`speculative.Drawn`), Qwen4 e Dory | 31 dic | **integrata.** Qwen4 a temperatura 1,0, quattro domande: +30% in totale, nessuna più lenta, stesso testo con lo stesso seme 4 su 4 (`results/estratti-31dec/`). Regola: almeno +20%. Dory non misurato | |
| Dory, bozza a 3 bit, a 8 bit, o uscita dopo il primo dei 2 giri | 31 dic | **scartate.** Simulazione: 3 bit +38%, 8 bit +5%, 4 bit +45%. Uscita dopo il primo giro: indovina il 7–24% (`accordo.py`, `sincrona.py`) | |
| Conversazione in un blocco unico per strato (`DecodePipeline.glued`) invece di riunire le pagine a ogni token | 31 dic | **integrata.** Dory a 32.768 token 7,65 → 13,1 tok/s, A B B A nella stessa chat, picco 5,82 → 5,66 GiB, stessi bit nei test. Defiant: misura non valida, RAM occupata da un altro server, da rifare | |
| [Swift-Qwen4](prossimi-passi.md#swift-qwen4-stessi-esperti-meno-ragionamento) come variante, 36 compiti da agente | 1 gen | 27 giusti in 2.590 s contro 28 in 3.886 di Qwen4. Regola: predefinito solo con almeno 28. **Resta un'opzione** (`--variant`) | si trovano compiti nuovi, o esce una versione nuova |
| Meno esitazioni nel ragionamento di Qwen4 (21 parole come «wait» e «hmm»), a pesi invariati: vietate come in [NoWait](https://arxiv.org/abs/2506.08343) o sfavorite di 3 punti come in [TIP](https://arxiv.org/abs/2501.18585) | 1 gen | **scartate tutte e due** alla prima prova. 12 compiti difficili, servivano almeno 6 giusti in 2.530 s: vietate 5 in 3.618 s, sfavorite 5 in 3.358, Qwen4 com'è 6 in 3.162. I token calano solo del 7 e del 4% (`results/calma-1gen/`) | no: il risparmio di Swift viene dall'addestramento |
| Dove va il tempo di lettura di Dory (`lettura.py`), 2 giri, 8 bit | 1 gen | 286 token/s contro un massimo teorico di circa 340 per questa GPU: 84%. Ogni 1.024 token strati ricorrenti 1,69 s, reti dense 1,19, attenzione 0,62. Niente di grosso da recuperare senza cambiare pesi o giri | cambia la GPU o il formato dei pesi |
| Swift (con la modifica senza rifiuti) e Qwen4 su otto lavori veri: chat, business plan, due siti, programma, progetto, scrittura, analisi | 1 gen | voti alla cieca 49 contro 50 su 80, tempo 3.782 contro 4.642 s (−18,5%, serviva −20%). Due terzi abbondanti del vantaggio vengono da un solo sito: senza, −4,7%. **Resta un'opzione**. Una prova per lavoro | si trovano lavori nuovi o una versione nuova |
| Swift (con la modifica senza rifiuti) e Qwen4 sugli stessi 36 compiti da agente | 1 gen | 28 giusti entrambi, 3.298 contro 3.812 s (−13,5%). Difficili −24%, facili +38%. **Resta un'opzione** | come sopra |
| Swift contro il Qwen4 locale, che è una versione senza rifiuti: pesi | 1 gen | la modifica senza rifiuti sta nelle uscite dell'attenzione di 21 strati fra il 10 e il 34: una direzione cambiata, in 10 strati anche una seconda azzerata. Nel resto Swift si scosta dai nostri pesi meno di mezzo gradino Q4_K nel 99,5% dei numeri. **Modifica portata in Swift** (`results/idee-1gen/libera.py`), verificata strato per strato. 20 domande lecite: nessun rifiuto, né prima né dopo | |
| Swift e Qwen4 alla pari nel motore | 1 gen | 16,7 e 16,3 tok/s, 105 e 103 ms per giro, picco 7,4 GiB entrambi. Swift ha 223 MiB in meno per gli esperti perché l'attenzione è Q6_K | |
| [Qwen4 originale di lmstudio-community](qwen4.md#il-file-scaricato-dallinstallazione-1-gennaio-2027) (Q4_K_M), quello scaricato dall'installazione | 1 gen | **funziona.** 15,6 contro 15,9 tok/s, 131.072 token letti in 443 contro 447 s, picco 7,55 GiB, immagini 12 su 12, 24 compiti 23 giusti in 902 s contro 22 in 650, programma 13 controlli su 15. Prova ridotta: niente compiti difficili, 160 domande e sito. File cancellato | il file cambia revisione |
| Previsione degli esperti corretta con l'errore della parola prima, 1–3 strati di anticipo ([DeepInfer-Mac](prossimi-passi.md#tecniche)) | 1 gen | **scartata.** Su due testi mai usati per scegliere, un anticipo di uno strato copre il 49,6% degli esperti mancanti contro il 49,3% di oggi, servivano 10 punti in più. Due strati, alla precisione di oggi, il 30%. Giuste 79,0% delle letture invece di 74,2% (`results/idee-1gen/trasporto.py`) | cambia il modello |
| Matrici comuni lette una volta sola quando si verificano più parole (`results/vuoti-1gen/`) | 1 gen | **scartata**, bit identici ma +0,3% su risposte vere (1,9 parole in media per passaggio). Le matrici sono da 4 MB e sembrano restare nella cache del chip: rileggerle costa poco, da 37 a 43 µs con due parole | cambia il Mac |
| Esperto scelto da più parole letto una volta sola senza fermate | 1 gen | **scartata**, bit identici ma passaggio più lento, +7% con 2 parole, +11% con 3, +12% con 4 | no |
| DFlash con selettore ricalibrato e meno lavoro per proposta, nuova sessione Hermes | 2 gen | 73,28% contro 73,12%, 13,36 contro 13,41 token/s a 8 GiB. Stessi 1.570 ID. Bozza da 12,88 a 12,23 ms ma 863 chiamate contro 837. Scartata la combinazione | cambiano proiezioni o controllo dei tempi |
| DFlash, prudenza sulle posizioni successive e breve pausa dopo una serie in perdita | 2 gen | Scartata. Qwen4 a 8 GiB su tre turni di Hermes, 400/587 → 350/466 (68,14% → 75,11%), 13,48 → 13,41 tok/s. Solo maschera condivisa e convoluzione ottimizzata integrate, 417/613, 13,47 tok/s, 12,17 → 11,88 ms per chiamata. Stessi 1.416 ID a versione | cambiano bozza o politica di costo |
| [Controllo seriale del calcolo ottimizzato di DFlash installato](qwen4.md#costo-di-dflash-nelle-chat-lunghe-2-gennaio-2027) | 2 gen | 707/707 ID identici al riferimento senza bozza e senza copie, tre turni reali Hermes fino a 63.463 token. Qwen4 a 8 GiB, temperatura zero, 180/251 dirette (71,71%). Il riferimento scalda la cache, i tempi non misurano il guadagno | cambiano le regole della bozza o la verifica |
| [Selettore per finestra DFlash piena](qwen4.md#ricalibrazione-del-selettore-dflash-1-gennaio-2027) (2.048 posizioni effettive) | 1 gen | **Scartato.** Sei risposte, due coppie alternate ciascuna. 919/1.151 → 947/1.208, dal 79,84 al 78,39%, 15,42 → 15,57 tok/s. 2.040 token identici. Servivano più accettate sia in percentuale sia in numero e velocità entro il 3% o migliore | cambio di finestra o bozza |
| Replica appaiata della stima per posizione, viste le forti oscillazioni fra giri (62 passi singoli contro 12) | 1 gen | Scartata nelle chat brevi. Replica 74,88 → 78,70%, velocità −0,6%. Tutti i giri 74,87 → 78,27% ma −3,30% (limite 3%). Diverso con Hermes a 61.819 token, da 224/312 a 245/314, 21 passaggi risparmiati. 792 token identici, 59,20 → 61,67 s | protocollo di alternanza diverso |
| Affidabilità DFlash tenendo conto della penalità di disaccordo già applicata da ExactLookup | 1 gen | Scartata. 1.107/1.489 → 1.114/1.514, 15,74 → 16,18 tok/s. La percentuale scende da 74,35 a 73,58%. 2.280 token identici | cambia il trattamento delle proposte |
| Affidabilità di DFlash dopo il riequilibrio dei punteggi, distinta per posizione | 1 gen | Scartata. 908/1.213 → 860/1.105, dal 74,86 al 77,83% ma meno accettate e 14,39 → 13,57 tok/s. Su una risposta Python 62 passi singoli contro 12 nella base | cambia il selettore |
| [Claude Code e Codex veri con Qwen4](server.md#claude-code-e-codex) (`results/dialetti-1gen/`) | 1 gen | funzionano. Stesso progetto con due difetti: corretti entrambi in 132 e 75 s, 5 controlli nascosti su 5. Una prova ciascuno | esce una versione nuova che cambia formato |
| Attenzione e reti comuni di Qwen4 a 6 bit, stesso modello e stesso autore (`results/preciso-1gen/`) | 1 gen | **Scartata** il 2 gennaio, guadagno troppo piccolo. Previsione delle parole su 32 testi: NLL 0,8039 → 0,8004, −0,0036 (−0,0069, −0,0001), 20 testi migliorati su 32. Velocità 16,47 → 16,05 tok/s (−2,6%, massimo ammesso 3%), picco 7,4 GiB per entrambi. 36 compiti e 160 domande non fatti | cambia il modello o il file a 6 bit |
| Saltare gli esperti che mancano dalla RAM e pesano poco (`results/velocita-2gen/salta.py`) | 2 gen | **scartata** a tavolino. Gli otto pesi sono quasi uguali (dal 22 all'8%): per leggere il 17% in meno si perde in media l'1,9% del peso a ogni strato, per il 44% in meno il 6,6% | cambia il modello |
| Esperti previsti dalla parola da leggere, per usare il disco durante la bozza (`parola2.py`) | 2 gen | **scartata** a tavolino. Copre al massimo il 9% dei mancanti e le letture giuste sono l'8–14%. Tabella costruita solo da una sessione | una tabella da molti più testi |
| [Mescolatore dei quattro flussi a 8 bit e operazioni comuni fuse](qwen4.md#mescolatore-a-8-bit-e-operazioni-fuse-2-gennaio-2027) (`results/velocita-2gen/`) | 2 gen | **integrati.** Due coppie alternate, quattro testi: 15,85 e 15,90 → 17,61 e 17,34 tok/s (+10%, soglia 4%), picco uguale. NLL su 32 testi 0,8039 → 0,8020 (−0,0039, −0,0003). I testi scritti cambiano. Chat lunghe non misurate | chat lunghe |
| [Bozza DFlash-2 con il motore più veloce](qwen4.md#mescolatore-a-8-bit-e-operazioni-fuse-2-gennaio-2027): rende ancora? (`results/velocita-2gen/bozza.py`) | 2 gen | **sì, resta com'è.** Sei testi, ordine senza, con, con, senza: 15,18 e 15,43 → 16,70 e 16,67 tok/s (+9%), 780 parole identiche. Solo il racconto perde, −1%. Scelta perfetta testo per testo +0,2%, mai una chiamata a vuoto al massimo +3% | cambia la bozza o il costo di un passaggio |
| Fondere anche gli strati ricorrenti di Qwen4 (`results/velocita-2gen/ricorrente.py`) | 2 gen | **non serve.** Tutti e 30 costano circa 2,9 ms a passaggio, di cui 2,2 la ricorrenza già fusa: resta meno dell'1% | |
| [1.046.528 token](prossimi-passi.md) in 8 GiB (`results/milione-1gen/`) | 1 gen | In corso | |
| Punteggi dell'indice QSA sommati in un passaggio solo, per 64 token (`punteggi.py`) | 1 gen | **integrato**, stessi bit. 2,27 → 1,79 ms a 131.072 token, 8,76 → 6,67 a 524.288, 21,40 → 16,61 a 1.048.576. A pezzi di indice: nessun altro guadagno sotto il milione | cambia MLX |
| Ricalibrare il selettore di DFlash-2 con i punteggi dei candidati e le previsioni precedenti | 1 gen | Da sola scartata. Sui sei testi separati a tre proposte fisse 1.624 → 1.664 token corretti su 3.366. Due coppie alternate in generazione, 988/1.239 → 994/1.245, 14,19 → 13,34 tok/s. Token identici | cambia la bozza |
| Replica dei 24 ms con gli stessi quattro testi, formato, 200 token e tempi di attesa per verifica di `vuoti.py` | 1 gen | **Conferma limitata.** Due coppie alternate. Oggi la base era 34,76 ms, scesa a 31,98 ms. Bozza da 12,56 a 12,23 ms per chiamata. 13,50 → 13,97 tok/s in totale, una coppia più lenta. 1.600 token identici su 1.600 | cambia il motore |
| Due risposte della CPU per strato, esperti residenti sulla GPU mentre si caricano gli altri | 1 gen | **Scartata.** Bit e recupero verificati, 15,65 → 16,11 tok/s (+2,93%, soglia fissata 3%). Richiede una seconda attesa Metal e due calcoli parziali per strato | cambia il kernel |
| Letture certe lanciate prima di aspettare quelle previste, previsione e calcolo sovrapposti, DFlash senza attesa sulle chiavi | 1 gen | **Integrate.** Cinque coppie, quattro testi, 8 GiB. Attesa 27,69 → 26,65 ms, bozza 12,10 → 11,68 ms, 15,65 → 15,79 tok/s (+0,9%, entro il rumore), 2.200 token identici. [Hermes a 59.956 token](qwen4.md#attesa-delle-letture-e-proiezioni-di-dflash-2-1-gennaio-2027), 780/780 identici, 11,18 → 11,36 tok/s, terzo turno più lento | cambio del percorso di verifica |
| Dove va il tempo di un giro, chat breve (`cpu.py`, `giri.py`, `vuoti.py`) | 1 gen | circa 101 ms: bozza 10, verifica 91, di cui 24 di attesa del disco. Passaggio 46, 59 e 69 ms con esperti in RAM, 64, 89 e 113 nell'uso vero, con 21, 43 e 62 esperti mancanti. Python non frena la GPU. I passaggi che aprono una pagina pesano circa il 5%. La previsione degli esperti costa 4–7 ms | cambia `flow.py` |
| Previsione degli esperti con la porta media dello strato, invece di quella vera | 1 gen | **scartata.** Calcolo più corto di 3–4 ms, logits identici, ma copre meno (44,7 contro 48,2%) e il disco riprende il guadagno: +0,8% in cinque giri alternati, servivano 3. Le prime prove, +4,0% e +1,8%, erano troppo corte. Due strati di anticipo non aggiungono nulla (`finale4.txt`) | si trova una previsione altrettanto precisa |
| Altre regole per la cache degli esperti (circa 40) | 24–27 dic | la migliore legge l'1,5% in meno | no |
| Prevedere gli esperti da parola o strato precedente | 26 dic | giusti dall'11 al 31% | no |
| Più lettori, priorità, ordine delle letture | 24–27 dic | SSD già al massimo con 4 | cambia il Mac |
| Esperti vicini su disco (18 GiB in più) | 27 dic | da −2 a +3% | cambia il Mac |
| Compressione senza perdita degli esperti | 24 dic | al massimo 6% | no |
| Più risposte insieme per dividere le letture | 26 dic | letture per token in aumento | no |
| Esperti dalle pagine del file, senza copia | 24 dic | 57 → 145 ms a token | cambia MLX |
| GPU tenuta sveglia, strati in anticipo | 27 dic | nessun guadagno | no |
| [Indice senza copia](qwen4.md#contesti-fino-a-524288-token-28-dicembre-2026) | 28 dic | integrato, 0,5 GiB in più agli esperti a 524.288 | |
| Sfoltire l'indice | 28 dic | salta lo 0,04% | no |
| [Token della chat riusati fra i messaggi](server.md#riuso-tra-le-richieste) | 30 dic | integrato, 1,30 → 0,25 s a 483.000 token | |
| [Un solo passaggio per messaggio](server.md#riuso-tra-le-richieste) | 30 dic | integrato, prima parola 6,05 → 5,63 s a 131.072 token | |
| Attesa della prima parola, a pezzi | 30 dic | messaggio da 72 token: 3,0–3,3 s a 131.072 e 4,1–4,3 a 524.288, di cui 0,5–0,6 per l'apertura della risposta. Da 312 token: 5,7 e 12–13 s | si cambia la lettura dei messaggi |
| Messaggi medi letti a gruppi di 191 token invece che come testi | 31 dic | **scartato:** a 524.288 token da 11,7 a 12,4 s con 250 token, 15,0 → 33,2 con 760 (`results/medi-31dec/medi.py`) | no |
| Storia della chat riletta a blocchi e decompressa dalla GPU (`whole_pages`) | 31 dic | integrato, logits identici. Messaggio da 380 token: 11,8 → 6,3 s a 524.288, 6,0 → 4,6 a 131.072. Rileggere la storia prendeva 6,7 s su 11,8, una pagina alla volta (`fasi.py`) | |
| Solo le pagine di storia che il messaggio chiede (`SparseLayer._message`), in media il 35% | 31 dic | integrato, logits identici. A 524.288 token, messaggio da 380: 6,3 → 6,0 s, picco 7,1 → 6,1 GiB (`fasi2.txt`) | |
| Pagine mancanti lette quattro alla volta, dritte in memoria (`read_into`) | 31 dic | integrato, token identici. A 524.288: scrittura 8,2 → 8,9 e 11,2 → 11,5 tok/s, messaggio da 130 token 6,0 → 5,5 s. Legge più byte dal disco, 4,5 → 7,5 MiB a token (`scrive.txt`) | |
| Da quanti token un messaggio si legge come un testo | 31 dic | integrato (`short`): 192 sotto 131.072 token, 160 da lì, 128 da 393.216. Con 130 token a 524.288: 5,1 → 4,2 s. A 6.000 e 131.072 sotto i 160 è pari (`soglia.txt`). La soglia a 393.216 è interpolata, non misurata | |
| Limite di una risposta quando il programma non lo dice | 31 dic | da 4.096 a 16.384 token, di cui al massimo 2.048 di ragionamento (4.096 con «high»): con «low» nessuno dei 98 passi dei 24 compiti superava 2.048, e le 160 domande passano da 144 a 143. Hermes non manda un limite: nella prova del sito una risposta da 238 s è stata buttata e nessun file poteva superare circa 12 KB | |
| Picco con un messaggio da 760 token a 524.288 | 31 dic | 8,45 → 7,07 GiB, attesa da circa 15 a 8 s (`fasi2.py`) | |
| Compito reale: un sito intero con Hermes, poi le correzioni | 31 dic | 40 min e 41 min, `results/sito-31dec/`. Primo giro: fatti giusti, 6 difetti visibili. Secondo: 6 cause trovate e corrette su 6, disegno nuovo debole. 3 ragionamenti fermati al limite di 4.096 token, circa 15 min: da qui il limite di 2.048, **non ancora riprovato su un compito lungo** | cambia il modello o il limite |

## Qualità e comportamento di Qwen4

| Prova | Data | Esito | Rifare se |
|---|---|---|---|
| [Formato di chat, sei modalità](qwen4-formato.md) | 30 dic | formato ufficiale con «low» predefinito. Con il freno 146 domande su 160 e 22 compiti su 24 | esce un modello nuovo |
| Server di oggi, 160 domande a temperatura 0 | 30 dic | 148 giuste | cambia il calcolo del modello |
| [Temperatura 0,3 e 1,0](qwen4-formato.md#temperatura) | 30 dic | 21–23 compiti su 24, tempi +30 e +49%. Resta 0 | no |
| Temperatura alzata solo durante un giro a vuoto | 30 dic | si ripete in 3–4 prove su 9 | no |
| [Freno ai ragionamenti](server.md#ragionamenti-che-non-finiscono) | 30 dic | integrato, 133 → 146 con il vecchio formato, nessuna persa | si attiva su altri modelli |
| [Ripetere gli strati](prossimi-passi.md#ripetere-gli-strati-centrali-looping-28-dicembre-2026), con e senza adattatore | 28 dic | +1,25 punti e tempi più lunghi | esce un modello addestrato apposta |
| [KV compressa contro esatta a 524.288 token](qwen4.md#contesti-fino-a-524288-token-28-dicembre-2026) | 30 dic | 17 dati su 18 contro 18, 7,6–8,1 contro 2,8 tok/s. Resta compressa | con molti più dati, senza urgenza |
| Un pezzo o due nella lettura della richiesta | 30 dic | testi diversi 7 volte su 10, entrambi validi | no |
| Neural Engine con Core AI, solo studio, nessuna misura nostra | 31 dic | [nota di Pratik Gandhi](https://github.com/pratikgx/local-ai-field-notes/blob/main/notes/2026-12-22-gemma-4-e2b-coreai.md) su M5 Pro, Gemma 4 E2B: lettura 1,86 volte la GPU a 512 token, 1,12 a 32.768, scrittura circa la metà. Il modello è piccolo, convertito apposta e sta tutto in memoria. Per Qwen4 su Hugging Face non risulta una versione convertita, e i nostri esperti cambiano di continuo dall'SSD. Sulla sola bozza il margine è piccolo: 12–19 ms su passaggi da 160–195 | esce un Qwen4 per Core AI, o una bozza convertita |
| Pesi a 3 bit | 28 dic | esclusi, perdono qualità | no |
| [Revisore a mente fresca](prossimi-passi.md#tecniche) sui 9 compiti difficili provati | 1 gen | 2 compiti recuperati, nessuno perso, ma +66% di tempo già dopo 7 compiti contro un massimo del 35%. **Scartato come predefinito** per la regola. Compiti facili non provati | serve un controllo su richiesta, dove il tempo conta meno |
| [Cambio di modello dal centralino](server.md#hermes-agent) | 30 dic | 10–13 s, un solo modello in memoria | cambia `hub.py` |

## Altri modelli e parti

| Prova | Data | Esito | Rifare se |
|---|---|---|---|
| [Glimmer: più RAM, meno cache dei file, più righe](glimmer.md#uno-strato-una-lettura-26-dicembre-2026) | 26 dic | nessun guadagno utile, allerta di memoria | no |
| Glimmer: copia ridotta a 3 o 2 bit | 26 dic | accordo 89–90% e 61–68% | no |
| [MiniLM, terzo addestramento e Setaccio](memoria.md#terzo-addestramento-non-adottato) | 24 dic | non adottati | no |
| Ricerca dei ricordi con parole vicine | 25 dic | una fonte in più su 57 | no |

## Da provare

- Menu dei modelli dentro l'app di Hermes.
- Molti più dati da ritrovare in testi lunghi, per sapere quanto spesso sbaglia la KV compressa.

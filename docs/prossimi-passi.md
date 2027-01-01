# Quanto margine resta, e dove (26 dicembre 2026)

Obiettivo dello studio: cercare un salto grande, non altri ritocchi. Nessun peso scaricato, nessuna modifica al motore. Script in `results/margine-26dec/`. Le stime usano tracce vere di Qwen4 e i tempi misurati, ma restano stime.

## Con Qwen4-35B la velocità di scrittura è vicina al limite

| Idea | Risultato | Esito |
|---|---|---|
| Comprimere i pesi senza perdite | al massimo circa il 6% ([misura del 24 dicembre](qwen4.md#token-calcolati-insieme-e-il-limite-che-resta)) | scartata |
| Cache degli esperti perfetta | meno di 1,5 volte, e servirebbe conoscere il futuro | scartata |
| Più risposte che avanzano insieme, per dividere le letture | letture per token in aumento: 119 MiB da sola, 130 e 141 con 2 e 4 sullo stesso argomento, 150–198 con 2–5 diverse. Una risposta riusa già bene i propri esperti. Resterebbe il risparmio di GPU, non misurato | scartata per la velocità |
| Bozza che impara dalle risposte di Qwen4 | con il 20–30% di errori in meno +4–6%. Con una bozza **perfetta**, sempre 7 proposte al massimo, +28% | scartata |

Il principio della bozza che si adatta è pubblicato: [Test-Time Speculation](https://arxiv.org/html/2605.09329), [EDA](https://arxiv.org/html/2603.09527v1), [OnlineSpec](https://arxiv.org/html/2603.12617v1). Da noi rende poco perché la prima proposta è già giusta nel 77% dei casi e ogni token in più costa comunque GPU e disco.

## Un modello più grande nella stessa memoria

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) usa la stessa architettura `qwen4exp` che Orion già esegue, con altre dimensioni:

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---:|---:|
| Parametri, attivi per token | 35B, 3B | 125B, 6B |
| Strati, esperti per strato, scelti | 40, 256, 8 | 48, 512, 10 |
| Dimensione interna | 2.048 | 2.560 |
| Esperti a circa 4 bit | 18,2 GiB | 71,7 GiB (UD-Q4_K_XL, 104 GiB in tutto) |
| Pesi sempre in RAM | 2,2 GiB | circa 4,5 GiB |

**Velocità, stima:** con 12 GiB resterebbero 6–7 GiB per gli esperti, circa il 9%. Mancherebbe circa metà degli esperti richiesti, 0,5 GiB di letture per token. Attesi 2–4 tok/s contro 9. Ipotesi principale: esperti riusati come in Qwen4. Lo stesso calcolo per Qwen4 dà 115 MiB per token contro circa 130 misurati.

**Qualità: non è un miglioramento netto.** Nella [tabella ufficiale di Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) (dodici prove, letta il 26 dicembre) ognuno vince sei volte:

| Meglio Flash-Next | Meglio Qwen4-35B |
|---|---|
| FrontierCode-AA 27,1 contro 16,1 | DeepSWE 61,8 contro 58,7 |
| Terminal Bench 24,2 contro 21,2 | NL2Repo 51,7 contro 48,1 |
| GPQA 91,7 contro 86,9 | AutomationBench 57,9 contro 55,9 |
| AA-Briefcase 1567 contro 1486 | HealthBench Professional 47,4 contro 34,8 |
| APEX Agents 61,0 contro 59,0 | Chartography 27,8 contro 24,6 |
| Work360 43,7 contro 42,9 | VideoIndex 52,9 contro 51,4 |

I punteggi valgono per i pesi originali, non per le versioni a 4 bit.

**Lavoro necessario:** dimensioni lette dal file invece che scritte nel codice (nel motore sono fisse in molti punti), GGUF in più parti, matrici separate che nel nostro file sono unite, formati Q5_1, Q5_K, Q8_0 e IQ4_NL. Esiste una bozza [DFlash-2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2). La [licenza](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/LICENSE) permette l'uso interno e chiede un accordo a parte per offrire il modello, o assistenti di lavoro basati su di esso, a terzi.

Altri visti: Kolibri-1 (78B, 3,5B attivi) ha architettura diversa e pochi punteggi confrontabili. Qwen3.5-122B e MiniMax M2.7 attivano 10B per token, quindi sarebbero ancora più lenti.

## Tenere in RAM solo gli esperti giusti (27 dicembre 2026)

Domanda dell'utente: usare tutta la RAM per caricare il modello, poi tenere solo gli esperti che servono e lasciare il resto su SSD. Nessuna modifica al motore. Script in `results/margine-26dec/` (`idea.py`, `soffitto.py`, `uso.py`, `sveglia.py`, `pezzi.py`, `fantasma.py`, `cpu.py`).

**È quello che Orion fa già con Qwen4.** Con 8 GiB tiene circa 4 GiB di esperti e legge gli altri. Su cinque risposte vere 2,9–4,1 GiB coprono l'80% delle richieste, 4,3–5,9 il 90%, 7,8–9,9 il 99%. Leggere prima tutto il modello non serve: gli esperti utili si conoscono solo leggendo la domanda.

| Esperti in RAM | Fissi, scelti conoscendo già la risposta | Cache di Orion |
|---:|---:|---:|
| 4 GiB | 91 MiB letti a token | 102 |
| 6 GiB | 44 | 63 |
| 8 GiB | 18 | 40 |

Letture simulate. Al contrario, tenere tutti gli esperti e rileggere il resto costerebbe 2 GiB a passaggio, 0,65 s: il resto serve a ogni token. **Glimmer non ha esperti**: ogni token usa tutti i pesi, quindi lì l'idea non si applica.

**Perché più RAM non basta.** Da 8 a 12 GiB gli esperti da leggere scendono da 113 a 49 e da 56 a 32 a passaggio, ma la velocità non sale. Rifatto con sei prove alternate: 10,2 tok/s a 8 GiB, 8,7 a 12, perché macOS mette da parte la memoria della GPU non agganciata. Il disco è circa un quarto del tempo. **Superato lo stesso giorno** dalla [GPU senza fermate](qwen4.md#gpu-senza-fermate-27-dicembre-2026).

| Tempo per token, 8 GiB | ms |
|---|---:|
| Attesa del disco | 26–32 |
| Attesa della GPU | 42–49 |
| Attenzione e resto del passaggio | 25–27 |
| Bozza e altro | 12–14 |

Con tutti gli esperti già in RAM un passaggio da un token dura 57 ms. Senza aspettare il router fra uno strato e l'altro 43, stessi bit: è un limite teorico, perché richiede di conoscere già gli esperti. I 42 ms di GPU sono divisi fra esperti (8), stati ricorrenti (9), attenzione (7) e il resto (18).

**Scartati oggi:**

- tenere la GPU occupata durante le letture: 87 contro 89 ms, e 188 contro 110 con un carico maggiore;
- una consegna ai lettori per esperto invece di tre: 136 contro 125 ms;
- memoria sprecata come in Glimmer: qui fuori da MLX resta solo circa 0,5 GiB;
- calcolare più strati in anticipo sperando che gli esperti ci siano: a 8 GiB ne manca almeno uno in 24–36 strati su 40.

**Progetti simili letti** (numeri dei loro autori, su Mac diversi):

| Progetto | Cosa fa | Utile per noi |
|---|---|---|
| [Edge0](https://github.com/Edge0-AI/edge0) | 35B in 2,9 GiB, 15–18 tok/s su M4 Pro da 24 GB, con un router addestrato a prevedere | no: il percorso previsto entra nel calcolo, quindi cambia le risposte |
| [mlx-serve](https://github.com/ddalcu/mlx-serve/pull/1805) | Qwen4 a 6 bit in 16 GB, 18,7 tok/s su M1 Max, 95% degli esperti in RAM | stesso principio, su un Mac con memoria più veloce |
| [mlxpack](https://github.com/kevincorvallis/mlxpack) | parti di un esperto vicine su disco, +10–15% | no: nel GGUF ogni matrice di un esperto è già contigua |
| [Prefetch-Steered Routing](https://arxiv.org/abs/2610.34721) | preferisce gli esperti già in RAM | no: cambia le risposte |
| [Expert Tiering](https://arxiv.org/abs/2612.15161) | calcola gli esperti presenti mentre legge gli altri | già fatto da Orion |
| [inkling2-mini-mac](https://github.com/nedcut/inkling2-mini-mac) | operazioni di ogni strato fuse in pochi nuclei, circa +40% con gli stessi token | **sì, l'unica pista aperta per Qwen4**: agisce sui 18 ms di "resto" e sul lavoro della CPU. Guadagno da noi non misurato, da provare su uno strato |

**Un modello che entra tutto in RAM.** Inkling 2 Mini è già sul Mac (16,4 GiB, 15,9 senza la tabella dei token) e ripete tre volte i 12 strati centrali. [Epoch](https://vandatateam.com/blog/muse-glimmer-1-5-vs-qwen4-35b-a3b-vs-inkling-2-mini) lo mette alla pari con Qwen4 (151,6 contro 151,2), Artificial Analysis sotto (19,0 contro 23,9), Meta sotto nei lavori da agente (DeepSWE 48,2 contro 63,0). Su un M4 Pro da 24 GB, a memoria libera, altri ottengono 46,5 tok/s. Dalla banda di memoria del nostro M4 stimo circa 20, **non provato**. Occuperebbe quasi tutta la RAM.

## Altri progetti per Qwen4 letti il 27 dicembre 2026

Numeri dei loro autori, su Mac diversi dal nostro M4 (SSD a circa 3 GiB/s, 120 GB/s di memoria).

| Progetto | Cosa fa | Per noi |
|---|---|---|
| [dotori](https://github.com/sciencemj/dotori) | GPU senza fermate, ipotesi sullo strato dopo. 25–30 tok/s in 7,2 GB su M5, 40–60 in "turbo" | **presi** i primi due. Il turbo usa 5 esperti su 8 e preferisce quelli in RAM: cambia le risposte |
| [qwen4-35b-16gb-mac](https://github.com/jason-huanghao/qwen4-35b-16gb-mac) | circa 50 tok/s con 11–12 GiB su M6, SSD a 7 GB/s | parte del guadagno viene da un router che preferisce gli esperti in RAM. Gli 8 lettori da noi non rendono |
| [Strata](https://github.com/niko1221/strata) | copia degli esperti con le tre matrici vicine, +17% su M4 da 32 GB | non provato: 18 GiB di disco. Un altro progetto misura solo +4% |
| [macflash](https://github.com/Miracleofwinds/macflash) | 24,6 tok/s su M4 Pro da 24 GB, memoria restituita in 0,1 s | restituzione a blocchi già nostra |
| [mlx-node](https://github.com/mlx-node/mlx-node/pull/616), [mlx-serve](https://github.com/ddalcu/mlx-serve/pull/1506) | nuclei Metal fusi, modello tutto in RAM | aperta: somma pesata degli esperti nello stesso nucleo di `down` |

**Altre bozze:** [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) è la nostra riaddestrata su testi lunghi. [Provata il 27 dicembre: pari, scartata](qwen4.md#la-bozza-riaddestrata-da-inco-ai-provata-e-scartata). [RedHatAI](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-speculator.dflash2) e [DMTP](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) richiederebbero altro codice, e su MT-Bench RedHatAI accetta quanto la nostra (2,98 contro 3,01). Non scaricate: solo con il sì dell'utente.

## Cosa resta da fare: ricerca della sera del 27 dicembre 2026

**Aggiornamento, stessa sera:** i punti 1, 2 e 3 sono stati provati e integrati, vedi [copie lunghe e pezzi di Strata](qwen4.md#copie-lunghe-e-pezzi-di-strata-27-dicembre-2026) e [agenti che girano a vuoto](server.md#quando-un-agente-gira-a-vuoto).

Chiesta dall'utente dopo la prova di Hermes. Quando è stata scritta non toccava il motore. Script in `results/copia-27dec/`, quasi tutti senza GPU, sulle sessioni registrate.

**1. Accorgersi prima che l'agente gira a vuoto.** È il margine più grande per gli agenti, e riguarda anche la qualità. Nella prova dal vivo il secondo compito è durato 1.353 s: circa 920 sono passati fra la prima versione sbagliata della modifica e la soluzione. Qwen4 senza ragionamento ha riscritto tre volte la stessa modifica da circa 1.000 token. Orion ha acceso il ragionamento al terzo test fallito uguale (`mark_loops`). Il primo passo con ragionamento è finito al limite di 4.096 token (297 s), il secondo ha trovato la correzione di una riga in 182 s.

- Regola candidata: intervenire alla seconda volta che la **stessa identica modifica** viene chiesta senza messaggi dell'utente in mezzo. Sulle sessioni registrate scatta in due casi, tutti e due cicli veri, e nessun altro (`stessa.py`). Nella prova dal vivo sarebbe scattata tre richieste prima, circa 100 s. Il resto dipende da quanto il ragionamento trova la causa, e **non è provato**.
- [Unsloth](https://unsloth.ai/docs/models/qwen4-35b-a3b) consiglia il ragionamento per codice e agenti. Noi con gli agenti usiamo spesso `-nothink`, perché nelle prove del 23 dicembre era da 1,5 a 3 volte più rapido a parità di esito. Su un compito che si blocca il conto può ribaltarsi: da misurare con lo stesso compito.
- Alibaba ha messo in `qwen-code` un limite di cinque chiamate identiche di fila, secondo [AlphaSignal](https://alphasignal.ai/deep_dive/five-fixes-before-you-put-qwen4-35b-in-a-coding-agent). Il nostro controllo interviene già prima.

**2. Copiare dai file come l'agente li riscrive.** Idea di [AgSpec](https://arxiv.org/abs/2610.01108). Hermes riceve i file con i numeri di riga e le barre del JSON (`\n2|def f`), poi li riscrive senza: la copia di Orion si interrompe a ogni riga. Tenendo anche una versione ripulita, la prima riscrittura di un file già letto migliora del 20–24% nella stima. In tutta la sessione dal vivo circa −4% del tempo di scrittura, nulla sulle chat. La versione ripulita va usata solo con almeno 8 parole uguali: con 3 peggiora fino al 7%. La parte dal vivo usa una bozza simulata (`simula2.py`, `soglie.py`).

**3. Copie più larghe.** Oggi una copia verifica al massimo 32 token per passaggio, perché un token rifiutato non deve aver spostato una pagina della KV nel file. Con il percorso dei messaggi brevi, che attraversa le pagine, lo stesso testo va più in fretta (`largo.py`, 576 token tutti giusti, prompt da 1.565, 8 GiB, due prove alternate per riga, logits identici 576 su 576):

| Token per passaggio | Velocità | Picco |
|---:|---:|---:|
| 32, come oggi | 29,2 e 29,6 tok/s | 7,1 GiB |
| 96 | 33,5 e 33,1 | 7,2 GiB |
| 192 | 45,6 e 45,3 (+55%) | 7,6 GiB |

È il caso migliore: nessun token rifiutato. Per usarlo manca il modo di tornare indietro quando la copia sbaglia (rimettere stati e pagine com'erano e rileggere solo i token giusti), quindi conviene solo a copia già avviata da un pezzo. Nella sessione dal vivo circa 3.400 token su 13.800 stanno in tratti copiabili di almeno 128, ma due terzi sono le modifiche ripetute a vuoto. Guadagno atteso: riscrivere file lunghi, poco altrove.

**4. Scartati, stimati sulle stesse tracce.** Proseguire la copia dopo una parola cambiata ([permalloy](https://github.com/0xbyt4/permalloy), [Sparrow](https://github.com/YanTianlong-01/sparrow), che dichiarano +12–13% di token per passaggio): da noi fra −1,4 e +1,2%, perché DFlash-2 copre già quei punti.

**Altro letto oggi:**

| Fonte | Cosa dice | Per noi |
|---|---|---|
| [Expert Bytes](https://arxiv.org/abs/2610.34440) | leggere una volta sola un esperto usato da più token conviene solo da 5–8 token, o mai | da verificare se spiega il limite di 3 token |
| [CCAMoE](https://arxiv.org/abs/2611.28550) | bozza fatta con gli esperti già in memoria | abbiamo già una bozza che indovina l'84% delle prime parole |
| [Sparrow](https://github.com/YanTianlong-01/sparrow), [Astronomical](https://github.com/aosama/astronomical), [qwen4-35b-16gb-mac](https://github.com/jason-huanghao/qwen4-35b-16gb-mac) | 34–50 tok/s con 8–12 GB | altri chip. Il primo e il terzo preferiscono gli esperti in RAM: cambia le risposte |
| [Capacity-Law](https://arxiv.org/abs/2612.15529) | 235B da SSD su un PC da 32 GB: 0,3–0,4 tok/s | conferma che i modelli enormi restano fuori portata |

## Ripetere gli strati centrali («looping»), 28 dicembre 2026

Studio, nessuna modifica al motore. Un modello «looped» fa passare il testo più volte negli stessi strati centrali prima di rispondere. È «dinamico» se decide parola per parola quante volte ripetere, come [Think-at-Hard](https://arxiv.org/abs/2511.08577), che però richiede di addestrare un componente che decide e un adattamento dei pesi.

Per Qwen4-35B-A3B esistono versioni a **numero fisso** di giri: gli strati 12–27 passano 2 o 3 volte, con un piccolo adattatore addestrato ([analisi di Matthew D. White](https://matthewdwhite.substack.com/p/the-looped-qwen4-rush-retrofits-vs), che raccoglie dichiarazioni e verifiche altrui).

| | Dichiarato da chi le pubblica | Verifiche indipendenti |
|---|---|---|
| LiveCodeBench | 48,3 → 66,7% su 60 problemi | nessun vantaggio: 73,17 → 73,08 su 1.066 coppie |
| Velocità | 44–46% dell'originale | circa 2,1 volte più lento |
| Giri senza adattatore, uso di strumenti | – | 0 su 120, contro 112 dell'originale |

- **Costo in Orion, stima:** 72 passaggi di strato invece di 40, e la conversazione di 4 dei 10 strati QSA salvata tre volte: 18 copie di strato invece di 10.
- **Decisione:** non integrarlo. Cambia le risposte, dimezza circa la velocità e il guadagno non è confermato. Da riguardare se esce un modello addestrato dall'inizio per ripetere, con prove indipendenti.

### Giri variabili, parola per parola

Esiste già per Qwen4: [Adaptive-Looped-Qwen4-35B-A3B](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX) (Apache 2.0), un adattatore da 24 MB per MLX, derivato da quello di [Jason Titus](https://github.com/jasontitus/loopedqwen). I pesi del modello non cambiano.

- **Come decide:** dopo il primo e il secondo giro negli strati 12–27 confronta i quattro flussi interni del modello. Se vanno nella stessa direzione la parola esce, altrimenti rifà il giro, fino a tre. In media 1,8–1,9 giri. La conversazione salva solo gli stati del primo giro, quindi non cresce.
- **Cosa dichiara chi lo pubblica:** da −2,0 a +7,8 punti secondo la prova, per esempio LiveCodeBench 44 → 47 giusti su 60. Sono prove singole, e differenze così piccole possono essere caso. Su M3 Ultra scrive a 60 token al secondo invece di 70.
- **Cosa dice l'autore dell'adattatore dopo aver rifatto le prove:** [nessun guadagno di qualità](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/), 82,6 contro 82,0%. Il +18 iniziale era fortuna. Con tre giri ragiona con il 46–49% di parole in meno su pianificazione e correzione di errori, non su matematica e gare di programmazione.
- **Cosa dice chi ha controllato da fuori:** [Bojie Li](https://github.com/bojieli/looped-qwen-controlled), con un gemello addestrato senza giri: su Qwen4 nessuna differenza, né di qualità né di lunghezza. L'accorciamento somiglia a quello che Qwen4 fa già con il ragionamento impostato su «low».

**Senza adattatore, provato qui** (`results/looping-28dec/`): otto blocchi di strati, due intensità, 4.825 parole di soluzioni scritte da altri. Su 644 punti incerti Qwen4 sceglie la parola giusta 229 volte, le due varianti migliori 234, la peggiore 222. Un ripasso costa 61 ms, quasi quanto una parola.

### Ripasso a richiesta senza adattatore: provato e scartato

Su 160 domande (40 per prova, le stesse nelle due versioni) Qwen4 ripassava negli strati 12–27 quando le prime due parole erano vicine. Regola scritta prima: si scarta sotto i 2 punti di guadagno.

| | Giuste | MMLU-Pro | GSM8K | HumanEval | IFEval | Secondi per risposta |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 com'è | 140/160 | 31 | 40 | 37 | 32 | 19,7 |
| Con il ripasso | 142/160 | 33 | 40 | 38 | 31 | 21,6 |

Guadagna 1,25 punti: 5 domande corrette in più e 3 in meno, compatibile con il caso (p = 0,73), con il 10% di tempo in più. Ha ripassato 5.184 parole e ne ha cambiate 1.851. Con 160 domande un effetto piccolo non si può escludere.

### Adattatore pubblico a giri variabili: provato e scartato

L'adattatore di rapid-mlx (Apache 2.0) su 60 domande, 20 per prova, formato di chat ufficiale, le stesse nelle tre versioni. Regola scritta prima: almeno il 25% di token in meno di «high», non più di «low», al massimo una risposta giusta in meno. Con i giri spenti dà gli stessi bit del motore.

| Ragionamento | Giuste | Token scritti | Secondi per risposta |
|---|---:|---:|---:|
| «high» | 59/60 | 27.492 | 25,1 |
| «high» con l'adattatore | 59/60 | 26.167 | 45,3 |
| «low» | 57/60 | 20.682 | 18,8 |

Scrive solo il 5% di token in meno e impiega l'80% di tempo in più. Le risposte giuste sono le stesse. Il codice è una prova esterna al motore, quindi una versione ottimizzata costerebbe meno, ma il risparmio di token resta lontano dalla soglia.

## Motori veloci e conversazione su SSD, letti il 28 dicembre 2026

Solo lettura di codice e documenti, nessun programma eseguito. I numeri sono dei loro autori.

| Progetto | Cosa fa | Per noi |
|---|---|---|
| [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) | su M2 Pro da 16 GB 19 tok/s senza bozza, 57 con DFlash-2 | la velocità viene soprattutto da pesi a 3 bit: 11,3 GiB di esperti, quasi tutti in RAM. Distanza dal modello pieno in chat 0,054 contro 0,021 del Q4_K_M (KLD). No: perde qualità |
| La sua bozza ridotta a 98.304 parole | da 8,2 a 5,7 ms per bozza, risposte identiche | **no in italiano**: vedi sotto |
| [Basalt](https://github.com/jesdga95/basalt), vLLM, SGLang | molte chat insieme su schede NVIDIA | no: una persona, un Mac. L'inizio condiviso fra chat c'è già |
| [HorizonKV](https://github.com/ashhart/HKV) | conversazione di Qwen4 su SSD fino a 1.048.576 token, anche con MLX | già simile alla nostra. A quella lunghezza occupa 35–36 GiB, perché tiene in RAM tutto il modello. **Da provare** un'idea sull'indice, sotto |
| Le sue novità fino al 31 dicembre (0.9.0 e seguenti) | lettura strato per strato per Qwen4, residui per le pagine scartate, molto lavoro su schede NVIDIA e Windows | **riletto il 31 dicembre, niente da prendere.** La lettura per strato c'è già. A 64.000 token la «KV da 51 MiB» sta in un processo da 32,7 GiB, su un M5 Max da 128 GiB: Orion usa 8 GiB per tutto. Le pagine scartate riguardano altri modelli. Resta aperta solo l'idea dell'indice a 8 bit, sotto |
| Il suo riuso delle pagine per 16–32 parole | 83 tok/s contro 13 rileggendo a ogni parola | no: stessa prima scelta solo nel 90–92% delle parole, 9 risposte giuste contro 10 su 12 |
| [hybrid-cls-v2](https://github.com/Symbolia-Assurance/hybrid-cls-v2) | la «memoria da 27 MB» è la versione vecchia. Quella nuova deriva da HorizonKV | no: 7–9 tok/s su una scheda da 48 GB. La sua stessa prova di fedeltà risulta non superata (0,976 contro 0,998 richiesto), l'identità è su 24 parole |
| Il suo aggiornamento di un solo file cambiato | 40 s → 0,3 s | no: il testo dopo la modifica non viene riletto, quindi gli stati di Qwen4 non sono quelli veri. HorizonKV, che lo rilegge, non guadagna nulla (1,01 volte) |
| [MFlashKV](https://huggingface.co/saladday1/Qwen4-35B-A3B-MFlashKV) | anticipa le pagine tre strati prima, con un indice riaddestrato | no: cambia i pesi. Con la copia compressa in RAM le pagine da leggere sono poche |

**Perché la bozza ridotta non va in italiano.** Nel vocabolario di Qwen le parole italiane sono fra le ultime aggiunte. Oltre la posizione 98.304 cade il 36% di una frase italiana di prova, lo 0% della stessa in inglese. Nelle risposte già registrate: 14–21% nelle prove in italiano e con gli agenti, 0,5–0,7% nelle domande in inglese. Quelle parole la bozza non potrebbe più proporle.

**Provata anche accesa da sola, solo dove conviene: scartata.** La bozza guardava gli ultimi 256 token e usava la parte ridotta con al massimo l'1% di parole escluse. Risposte identiche. Con otto prove bilanciate per domanda, dopo una di riscaldamento, le quattro domande in inglese guadagnano 0,6, 1,9, 4,0 e 4,3%. Le due in italiano, dove la bozza resta intera, segnano 0,5 e 0,7%. Il guadagno vero è quindi circa il 2%, e solo due domande su quattro arrivano al 2%: ne servivano tre. Una prima misura dava +6,5%, ma era l'ordine delle prove: anche l'italiano saliva del 3,7% facendo lo stesso lavoro.

**Sfoltire l'indice: non rifarlo.** HorizonKV ha provato limiti matematici per saltare gruppi senza cambiare la scelta: su indici veri di Qwen4 ne salta lo 0,02–0,04%.

**Fatto lo stesso giorno: [l'indice senza copia](qwen4.md#contesti-fino-a-524288-token-28-dicembre-2026).** L'idea di partenza: a ogni passaggio Orion ricreava l'indice intero per aggiungere pochi gruppi (`mx.concatenate` in `qsa.py`): 320 MiB in più a 524.288 token, 640 a un milione, tolti agli esperti. Si può tenere una parte grande ferma e una piccola che cresce, e unire solo i punteggi. Secondo passo, come `exact_select` di HorizonKV: indice a 8 bit in RAM e ricalcolo preciso dei soli candidati, metà memoria e stessa scelta. Guadagno di velocità non misurato. Da verificare bit per bit, perché MLX può arrotondare in modo diverso secondo la forma delle matrici.

## Modelli con la struttura di Qwen4, visti il 31 dicembre 2026

Numeri dei produttori. Di Agent-Venus è stata provata la versione [Heretic-max](https://huggingface.co/T1BS/Agent-Venus-35BA3B-Heretic-max-GGUF), con `--model qwen4 --gguf FILE`: un po' più brava di Qwen4 nei lavori veri, ma con il 77% di tempo in più. Esclusa il 1 gennaio 2027 ([prove](prove.md)).

| Modello | Che cos'è | Per Orion |
|---|---|---|
| [Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B), Apache 2.0 | Qwen4-35B-A3B riaddestrato per agenti. Media di 20 prove per agenti 64,3 contro 57,3 di Qwen4, Terminal-Bench 2.1 86,7 contro 85,4 | **il candidato migliore.** `config.json` identico, stesso vocabolario. Il [Q4_K_M di bartowski](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF) (36,1 GB) ha tutti i tensori del nostro file più lo strato 40 (MTP), ma parti dense in Q8_0 e alcuni esperti in Q5_K: il lettore va esteso |
| [Uni-Merge-Qwen4-35B-A3B-General-10in1](https://huggingface.co/inclusionAI/Uni-Merge-Qwen4-35B-A3B-General-10in1), Apache 2.0 | fusione di dieci varianti, fra cui Agent-Venus | codice +3, chiamate di strumenti +2, matematica +3,4 punti su Qwen4: meno mirato |

Da verificare prima di adottarne uno: se la bozza DFlash-2, addestrata su Qwen4, indovina altrettanto, e i nostri 24 compiti.

## Seppia e Qwen4 su una scheda da 8 GB, letti il 31 dicembre 2026

[Seppia](https://github.com/sfumato-ai/seppia) è un motore C++ e CUDA solo per schede NVIDIA. Una [variante](https://github.com/aacruzgon/seppia/tree/consumer-pc) fa girare Qwen4-35B-A3B su una RTX 3070 da 8 GB con 64 GB di RAM: 136 tok/s in prosa, 176 nel codice, 72–96 fra 256.000 token e un milione, con un [registro di 50 esperimenti](https://aacruzgon.github.io/qwen4-rtx3070-bench/). Numeri dell'autore. Lì tutti gli esperti stanno in RAM. Su Orion stanno sull'SSD, molto più lento: i suoi numeri non sono raggiungibili con lo stesso metodo. Licenza Business Source: si leggono le idee, **non si copia il codice**.

| Idea | Risultato loro | Per Orion |
|---|---|---|
| [SealKV](https://arxiv.org/abs/2612.02036): togliere da ogni blocco di token la media di ciascun canale, poi comprimere | 2 bit con poca perdita | **integrata** il 1 gennaio ([misure](qwen4.md#kv-compressa-più-precisa-1-gennaio-2027)). A pari spazio l'errore cala del 54% nelle chiavi e del 39% nei valori |
| Uso degli esperti contato per token e non per passaggio | −6% di letture mancate in un caso, −0,4% in un altro, da solo neutro in velocità | **già fatto** in `active_rows`. Contatori che dimezzano: −0,7% su testi nuovi, scartati |
| Posti diversi per ogni strato, tabella fissa | −2–3% di letture mancate | **scartati**: −0,2 e −1,5% su testi diversi da quelli usati per la tabella |
| Saltare la bozza quando conviene (`c0`, costo di un passaggio senza proposte) | +5% in prosa | **già coperto** da `ExactLookup._model` |
| Esperti mancanti calcolati dalla CPU | da 66 a 85 tok/s | no: evita la copia da RAM a scheda, che su Mac non esiste |
| Un esperto previsto per lo strato dopo | +6% | no: provato il 26 dicembre, la previsione costava quanto rendeva |
| Conversazioni ferme parcheggiate, copie larghe secondo la lunghezza trovata | sì | ci sono già |

## Modelli e idee nuove, ricerca del 1 gennaio 2027

Numeri dei loro autori, salvo dove è scritto «nostro». Per le intestazioni dei file abbiamo scaricato solo i primi 42 MB.

### Swift-Qwen4: stessi esperti, meno ragionamento

[Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (Apache 2.0) è Qwen4 riaddestrato per ragionare meno. Dichiara dal 26 al 48% di parole in meno con punteggi pari o migliori. Chi l'ha provato è più prudente:

- [Un controllo dei dati](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/discussions/12) mostra che i +7 punti su Terminal-Bench vengono da come sono state contate le prove lunghe di Qwen4. Senza quel limite Qwen4 fa 79,6% e Swift 77,1%. Gli autori non hanno ancora risposto nel merito.
- [Su un Mac mini M4 Pro](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/discussions/26): 28,5% di parole in meno negli agenti, 34 compiti risolti su 46 contro 38, differenza che può essere caso.
- [Un'altra prova](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/discussions/8): 20 compiti su 20 per entrambi, 43% di ragionamento in meno.

Quindi: **più rapido sì, più bravo non dimostrato.**

**La parte interessante.** Nella stessa discussione due persone hanno confrontato i pesi: cambia solo l'attenzione. Esperti, router, tabelle e uscita sono identici a Qwen4. Nel [GGUF Q4_K_M degli autori](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) l'attenzione pesa 1,37 GB in Q8_0 (nostro conteggio), contro 0,82 GB della nostra in Q4_K.

**Varianti che condividono gli esperti, integrate il 1 gennaio 2027.** Un file piccolo con le sole matrici diverse, letto sopra il GGUF che c'è già: una variante costa 1 GB su disco invece di 35. [Come si usa](qwen4.md#varianti-che-condividono-gli-esperti).

**Swift provato in Orion**, sola attenzione convertita in Q6_K, sforzo «low», temperatura 0, regole scritte prima (`results/idee-1gen/piano.md`):

| | Qwen4 | Swift |
|---|---:|---:|
| 24 compiti da agente | 22 in 724 s | 22 in 623 s |
| 12 compiti difficili | 6 in 3.162 s | 5 in 1.966 s |
| Totale | 28 su 36 in 3.886 s | 27 su 36 in 2.590 s (−33%) |

**Resta un'opzione.** Per diventare il predefinito doveva risolverne almeno 28. Un compito di differenza può essere caso, e sui 12 difficili i due ne risolvono in gran parte di diversi: 2 in comune. I 24 compiti di Qwen4 sono stati misurati con il motore del 28–30 dicembre, quindi lì il confronto dei tempi è indicativo. Sui 12 difficili, stesso motore: −38% di tempo, −43% di parole. La nostra attenzione è Q4_K e quella di Swift Q6_K: una parte della differenza può venire dalla precisione.

**Da sapere (1 gennaio, mattina).** Il Qwen4 di queste prove è una versione senza rifiuti. La modifica sta nelle uscite dell'attenzione di 21 strati, e le matrici di Swift la cancellavano. È stata riportata in Swift con la stessa forza, lungo le sole direzioni cambiate. Nel resto dell'attenzione le due versioni sono quasi uguali, quindi una parte del vantaggio nella tabella potrebbe venire proprio dalla modifica mancante. La tabella vale quindi solo per Swift originale.

**Versione corretta, otto lavori veri** (chat, business plan, due siti, programma, modifica di un progetto, testi, analisi), stesso motore, voti dati senza sapere l'autore: Swift 49 su 80 in 63 minuti, Qwen4 50 in 77. Il 18,5% di tempo in meno viene soprattutto da un sito in cui Qwen4 ha ricontrollato la pagina dieci volte; senza quel lavoro è il 4,7%. Swift ha fatto meglio siti, piano e analisi, Qwen4 programma, testi e chat. **Resta un'opzione.**

**Versione corretta, gli stessi 36 compiti**, motore uguale, una prova per compito:

| | Qwen4 | Swift corretto |
|---|---|---|
| 24 facili | 22, 650 s, 6.316 parole | 22, 899 s, 8.099 parole |
| 12 difficili | 6, 3.162 s, 51.723 parole | 6, 2.398 s, 33.551 parole |
| insieme | 28, 3.812 s | 28, 3.298 s (−13,5%) |

Swift risparmia dove Qwen4 ragiona a lungo: −24% di tempo e −35% di parole nei difficili. Nei compiti facili, dove Qwen4 quasi non ragiona, è più lento. Con la modifica senza rifiuti il vantaggio è minore di quello di Swift originale (−38% nei difficili), ma con una sola prova per versione la differenza può essere caso.

**Da dove viene il risparmio.** Un campione di ogni tipo di matrice dei modelli pubblicati, letto il 1 gennaio, conferma che cambia solo l'attenzione, di circa lo 0,1%. Negli otto lavori Swift scrive 32 volte «hmm», «wait» e simili contro 78 di Qwen4. Si sta provando a ridurle in Qwen4 senza cambiare i pesi.

**Lo stesso risparmio senza cambiare i pesi: provato e scartato (1 gennaio).** Mentre il nostro Qwen4 ragiona, 21 parole di esitazione come «wait» e «hmm» venivano vietate o sfavorite. Sui 12 compiti difficili ne risolve 5 invece di 6 e impiega il 14% e il 6% di tempo in più. Le parole scritte calano solo del 7 e del 4%: togliere «hmm» non toglie il ripensamento, che riparte con altre parole. Swift ragiona meno perché è stato addestrato a farlo. Chi vuole quel comportamento senza rifiuti ha già la variante corretta con `--variant`.

### Altri modelli

| Modello | Numeri | Per Orion |
|---|---|---|
| [Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) | 30B, 3B attivi. Terminal-Bench 2.1 85,3 contro 85,7 di Qwen4, DeepSWE 55,4 contro 61,8, NL2Repo 55,6 contro 51,7 | pari nel complesso, e ha un'altra struttura (Mamba) da scrivere da zero: non conviene |
| [NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Terminal-Bench 4.1 32,8 contro 21,2, AutomationBench 70,2 contro 57,9 | **il più bravo fra quelli di taglia possibile**, ma attiva 6,7B per parola contro 3B e ha una struttura nuova: lento da SSD. Licenza propria da leggere |
| [Adattatore per OpenCode](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted) | 28–45% di parole in meno a «low», differenze di punteggio entro 3 punti | alternativa a Swift, stessa idea |
| [DSpine2](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8), bozza da 1,1 GB | 4,25 parole accettate contro 3,51 di DFlash-2 | da noi una bozza perfetta darebbe al massimo +14%, perché Orion si ferma a 3 proposte: guadagno atteso di pochi punti, codice nuovo da scrivere |
| [LastKV-Qwen4](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) | conversazione 10 volte più piccola | cambia i pesi, e la conversazione non è il nostro limite di velocità |
| [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) e [QUASAR](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) a 3 bit | 100,2% e 98,4% della media del modello pieno in cinque prove | i pesi a 3 bit restano esclusi. Da riconsiderare solo se l'utente lo chiede |

### Tecniche

| Fonte | Cosa dice | Per Orion |
|---|---|---|
| [Rethinking Verification in Agent Harnesses](https://arxiv.org/abs/2610.34577) | 17 modi di far controllare il lavoro, 7 modelli. Ricontrollarsi da soli rende poco. Un revisore con contesto nuovo: +5,9–9,5 punti su Terminal-Bench a 1,13–1,25 volte il costo | **in prova**, `results/idee-1gen/revisore.py`. Qwen4 ha dichiarato finiti 3 compiti difficili su 12 che erano sbagliati |
| [DeepInfer-Mac](https://arxiv.org/abs/2610.36564) | M4 da 24 GB: previsione degli esperti corretta con l'errore della parola prima, 1,28 volte con 512 MiB di esperti | **in prova**, `trasporto.py`. Orion ha già metà del metodo e 8 GiB di budget: il guadagno sarà più piccolo |
| [SPORK](https://arxiv.org/abs/2607.03333) | avvia gli strumenti mentre il modello ragiona ancora | no: gli strumenti li esegue l'agente, non Orion, e la GPU è una |
| [AiiStream Q4](https://github.com/ZiminCN/aiistream-q4) | 15,7–16,9 tok/s su M5 da 16 GB, risposte identiche | niente di nuovo: Orion ha già le stesse cose, più la bozza |

## Verso un milione di token, 1 gennaio 2027

La finestra di Qwen4 arriva a 1.048.576 token. Finora abbiamo provato la metà. Stime dai dati misurati a 524.288, **non ancora verificate**:

| | 524.288, misurato | 1.046.528, stimato |
|---|---:|---:|
| Lettura iniziale | 38 minuti | circa 90 minuti |
| Scrittura | 7,4–8,1 tok/s | 4–7 tok/s |
| KV su SSD | 2,5 GiB | 5 GiB |
| File temporaneo durante la lettura | 10 GiB | 20 GiB |
| Indice in memoria | 320 MiB | 640 MiB |

- **Dove va il tempo.** A 524.288 token l'attenzione prende 1.115 secondi su 2.267. Cresce con la lunghezza, mentre il resto costa sempre uguale, circa 72 secondi ogni 32.768 token.
- **Memoria.** Oltre 524.288 token l'attenzione di uno strato chiede fino a 1,2 GiB in più. Ora la lettura li riserva prima e gli esperti in RAM fanno posto (`qsa.prompt_room`).
- **Punteggi dell'indice.** Sommati in un passaggio solo, stessi bit: 21,4 → 16,6 ms ogni 64 token a un milione.
- **Letti e non adatti così come sono.** ZeroLattice arriva a 2 milioni, ma su una scheda da 32 GB. CertK accelera la scelta fra più GPU. KVQSA aggiunge a modelli densi una scelta che Qwen4 ha già. Tessera approssima l'attenzione.

## Cosa resta da migliorare, ricerca della sera del 1 gennaio 2027

Nessuna di queste idee è ancora misurata nel motore. La scrittura è vicina al limite dell'SSD di questo Mac, quindi la ricerca guarda soprattutto precisione e uso.

**1. Più precise le parti che stanno sempre in memoria.** Nel Q4_K_M attenzione e reti comuni sono in gran parte a 4 bit, ma pesano poco: gli esperti occupano 18,2 GiB, queste 0,8. L'autore della versione che usiamo pubblica [lo stesso modello a 6 e 8 bit](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF). Su 36 campioni in sei strati, rispetto agli 8 bit:

| | 4 bit | 6 bit |
|---|---:|---:|
| Errore di arrotondamento nelle matrici oggi a 4 bit | 7,1–9,3% | 1,8–2,5% |
| Memoria per attenzione e reti comuni | 0,83 GiB | 1,07 GiB |

Dove anche il Q4_K_M usa 6 bit i valori coincidono, quindi i pesi di partenza sono gli stessi. Orion legge già un file così con `--variant`: 1,1 GB su disco, circa 250 MiB tolti agli esperti. Un file di misura simile, Swift, aveva lasciato la velocità uguale (16,7 contro 16,3 tok/s). Resta da misurare quanto migliorano le risposte: l'errore delle matrici da solo non lo dice, e gli esperti restano a 4 bit.

**2. Tutto a 6 bit, come modalità precisa.** `experts.py` accetta già esperti Q6_K. Ogni lettura peserebbe circa il 35% in più e in memoria ne starebbero meno: sarà più lento, quanto va misurato. Il file intero è di 51,3 GB.

**3. Claude Code e Codex.** Il server offre solo `/v1/chat/completions`. Claude Code usa l'interfaccia di Anthropic (`/v1/messages`), Codex quella nuova di OpenAI (`/v1/responses`). [InferSSD](https://github.com/wici-ai/inferssd), [Kapitsa](https://github.com/nace-ai/kapitsa) e [Inferrax](https://github.com/erfanzar/inferrax) le offrono entrambe.

**4. Una prova di velocità da condividere.** Le misure vengono da un solo Mac. Un comando che prova Orion e prepara un testo da incollare, senza inviare nulla da solo, permetterebbe di raccogliere quelle degli altri. Kapitsa ha `bench --submit`.

**Letti e messi da parte:**

| Fonte | Cosa dice | Perché no |
|---|---|---|
| [Quanto resta alle bozze sui modelli a esperti](https://arxiv.org/abs/2612.47734) | accorciare la bozza secondo il caso rende +45% se gli esperti non sono sulla scheda | Orion lo fa già, al massimo 3 proposte |
| [TreeStack](https://arxiv.org/abs/2612.44947) | verifica ad albero con strati ricorrenti come quelli di Qwen4 | più rami chiedono più esperti diversi, cioè più letture dall'SSD |
| [H-OPT](https://arxiv.org/abs/2612.35846) | una bozza più lunga serve a scegliere quali esperti tenere, −3,3–17,5% per parola | le regole migliori per la nostra cache leggono solo l'1,5% in meno |
| [QUESO](https://arxiv.org/abs/2612.44512) | correzioni ai pesi lette dal disco, circa −5% di velocità | adatto a chi ha i pesi in RAM: il nostro SSD è già al massimo |
| [Astronomical](https://github.com/aosama/astronomical), [Swiftlet](https://github.com/leonickson1/Swiftlet) | Qwen4 in 8 GB a 34 tok/s e in 3,9 GiB a 19 tok/s, su M5 Pro | chip più veloce. Nessuna tecnica nuova nelle loro pagine |

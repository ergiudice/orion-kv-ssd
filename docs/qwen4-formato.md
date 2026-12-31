# Come parlare a Qwen4: formato di chat, ragionamento e strumenti

Studio del 28 dicembre 2026 su documenti ufficiali, GitHub, prove altrui e pubblicazioni. I punti 1 e 2 di «Cosa fare» sono nel motore dal 30 dicembre 2026, vedi [l'esito](#esito-del-30-dicembre-2026). «Orion oggi» nel testo è quello del 28. I numeri degli altri vengono da altri computer e spesso da poche prove. Script in `results/formato-studio-28dec/`.

## In breve

1. **Usare il codificatore ufficiale di Qwen4**, non il template di Qwen3.5 che Orion usa oggi, e nemmeno il template jinja del GGUF trattato come testo unico.
2. **Con gli agenti:** ragionamento `high`, conservando i ragionamenti dei turni precedenti e con un tetto alla lunghezza. Evitare `low`.
3. **Per risposte rapide:** ragionamento spento (`off`). Sulle nostre 160 domande brevi il formato vero non è ancora risultato migliore del vecchio.
4. **Rendere più robusto il lettore delle chiamate di strumenti:** in casi rari perde testo senza avvisare.

I punti 2 e 3 sono raccomandazioni da provare su Orion, non risultati nostri.

## Esito del 30 dicembre 2026

Prove su Orion, regole scritte prima. 24 compiti da agente con strumenti veri e 160 domande nuove, fino a 4.096 token in più per chi ragiona.

| | Compiti | Tempo dei compiti | Domande | Con il [freno](server.md#ragionamenti-che-non-finiscono) | Secondi per risposta |
|---|---:|---:|---:|---:|---:|
| Vecchio, senza ragionamento | 22 | 994 s | 137 | 137 | 17 |
| Ufficiale, `off` | 23 | 700 s | 145 | 145 | 21 |
| Vecchio, con ragionamento | 23 | 2.629 s | 133 | 146 | 99 |
| **Ufficiale, `low`** | 22 | 724 s | 144 | 146 | 33 |
| Ufficiale, `high` | 22 | 743 s | 146 | 150 | 44 |
| Ufficiale, `xhigh` | 23 | 1.504 s | 145 | 149 | 52 |

I secondi per risposta sono senza freno e comprendono l'attesa della prima parola.

- **Scelto il formato ufficiale**, con `low` quando ragiona. A parità di risposte giuste impiega circa un terzo del tempo.
- **Non supera la regola scritta prima per un compito** (22 contro 23). La scelta è dell'utente, per la velocità e perché è il formato di addestramento. Un compito su 24 non distingue i due formati.
- **Senza ragionamento** su 320 domande in tutto è pari: 285 contro 282.
- **Non è vero che sia sempre migliore.** Qwen lo indica come riferimento e i [template corretti dalla comunità](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) lo seguono. Però in [5.535 passaggi di telefonate](https://dasha.ai/blog/qwen4-35b-a3b-test-calls), senza ragionamento, un template riscritto fa 65,0% contro 61,5%. Non abbiamo trovato confronti pubblici con il formato di Qwen3.5.
- **`low` contro `high`:** la raccomandazione iniziale di questo studio, evitare `low` con gli agenti, nei nostri 24 compiti non trova conferma: 22 e 22, stesso tempo.

## Il formato ufficiale

[Qwen pubblica un codificatore di riferimento](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md), `encoding_qwen4.py`. Il template jinja è fornito «solo per compatibilità».

| | Orion oggi (Qwen3.5) | Qwen4 ufficiale |
|---|---|---|
| Prima riga | nessuna | `Reasoning effort is set to high.` (o `xhigh`, `low`, `off`) |
| Istruzioni dell'agente | dopo gli strumenti, nello stesso messaggio | in un messaggio di sistema separato |
| Ragionamento | `<think>` con a capo intorno | `<think>…</think>` senza a capo |
| Ragionamenti dei turni passati | tolti a ogni nuova domanda dell'utente | conservati |
| Risultati degli strumenti | dentro un messaggio `user`, fra `<tool_response>` | messaggio proprio, ruolo `tool` |
| Istruzioni sugli strumenti | testo lungo con `<IMPORTANT>` | due righe e un esempio |
| Testo scritto da utente e file | un `<think>` o `<\|im_end\|>` nel testo diventa un comando | resta testo |

**Perché la stringa intera non basta.** Il codificatore converte in token ogni pezzo separatamente. Convertendo tutto insieme cambiano due cose: i comandi scritti dentro un file diventano comandi veri, e un risultato che finisce con un a capo si fonde con quello del formato. Secondo Qwen la seconda differenza non dovrebbe cambiare molto la qualità, ma consiglia comunque il codificatore.

**Sulle nostre sessioni registrate** (`pezzi.py`, 186 richieste di Hermes e OpenCode): il testo prodotto dal template del GGUF è identico a quello ufficiale in 186 casi, i token in 121. Le altre 65 dipendono da pochi messaggi che poi restano nella storia: 9 risultati di strumenti che finiscono con un a capo e uno che contiene comandi nel testo, più un caso isolato. Il codificatore ricostruito per la prova dà gli stessi token dell'esempio ufficiale.

**Accenti scomposti e altre scritture** (`segni.py`). La libreria usata dal server unisce le lettere scritte in due pezzi (e + accento) e divide diversamente hindi e arabo vocalizzato, il codificatore ufficiale no. Nessuna differenza nei 463 testi distinti delle nostre sessioni: l'italiano scritto normalmente è uguale.

**Sicurezza.** Uno [studio](https://arxiv.org/abs/2609.35932) inserisce comandi falsi nei risultati degli strumenti. Trattandoli come testo, gli attacchi riusciti calano di 39–66 punti in tre famiglie di modelli su quattro, di 8 su Qwen3-8B. Conta per un agente che legge pagine web e file altrui.

## Quanto conta il formato

- [Prove su sei errori tipici](https://ryosukematsuda.github.io/material/pdf/YANS2026_Kwekyongsing.pdf): uno spazio o un a capo cambiano al massimo 1,9 punti in un test di conoscenze. Togliere segni di struttura o usare il template di un altro modello costa fino a 58 punti nel seguire istruzioni. Dipende dal modello.
- [Studio sui template](https://hal.science/hal-05764518v1): in addestramento la scelta del template pesa, e nei Qwen l'effetto sembra calare al crescere del modello.
- [Token diversi, stesso testo](https://arxiv.org/abs/2506.19004): Qwen-2.5 conserva il 93,4% dei risultati anche con una divisione in token casuale.

Il nostro caso sta in mezzo: i due formati sono parenti stretti. Sulle 160 domande brevi: vecchio senza ragionamento 145, vero `off` 140, vero `low` 147. Nessuna differenza distinguibile dal caso. Quelle domande però non usano strumenti né più turni, proprio dove i formati differiscono di più.

## Quanto ragionamento

| Fonte | `off` | `low` | `high` |
|---|---:|---:|---:|
| [Lavori quotidiani, 60 tentativi](https://runtimenotes.com/blog/beyond-tokens-per-second-qwen4-35b-a3b-on-a-gb10/) | 52 | 53 | 55 |
| [Sette funzioni Python, 50 controlli](https://github.com/kr4ckhe4d/local-llm-benchmarks/blob/main/qwen4-35B-A3B.md) | 36 | 33 | 35–37 |
| Token scritti nella stessa prova | – | 16.688 | 125.350–133.855 |
| [Sei piccoli compiti da agente](https://www.500xengineer.com/blog/qwen4-mac-coding-test/), 3 giri | – | 18/18, circa 360 s in tutto | 18/18, circa 360 s |

I guadagni di `high` sono piccoli, il costo in token può essere enorme. A 13 token al secondo, 4.000 token di ragionamento sono 5 minuti.

### Qwen4 può smettere di ragionare

Dopo `<think>` il modello può chiudere subito e agire alla cieca. [Misure su vLLM](https://github.com/vllm-project/vllm/issues/72149), poche sessioni:

| | Passi senza ragionamento |
|---|---:|
| `low`, ragionamenti passati tolti | 19 su 45 |
| `low`, conservati | 19 su 63 |
| `high`, tolti | 33 su 65 |
| `high`, conservati | 13 su 55 |

Un blocco vuoto nella storia rende più probabile il successivo. [Un'altra prova](https://runtimenotes.com/blog/beyond-tokens-per-second-qwen4-35b-a3b-on-a-gb10/) con `high`: 62–74% di passi senza ragionamento se il programma non rimanda i precedenti, 0–4% se li rimanda. I compiti erano comunque risolti: cambia il comportamento, non è dimostrata una perdita di qualità. Nella segnalazione originale invece l'agente girava a vuoto fino al limite, e senza ragionamento finiva.

**Da noi:** Hermes e OpenCode rimandano già i ragionamenti (tutti i passi nelle sessioni registrate con ragionamento acceso). Li toglie il vecchio formato, a ogni nuova domanda dell'utente.

### Può anche non fermarsi, o fermarsi a metà

[Segnalato a Qwen, ancora aperto](https://github.com/QwenLM/Qwen4/issues/26): con ragionamenti molto lunghi (da circa 21.000 token) la risposta può finire dentro il ragionamento, vuota. In quelle prove un tetto di 8.000–10.000 token ha dato 46 risposte buone su 46. Un tetto troppo basso peggiora: con 256 token, 3 prove su 8 non hanno agito.

**Da noi, fino al 30 dicembre:** se il programma non indicava un limite, Orion si fermava a 4.096 token **in tutto**, ragionamento compreso. [Ora sono 16.384](server.md#ragionamenti-che-non-finiscono). Con `high` un compito difficile può quindi finire senza risposta. È già successo con Hermes.

### Temperatura

Qwen consiglia 1,0 con ragionamento e 0,7 senza. Orion usa 0, per avere sempre la stessa risposta. [Diversi autori](https://www.artificialignorance.net/qwen4-looping-fix-repetition-endless-thinking/) collegano lo zero ai giri a vuoto, senza una prova diretta su Qwen4. Nella prova delle sette funzioni 0 e 1,0 danno 37 e 35 su 50, e la temperatura 1,0 non ha evitato i ragionamenti troppo lunghi. Il server accetta già la temperatura chiesta dal programma.

**Rimisurata il 30 dicembre con il formato ufficiale e «low», il predefinito resta 0.** A 1,0 con `top_p` 0,95 e `top_k` 20, come consiglia Qwen.

| | 0 | 0,3 | 1,0 |
|---|---|---|---|
| Compiti da agente giusti su 24, due semi | 22 | 22 e 21 | 21 e 23 |
| Tempo dei 24 compiti | 724 s | 955 e 930 s | 1.091 e 1.074 s |
| Domande giuste su 160, un seme | 144 | non provata | 147 |

- **Regola scritta prima:** almeno 2 compiti in più di media, non più di 2 punti persi sulle domande, tempo degli agenti entro il 10%. Falliscono la prima e la terza.
- **Domande:** 9 guadagnate e 6 perse, p = 0,61: nessuna differenza dimostrata. Il riferimento a 0 è stato generato senza server.
- **Tempo:** sopra 0 non lavorano né la bozza né le copie.
- **Alzarla solo durante un giro a vuoto: scartato.** Un giro vero ripreso in tre punti, con le note di Orion: a 0 l'azione è nuova in 2 punti su 3. A 0,3, 0,5 e 0,7 si ripete in 4, 3 e 4 prove su 9.

## Il lettore delle risposte

Casi segnalati ad altri motori, provati sul nostro (`lettore.py`, senza modello):

| Caso | Orion |
|---|---|
| Chiamata scritta dentro il ragionamento ([18 su 80 perse altrove](https://github.com/QwenLM/Qwen4/issues/26)) | letta bene |
| Tipi degli argomenti: `True`, numeri, liste, testo «123» | letti bene |
| **Contenuto con `</parameter>` nel testo**, per esempio un file che parla di questo formato | **tagliato in quel punto, senza avviso** |
| `<tool_call>` citato in una risposta | il resto della risposta si perde |
| [Dialetti sbagliati](https://github.com/jundot/omlx/issues/5972), come `function_calls><invoke …>` | chiamata scartata senza avviso, l'agente si ferma |
| Fine dentro il ragionamento | risposta vuota |

Il caso in grassetto è il più serio: può scrivere un file incompleto. Il lettore ufficiale chiude un valore solo dove `</parameter>` sta a inizio riga.

## Cosa fare, in ordine

1. **Codificatore a pezzi** nel server e nella chat: contenuti senza comandi, protocollo con i comandi. Verifica: stessi token di `encoding_qwen4.py` sulle 186 richieste.
2. **Lettore di strumenti:** `</parameter>` solo a inizio riga, chiamata illeggibile restituita come testo o errore invece che scartata.
3. **Parole dei programmi tradotte:** Hermes chiede `medium`, che Qwen4 non conosce. [SGLang](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) lo tratta come `high`, `minimal` come `low`, `none` come `off`. vLLM lo rifiuta.
4. **Confronto con strumenti veri**: vecchio formato, `off`, `low`, `high`. Contare anche i passi senza ragionamento e le risposte vuote.
5. **Tetto al ragionamento**, da 8.192 token in su, separato dal limite della risposta. Solo se il punto 4 mostra che `high` conviene: è una funzione nuova.
6. **Accendere il ragionamento a metà di un giro a vuoto.** Aprire `<think>` lasciando in testa `Reasoning effort is set to off.` è una combinazione che il formato ufficiale non produce mai per una nuova risposta. Misurare quante volte Qwen4 chiude subito il blocco: basta la probabilità della prima parola.

**Da non fare:** scrivere istruzioni di formato proprie, togliere i ragionamenti dalla storia per risparmiare token, usare `low` come via di mezzo per gli agenti senza averlo misurato. Sul conservare i ragionamenti gli studi generali [non sono](https://arxiv.org/abs/2611.10982) [concordi](https://arxiv.org/abs/2609.29875), ma Qwen4 è addestrato a trovarli.

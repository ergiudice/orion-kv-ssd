# Server compatibile OpenAI

Orion espone un modello locale con le stesse API di OpenAI. OpenCode, Unsloth Studio, l'SDK OpenAI e gli altri client che accettano un indirizzo personalizzato possono usarlo come qualsiasi altro provider.

```sh
.venv/bin/python -m ssd_kv.server --model defiant --context 32768
```

Indirizzo predefinito: `http://127.0.0.1:8080/v1` (`--port` per cambiarlo). Modelli: `defiant`, `qwen3moe`, `llama8`, `smol` e `qwen4`.

## Cosa offre

- `GET /v1/models` e `GET /health`.
- `POST /v1/chat/completions`:
  - risposta intera o in streaming (`stream`, `stream_options.include_usage`);
  - chiamate di strumenti (`tools`): il formato si riconosce dal template del modello con i parser di MLX-LM. Funziona con Defiant, Qwen3-MoE e Qwen4, non con Llama 8B e SmolLM2;
  - ragionamento separato dalla risposta (`reasoning_content`);
  - `max_tokens`, `stop`, `temperature`, `top_p`, `top_k`, `min_p`, `seed` e `chat_template_kwargs`.
- Per i modelli che ragionano, `/v1/models` elenca anche `orion-<modello>-nothink`. È lo stesso modello con il ragionamento spento, utile per i compiti brevi come i titoli.
- Con `temperature` 0, il valore predefinito, la stessa richiesta dà la stessa risposta token per token.

## Riuso tra le richieste

Gli agenti rimandano tutta la conversazione a ogni richiesta. Il server tiene aperte fino a `--slots` conversazioni (2 per impostazione predefinita; con Qwen4 le conversazioni condividono pesi e cache esperti, ognuna con la sua KV) e manda ogni richiesta a quella che ha già il prefisso più lungo. Così la parte già vista non viene ricalcolata (`ssd_kv/conversation.py`). Le richieste non collegate, come il titolo di una sessione, vanno in un'altra conversazione e non cancellano quella dell'agente.

I template riscrivono l'apertura della risposta, per esempio `<think>`, quando la risposta diventa storia. Per questo il server salva un punto di ripresa anche alla fine dei messaggi, prima dell'apertura. `usage.prompt_tokens_details.cached_tokens` riporta i token riusati.

## OpenCode

Aggiungi il provider in `~/.config/opencode/opencode.json` oppure in un `opencode.json` di progetto:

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

## Unsloth Studio

Da Impostazioni → Connections → Add Provider scegli un endpoint compatibile OpenAI, con indirizzo `http://127.0.0.1:8080/v1` e una chiave qualsiasi (vedi la [guida di Unsloth](https://unsloth.ai/docs/integrations/connections)). Questo passaggio non è stato provato nell'app.

## Sicurezza

Il server ascolta solo su `127.0.0.1`. Per aprirlo ad altri dispositivi servono `--host` e `--api-key` insieme, e i client devono mandare `Authorization: Bearer CHIAVE`. Il server non registra prompt né risposte. `--stats` scrive su stderr una riga per richiesta con soli numeri: token del prompt, token riusati, token generati, secondi e numero di chiamate di strumenti.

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

Dopo il primo prompt Qwen4 elabora il testo nuovo come la prima lettura, a blocchi, rileggendo dalla cache la KV già scritta. Ogni passata espande in FP16 quasi tutti gli esperti di ogni strato: circa 35 s fissi a qualunque lunghezza (`results/qwen4-chunk-21dec/sizes.log`). Sotto i 192 token (`CHUNK_MIN`) conviene ancora il passo singolo, che si usa in automatico. La stessa continuazione ripetuta dà gli stessi bit, e due conversazioni alternate danno gli stessi bit delle esecuzioni separate (`check.py`, `siblings.py`). Un unico prefill di tutta la storia usa altri confini e può differire negli ultimi bit, come già per i documenti salvati.

## Limiti

- Una richiesta alla volta: le altre aspettano in coda.
- Qwen4 paga circa 35 s fissi per ogni messaggio nuovo di almeno 192 token, per espandere gli esperti. Defiant resta il più rapido per gli agenti.
- Il primo prompt di un agente viene letto per intero. Per OpenCode sono circa 9.000 token: 49 s con Defiant, 66 s con Qwen4.
- Solo contenuti di testo, niente immagini.

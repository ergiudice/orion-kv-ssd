# Server and agents

[Project page](../../README.md) · [Short guide](guide.md) · [Full notes and measurements, in Italian](../server.md)

Orion serves a local model with the same API as OpenAI. Any client that accepts a custom address can use it.

```sh
.venv/bin/python -m ssd_kv.server --model qwen4
```

Address: `http://127.0.0.1:8080/v1` (`--port` changes it). It answers only to this Mac. Models: `qwen4`, `defiant`, `llama8`, `qwen3moe`, `dory`, `glimmer` and `smol`. The name to use in the client is `orion-` followed by the model, for example `orion-qwen4`. The key can be anything.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "orion-qwen4", "messages": [{"role": "user", "content": "Hello"}]}'
```

## What it supports

- `GET /v1/models`, `GET /health` and `POST /v1/chat/completions`, whole or streamed.
- `POST /v1/messages` for Claude Code and `POST /v1/responses` for Codex.
- Tool calls with Qwen4, Defiant and Qwen3 MoE.
- Reasoning separate from the answer, in `reasoning_content`.
- `max_tokens`, `stop`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `reasoning_effort` and `thinking_token_budget`.
- `orion-<model>-nothink`: the same model with its reasoning off.

The default temperature is 0. At 0 the same request gives the same answer, token for token.

Qwen4 has four levels of reasoning. Orion uses `low` unless the client asks for `high`, `xhigh` or `off`. `medium` counts as `low`.

## Long conversations

A conversation grows up to the window of the model (1,048,576 tokens for Qwen4) or to the free space on the SSD. We have measured Qwen4 up to 524,288 tokens. `--context N` sets a lower limit. Beyond it the client receives the error `context_length_exceeded`, and agents then summarise and go on.

Agents send the whole conversation at every step. Orion keeps up to two conversations open and reads only what is new. It works on one request at a time.

**Stopping a chat while it is being read.** With Qwen4 a long read stops within seconds when another chat is waiting, or after 30 seconds if the same request does not come back.

## When a model goes round in circles

- **Endless reasoning.** When most of the last 512 tokens were already written, or only the room for the answer is left, Orion closes the reasoning and the model answers. On 160 questions this raised the right answers from 144 to 146 and lost none. `--no-brake` turns it off.
- **Repeated actions.** When an agent repeats the same action with the same outcome, Orion adds a note to the result. At the fourth warning about the same action it ends the turn and the model reports what it found.
- **Endless checks.** After 24 successful checks with no change in between, the turn ends with a report.

These controls stop the loop. They do not correct the work.

## Images

With the `vision` model installed, Qwen4 accepts images inside the message (`data:image/...;base64,...`). Web addresses are refused, so nothing is downloaded. The vision part loads only when an image arrives: the first word took 4–12 seconds in our tests.

## OpenCode

Choose *OpenCode on a folder* in the launcher, or start the server and add this to `opencode.json` in your project:

```json
{
  "small_model": "orion/orion-qwen4-nothink",
  "provider": {
    "orion": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Orion (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "orion-qwen4": { "name": "Qwen4 35B", "tool_call": true, "reasoning": true,
                         "limit": { "context": 65536, "output": 8192 } },
        "orion-qwen4-nothink": { "name": "Qwen4 35B, no reasoning", "tool_call": true,
                                 "limit": { "context": 65536, "output": 8192 } }
      }
    }
  }
}
```

`small_model` writes the titles of the sessions: without it they would use the full reasoning.

## Hermes Agent

Hermes Agent needs a context of at least 64,000 tokens, so it works with Qwen4 and Defiant. After installing it from [its official site](https://hermesagent.com/desktop), put this in `~/.hermes/config.yaml`:

```yaml
model:
  provider: custom
  base_url: http://127.0.0.1:8080/v1
  default: orion-qwen4-nothink
```

Then open **Start Hermes.command**. Inside the app you can switch between the Orion models: one is in memory at a time, and it changes at the next message. After 30 minutes without requests the memory is released.

## Claude Code and Codex

Start the server from the launcher, or with `.venv/bin/python -m ssd_kv.hub`. Then, in the folder of your project:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=orion ANTHROPIC_MODEL=orion-qwen4 \
  CLAUDE_CODE_EFFORT_LEVEL=low claude
```

```sh
codex -m orion-qwen4 -c model_provider=orion \
  -c 'model_providers.orion={name="Orion",base_url="http://127.0.0.1:8080/v1",wire_api="responses"}'
```

These hold for that command only and leave your settings as they are. Tools that run on the servers of Anthropic and OpenAI, such as web search, are not available. `low` is the level of reasoning we measured with Qwen4: Claude Code asks for more by itself. We checked both with Qwen4 on a two-file project with two bugs: both fixed them, in 132 and 75 seconds. The first request took 48 and 38 seconds, and 16 and 9 in the next session, because the instructions of the program are kept on the SSD. Larger projects have not been tried.

## Privacy

Everything stays on this Mac. Conversations are saved **unencrypted** in `~/Library/Caches/Orion`, so they can resume after a restart. `--no-chats` and `--no-memory` turn this off. [What is saved](memory.md)

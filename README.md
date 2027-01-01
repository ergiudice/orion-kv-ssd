<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rlg-software-dark.svg">
    <img src="assets/rlg-software-light.svg" alt="rlg.software" width="260">
  </picture>
</p>

<h1 align="center">Orion KV-SSD</h1>

<p align="center"><b>Run AI models and conversations that do not fit in your Mac's memory.</b></p>

<p align="center">
  <a href="README.it.md">Italiano</a> ·
  <a href="#measured-results">Results</a> ·
  <a href="#get-started">Get started</a> ·
  <a href="docs/reference.md">Technical reference</a> ·
  <a href="#contact">Contact</a>
</p>

Orion is a local inference engine for Apple Silicon, built on [MLX](https://github.com/ml-explore/mlx). It keeps on the SSD what a model is not using at that moment, and in memory only the active part.

On a Mac with an M4 chip and 24 GB of memory, Orion runs **Qwen4 35B, a 37 GB model file, within an 8 GiB memory budget**, with conversations of up to **524,288 tokens**. Everything stays on your computer.

> Orion is a research prototype. The numbers below come from one Mac and describe what we measured there, including what does not work well yet.

## What it can do

- **Large models in little memory.** Mixture-of-experts models such as Qwen4 read from the SSD only the experts each word needs.
- **Very long conversations.** The conversation memory (KV cache) lives on the SSD in compressed form. New messages do not reread what came before.
- **Context that grows by itself.** There is no window to choose in advance: the conversation grows on the SSD while memory stays within the budget. From 131,072 to 524,288 tokens the peak goes from 7.66 to 7.96 GiB.
- **Fast drafts, checked.** A small model proposes the next words and the large one verifies every one of them. At temperature 0 the text stays the same, token for token.
- **Coding agents.** An OpenAI-compatible local server with streaming, tool calls and separate reasoning. Used with [OpenCode](docs/en/server.md#opencode) and Hermes Agent. It also speaks the formats of [Claude Code and Codex](docs/en/server.md#claude-code-and-codex).
- **Hermes Agent, from its own app.** [Connected once](docs/en/server.md#hermes-agent), you pick the Orion model from the menu in Hermes: Orion loads it at the next message and frees the memory after 30 minutes without requests.
- **Resume after a restart.** A saved 7,100-token conversation resumes in 5 seconds instead of 40.
- **Images.** With Qwen4 the server reads screenshots, photos and documents. The vision part loads only when an image arrives.
- **Protection from endless loops.** Orion closes a reasoning that goes round in circles, and ends the turn of an agent that keeps repeating the same action.

## Measured results

Mac with M4 chip and 24 GB of memory, Qwen4 35B A3B in Q4_K_M, 8 GiB budget, temperature 0. Measured between 27 December 2026 and 1 January 2027.

### Long conversations

| Conversation | First read | First word of a new question | Writing | Peak memory | Space on SSD |
|---:|---:|---:|---:|---:|---:|
| 131,072 tokens | 7 min 26 s | 3.5–7.1 s | 12.7–14.1 tok/s | 7.66 GiB | 0.6 GiB |
| 262,144 tokens | 16 min 23 s | 5.1–9.0 s | 8.7–9.7 tok/s | 7.77 GiB | 1.25 GiB |
| 524,288 tokens | 37 min 51 s | 7.3–10.2 s | 7.6–8.1 tok/s | 7.96 GiB | 2.5 GiB |

The long first read happens once: after that the conversation stays saved. At 524,288 tokens Orion found 18 facts out of 18 in our synthetic test. Peaks refer to one conversation at a time. [Method and limits](docs/qwen4.md#contesti-fino-a-524288-token-28-dicembre-2026)

### Same text, less waiting

| Use | Before | Now |
|---|---:|---:|
| Chat about a file | 10.3–10.4 tok/s | **14.2 tok/s** |
| Writing in a 131,072-token conversation | 4.9–5.8 tok/s | **11.5–12.9 tok/s** |
| Rewriting a file read by an agent | 18.2 tok/s | **33.5 tok/s** |
| First word after a 380-token message, 524,288-token chat | 11.8 s | **6.0 s** |

Each row compares two versions of Orion on the same work, with identical tokens. They are separate improvements made on different days and do not add up. [All the measurements](docs/qwen4.md)

### Quality

| Test | Result |
|---|---:|
| 160 questions on knowledge, maths, code and instructions | 146 correct |
| 24 simple agent tasks with real tools | 22 solved |
| 12 difficult agent tasks | 6 solved |
| 8 real jobs (websites, a program, texts, analysis), marked blind | 50 out of 80 |

These results describe the model running inside Orion, a community version of Qwen4, with one run per task. The real jobs were marked by another AI model without knowing the author. On real jobs it gives a useful first version that **still needs review**. Our [test log](docs/prove.md) also lists the ideas that did not work.

## Supported models

| Model | Good for | Writing speed |
|---|---|---:|
| Qwen4 35B A3B | The best answers, agents, very long conversations | 8–15 tok/s |
| Defiant 9B | Everyday use and agents | about 10 tok/s, up to 83 when rewriting text |
| [Dory2.0 4B](docs/dory.md) | Short answers at higher speed, quality still being measured | 20–26 tok/s |
| Llama 3.1 8B | Chat | 13–18 tok/s |
| Qwen3 30B A3B | Experiments: 6.5 GB peak instead of 18.6 | 2–7 tok/s |
| [Muse-Glimmer 1.5 30B](docs/glimmer.md) | Single questions without hurry | 1–2.5 tok/s |

Other families need an adapter. Model weights are not included and keep their own licences.

## How it works

1. **Experts on the SSD.** Qwen4 uses a few of its 256 experts per layer for each word. The most used stay in memory, the others are read while the GPU is already working.
2. **Conversation on the SSD.** Keys and values are written to a file in compressed pages. An index in memory picks the parts that matter for each word.
3. **Drafts and verification.** A small DFlash-2 model proposes several words. The large model checks them together in one pass and keeps only the right ones.
4. **A real budget.** Memory is measured on the whole process. When space runs out, Orion reads more from the SSD instead of growing.

## Get started

You need a Mac with an Apple chip. Get the project:

```sh
git clone https://github.com/ergiudice/orion-kv-ssd.git
```

1. Open **Install Orion.command** from the Finder. It prepares everything inside the project folder and asks which models to download: from 0.3 GB, only to try it, to about 37 GB for Qwen4.
2. Open **Start Orion.command** for a chat in the Terminal, OpenCode, Hermes Agent or the server.

[Short guide](docs/en/guide.md)

To connect any program that speaks the OpenAI API, start the server and use `http://127.0.0.1:8080/v1`:

```sh
.venv/bin/python -m ssd_kv.server --model qwen4
```

## Limits

- It runs only on Apple Silicon and has been measured on a single M4 Mac. **Benchmark Orion.command** measures yours in one to three minutes and prepares a table to share. It sends nothing.
- It serves one request at a time.
- The first read of a very long text takes minutes.
- The Qwen4 results come from a community version of the model. The installer downloads the original. In a [shorter check](docs/en/qwen4.md#the-file-the-installer-downloads) it ran at about the same speed and within the same memory, up to 131,072 tokens. The harder tasks were not repeated with it.
- The compressed conversation is a small approximation, chosen because it is much faster. An exact mode is available: 2.8 tok/s at 524,288 tokens.
- With two long conversations open together, an agent session reached 9.2 GiB.
- Saved conversations stay on your Mac **unencrypted**. `--no-chats` and `--no-memory` turn them off.

## Documentation

**In English:** [Short guide](docs/en/guide.md) · [Server and agents](docs/en/server.md) · [Qwen4](docs/en/qwen4.md) · [Conversation memory](docs/en/memory.md) · [Technical reference](docs/reference.md)

**In Italian, with every measurement:** [Qwen4](docs/qwen4.md) · [Server](docs/server.md) · [Test log](docs/prove.md) · [What we are studying](docs/prossimi-passi.md)

## Contact

Orion is made by **rlg.software**. If you are evaluating it at your company, or want to build it into a product, get in touch: context lengths, memory budgets and real uses are the most helpful information.

- Email: [roberto.logiudice@hotmail.it](mailto:roberto.logiudice@hotmail.it)
- Questions, problems and ideas: [open an issue](https://github.com/ergiudice/orion-kv-ssd/issues/new). Issues are public, so please leave out confidential information.

If Orion is useful to you, a star on GitHub helps other people find it.

## License

Copyright 2026 ergiudice. Released under the [Apache License 2.0](LICENSE), which allows commercial use. See [NOTICE](NOTICE) and the [third-party licences](docs/licenze).

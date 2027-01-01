# Orion KV-SSD

**SSD-backed KV cache for Apple Silicon, built on MLX-LM.**

[Guida in italiano](README.it.md) · [Long-context probes](results/LONG_CONTEXT.md) · [Benchmarks](results/SELEZIONE.md) · [Implementation notes](docs/selezione.md)

Orion KV-SSD keeps recent keys and values in a fixed-size ring and streams older pages from a temporary file during both prompt processing and token generation. The goal is to measure how much context a local model can use under a constrained KV memory budget, and what that costs in latency and accuracy.

This is a research prototype for single-request, text-only inference. The standard path keeps the model weights resident. An experimental [Qwen4 35B A3B path](docs/qwen4.md) streams routed experts and individual embedding rows directly from a local Q4_K_M GGUF, with a paged KV cache and native four-token group selection. Use `--memory-gib 8`, `12` or `16` to enable adaptive expert caching, predictive reads and Metal matvecs on packed weights. These are process memory targets. The CLI defaults to the baseline (`0`).

Qwen4 supports optional `--packed-reuse` for mixed KV pages when there is no compressed copy in RAM (`--memory-gib 0`). At a 32 MiB reuse budget, each of the ten sparse layers can retain 216 compressed pages instead of 51 decoded pages. See the [128K comparison](docs/qwen4-riuso-128k.md) for answer checks, KV reads and latency.

With RadixArk's DFlash-2 draft in `.models/qwen4-dflash2`, Qwen4 chat and server propose several tokens at a time and verify each one exactly. Greedy output stays identical token for token: 5.3 → 8.8 tok/s on five new texts at 8 GiB, 6.8–7.0 → 8.6–8.8 on nine real agent requests at 12 GiB (M4, 24 GiB). [Setup and measurements](docs/qwen4.md#modello-ausiliario-dflash-2). Since 24 December 2026 the GPU computes while the missing experts arrive: a further 7.4–7.5 → 9.1–9.7 tok/s on three requests at 8 GiB, same tokens, and a 6,000-token prompt in 26.8 s instead of 35.7. [How and measurements](docs/qwen4.md#esperti-letti-mentre-la-gpu-lavora). After the work of 25 and 26 December, still at 8 GiB and with the same tokens, a chat of three questions generates 12.4–12.8 tok/s, a 1,400-token message in an open chat is read in about 7 s instead of 11.5 ([measurements, in Italian](docs/qwen4.md#file-letti-in-una-chat-aperta)) and a 20,000-token opening prompt in 64 s. Rewriting a file already in the text runs at 15.4–17.0 tok/s instead of 13.0–14.1 ([measurements, in Italian](docs/qwen4.md#disco-e-gpu-insieme-26-dicembre-2026)), editing some of its functions at 12.7–13.3 instead of 11.1–11.9 ([measurements, in Italian](docs/qwen4.md#bozza-che-prosegue-e-calcoli-più-leggeri-26-dicembre-2026)). Since 27 December the GPU no longer stops at each layer: a chat of three questions about a file, alternating runs, goes from 10.3–10.4 to 14.2 tok/s with the same tokens. In long agent chats more experts stay in RAM, 3.8 GiB instead of 2.6 at 49,000 tokens, with about 30% fewer misses ([measurements, in Italian](docs/qwen4.md#più-esperti-in-ram-nelle-chat-lunghe-27-dicembre-2026)). Since 28 December 2026 Qwen4 handles **524,288 tokens in 8 GiB**: about 38 minutes for the first read, then 7–10 s to the first word and 7.4–8.1 tok/s. At 131,072 tokens writing goes from 4.9–5.8 to 11.5–14.1 tok/s with the same tokens ([measurements and limits, in Italian](docs/qwen4.md#contesti-fino-a-524288-token-28-dicembre-2026)). Since 1 January 2027 the compressed conversation is more precise at the same size and speed: a third less error at 131,072 tokens, and 18 facts out of 18 at 524,288 instead of 17 ([measurements, in Italian](docs/qwen4.md#kv-compressa-più-precisa-1-gennaio-2027)). Since the same day long copies are verified up to 96 tokens at a time, in conversations of up to about 51,000 tokens: rewriting an unchanged file goes from 23.0 to 30.4 tok/s, one an agent has read with line numbers from 18.2 to 33.5, same tokens; copied text arrives in blocks, with pauses of up to 3.6 s ([measurements, in Italian](docs/qwen4.md#copie-lunghe-e-pezzi-di-strata-27-dicembre-2026)). With an 8 GiB budget the process peak stays below 8 GiB at every length tested.

Qwen4's experimental `--global-experts` pools expert memory across layers at a positive `--memory-gib` target. In `ssd_kv.document --model qwen4 --head-index`, type `/recall Where is the car?` to search earlier user messages. The index stores unencrypted compressed keys in temporary files and returns up to three candidate previews. It can suggest unrelated messages and never inserts them into the prompt. See the [128K tests at 8 and 12 GiB](docs/qwen4-cache-globale.md).

**Muse-Glimmer 1.5 30B** (Q4_K_M GGUF) answers in the terminal chat and through the server while reading from the SSD the weights that do not fit in RAM. DFlash drafts are verified and the tokens are those of the normal decode, at about 0.4–0.8 s per token. [Usage, measurements and limits](docs/glimmer.md).

## Start

On a configured Mac open [Avvia Orion.command](Avvia%20Orion.command) (menus in Italian): pick a model, then a terminal chat, OpenCode or [Hermes Agent](docs/server.md#hermes-agent) on a folder, or the server for other apps. [Avvia Hermes.command](Avvia%20Hermes.command) opens the Hermes desktop app with every model fit for agents, and you switch model inside the app. [Short guide, in Italian](docs/guida.md). Conversations grow up to the model's window or the free SSD space.

## Ask several questions about one document

```sh
.venv/bin/python -m ssd_kv.document README.md --model smol
```

Pass a UTF-8 text file and enter one question per line. Type `esci` to stop. Choose `smol`, `llama8`, `defiant`, `qwen4` or `qwen3moe` (Qwen3-30B-A3B 4-bit MLX in `.models/qwen3moe`, experts read from the SSD). Each question continues the conversation: earlier questions and answers stay in the context and are not computed again (`ssd_kv/conversation.py`). If the history changes, Orion resumes from the last saved point that still matches, usually the end of the previous question. Without a file it is a plain chat. `--no-chat` restores independent questions, each from the document alone. Chat grows up to the native window and available SSD space. Optionally cap combined question and answer tokens with `--suffix N`. The document and room for the reply must fit in the window. Reuse requires an extra copy of the active ring and model state. The prefix is reused across restarts by default. This stores sensitive model state unencrypted under `~/Library/Caches/Orion/prefixes`, capped at 24 GiB with least recently used copies removed first. Use `--no-persist` to opt out. Use `--cache-dir` to choose a private location or `--refresh` to rebuild. [Storage details and 64K results](docs/persistenza.md).

Try `.venv/bin/python -m ssd_kv.document --model llama8 --adaptive-context` for experimental turn retrieval. The CLI keeps tokenized turns and a lexical index in a private, unencrypted temporary SQLite file, removed on normal exit. It retains the whole document, the first and latest turns, and recognized standing instructions and corrections. Beyond 4,096 history tokens or when the next turn would overflow, a small local logistic classifier scores up to 32 lexical matches. Selected turns stay in order. The CLI reports omissions and refuses ambiguous overflows or requests that require unavailable space. This can change answers and increase first-token latency. The default retains the full conversation up to the limit. The server does not select turns.

For paraphrases, use `--semantic-context` instead of `--adaptive-context`. This optional CLI mode retains all history while it fits. On overflow MiniLM scans the original exchanges in the temporary SQLite archive. JevStyle can add evidence to the protected turns. Both run locally in a separate environment and exit before generation. They add temporary memory and latency, can miss details and can cause a request to be refused. [Setup commands and limits, in Italian](docs/prefill.md#minilm-e-jevstyle).

**Variants.** A model derived from Qwen4 that changes only part of the weights loads as a small file on top of the usual one: `--variant FILE.gguf`. [How it works](docs/qwen4.md#varianti-che-condividono-gli-esperti) (Italian).

**Images.** With Qwen4 the server also reads screenshots, photos and documents, loading the vision encoder only when an image arrives. [How to enable it](docs/server.md#immagini) (Italian).

**Dory2.0 4B.** A small NVIDIA model that runs its middle layers one to four times. With two loops it writes 26 tokens per second on average, with four 20, in less than 8 GiB. Quality is still being measured. [Notes](docs/dory.md) (Italian).

**With OpenCode, Unsloth Studio and other agents.** `.venv/bin/python -m ssd_kv.server --model defiant` serves Orion with the OpenAI API at `http://127.0.0.1:8080/v1`: streaming, tool calls, separate reasoning and conversation reuse across requests. If Qwen4's reasoning goes round in circles, Orion closes it so the answer still arrives. With OpenCode a file-reading task takes about 1 minute 10 seconds with Defiant and 2 minutes with Qwen4. The agent's system prompt stays on disk: from the second session the same task takes 30 seconds with Defiant (first request 52 to 8 seconds) and Qwen4's first request drops from 67 to 20 seconds. In a new folder the first word takes 4 seconds with Defiant and 13 with Qwen4. [Setup, measurements and limits, in Italian](docs/server.md). Conversations resume after a restart (Qwen4, 7,100 tokens: 40 → 5 s) and a chat can use what you said in another one. The texts stay on this Mac, unencrypted: `--no-chats` and `--no-memory` turn this off. [Conversation memory, in Italian](docs/memoria.md). Qwen4 uses raw completion and an 8 GiB target by default. The other models use a chat template and allow temporary activation storage when one KV layer fits but the whole prompt does not. This trades extra file writes for fewer KV reads. The standard CLI opts in with `--spill-hidden`. [Costs, limits and measurements in Italian](docs/prefill.md). An agent that cannot see images can check a web page with `python3 ssd_kv/look.py PAGE`: it opens the page on a computer and on a phone and says in words what is wrong ([how](docs/server.md#controllare-una-pagina-senza-vederla)).

## Run a small model

Use an Apple Silicon Mac with Metal, Python 3.11 and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root. The download script fetches [SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and checks its SHA-256 digests. Model weights are excluded from this repository.

```sh
uv venv --python 3.11 .venv
uv pip install -r requirements.lock
sh scripts/download_smol.sh
.venv/bin/python -m pytest tests -q
printf '%s' 'What is the capital of France?' | .venv/bin/python -m ssd_kv --prefetch --tokens 16
```

From the Finder, `Avvia Orion.command` starts a chat, OpenCode or the server with the models it finds. To force a longer prompt through selective decoding, run the following command.

```sh
.venv/bin/python -c 'print("A blue notebook is on the desk. " * 68 + "What is the capital of France?")' \
  | .venv/bin/python -m ssd_kv --ram-mib 4 --disk-mib 256 --page 128 --fraction 0.5 --prefetch --tokens 12
```

The answer goes to stdout. JSON on stderr reports logical file reads and writes. Short prompts may fit entirely in the ring. Set `--fraction 1` for full attention, the default. The memory budget covers the FP16 page pool, transfer reserve and page index. Weights, recurrent states, allocator caches, working tensors and macOS memory fall outside that budget.

## Faster inference with bounded extra memory

Run this command for independent requests with one model load. Type `esci` to exit. All pages are used by default. Adaptive selection is optional and can significantly change Defiant outputs.

```sh
.venv/bin/python -m ssd_kv --interactive --stream --fraction 1 --prefetch \
  --workspace-mib 32 --reuse-mib 6 --lookahead --ram-mib 4 --ssd-bits 16 --tokens 96
```

The standard CLI also offers experimental `--speculative` (spec-10-8). It drafts up to eight tokens using 10% of cold pages, verifies against all pages and streams only verified output. Use it without `--adaptive` or `--fraction`. Full serial decoding remains the default. Near ties can still change output through rounding, and rechecking them can cost more than serial decoding. [Usage and Defiant validation in Italian](docs/selezione.md#decodifica-speculativa-con-verifica-completa).

During decoding, `--reuse-mib` sets aside part of the workspace for frequently used pages. `--lookahead` enables bounded prefetching for the next attention layer while MLX computes the current layer. Only pages selected by the actual query enter attention. Both options are off by default in the CLI. With `--workspace-mib auto` and `--lookahead`, the workspace also covers the read-ahead window, so decoding stays on fused attention, the reference path. Each layer's fused attention runs asynchronously: Orion reads the next layer's pages and stores the previous layer's K/V while the GPU computes, with bit-identical logits (Llama 8B at 1K: 5.8 → 14.2 tok/s without lookahead, 16.6 with it). `--reuse-mib auto`, the default in the CLI and `ssd_kv.document`, keeps KV pages resident in RAM and resizes them at every decode step from free memory: they grow with the context while a system margin (one eighth of RAM, at least 1.5 GiB), the workspace and the expert cache stay free, and shrink when other programs need memory, from free RAM and the macOS kernel pressure level (a warning releases half the pages per step, critical all of them), since available memory includes compressible pages and reacts late; the freed buffers go back to the system. With 8 GiB taken by another active program mid-generation (Llama 8B, 32K), Orion releases everything within three steps, behaves like no reuse (initial stall 29 s vs 22 s, swap +3.4 GB vs +2.7 GB) and is back at 4.2 tok/s two steps after the memory is freed. Only where pages come from changes, so logits stay bit-identical (Llama 8B at 32K: 1.7 → 4.2 tok/s, file reads over 16 steps 63.8 → 4.0 GB; at 8K: 5.3 → 10.2). With streamed MoE experts the context's KV pages come before the expert cache: a resident page saves a read at every step, a cached expert only when a token routes to it. The expert cache gets what is left (at least 1 GiB) and gives memory back first under pressure. After a prefill Orion returns MLX's pool of freed buffers to the system (up to 10 GB in our runs). Qwen3-MoE at 32K: 1.6–1.7 → 2.55 tok/s, bit-identical logits. A number reserves a fixed share of the workspace instead, up to half.

Qwen3-MoE models in MLX format are supported too: attention, router and shared weights stay in memory, while the stacked experts are read from the model's safetensors on demand through a RAM cache (half of what stays free after 4 GiB), bit-identical to the model fully in memory (`ssd_kv/moe.py`). Verified on Qwen3-30B-A3B 4-bit: identical logits over 2K tokens and 16 steps, 6.5 GB peak instead of 18.6 GB. Missing experts are read concurrently, and during prefill the next layer is read ahead into the OS cache. The standard CLI defaults to FP16, `--ram-mib auto` (two recent pages per layer plus the transfer reserve, fixed per model and page, never from free RAM, because with compressed `--ssd-bits` the number of hot pages changes the output) and `--workspace-mib auto` / `--disk-mib auto`: the workspace comes from free RAM, up to what the whole context needs, keeping a quarter of available memory (at least 1.5 GiB) free; if one full layer does not fit, hidden activations spill to the SSD, and below that Orion streams pages. The KV file is sized to the context and refused with a message when the SSD lacks room plus a 2 GiB margin. `--workspace-mib 0` forces page streaming. With workspace, the engine processes the initial prompt layer by layer and merges adjacent selected reads before using MLX fused attention. `--workspace-mib` covers retained hidden chunks and a layer’s KV during prefill, or the estimated attention inputs during decoding. It is separate from `--ram-mib` and excludes transient kernel allocations. When space runs out, Orion continues with smaller page operations.

`--ssd-bits 8` or `4` compresses only evicted KV pages. Both modes are lossy. Use 16 for fidelity. See the [Italian performance guide and benchmark commands](docs/velocita.md). The measurements below predate these optional paths.

## How it works

- [Storage](ssd_kv/store.py) uses a private temporary file, fixed-size records, checksums and positional I/O. The file is closed at the end of each session.
- [Exact attention](ssd_kv/attention.py) visits every page and combines the results with an online softmax in FP32. Numerical differences from native attention are possible.
- [Selective decode](ssd_kv/index.py) ranks pages using per-head key extrema and the current query, inspired by [Quest](https://proceedings.mlr.press/v235/tang24l.html). It keeps the first page and recent tokens, then spends the remaining read budget on high-scoring pages. Prefill uses all pages. Skipping or quantizing pages can change the answer.

## Measurements on an Apple M4 with 24 GiB

Median decode speed in tokens/s across five synthetic prompts of 1,088 tokens each. Each run compares 12 decode steps with the same input tokens. The final column measures logical reads per step at a 50% page budget.

| Model | Resident FP16 KV | Full file reads | 50% reads | 25% reads | MB/step at 50% |
|---|---:|---:|---:|---:|---:|
| Llama 3.1 8B Instruct, MLX 4-bit | 21.79 | 4.35 | 5.10 | 4.83 | 67.63 |
| Defiant Fable 9B, converted MLX 8-bit | 11.24 | 7.26 | 8.43 | 9.03 | 16.91 |

Both models matched the full-read greedy choices on all 60 measured positions at 50%. In a separate free-generation test, Defiant answered one of three retrieval questions incorrectly at 25%. A resident cache was fastest when it fit. These small samples do not establish general quality or sustained SSD throughput.

See [raw Llama measurements](results/llama8-selection/runs.jsonl), [raw Defiant measurements](results/defiant-selection/runs.jsonl) and the [SmolLM2 context sweep](results/RISULTATI.md). The Defiant importer is specific to one Qwen3.5 GGUF checksum and converts a text-only copy to MLX. The paging engine runs inside MLX. Ollama was used separately for a [one-prompt sanity check](results/defiant-selection/ollama.json).

## Adaptive reads

Use `--adaptive` instead of `--fraction` to choose a page budget independently for each attention layer and decode token. The first page is always included. Among the remaining candidates the selector tests whether 25% or 50% of all cold pages suffice to cover 65% of the normalized head votes. When neither suffices, it reads every page. This is a heuristic and can miss relevant context. A full read on one layer cannot correct earlier approximations.

The [long-context experiments](results/LONG_CONTEXT.md) use 512-token pages and hold the question out until after prefill. The common prefix is computed once for each length and model. All trials use the same cold file and restore the logical end of the last page and the recurrent state. Only the benchmark rewinds the tail. The full generation CLI is append-only.

To repeat the experiments with the two models already installed, choose new output directories. Both commands run a long prefill and substantial disk reads. The Llama experiment uses about 2.2 GB of temporary storage at the longest tested prefix.

```sh
.venv/bin/python -m ssd_kv.long_context --model .models/llama8 --ram-mib 96 --output results/local-long-8b
.venv/bin/python -m ssd_kv.long_context --model .models/defiant --ram-mib 32 --output results/local-long-9b
```

On the 16,640-token probes, adaptive reads reduced logical bytes by **71.1% for Llama** and **75.0% for Defiant** during the 14-token question. Including prefill, savings were 33.7% and 35.6%. Both retrieved the correct word. Defiant always chose the 25% budget in these probes. Testing on diverse documents and longer generated answers remains necessary.

The same long-context settings can be used for a text file on the 8B model.

```sh
.venv/bin/python -m ssd_kv --model .models/llama8 --page 512 --ram-mib 96 \
  --disk-mib 2304 --adaptive --prefetch --tokens 64 < prompt.txt
```

## Benchmark data

Use `prompts/` for private input files and a fresh directory under `results/` for each run. Git ignores new files there by default. Changes to previously published files are still tracked. Review synthetic prompts, token IDs and model filenames before sharing a run. Token IDs can be decoded.

The published benchmarks retain chip and RAM capacity, software versions, checksums and process measurements. The current benchmark tools omit local paths, wall-clock timestamps, free space and system-wide counters. The archived code in `results/selection-source/` predates these changes. Use `ssd_kv/` for new runs.

## Evaluating Orion at work?

If you are testing Orion at your company or integrating it into a commercial product, you are welcome to [contact @ergiudice through a GitHub issue](https://github.com/ergiudice/orion-kv-ssd/issues/new). Context lengths, memory budgets and integration feedback are especially useful. Issues are public, so please leave out confidential information.

Contact is optional. Apache 2.0 permits evaluation and commercial use without prior approval.

## License

Copyright 2026 ergiudice. Orion KV-SSD is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Third-party dependencies and model weights remain subject to their own licenses.

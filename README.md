# VelaKV

**SSD-backed KV cache for Apple Silicon, built on MLX-LM.**

[Guida in italiano](README.it.md) · [Benchmarks](results/SELEZIONE.md) · [Implementation notes](docs/selezione.md)

VelaKV keeps recent keys and values in a fixed-size ring and streams older pages from a temporary file during both prompt processing and token generation. The goal is to measure how much context a local model can use under a constrained KV memory budget, and what that costs in latency and accuracy.

This is a research prototype for single-request, text-only inference. The current experiments impose a small KV budget on models that also fit in unified memory with a resident cache. Testing beyond physical memory capacity is still ahead.

## Run a small model

Use an Apple Silicon Mac with Metal, Python 3.11 and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root. The download script fetches [SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and checks its SHA-256 digests. Model weights are excluded from this repository.

```sh
uv venv --python 3.11 .venv
uv pip install -r requirements.lock
sh scripts/download_smol.sh
.venv/bin/python -m pytest -q
./Avvia.command
```

Press Return at the prompt for a built-in demo. To force a longer prompt through selective decoding, run the following command.

```sh
.venv/bin/python -c 'print("A blue notebook is on the desk. " * 68 + "What is the capital of France?")' \
  | .venv/bin/python -m ssd_kv --ram-mib 4 --disk-mib 256 --page 128 --fraction 0.5 --prefetch --tokens 12
```

The answer goes to stdout. JSON on stderr reports logical file reads and writes. Short prompts may fit entirely in the ring. Set `--fraction 1` for full attention, the default. The memory budget covers the FP16 page pool, transfer reserve and page index. Weights, recurrent states, allocator caches, working tensors and macOS memory fall outside that budget.

## How it works

- [Storage](ssd_kv/store.py) uses a private temporary file, fixed-size records, checksums and positional I/O. The file is closed at the end of each session.
- [Exact attention](ssd_kv/attention.py) visits every page and combines the results with an online softmax in FP32. Numerical differences from native attention are possible.
- [Selective decode](ssd_kv/index.py) ranks pages using per-head key extrema and the current query, inspired by [Quest](https://proceedings.mlr.press/v235/tang24l.html). It keeps the first page and recent tokens, then spends the remaining read budget on high-scoring pages. Prefill remains exact. Skipping pages can change the answer.

## Measurements on an Apple M4 with 24 GiB

Median decode speed in tokens/s across five synthetic prompts of 1,088 tokens each. Each run compares 12 decode steps with the same input tokens. The final column measures logical reads per step at a 50% page budget.

| Model | Resident FP16 KV | Full file reads | 50% reads | 25% reads | MB/step at 50% |
|---|---:|---:|---:|---:|---:|
| Llama 3.1 8B Instruct, MLX 4-bit | 21.79 | 4.35 | 5.10 | 4.83 | 67.63 |
| Defiant Fable 9B, converted MLX 8-bit | 11.24 | 7.26 | 8.43 | 9.03 | 16.91 |

Both models matched the full-read greedy choices on all 60 measured positions at 50%. In a separate free-generation test, Defiant answered one of three retrieval questions incorrectly at 25%. A resident cache was fastest when it fit. These small samples do not establish general quality or sustained SSD throughput.

See [raw Llama measurements](results/llama8-selection/runs.jsonl), [raw Defiant measurements](results/defiant-selection/runs.jsonl) and the [SmolLM2 context sweep](results/RISULTATI.md). The Defiant importer is specific to one Qwen3.5 GGUF checksum and converts a text-only copy to MLX. The paging engine runs inside MLX. Ollama was used separately for a [one-prompt sanity check](results/defiant-selection/ollama.json).

## Next experiments

Profile page transfer and attention separately, evaluate query-dependent read budgets, then test longer contexts against the same full-attention reference. The current selector uses a fixed fraction and ranks pages dynamically.

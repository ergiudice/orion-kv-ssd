# Adaptive reads on longer contexts

Apple M4, 24 GiB. One synthetic prefix per model and length, 512 tokens per page, one hot page per full-attention layer. Each trial starts from the same exact prefill. The held-out question is fed one token at a time with the indicated policy. The answer is the greedy next token. The expected word is **orange**. The fact is at 46% of the prefix, surrounded by repeated distractors.

Steps/s measures the single-token forward pass including selection, file reads and argmax. The match count includes intermediate next-token predictions on the same input sequence. This retrieval probe predicts only one answer token. Sustained free generation remains unmeasured. Reads are logical file bytes including record padding. The Saved column applies to the question only. All three modes use the same complete prefill.

## Llama 3.1 8B Instruct · MLX 4-bit

| Prefix tokens | Policy | MB/step | Saved | Steps/s | Matches vs exact | Answer |
|---:|---|---:|---:|---:|---:|---|
| 8,448 | Exact | 1075.8 | 0.0% | 1.39 | 14/14 | 'orange' |
| 8,448 | 50% | 537.9 | 50.0% | 2.52 | 14/14 | 'orange' |
| 8,448 | Auto | 290.6 | 73.0% | 3.02 | 14/14 | 'orange' |
| 16,640 | Exact | 2151.7 | 0.0% | 0.80 | 14/14 | 'orange' |
| 16,640 | 50% | 1075.8 | 50.0% | 1.53 | 14/14 | 'orange' |
| 16,640 | Auto | 622.0 | 71.1% | 2.31 | 14/14 | 'orange' |

- **8,448 tokens** · Prefill 71.5 s, 8.07 GB read and 1.08 GB written. Including prefill, Auto saved 47.5% of logical reads across this short question. Auto decisions at 25% / 50% / 100% were 412 / 36 / 0. The page pool, transfer reserve and index total 74.01 MiB.
- **16,640 tokens** · Prefill 190.1 s, 33.35 GB read and 2.15 GB written. Including prefill, Auto saved 33.7% of logical reads across this short question. Auto decisions at 25% / 50% / 100% were 378 / 70 / 0. The page pool, transfer reserve and index total 76.01 MiB.

[Raw measurements](long-llama8/runs.jsonl) · [Manifest](long-llama8/manifest.json)

## Defiant Fable 9B · converted MLX 8-bit

| Prefix tokens | Policy | MB/step | Saved | Steps/s | Matches vs exact | Answer |
|---:|---|---:|---:|---:|---:|---|
| 8,448 | Exact | 269.0 | 0.0% | 3.84 | 14/14 | 'orange' |
| 8,448 | 50% | 134.5 | 50.0% | 4.95 | 14/14 | 'orange' |
| 8,448 | Auto | 67.2 | 75.0% | 6.17 | 14/14 | 'orange' |
| 16,640 | Exact | 537.9 | 0.0% | 2.67 | 14/14 | 'orange' |
| 16,640 | 50% | 269.0 | 50.0% | 3.87 | 14/14 | 'orange' |
| 16,640 | Auto | 134.5 | 75.0% | 4.94 | 14/14 | 'orange' |

- **8,448 tokens** · Prefill 51.8 s, 2.02 GB read and 0.27 GB written. Including prefill, Auto saved 48.8% of logical reads across this short question. Auto decisions at 25% / 50% / 100% were 112 / 0 / 0. The page pool, transfer reserve and index total 24.51 MiB.
- **16,640 tokens** · Prefill 112.9 s, 8.34 GB read and 0.54 GB written. Including prefill, Auto saved 35.6% of logical reads across this short question. Auto decisions at 25% / 50% / 100% were 112 / 0 / 0. The page pool, transfer reserve and index total 25.01 MiB.

[Raw measurements](long-defiant/runs.jsonl) · [Manifest](long-defiant/manifest.json)

Auto selects the smallest of 25% and 50% that covers at least 65% of the normalized page votes. Otherwise it reads all pages. The first page is pinned and omitted from vote normalization. These votes estimate relevance and cannot certify answer quality. The experiment is too small to rank modes by latency reliably. The memory budget excludes model weights, activations, macOS caches and recurrent states.

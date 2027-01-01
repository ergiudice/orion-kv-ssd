# Qwen4 35B A3B in Orion

[Project page](../../README.md) · [Short guide](guide.md) · [Full notes and measurements, in Italian](../qwen4.md)

Qwen4 35B A3B is a mixture-of-experts model. In Q4_K_M its file takes about 37 GB. Orion runs it with an 8 GiB budget for the whole process.

## What stays in memory and what does not

- **Experts.** Each of the 40 layers has 256 experts and uses 8 of them for each token. The most used stay in memory in compressed form, the others are read from the model file. The GPU keeps working while they arrive.
- **Conversation.** Keys and values are written to a file on the SSD, with 4-bit keys and 2-bit values. Ten layers use the model's own index to choose up to 512 groups of four tokens, and only their pages are needed.
- **Embedding tables.** They stay on the SSD, and only the rows needed are read.

`--memory-gib` changes the budget. In our tests 12 GiB gave at most 15% more speed in short chats and nothing at 131,072 tokens, so the default stays 8.

## Drafts

[DFlash-2 by RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) proposes up to 7 tokens and Qwen4 checks all of them. Text already in the conversation is proposed too, which makes rewriting a file faster. Every token is the one Qwen4 would have chosen alone.

## Speed

M4, 24 GB, 8 GiB budget, temperature 0.

| Use | Writing |
|---|---:|
| Chat about a 1,300-token file | 14.2 tok/s |
| Rewriting an unchanged file | 30.4 tok/s |
| Conversation of 131,072 tokens | 12.7–14.1 tok/s |
| Conversation of 262,144 tokens | 8.7–9.7 tok/s |
| Conversation of 524,288 tokens | 7.6–8.1 tok/s |

Reading is slower than on a machine that holds the whole model: 131,072 tokens take 7 min 26 s, and 524,288 take 37 min 51 s. A new message of 380 tokens in a 524,288-token conversation waits 6 seconds for its first word.

## How exact it is

The compressed conversation is an approximation. Compared with the exact one on 24 requests at 131,072 tokens, the average error of the predictions (KL divergence) is 0.043. At 524,288 tokens both found 18 facts out of 18 in our synthetic test. The exact mode writes at 2.8 tok/s at that length, against about 8.

## Which file to use

### The file the installer downloads

The installer downloads the Q4_K_M file of [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF), made from the original Qwen4. Our full measurements were made with a community version of the same structure, so the answers can differ. On 1 January 2027 we downloaded the original with the installer's script and compared the two:

| | Original | Version we measured |
|---|---:|---:|
| Writing, short chats (median of 3) | 15.6 tok/s | 15.9 tok/s |
| Reading 131,072 tokens | 7 min 23 s | 7 min 27 s |
| Writing at 131,072 tokens, two answers | 15.5 and 13.6 tok/s | 14.9 and 15.1 tok/s |
| Peak memory at 131,072 tokens | 7.55 GiB | 7.59 GiB |
| Questions about images | 12 of 12 | 11 of 12 |
| Everyday agent tasks | 23 of 24, 902 s | 22 of 24, 650 s |

The original took longer on the agent tasks because it reasoned more in three of them. We also asked it for a command-line expense tracker: it works, but it accepted `nan` as an amount and did not apply a limit when the same category was written with different capitals. Not repeated with this file: the 12 hard tasks, the 160 questions, a website and contexts beyond 131,072 tokens.

To use another file with the same structure: `--gguf FILE`. The experts must be in Q4_K or Q6_K. Files split in several parts are not supported.

`--variant FILE` loads a small file with only the matrices that change, on top of the usual one. [How it works, in Italian](../qwen4.md#varianti-che-condividono-gli-esperti)

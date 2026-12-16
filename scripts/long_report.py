"""Cross-check actual reads against page decisions and summarize the long trials."""
import json
from pathlib import Path


def summarize(root):
    env = json.loads((root / "manifest.json").read_text())
    rows = [json.loads(line) for line in (root / "runs.jsonl").read_text().splitlines()]
    detail = []
    for context in env["args"]["contexts"]:
        runs = {r["fraction"]: r for r in rows if r["context"] == context}
        assert set(runs) == {1, .5, None}
        exact = runs[1]
        cold = (context-1)//env["args"]["page"] + 1 - exact["slots"]
        record = exact["record_bytes"]
        layers = env["full_layers"]
        assert exact["write_bytes"] == cold*record*layers
        assert exact["slots"] == 1
        assert exact["prefill_read_bytes"] == cold*(cold-1)//2*layers*record
        for frac, name in [(1, "Exact"), (.5, "50%"), (None, "Auto")]:
            r = runs[frac]
            assert r["nocache"] and r["question"] == exact["question"]
            assert r["hot_bytes"]+r["index_bytes"]+r["reserve"] <= env["args"]["ram_mib"]*2**20
            if frac is None:
                counts = [r["decisions"].get(str(k), 0) for k in (25,50,100)]
                assert sum(counts) == r["steps"] * layers
                records = sum(v*((cold*p+99)//100) for p,v in zip((25,50,100),counts))
                detail.append((context, counts, r))
            else:
                records = r["steps"]*layers*int(cold*frac)
            assert records*record == r["read_bytes"]
            assert r["matches"] == sum(x==y for x,y in zip(r["predictions"],exact["predictions"]))
            print(f'| {context:,} | {name} | {r["read_bytes"]/r["steps"]/1e6:.1f} | '
                  f'{r["saved"]:.1%} | {r["step_tps"]:.2f} | {r["matches"]}/{r["steps"]} | '
                  f'{r["answer"]!r} |')
    print()
    for context, counts, r in detail:
        exact_bytes = r["write_bytes"]*r["steps"]
        overall = (exact_bytes-r["read_bytes"])/(r["prefill_read_bytes"]+exact_bytes)
        print(f'- **{context:,} tokens** · Prefill {r["prefill_s"]:.1f} s, '
              f'{r["prefill_read_bytes"]/1e9:.2f} GB read and {r["write_bytes"]/1e9:.2f} GB written. '
              f'Including prefill, Auto saved {overall:.1%} of logical reads across this short question. '
              f'Auto decisions at 25% / 50% / 100% were {counts[0]} / {counts[1]} / {counts[2]}. '
              f'The page pool, transfer reserve and index total '
              f'{(r["hot_bytes"]+r["index_bytes"]+r["reserve"])/2**20:.2f} MiB.')
    print(f'\n[Raw measurements]({root.name}/runs.jsonl) · [Manifest]({root.name}/manifest.json)\n')


print("""# Adaptive reads on longer contexts

Apple M4, 24 GiB. One synthetic prefix per model and length, 512 tokens per page, one hot page per full-attention layer. Each trial starts from the same exact prefill. The held-out question is fed one token at a time with the indicated policy. The answer is the greedy next token. The expected word is **orange**. The fact is at 46% of the prefix, surrounded by repeated distractors.

Steps/s measures the single-token forward pass including selection, file reads and argmax. The match count includes intermediate next-token predictions on the same input sequence. This retrieval probe predicts only one answer token. Sustained free generation remains unmeasured. Reads are logical file bytes including record padding. The Saved column applies to the question only. All three modes use the same complete prefill.\n""")
for folder, label in [("long-llama8", "Llama 3.1 8B Instruct · MLX 4-bit"),
                      ("long-defiant", "Defiant Fable 9B · converted MLX 8-bit")]:
    print(f"## {label}\n")
    print("| Prefix tokens | Policy | MB/step | Saved | Steps/s | Matches vs exact | Answer |")
    print("|---:|---|---:|---:|---:|---:|---|")
    summarize(Path("results")/folder)
print("Auto selects the smallest of 25% and 50% that covers at least 65% of the normalized page votes. "
      "Otherwise it reads all pages. The first page is pinned and omitted from vote normalization. "
      "These votes estimate relevance and cannot certify answer quality. The experiment is too small to rank modes by latency reliably. "
      "The memory budget excludes model weights, activations, macOS caches and recurrent states.")

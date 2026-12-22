"""Replay actual Qwen4 routes. Estimates reads, never execution time.

Use after qwen_long_eval.py. Capacity follows the measured run at each step.
All eight routed experts count, including misses not admitted to the cache.
"""
import argparse
from collections import Counter, OrderedDict
from itertools import islice
import json
from pathlib import Path

import numpy as np


def read_trace(folder, name):
    records = list(map(json.loads, (folder / f"{name}.jsonl").read_text().splitlines()))
    sizes = np.asarray(records[0]["sizes"], dtype=np.int64)
    steps = []
    for row in records[1:]:
        with np.load(folder / f"{name}-{row['question']}.npz") as a:
            assert len(a["ids"]) == row["suffix"] + len(row["tokens"]) - 1
            for t, (ids, caps) in enumerate(zip(a["ids"].tolist(), a["capacity"].tolist())):
                steps.append((t, t >= row["suffix"], ids, caps))
    return sizes.tolist(), steps


def replay(sizes, steps, policy):
    layers = len(sizes)
    cache = [OrderedDict() for _ in sizes]
    freq = [Counter() for _ in sizes]
    misses, requests = np.zeros(layers, np.int64), np.zeros(layers, np.int64)
    batches = Counter()
    occupied = []
    shared = OrderedDict()
    held = 0
    for t, generating, routes, caps in steps:
        if policy.startswith("global"):
            budget = sum(c*s for c, s in zip(caps, sizes))
            while held > budget:
                held -= sizes[shared.popitem(last=False)[0][0]]
        for layer, (ids, cap, size) in enumerate(zip(routes, caps, sizes)):
            period = 32 if policy.endswith("32") else 8
            if (t+1) % period == 0:
                freq[layer] = Counter({k: v//2 for k, v in freq[layer].items() if v > 1})
            counts = freq[layer]
            counts.update(ids)
            if policy.startswith("global"):
                keys = [(layer, e) for e in ids]
                absent = [key for key in keys if key not in shared]
                for key in keys:
                    if key in shared:
                        shared.move_to_end(key)
                for key in absent:
                    if size > budget:
                        continue
                    while held+size > budget:
                        if policy == "global_lru":
                            victim = next(iter(shared))
                        else:
                            victim = min(islice(shared, 8), key=lambda k: freq[k[0]][k[1]])
                        del shared[victim]
                        held -= sizes[victim[0]]
                    shared[key] = None
                    held += size
            else:
                bank = cache[layer]
                while len(bank) > cap:
                    bank.popitem(last=False)
                absent = [e for e in ids if e not in bank]
                for e in ids:
                    if e in bank:
                        bank.move_to_end(e)
                if cap:
                    for e in absent:
                        if len(bank) == cap:
                            if policy == "lru":
                                bank.popitem(last=False)
                            else:
                                victim = min(islice(bank, 8), key=counts.__getitem__)
                                if policy.startswith("admit") and counts[e] < counts[victim]:
                                    continue
                                del bank[victim]
                        bank[e] = None
            if generating:
                misses[layer] += len(absent)
                requests[layer] += len(ids)
                batches[len(absent)] += 1
        if generating:
            used = held if policy.startswith("global") else sum(
                len(bank)*s for bank, s in zip(cache, sizes))
            assert used <= sum(c*s for c, s in zip(caps, sizes))
            occupied.append(used)
    rates = 1 - misses / requests
    return dict(policy=policy, hits=int((requests-misses).sum()), requests=int(requests.sum()),
                mean_held_bytes=float(np.mean(occupied)), batches=batches,
                miss_bytes=int(misses @ sizes), hit_rate=float(1-misses.sum()/requests.sum()),
                layer_min=[int(rates.argmin()), float(rates.min())],
                layer_max=[int(rates.argmax()), float(rates.max())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for path in sorted(args.folder.glob("[0-9]*-*.jsonl")):
        sizes, steps = read_trace(args.folder, path.stem)
        for policy in ("orion", "lru", "global_lru", "global8", "global32", "admit8",
                       "age32", "admit32"):
            print(json.dumps(dict(run=path.stem, **replay(sizes, steps, policy))))


if __name__ == "__main__":
    main()

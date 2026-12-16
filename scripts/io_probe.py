"""Small bounded positional-read probe, no privileged cache purge."""
import fcntl
import json
import os
import random
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product

SIZE = 64 * 2**20
rng = random.Random(42)


def probe(f, size, order, depth):
    offsets = list(range(0, SIZE, size))
    if order == "random":
        rng.shuffle(offsets)

    def read(offset):
        t = time.perf_counter()
        if len(os.pread(f.fileno(), size, offset)) != size:
            raise OSError("Lettura incompleta")
        return (time.perf_counter()-t)*1000

    with ThreadPoolExecutor(depth) as pool:
        start = time.perf_counter()
        durations = list(pool.map(read, offsets))
        elapsed = time.perf_counter()-start
    return dict(order=order, workers=depth, block_bytes=size, bytes=SIZE,
                seconds=elapsed, MB_s=SIZE/elapsed/1e6,
                p50_ms=statistics.median(durations), p95_ms=sorted(durations)[int(.95*len(durations))])


with tempfile.TemporaryFile(dir=".", buffering=0) as f:
    if hasattr(fcntl, "F_NOCACHE"):
        fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
    for _ in range(SIZE//2**20):
        if f.write(os.urandom(2**20)) != 2**20:
            raise OSError("Scrittura incompleta")
    os.fsync(f.fileno())
    cases = list(product([64*1024, 512*1024, 2**20], ["random", "sequential"], [1, 4]))
    for repeat in range(5):
        rng.shuffle(cases)
        for case in cases:
            row = probe(f, *case)
            print(json.dumps(dict(**row, nocache=hasattr(fcntl, "F_NOCACHE"), repeat=repeat)))

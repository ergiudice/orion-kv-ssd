"""SSD layout microbenchmark, not model inference. Uses synthetic Q4_K rows."""
import fcntl
import json
import os
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median


EXPERTS = 256
PART = 4096 * 144  # 2048 x 512 GGUF Q4_K


def prepare(f, packed):
    fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
    rng = random.Random(42)
    for expert in range(EXPERTS):
        for part in range(3):
            offset = 3*expert+part if packed else part*EXPERTS+expert
            if os.pwrite(f.fileno(), rng.randbytes(PART), offset*PART) != PART:
                raise OSError("Scrittura incompleta")
    os.fsync(f.fileno())


def fetch(pool, fd, ids, packed):
    if packed:
        jobs = [pool.submit(os.pread, fd, 3*PART, e*3*PART) for e in ids]
    else:
        jobs = [pool.submit(os.pread, fd, PART, (part*EXPERTS+e)*PART)
                for e in ids for part in range(3)]
    result = [job.result() for job in jobs]
    if sum(map(len, result)) != 3*PART*len(ids):
        raise OSError("Lettura incompleta")
    return result


def main():
    with tempfile.TemporaryFile() as separated, tempfile.TemporaryFile() as packed, \
            ThreadPoolExecutor(max_workers=4) as pool:
        prepare(separated, False)
        prepare(packed, True)
        files = [separated.fileno(), packed.fileno()]
        for size in (1, 2, 4):
            order = random.Random(100+size).sample(range(EXPERTS), 128)
            batches = [order[i:i+size] for i in range(0, len(order), size)]
            check = batches[0]
            assert b"".join(fetch(pool, files[0], check, False)) == b"".join(
                fetch(pool, files[1], check, True))
            elapsed = [[], []]
            for layout in (0, 1, 1, 0, 0, 1, 1, 0):
                start = time.perf_counter()
                for batch in batches:
                    fetch(pool, files[layout], batch, layout)
                elapsed[layout].append((time.perf_counter()-start)*1000/len(batches))
            print(json.dumps(dict(batch=size, samples_ms=elapsed,
                                  median_ms=[median(v) for v in elapsed])), flush=True)


if __name__ == "__main__":
    main()

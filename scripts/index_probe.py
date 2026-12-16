"""Measure the per-page CPU cost of indexing a contiguous FP16 key tensor."""
from timeit import repeat
from statistics import median

import numpy as np


def probe():
    keys = np.random.default_rng(42).standard_normal((8, 512, 128)).astype("f2")
    out = np.empty((2, 8, 128), dtype="f2")

    def before():
        if not np.isfinite(keys).all():
            raise ValueError
        np.min(keys, axis=1, out=out[0])
        np.max(keys, axis=1, out=out[1])

    def after():
        work = keys.astype("f4")
        np.min(work, axis=1, out=out[0])
        np.max(work, axis=1, out=out[1])
        if not np.isfinite(out).all():
            raise ValueError

    before()
    expected = out.copy()
    after()
    np.testing.assert_array_equal(out, expected)
    for operation in (before, after):
        seconds = repeat(operation, number=100, repeat=5)
        print(operation.__name__, "ms/page", round(median(seconds)*10, 4))


if __name__ == "__main__":
    probe()

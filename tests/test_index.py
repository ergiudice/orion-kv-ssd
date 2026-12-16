import numpy as np
import pytest

from ssd_kv.index import PageIndex
from ssd_kv.cache import PagedKV


def test_bound_and_signed_queries():
    rng = np.random.default_rng(42)
    idx = PageIndex(1, 70, 2, 16)
    keys = rng.normal(size=(70, 2, 8, 16)).astype("f2")
    for p, k in enumerate(keys):
        idx.add(0, p, k)
    q = rng.normal(size=(6, 1, 16)).astype("f2")
    oracle = np.einsum("phnd,hgd->phgn", keys.astype("f8"), q.reshape(2, 3, 16).astype("f8"))
    assert np.all(idx.scores(0, q)+1e-5 >= oracle.max(axis=3)/4)
    assert len(idx.select(0, q, .25)) == 18


@pytest.mark.parametrize("prefetch", [False, True])
def test_query_changes_reads_and_all_pages_recoverable(prefetch):
    with PagedKV(1, 1, 8, 128, 30000, 2**20, 1280, fraction=.25, prefetch=prefetch) as c:
        for i in range(9):
            c.append(0, *np.full(c.store.shape, i, np.float16))
        assert c.slots == 1
        assert c.hot.nbytes+c.reserve+c.index.bounds.nbytes <= 30000
        assert c.index_bytes == c.index.bounds.nbytes
        def values(q):
            return [x[0, 0, 0, 0] for x in c.blocks(0, q)]
        query = np.ones((2, 1, 8), "f2")
        assert values(query) == [0, 7, 8]
        assert values(-query) == [0, 1, 8]
        assert c.store.read_bytes == 4*c.store.record_bytes
        assert values(None) == list(range(9))


@pytest.mark.parametrize("fraction", [-1, 0, float("nan"), 1.1])
def test_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        PagedKV(1, 1, 8, 128, 30000, 2**20, 1280, fraction=fraction)


def test_adaptive_limits_and_fallback():
    idx = PageIndex(1, 8, 1, 8)
    q = np.ones((1, 1, 8), "f2")
    for p in range(8):
        idx.add(0, p, np.full((1, 8, 8), 10 if p == 4 else 0, "f2"))
    assert idx.select(0, q, None) == [0, 4]
    assert list(idx.select(0, -q, None)) == list(range(8))
    idx.bounds[0, 5:7] = 10
    assert idx.select(0, q, None) == [0, 4, 5, 6]
    assert idx.decisions == {25: 1, 50: 1, 100: 1}
    with pytest.raises(ValueError):
        PageIndex(1, 1, 1, 8).add(0, 0, np.full((1, 8, 8), np.nan, "f2"))


def test_extrema_match_fp16():
    rng = np.random.default_rng(42)
    idx = PageIndex(1, 1, 8, 128)
    keys = rng.normal(size=(8, 512, 128)).astype("f2")
    idx.add(0, 0, keys)
    np.testing.assert_array_equal(idx.bounds[0, 0], np.stack([keys.min(1), keys.max(1)]))

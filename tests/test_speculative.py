"""Speculative decode must reproduce exact greedy decoding, token for token."""
import mlx.core as mx
import pytest

from ssd_kv.adapter import Session
from ssd_kv.prefix import SharedPrefix
from ssd_kv.speculative import Speculator
from test_adapter import small

OPTS = dict(page_tokens=32, ram_bytes=66000, disk_bytes=2**20, context_limit=512,
            workspace_bytes=2**20, lookahead=True, fraction=None)


def exact_greedy(s, y, n):
    s.cache.fraction = 1.0
    out, t = [], mx.argmax(y).item()
    while len(out) < n:
        out.append(t)
        if len(out) < n:
            t = mx.argmax(s.step([t], decode=True)).item()
    s.cache.fraction = None
    return out


@pytest.mark.parametrize("draft,width", [(None, 4), (0.25, 3), (0.01, 6)])
def test_speculative_matches_exact_across_page_boundaries(draft, width):
    ids = [(7 * i) % 128 for i in range(200)]
    with Session(small(), **OPTS) as s:
        shared = SharedPrefix(s, ids)
        reference = exact_greedy(s, shared.start(ids), 90)
        written = s.cache.store.written
        sp = Speculator(s, draft=draft, width=width)
        got = sp.generate(shared.start(ids), 90)
        assert got == reference
        # Same cache contents afterwards: same file length and positions.
        assert s.cache.store.written == written
        assert s.cache.positions == [len(ids) + 89] * len(s.cache.positions)
        assert sp.stats["cycles"] > 0 and sp.stats["plain"] > 0
        assert s.cache.fraction is None and s.pipeline.pending is None


def test_speculative_requires_index():
    with Session(small(), **dict(OPTS, fraction=1.0)) as s:
        with pytest.raises(ValueError):
            Speculator(s)

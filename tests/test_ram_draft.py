"""Small CPU-friendly correctness checks. No pretrained weights needed."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.adapter import Session
from ssd_kv.prefix import SharedPrefix
from ssd_kv.ram_draft import DraftMemory
from ssd_kv.speculative import Speculator
from test_adapter import small
from test_speculative import OPTS, exact_greedy


@pytest.mark.parametrize("scale_q", [0., 1., 18.])
def test_at_pivot_matches_dense_softmax_with_unequal_groups_and_hot_tail(scale_q):
    rng = np.random.default_rng(42)
    heads, kv, dim, page = 6, 2, 16, 8
    q = (scale_q * rng.normal(size=(heads, 1, dim))).astype(np.float16)
    pages = [rng.normal(size=(2, kv, page, dim)).astype(np.float16) for _ in range(7)]
    hot = rng.normal(size=(2, kv, 3, dim)).astype(np.float16)
    token = rng.normal(size=(2, kv, 1, dim)).astype(np.float16)
    cache = SimpleNamespace(positions=[59], context=59, cold_count=lambda _: 7,
                            store=SimpleNamespace(shape=pages[0].shape),
                            blocks=lambda layer, pages: iter([hot]))
    # Seven pages in groups of three, three and one, two atoms per group.
    budget = 3 * heads * 2 * (4*dim+4)
    cache.draft_budget = budget
    memory = DraftMemory(cache, heads)
    passed = list(memory.capture(0, mx.array(q), .25, iter(pages+[hot])))
    assert all(x is y for x, y in zip(passed, pages+[hot])) and len(passed) == 8
    assert memory.nbytes == budget
    got = memory.attend(0, mx.array(q), mx.array(token[0]), mx.array(token[1]), .25)
    k, v = np.concatenate(pages+[hot, token], axis=2).astype(np.float64)
    score = q @ k.repeat(3, axis=0).swapaxes(1, 2) * .25
    weights = np.exp(score - score.max(axis=-1, keepdims=True))
    expected = (weights / weights.sum(axis=-1, keepdims=True)) @ v.repeat(3, axis=0)
    np.testing.assert_allclose(np.asarray(got), expected, atol=.002, rtol=.002)


@pytest.mark.parametrize("workspace,lookahead", [(0, False), (2**20, True)])
def test_no_draft_io_across_pages_and_rewinds(monkeypatch, workspace, lookahead):
    opts = dict(OPTS, ram_draft=True, fraction=1., workspace_bytes=workspace, lookahead=lookahead)
    with Session(small(), **opts) as s:
        prompt = list(range(32))*6 + [1]
        doc = SharedPrefix(s, prompt)
        sp = Speculator(s, width=5, adaptive=False)
        assert s.cache.index is None
        original = s.cache.store.read_span
        drafting = False
        reads = []

        def read(*args):
            assert not drafting
            reads.append(args)
            return original(*args)

        monkeypatch.setattr(s.cache.store, "read_span", read)
        propose = sp._draft

        def checked(*args):
            nonlocal drafting
            drafting = True
            try:
                return propose(*args)
            finally:
                drafting = False

        monkeypatch.setattr(sp, "_draft", checked)
        for suffix in ([2], [4, 5, 6]):
            ref = exact_greedy(s, doc.start(prompt+suffix), 43)
            reads.clear()
            got = sp.generate(doc.start(prompt+suffix), 43)
            assert got == ref and reads
            assert s.cache.positions == [len(prompt)+len(suffix)+42]*2
            assert sp.stats["draft_read_bytes"] == 0
            assert sp.stats["drafted"] > 0 and sp.stats["refreshes"] >= 2
            assert 0 < sp.stats["ram_bytes"] <= s.cache.draft_budget
            assert not s.pipeline or s.pipeline.pending is None


def test_rejected_ram_proposals_are_never_emitted(monkeypatch):
    with Session(small(), **dict(OPTS, ram_draft=True, fraction=1.)) as s:
        ids = list(range(32))*6 + [1]
        doc = SharedPrefix(s, ids)
        ref = exact_greedy(s, doc.start(ids), 10)
        sp = Speculator(s, width=3, adaptive=False)
        propose = sp._draft

        def wrong(*args):
            out = propose(*args)
            out[0] = (ref[s.cache.positions[0]-len(out)-len(ids)+1]+1) % 128
            return out

        monkeypatch.setattr(sp, "_draft", wrong)
        assert sp.generate(doc.start(ids), 10) == ref
        assert sp.stats["cycles"] > 0 and sp.stats["accepted"] == 0
        with pytest.raises(ValueError):
            Speculator(s, draft=.1)


def test_ram_cli_verified_output(monkeypatch, capsys):
    import io
    import json
    import sys
    from ssd_kv import __main__ as cli

    model = small()
    tokens = SimpleNamespace(encode=lambda _: list(range(32))*6 + [1], eos_token_ids=set(),
                             decode=lambda ids: " ".join(map(str, ids)))
    monkeypatch.setattr(cli, "load_local", lambda _: (model, tokens))
    monkeypatch.setattr(cli, "options", lambda _: {k: v for k, v in OPTS.items()
                                                   if k not in ("context_limit", "fraction")})

    def call(extra):
        monkeypatch.setattr(sys, "argv", ["ssd_kv", "--raw", "--tokens", "32", *extra])
        monkeypatch.setattr(sys, "stdin", io.StringIO("prompt"))
        cli.main()
        answer, log = capsys.readouterr()
        return answer, json.loads(log)

    ref, exact = call([])
    answer, stats = call(["--ram-draft"])
    assert answer == ref
    assert stats["index_bytes"] == 0
    assert stats["speculative"]["draft_read_bytes"] == 0
    assert stats["speculative"]["profile"] == "ram-8"
    assert stats["speculative"]["cycles"] > 0
    assert exact["decode_read_bytes"] > 0 and stats["decode_read_bytes"] > 0
    for extra in [["--speculative"], ["--adaptive"], ["--fraction", ".1"]]:
        with pytest.raises(SystemExit):
            call(["--ram-draft", *extra])


def test_capture_taps_a_single_read_and_ignores_hypothetical_rows():
    with Session(small(), **dict(OPTS, ram_draft=True, fraction=1.)) as s:
        doc = SharedPrefix(s, list(range(32))*6 + [1])
        sp = Speculator(s, width=3)
        reads = s.cache.store.read_bytes
        initial = sp._refresh([2, 3], pipelined=True, readout="all")
        cost = s.cache.store.read_bytes-reads
        assert cost == s.cache.cold_count(len(doc.ids))*s.cache.store.record_bytes*2
        saved = sp.memory.entries.copy()
        doc._rewind()
        different = sp._refresh([2, 7], pipelined=True, readout="all")
        np.testing.assert_array_equal(initial[0], different[0])
        for i in saved:
            for a, b in zip(saved[i], sp.memory.entries[i]):
                np.testing.assert_array_equal(a, b)


def test_long_diffuse_tail_keeps_mass_with_a_fixed_budget():
    # 512 pages, a single synthetic head. Dropping every token except the
    # peak in each group would return zero for this head.
    page, dim, cold = 128, 4, 512
    cache = SimpleNamespace(positions=[65536], context=65536, cold_count=lambda _: cold,
                            store=SimpleNamespace(shape=(2, 1, page, dim)),
                            blocks=lambda layer, pages: iter(()))
    # Exactly 32 groups of 2048. Each group has one log(100) peak and
    # 2047 weak contributions. Token zero is the first winner.
    budget = 32 * 2 * (4*dim+4)
    cache.draft_budget = budget
    memory = DraftMemory(cache, 1)
    q = mx.array([[[1., 0., 0., 0.]]], mx.float16)
    zero = mx.zeros_like(q)

    def pages():
        for i in range(cold):
            data = np.zeros((2, 1, page, dim), np.float16)
            data[1] = 1.
            if i % 16 == 0:
                data[0, 0, 0, 0] = np.log(100.)
                data[1, 0, 0] = 0.
            yield data

    assert sum(1 for _ in memory.capture(0, q, 1., pages())) == cold
    assert memory.nbytes == budget
    got = memory.attend(0, q, zero, zero, 1.)
    expected = (32*2047) / (32*(2047+np.exp(float(np.float16(np.log(100)))))+1)
    np.testing.assert_allclose(np.asarray(got), expected, atol=.001)


def test_fixed_ram_can_cover_context_larger_than_a_full_page_index():
    from ssd_kv.cache import PagedKV
    opts = dict(layers=2, heads=2, dim=32, page_tokens=32, ram_bytes=66000,
                context=65536, disk_bytes=128 << 20)
    with pytest.raises(BufferError):
        PagedKV(**opts, fraction=None)
    with PagedKV(**opts, ram_draft=True) as cache:
        assert cache.index is None
        assert cache.hot.nbytes + cache.reserve + cache.draft_budget <= opts["ram_bytes"]
        memory = DraftMemory(cache, 4)
        assert 0 < memory.max_groups * memory.tile_pages < cache.cold_count(cache.context)


def test_tiny_budget_keeps_exact_without_growing_the_ring():
    with Session(small(), **dict(OPTS, ram_draft=True, fraction=1., ram_bytes=57344)) as s:
        prompt = list(range(32))*6 + [1]
        doc = SharedPrefix(s, prompt)
        ref = exact_greedy(s, doc.start(prompt), 7)
        sp = Speculator(s, width=3)
        assert s.cache.draft_budget == 0
        assert sp.generate(doc.start(prompt), 7) == ref
        assert sp.stats["drafted"] == sp.stats["ram_bytes"] == 0

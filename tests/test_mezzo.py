"""Prompts of hundreds of thousands of tokens: read in pieces, and with the
groups to attend to chosen without sorting them. Same bits either way."""
import os

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.cache import PagedKV
from ssd_kv.pieces import Pieces
from ssd_kv.pipeline import DecodePipeline
from ssd_kv.qsa import LONGEST, SparseLayer, _above_zero, _sorted_groups, _top_groups, prompt_room


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
@pytest.mark.parametrize("width", [3, 512, 700, 1023, 1025, 12290])
@pytest.mark.parametrize("kind", ["spread", "ties", "zeros", "rising", "bunched"])
def test_best_groups_without_sorting(width, kind):
    rng = np.random.default_rng(width)
    shape = 6, width
    scores = {"spread": lambda: rng.gamma(2, 1, shape),
              "ties": lambda: rng.integers(0, 40, shape) / 8,
              "zeros": lambda: np.maximum(rng.normal(-2.4, 1, shape), 0),
              "rising": lambda: np.sort(rng.random(shape), 1),
              "bunched": lambda: rng.random(shape) * (np.arange(width) % 6000 < 600)}[kind]()
    valid = rng.integers(max(1, width - 900), width + 1, 6)
    valid[:3] = width, min(width, 300), 1
    scores, valid, take = mx.array(scores.astype(np.float32)), mx.array(valid), min(width, 512)
    got, ref = _top_groups(scores, take, valid), _sorted_groups(scores, take, valid)
    assert np.array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("rows,width", [(1, 2048), (3, 5000), (64, 4097), (64, 33000)])
def test_scores_added_in_one_pass_have_the_same_bits(rows, width):
    mx.random.seed(width)
    raw = mx.random.normal((rows, 4, width)) * 7
    assert np.array_equal(np.asarray(_above_zero(raw)), np.asarray(mx.maximum(raw, 0).sum(axis=1)))


def test_only_past_half_a_million_tokens_a_prompt_asks_for_more_room():
    assert prompt_room(LONGEST) == prompt_room(1000) == 0
    assert 1.1 < prompt_room(1 << 20) / 2**30 < 1.2


def test_pieces_give_back_what_they_took_and_refuse_damage():
    rng = np.random.default_rng(1)
    k, v = (rng.integers(0, 1 << 15, (20000, 2, 256), np.uint16).view(np.float16) for _ in range(2))
    pieces = Pieces(2, 20000)
    try:
        for rows in (9000, 9001, 20000):
            pieces.write(1, k[:rows], v[:rows])
        out = [np.empty_like(k), np.empty_like(v)]
        pieces.read(1, *out)
        assert out[0].tobytes() == k.tobytes() and out[1].tobytes() == v.tobytes()
        assert pieces.rows == [0, 20000]
        os.pwrite(pieces.file.fileno(), b"\1\2\3\4", pieces._at(1, 1, 9500))
        with pytest.raises(OSError):
            pieces.read(1, *out)
    finally:
        pieces.close()


@pytest.mark.parametrize("bits", [16, "mixed"])
@pytest.mark.parametrize("cuts", [(512, 1024), (2560,), (1536, 2048, 2560)])
def test_a_layer_read_in_pieces_has_the_bits_of_one_pass(cuts, bits):
    rng = np.random.default_rng(7)
    d, total = 64, 3000
    shapes = {"indexer.k_proj": (128, d), "indexer.q_proj": (512, d), "attn_k": (512, d),
              "attn_v": (512, d), "attn_q": (8192, d), "attn_output": (d, 4096)}
    weights = {k: mx.array((rng.standard_normal(s) / np.sqrt(s[1])).astype("f2")) for k, s in shapes.items()}
    ones = {n: mx.ones(n, dtype=mx.float16) for n in (128, 256)}
    w = lambda name: weights.get(name, ones[256 if name.startswith("attn") else 128])
    x = mx.array(rng.standard_normal((total, d)).astype("f2"))
    tiles = [x[a:a+512] for a in range(0, total, 512)]
    opts = dict(layers=1, heads=2, dim=256, page_tokens=32, ram_bytes=1 << 20,
                disk_bytes=64 << 20, context=4096, ssd_bits=bits)
    with PagedKV(**opts) as one, PagedKV(**opts) as two:
        whole = SparseLayer(3, w, one, DecodePipeline(one, 0, False))
        ref = mx.concatenate(whole(tiles, False))
        split, pieces = SparseLayer(3, w, two, DecodePipeline(two, 0, False)), Pieces(1, total)
        split.pieces, out, edges = pieces, [], (0, *cuts, total)
        try:
            for a, b in zip(edges, edges[1:]):
                pieces.last = b == total
                out += split([x[j:min(b, j+512)] for j in range(a, b, 512)], False)
        finally:
            pieces.close()
        assert np.asarray(mx.concatenate(out)).tobytes() == np.asarray(ref).tobytes()
        assert np.asarray(split.bank).tobytes() == np.asarray(whole.bank).tobytes()
        assert one.store.written == two.store.written
        assert one.store.raw_read(0, one.store.written) == two.store.raw_read(0, two.store.written)
        assert one.hot[:, :1].tobytes() == two.hot[:, :1].tobytes()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
@pytest.mark.parametrize("size", [24, 70, 1000])
def test_a_copy_smaller_than_the_conversation_changes_no_bit(monkeypatch, size):
    """Pages come and go as they are asked for, in single steps, several rows
    at once, across page spills and after going back."""
    from functools import partial
    from ssd_kv import qsa, qsa_mirror
    monkeypatch.setattr(qsa, "top_tokens", partial(qsa.top_tokens, budget=64))    # 16 groups a row
    rng = np.random.default_rng(5)
    d, first, total = 64, 3100, 3290
    shapes = {"indexer.k_proj": (128, d), "indexer.q_proj": (512, d), "attn_k": (512, d),
              "attn_v": (512, d), "attn_q": (8192, d), "attn_output": (d, 4096)}
    weights = {k: mx.array((rng.standard_normal(s) / np.sqrt(s[1])).astype("f2")) for k, s in shapes.items()}
    ones = {n: mx.ones(n, dtype=mx.float16) for n in (128, 256)}
    w = lambda name: weights.get(name, ones[256 if name.startswith("attn") else 128])
    x = mx.array(rng.standard_normal((total, d)).astype("f2"))
    opts = dict(layers=1, heads=2, dim=256, page_tokens=32, ram_bytes=1 << 20,
                disk_bytes=64 << 20, context=8192, ssd_bits="mixed")
    one = lambda key, v: v @ w(key).T
    many = lambda key, vs: [v @ w(key).T for v in vs]
    with PagedKV(**opts) as a, PagedKV(**opts) as b:
        plain, s = (SparseLayer(3, w, c, DecodePipeline(c, 0, False)) for c in (a, b))
        mirror = b.store.mirror = qsa_mirror.MixedMirror(b)
        mirror.n = size
        tiles = [x[j:min(first, j+512)] for j in range(0, first, 512)]
        plain(tiles, False), s(tiles, False)
        ref = []
        for i in range(first, total):
            ref.append(np.asarray(plain([x[i:i+1]], True, project=one)[0]))
            plain.commit()
        start = s.bank, s.tail, b.store.written, b.hot.copy(), b.cold_count(first)
        for turn in range(2):       # the second time after going back
            i = first
            while i < total:
                room = min(32 - i % 32, total - i, (1, 3, 32)[(i + turn) % 3])
                out, after = s.verify([x[j:j+1] for j in range(i, i+room)], many)
                for j in range(room):
                    np.testing.assert_array_equal(np.asarray(out[j]), ref[i+j-first])
                s.bank, s.tail = after[-1]
                i += room
            assert a.store.written == b.store.written
            s.bank, s.tail = start[:2]
            b.store.rewind(start[2])
            b.positions[0], b.hot[:] = first, start[3]
            mirror.rewind(start[4])
        assert (mirror.places[0] is None) == (size == 1000)
        assert size != 70 or 0 < mirror.missed < mirror.asked


def test_grown_index_reads_like_one_array(monkeypatch):
    """The index in parts: same scores and choice, bit for bit, whatever the
    passes, the rewinds and the parts; and what was there is never copied."""
    from ssd_kv.qsa import Grown, arrays, copied, grow, top_tokens
    rng = np.random.default_rng(3)
    draw = lambda n: mx.array(rng.normal(size=(n, 128)).astype(np.float16))
    whole = bank = draw(Grown.START + 5)
    first, seen = bank, []
    for step, n in enumerate((1, 1, 2, 700, 3, 1400, 1, 2048, 5000, 1)):
        more = draw(n)
        whole, bank = mx.concatenate([whole, more]), grow(bank, more)
        assert bank.shape == whole.shape and bank.nbytes == whole.nbytes
        assert bank.old[0] is first and copied(bank) <= Grown.STEP * 256
        seen.append((bank, len(whole)))
        for rows in (1, 3, 4, 64):
            q = mx.array(rng.normal(size=(rows, 4, 128)).astype(np.float32))
            for apart in (True, False) if rows < 5 else (False,):
                pos = len(whole) * 4 - rows + 2
                a, b = (np.asarray(top_tokens(q, x, pos, apart=apart)) for x in (whole, bank))
                np.testing.assert_array_equal(a, b)
    data = np.asarray(whole)
    for old, n in seen:         # a later pass leaves the earlier index alone
        assert np.asarray(old).tobytes() == data[:n].tobytes()
    for n in (3, 600, Grown.START - 1, Grown.START, Grown.START + 6, len(whole) - 1, len(whole)):
        cut = bank[:n]
        assert np.asarray(cut).tobytes() == data[:n].tobytes() and len(cut) == n
        assert isinstance(cut, mx.array) == (n < Grown.START)
        after = grow(cut, whole[:9])
        assert np.asarray(after).tobytes() == np.concatenate([data[:n], data[:9]]).tobytes()
    assert np.asarray(bank[Grown.START+3:]).tobytes() == data[Grown.START+3:].tobytes()
    monkeypatch.setattr(Grown, "MOST", 2)
    for _ in range(4):
        more = draw(Grown.STEP)
        whole, bank = mx.concatenate([whole, more]), grow(bank, more)
    assert len(arrays(bank)) <= 4 and np.asarray(bank).tobytes() == np.asarray(whole).tobytes()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
@pytest.mark.parametrize("sizes", [(40,), (512, 188), (512, 512, 33)])
def test_a_message_reads_only_the_pages_it_asks_for(sizes, monkeypatch):
    from ssd_kv import qsa
    rng = np.random.default_rng(11)
    d, first = 64, 6000
    shapes = {"indexer.k_proj": (128, d), "indexer.q_proj": (512, d), "attn_k": (512, d),
              "attn_v": (512, d), "attn_q": (8192, d), "attn_output": (d, 4096)}
    weights = {k: mx.array((rng.standard_normal(s) / np.sqrt(s[1])).astype("f2")) for k, s in shapes.items()}
    ones = {n: mx.ones(n, dtype=mx.float16) for n in (128, 256)}
    w = lambda name: weights.get(name, ones[256 if name.startswith("attn") else 128])
    # Text that changes subject: the message goes back to one of the first ones.
    subjects = rng.standard_normal((12, d))
    x = mx.array((subjects[np.arange(first)//500] + .2*rng.standard_normal((first, d))).astype("f2"))
    y = mx.array((subjects[2] + .2*rng.standard_normal((sum(sizes)+1, d))).astype("f2"))
    ends = np.cumsum((0, *sizes)).tolist()
    seen, whole = [], qsa.whole_pages
    monkeypatch.setattr(qsa, "whole_pages", lambda c, layer, pages, *a: (seen.append(len(pages)), whole(c, layer, pages, *a)))
    results = []
    for limit in (0, 2048):
        monkeypatch.setattr(qsa, "MESSAGE", limit)
        with PagedKV(layers=1, heads=2, dim=256, page_tokens=32, ram_bytes=1 << 20,
                     disk_bytes=64 << 20, context=8192, ssd_bits="mixed") as c:
            s = SparseLayer(3, w, c, DecodePipeline(c, 0, False))
            s([x[a:a+512] for a in range(0, first, 512)], False)
            c.positions[:] = [first]
            out = s([y[a:b] for a, b in zip(ends, ends[1:])], False)
            c.positions[:] = [first+sum(sizes)]
            out += s([y[-1:]], True)
            results.append([np.asarray(o) for o in out])
    for a, b in zip(*results):
        assert a.tobytes() == b.tobytes()
    assert seen[1] < seen[0]

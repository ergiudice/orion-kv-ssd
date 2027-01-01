import gguf
import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.budget import prefill_tile
from ssd_kv.cache import PagedKV
from ssd_kv.codec import MixedCodec
from ssd_kv.gguf_metal import expand
from ssd_kv.index import PageIndex
from ssd_kv.pipeline import DecodePipeline
from ssd_kv.qsa import compact, top_tokens, attend
from ssd_kv.qwen4 import ngrams


def test_adaptive_tile():
    assert prefill_tile(512<<20, 2048, available=8<<30, streams=4) == 512
    assert prefill_tile(512<<20, 2048, available=768<<20, streams=4) == 128
    with pytest.raises(BufferError):
        prefill_tile(1, 2048)


def test_finer_vote_limit_respects_pinned_and_top_pages():
    idx = PageIndex(1, 64, 1, 8, fine=True)
    for i in range(64):
        idx.add(0, i, np.full((1, 4, 8), 10 if i in (27, 38) else 0, 'f2'))
    assert idx.select(0, np.ones((1, 1, 8), 'f2'), None) == [0, 27, 38]
    assert len(idx.select(0, np.zeros((1, 1, 8), 'f2'), 1.)) == 64


def test_centered_pages_cost_the_same_and_lose_less():
    shape = (2, 2, 32, 256)
    rng = np.random.default_rng(7)
    x = (rng.standard_normal(shape) + 3*rng.standard_normal((2, 2, 1, 256))).astype('f2')
    new, old = MixedCodec(shape), MixedCodec(shape, centered=False)
    assert new.centered and new.size == old.size == 15488
    lost = [((np.asarray(c.decode(c.encode(x))) - x.astype('f4'))**2).sum((1, 2, 3)) for c in (new, old)]
    assert (lost[0] < .6*lost[1]).all()
    assert not MixedCodec((2, 1, 16, 128)).centered


def test_mixed_roundtrip_and_promotion():
    shape = (2, 2, 32, 256)
    x = np.random.default_rng(42).standard_normal(shape).astype('f2')
    x[1, 0, 2] *= 100
    c = MixedCodec(shape)
    data = c.encode(x)
    assert len(data) == c.size < x.nbytes // 4
    y = np.asarray(c.decode(data))
    assert y.shape == x.shape
    assert np.abs(x[1, 0, 2] - y[1, 0, 2]).max() < 2
    assert np.abs(x[0]-y[0]).mean() < .15


@pytest.mark.skipif(not mx.metal.is_available(), reason='Metal')
@pytest.mark.parametrize('kind', ['Q4_K', 'Q6_K'])
def test_gguf_gpu(kind):
    qtype = gguf.GGMLQuantizationType[kind]
    raw = np.random.default_rng(22).integers(0, 256, (16, gguf.GGML_QUANT_SIZES[qtype][1]), np.uint8)
    if kind == 'Q4_K':
        raw[:, :4] = np.array([.032, .027], dtype='f2').view('u1')
    else:
        raw[:, -2:] = np.array([.018], dtype='f2').view('u1')
    expected = gguf.dequantize(raw, qtype).astype('f2')
    actual = np.asarray(expand(mx.array(raw.ravel()), kind, (16, 256)))
    np.testing.assert_array_equal(actual, expected)


def test_qsa_partial_tail_and_causality():
    q = mx.ones((7, 4, 128))
    k = mx.ones((515, 128))
    ids = np.asarray(top_tokens(q, k, 2048))
    for j, valid in enumerate(ids):
        selected = valid[valid >= 0]
        end = 2049+j
        assert selected.size == 2048 + end%4
        assert selected.max() < end and len(set(selected)) == len(selected)
        assert set(range(end-end%4,end)).issubset(selected)
    vals = mx.arange(2060)[:,None,None] * mx.ones((1,2,256))
    z = attend(mx.zeros((7,16,256)), mx.zeros_like(vals), vals, mx.array(ids))
    np.testing.assert_allclose(np.asarray(z[:,0,0]), [x[x>=0].mean() for x in ids], atol=.01)


def test_qsa_cutoff_ties_keep_most_recent_groups():
    from ssd_kv.qsa import _sorted_groups, _top_groups
    scores = mx.array([[5., 1., 3., 3., 0., 3.],
                       [2., 2., 2., 2., 7., 7.],
                       [9., 8., 7., 6., 5., 4.]])
    valid = mx.array([6, 4, 6])
    groups = np.asarray(_top_groups(scores, 3, valid)).tolist()
    assert groups == np.asarray(_sorted_groups(scores, 3, valid)).tolist()
    assert groups == [[0, 3, 5], [1, 2, 3], [0, 1, 2]]
    rng = np.random.default_rng(0)
    distinct = mx.array(rng.permutation(4096).reshape(2, 2048).astype(np.float32))
    expected = np.sort(np.argsort(-np.asarray(distinct), axis=-1)[:, :512], axis=-1)
    np.testing.assert_array_equal(np.asarray(_top_groups(distinct, 512, mx.array([2048, 2048]))), expected)


def test_compact_sparse_only_requested_pages():
    with PagedKV(1, 1, 8, 128, 30000, 2**20, 2048) as cache:
        for i in range(10):
            cache.append(0, *np.full(cache.store.shape, i, np.float16))
        pipe = DecodePipeline(cache, 8192, False)
        ids = mx.array([[1280, 385, 15, 1200, -1]])
        x = mx.full((1,1,8), 10, mx.float16)
        k,v,local = compact(cache,pipe,0,x,x,ids)
        assert np.asarray(k[local[0,:4],0,0]).tolist() == [10,3,0,9]
        assert local[0,-1].item() == -1 and pipe.requests == 2


def test_ngram_eos_reset():
    meta = {'ple.eos_token_id': 9, 'ple.layer_multipliers': [13,17,19],
            'ple.head_vocab_sizes': [101]*16, 'ple.head_offsets': list(range(16))}
    assert np.array_equal(ngrams([2,4,9,7],meta)[-1], ngrams([7],meta)[0])


def test_local_gguf_discovery(tmp_path, monkeypatch):
    from ssd_kv.qwen4_run import find_local
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path))
    path = tmp_path / 'models--a/snapshots/1/Qwen4-35B-A3B-Q4_K_M.gguf'
    path.parent.mkdir(parents=True)
    (path.parent / 'Qwen4-35B-A3B-IQ2_XXS.gguf').touch()
    with pytest.raises(ValueError):
        find_local()
    path.touch()
    assert find_local() == path
    other = tmp_path / 'models--a/snapshots/2' / path.name
    other.parent.mkdir()
    other.touch()
    with pytest.raises(ValueError):
        find_local()


def test_expert_offload_reads_only_distinct_rows(tmp_path):
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from ssd_kv.gguf_weights import Weights

    path = tmp_path / 'expert.bin'
    rows = np.arange(256*4, dtype='f2').reshape(256,2,2)
    path.write_bytes(rows.tobytes())
    w = Weights.__new__(Weights)
    w.resident = {}
    w.bytes, w.calls = Counter(), Counter()
    w.tensors = {f'blk.0.ffn_{part}_exps': (rows.shape, gguf.GGMLQuantizationType.F16,
                                          0, rows.nbytes) for part in ('gate','up','down')}
    with path.open('rb', buffering=0) as w.file, ThreadPoolExecutor(2) as w.readers:
        w.scatter, w.staging, w.compressed = w.readers, None, {}
        x = mx.array(np.eye(2, dtype='f2'))
        kept, seen = {10: []}, []
        def work(a, b, times):
            seen.append((a, b))
            return mx.concatenate([times(part, x, np.full(2, e-a)) for e in range(a, b) for part in range(3)])
        out, = w.through_experts(0, np.array([9, 10, 48]), work, kept, {48: [rows[48].view('u1').ravel()]*3})
        np.testing.assert_array_equal(np.asarray(out).reshape(3, 3, 2, 2),
                                      np.repeat(rows[[9,10,48]].swapaxes(1, 2)[:, None], 3, 1))
        assert seen == [(0, 3)] and w.bytes['experts'] == 3*2*8 and w.calls['experts'] == 3
        assert [np.asarray(p).tobytes() for p in kept[10]] == [rows[10].tobytes()]*3
        with pytest.raises(ValueError):
            w.dense('blk.0.ffn_down_exps')
        with pytest.raises(ValueError):
            w.through_experts(0, np.array([256]), work)


def _packed_rows(kind, count, seed=0):
    """Valid GGUF bytes of `count` rows of 256 values, with small weights."""
    block, at, scale = {"Q4_K": (144, slice(0, 4), .0008), "Q6_K": (210, slice(208, 210), .0001)}[kind]
    raw = np.random.default_rng(seed).integers(0, 256, (count, block), np.uint8)
    raw[:, at] = np.full((at.stop-at.start)//2, scale, np.float16).view(np.uint8)
    return raw


@pytest.mark.skipif(not mx.metal.is_available(), reason='Metal')
@pytest.mark.parametrize('kind', ['Q4_K', 'Q6_K'])
@pytest.mark.parametrize('n,k', [(512, 2048), (2048, 512)])
def test_product_on_packed_experts_has_the_bits_of_gather_mm(kind, n, k):
    """Any number of rows per expert, also none, one, and more than a tile."""
    from ssd_kv.gguf_metal import _direct, _expanded, direct_is_exact
    assert direct_is_exact()
    rng = np.random.default_rng(3)
    packed = mx.array(_packed_rows(kind, 4*n*k//256).ravel())
    for sizes in ((1, 0, 32, 33), (7, 31, 90, 0), (0, 1, 0, 0)):
        local = np.repeat(np.arange(4), sizes)
        x = mx.array((rng.normal(size=(len(local), k))*rng.choice([.01, 1, 40], (len(local), 1))).astype('f2'))
        a = _direct(x, packed, kind, n, k, local)
        b = _expanded(x, packed, kind, (4, n, k), 4, local)
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


@pytest.mark.skipif(not mx.metal.is_available(), reason='Metal')
def test_dense_matrices_expand_again_from_memory(tmp_path):
    """A second prompt uses the packed bytes kept by the first: no reads."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from ssd_kv.gguf_weights import Weights
    raw = _packed_rows("Q4_K", 4*8)
    path = tmp_path / 'dense.bin'
    path.write_bytes(raw.tobytes())
    w, key = Weights.__new__(Weights), 'blk.3.attn_q'
    w.resident, w.pending, w.compressed, w.resident_bytes, w.pack_dense = {}, {}, {}, 0, True
    w.bytes, w.calls = Counter(), Counter()
    w.tensors = {key: ((4, 2048), gguf.GGMLQuantizationType.Q4_K, 0, raw.size)}
    with path.open('rb', buffering=0) as w.file, ThreadPoolExecutor(2) as w.readers:
        w.scatter = w.readers
        first = np.asarray(w.dense(key)).tobytes()
        for _ in range(2):
            w.finish_dense()
            assert not w.resident and not w.pending and w.resident_bytes == raw.size
            assert np.asarray(w.dense(key)).tobytes() == first and w.bytes['dense'] == raw.size


def test_experts_are_read_ahead_until_the_layer_knows_its_own():
    """Those in memory and those the last prompt hardly used are left out."""
    from threading import Event
    from types import SimpleNamespace
    from ssd_kv import gguf_weights
    from ssd_kv.gguf_weights import Weights
    from ssd_kv.qwen4 import Qwen4
    from concurrent.futures import ThreadPoolExecutor
    asked = []
    m = Qwen4.__new__(Qwen4)
    m.shared, m.bank = dict(routes={}), SimpleNamespace(rows=[{3: None}]*40)
    m.weights = SimpleNamespace(warm_experts=lambda i, ids: asked.append((i, ids.tolist())))
    m.warm(5, 300)
    m.warm(40, 5000)
    assert not asked        # a short message, and nothing known about it
    m.warm(5, 600)
    assert asked.pop() == (5, [e for e in range(256) if e != 3])
    m.shared['routes'][5] = np.bincount([3]*4000 + [7]*3990 + [9]*10, minlength=256)
    m.warm(5, 50)
    m.warm(5, 600)
    assert asked == [(5, [7]), (5, [7, 9])]

    w, reads, gate, busy = Weights.__new__(Weights), [], Event(), Event()
    w.tensors = {f'blk.{i}.ffn_{part}_exps': ((256, 1), None, (3*i+p)*2560, 2560)
                 for i in range(2) for p, part in enumerate(('gate', 'up', 'down'))}
    w.file, w.warming = SimpleNamespace(fileno=lambda: 0), set()
    def pread(fd, size, at):
        reads.append((at, size))
        busy.set()
        assert gate.wait(5)
    with pytest.MonkeyPatch.context() as patch, ThreadPoolExecutor(1) as w.warmer:
        patch.setattr(gguf_weights.os, 'pread', pread)
        w.warm_experts(0, np.array([2, 3, 9]))
        w.warm_experts(0, np.array([5]))        # already asked
        w.warm_experts(1, np.array([4]))
        assert busy.wait(5)
        w.cool(0)
        gate.set()
        w.warmer.shutdown(wait=True)
    assert reads == [(20, 20)] + [((3+p)*2560+40, 10) for p in range(3)]


def test_qsa_pool_across_partial_tiles():
    from ssd_kv.qsa import SparseLayer
    rng = np.random.default_rng(16)
    x = mx.array(rng.standard_normal((49, 128)).astype('f2'))
    def w(name):
        return mx.eye(128, dtype=mx.float16) if name.endswith('_proj') else mx.ones(128)
    complete = SparseLayer(3,w,None,None)
    rolling = SparseLayer(3,w,None,None)
    complete.index(x,0)
    for begin,end in [(0,13),(13,28),(28,47),(47,48),(48,49)]:
        rolling.index(x[begin:end],begin)
    np.testing.assert_allclose(np.asarray(complete.bank),np.asarray(rolling.bank), atol=.003)
    np.testing.assert_array_equal(np.asarray(complete.tail), np.asarray(rolling.tail))


def test_mixed_long_sparse_cold_read_and_ring_spill():
    opts = dict(layers=1, heads=2, dim=256, page_tokens=32, ram_bytes=368640,
                disk_bytes=4<<20, context=4096, ssd_bits='mixed', prefetch=True)
    rng = np.random.default_rng(111)
    with PagedKV(**opts) as cache:
        for i in range(65):
            cache.append(0,*rng.standard_normal(cache.store.shape).astype('f2'))
        assert cache.slots == 1
        pipe = DecodePipeline(cache, 3*cache.store.page_bytes, False)
        ids = mx.array([[0,15,32,89,1812,2050,2079,2080,-1]])
        x = mx.zeros((1,2,256), dtype=mx.float16)
        k,v,local = compact(cache,pipe,0,x,x,ids)
        assert k.shape == v.shape == (32*5+1, 2, 256)
        assert cache.store.read_bytes == 4*cache.store.record_bytes
        first = np.asarray(k[local[0,:-1]])
        k,v,local = compact(cache,pipe,0,x,x,ids)
        np.testing.assert_array_equal(first, np.asarray(k[local[0,:-1]]))
        assert pipe.hits == 3 and cache.store.read_bytes == 5*cache.store.record_bytes
        cache.append(0, np.asarray(x.swapaxes(0,1)), np.asarray(x.swapaxes(0,1)))
        assert cache.cold_count(cache.positions[0]) == 65


def test_mixed_long_context_indices_are_signed_and_include_tail():
    q = mx.ones((2, 4, 128))
    k = mx.ones((16385, 128))
    selected = np.asarray(top_tokens(q, k, 65538))
    assert selected.dtype.kind == 'i'
    assert set(selected[0, -3:]) == {65536, 65537, 65538}
    assert (selected[1, -3:] == -1).all()
    assert selected.max() < 65541


def test_synthetic_benchmark_uses_exact_input_length():
    from ssd_kv.qwen4_run import make_prompt
    class Text:
        def encode(self, text, **kwargs):
            from types import SimpleNamespace
            return SimpleNamespace(ids=list(text.encode()))
    prompt = bytes(make_prompt(Text(), 65536))
    assert len(prompt) == 65536
    assert prompt.index(b'\nThe secret color') == int(.46*65536)
    assert prompt.endswith(b'Locker ZETA is')


def test_short_qsa_prefix_matches_reference_across_metal_buffer_boundary():
    import mlx.core as mx
    from ssd_kv.qsa import gathered_attend
    mx.random.seed(42)
    q = mx.random.normal((1, 16, 256)).astype(mx.float16)
    k = mx.random.normal((9, 2, 256)).astype(mx.float16)
    v = mx.random.normal((9, 2, 256)).astype(mx.float16)
    for n in range(1, 10):
        ids = mx.arange(n)[None]
        np.testing.assert_array_equal(np.asarray(attend(q, k[:n], v[:n], ids)),
                                      np.asarray(gathered_attend(q, k[:n], v[:n], ids)))


def test_indexed_qsa_attention_is_bit_identical_to_gathered_sdpa():
    import mlx.core as mx
    from ssd_kv.qsa import _indexed_attend, gathered_attend, top_tokens
    mx.random.seed(3)
    keys = (mx.random.normal((2048, 2, 256)) * 2).astype(mx.float16)
    values = mx.random.normal((2048, 2, 256)).astype(mx.float16)
    bank = mx.random.normal((512, 128)).astype(mx.float16)
    query = mx.random.normal((64, 4, 128)).astype(mx.float16)
    q = (mx.random.normal((64, 16, 256)) * 3).astype(mx.float16)
    for pos in (300, 1900):  # early rows have -1 groups and a partial tail
        ids = top_tokens(query, bank, pos, budget=512)
        assert (np.asarray(ids) < 0).any()
        assert np.array_equal(np.asarray(_indexed_attend(q, keys, values, ids)),
                              np.asarray(gathered_attend(q, keys, values, ids)))


def test_batched_routed_experts_match_single_tiles():
    """Neither the other tiles nor the groups the experts come in change a row."""
    from functools import partial
    from ssd_kv.qwen4 import nn, routed_experts
    mx.random.seed(5)
    E = 37
    weights = [(mx.random.normal(shape) * .02).astype(mx.float16)
               for shape in ((E, 512, 2048), (E, 512, 2048), (E, 2048, 512))]
    class Fake:
        GROUP = 16
        def through_experts(self, number, ids, work, retain, held):
            def times(a, part, x, local):
                assert (np.diff(local) >= 0).all()
                return mx.gather_mm(x[:, None], weights[part].swapaxes(-1, -2), sorted_indices=True,
                                    rhs_indices=mx.array(ids[a+local].astype(np.int32)))[:, 0]
            return [work(a, min(a+self.GROUP, len(ids)), partial(times, a))
                    for a in range(0, len(ids), self.GROUP)]
    fake = Fake()
    xs = [mx.random.normal((n, 2048)).astype(mx.float16) for n in (64, 32, 96)]
    ids = [np.asarray(mx.random.randint(0, E, (len(x), 8)).astype(mx.uint32)) for x in xs]
    probs = [mx.softmax(mx.random.normal((len(x), 8)), axis=1) for x in xs]
    batched = [np.asarray(y) for y in routed_experts(xs, ids, probs, fake, 0)]
    fake.GROUP = E
    for x, i, p, b in zip(xs, ids, probs, batched):
        np.testing.assert_array_equal(np.asarray(next(routed_experts([x], [i], [p], fake, 0))), b)
    # Row 5 of the second tile, one product at a time.
    x, expected = xs[1][5:6].astype(mx.float32), 0
    for j, e in enumerate(ids[1][5].tolist()):
        gate, up, down = (w[e].astype(mx.float32).T for w in weights)
        expected += (nn.silu(x @ gate) * (x @ up)) @ down * probs[1][5, j]
    np.testing.assert_allclose(batched[1][5], np.asarray(expected)[0], rtol=.02, atol=.002)


@pytest.mark.skipif(not mx.metal.is_available(), reason='Metal')
@pytest.mark.parametrize('groups', [1, 3, 16])
def test_weighing_experts_in_place_has_the_bits_of_gather_and_sum(groups):
    from ssd_kv.gguf_metal import weigh
    rng = np.random.default_rng(groups)
    sizes = rng.multinomial(8*70 - groups, np.ones(groups)/groups) + 1
    outputs = [mx.array((rng.normal(size=(n, 2048))*rng.choice([.001, 1, 50], (n, 1))).astype('f2')) for n in sizes]
    where = np.concatenate([np.stack([np.full(n, g), np.arange(n)], 1) for g, n in enumerate(sizes)])
    order = rng.permutation(len(where))
    prob = mx.softmax(mx.array(rng.normal(size=(70, 8)).astype('f4')*3), axis=1)
    chosen = mx.concatenate(outputs)[mx.array(order)].reshape(70, 8, 2048)
    expected = np.asarray(mx.sum(chosen*prob[:, :, None], axis=1))
    assert np.asarray(weigh(outputs, where[order].reshape(70, 8, 2), prob)).tobytes() == expected.tobytes()


@pytest.mark.parametrize("first,total", [(500, 900), (2000, 2100)])
def test_qsa_continuation_matches_single_prefill(first, total):
    # A continuation reads the history back from the cache. Dense causal rows and selected rows past 2048 agree
    # with one prefill up to rounding, and the cache holds the same keys.
    from ssd_kv.qsa import SparseLayer
    rng = np.random.default_rng(7)
    d = 64
    shapes = {"indexer.k_proj": (128, d), "indexer.q_proj": (512, d), "attn_k": (512, d),
              "attn_v": (512, d), "attn_q": (8192, d), "attn_output": (d, 4096)}
    weights = {k: mx.array((rng.standard_normal(s) / np.sqrt(s[1])).astype('f2'))
               for k, s in shapes.items()}
    def w(name):
        return weights[name] if name in weights else mx.ones(256 if name.startswith("attn") else 128,
                                                            dtype=mx.float16)
    x = mx.array(rng.standard_normal((total, d)).astype('f2'))
    opts = dict(layers=1, heads=2, dim=256, page_tokens=32, ram_bytes=1 << 20,
                disk_bytes=64 << 20, context=4096)
    with PagedKV(**opts) as one, PagedKV(**opts) as two:
        whole = SparseLayer(3, w, one, DecodePipeline(one, 0, False))
        ref = whole([x], False)[0]
        split = SparseLayer(3, w, two, DecodePipeline(two, 0, False))
        head = split([x[:first]], False)[0]
        tail = split([x[first:first+37], x[first+37:]], False)
        assert two.positions[0] == total
        got = mx.concatenate([head, *tail])
        np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32),
                                   atol=2e-2, rtol=2e-2)
        a = np.concatenate([np.asarray(b) for b in one.blocks(0, pages=list(range(one.cold_count(total))))], 2)
        b = np.concatenate([np.asarray(b) for b in two.blocks(0, pages=list(range(two.cold_count(total))))], 2)
        np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), atol=1e-2)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("first", [30, 2046, 2100])
@pytest.mark.parametrize("most", [7, 32])
def test_qsa_verify_equals_single_decode_steps_and_forgets_rejected_rows(first, mirrored, most):
    """Several tokens at once give each row the bits of its own decode step,
    dense and selected, across a page spill; rejected rows leave no trace."""
    from ssd_kv.qsa import SparseLayer
    from ssd_kv.qsa_mirror import MixedMirror
    rng = np.random.default_rng(11)
    d, total = 64, first + (44 if most == 7 else 100)
    shapes = {"indexer.k_proj": (128, d), "indexer.q_proj": (512, d), "attn_k": (512, d),
              "attn_v": (512, d), "attn_q": (8192, d), "attn_output": (d, 4096)}
    weights = {k: mx.array((rng.standard_normal(s) / np.sqrt(s[1])).astype('f2'))
               for k, s in shapes.items()}
    ones = {n: mx.ones(n, dtype=mx.float16) for n in (128, 256)}
    w = lambda name: weights.get(name, ones[256 if name.startswith("attn") else 128])
    x = mx.array(rng.standard_normal((total, d)).astype('f2'))
    opts = dict(layers=1, heads=2, dim=256, page_tokens=32, ram_bytes=1 << 20,
                disk_bytes=64 << 20, context=4096, ssd_bits="mixed")
    one = lambda key, v: v @ w(key).T
    many = lambda key, vs: [v @ w(key).T for v in vs]

    def layer(cache):
        if mirrored:
            cache.store.mirror = MixedMirror(cache)
        s = SparseLayer(3, w, cache, DecodePipeline(cache, 0, False))
        s([x[:first]], False)
        return s
    with PagedKV(**opts) as a, PagedKV(**opts) as b:
        s, ref = layer(a), []
        for i in range(first, total):
            ref.append(np.asarray(s([x[i:i+1]], True, project=one)[0]))
            s.commit()
        v, i, turn = layer(b), first, 0
        while i < total:
            room = min(32 - i % 32, total - i, most)
            good = max(1, room - turn % 3)     # the last ones are wrong guesses
            rows = [x[j:j+1] for j in range(i, i+good)] + [x[j:j+1] * -1 for j in range(good, room)]
            out, after = v.verify(rows, many)
            for j in range(good):
                np.testing.assert_array_equal(np.asarray(out[j]), ref[i+j-first])
            v.bank, v.tail = after[good-1]
            i, turn = i + good, turn + 1
            b.positions[0] = i
        assert a.store.written == b.store.written


def test_exact_lookup_follows_the_greedy_text_whatever_it_proposes():
    from ssd_kv.speculative import ExactLookup
    base = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    truth = base[:9] + [40, 41] + base * 3 + [50, 99, 51]   # 99 ends the answer

    class Session:
        def __init__(self):
            self.held, self.trial, self.passes = [], None, 0
        def _after(self, seq):
            n = len(seq)
            y = np.zeros(128, 'f4')
            y[truth[n] if seq == truth[:n] and n < len(truth) else 1] = 1
            return mx.array(y)
        def forward(self, t):
            self.passes += 1
            self.held += t
            return self._after(self.held)
        def verify_room(self):
            return 32 - len(self.held) % 32
        def verify(self, t):
            assert len(t) <= self.verify_room()
            self.passes += 1
            self.trial = t
            return [self._after(self.held + t[:i+1]) for i in range(len(t))]
        def commit(self, n):
            self.held += self.trial[:n]
    class Flat:                    # always worth trying: no timing in the test
        def add(self, n, seconds):
            pass
        def __call__(self, n):
            return .01
    s = Session()
    spec = ExactLookup(s, base)
    spec.pace = Flat()
    out = list(spec.iter_tokens(s._after([]), 200, {99}))
    assert out == truth[:truth.index(99)] and s.held == spec.fed == out
    assert spec.stats["accepted"] > 15 and s.passes < len(out) - 15
    s = Session()
    spec = ExactLookup(s, base)
    spec.pace = Flat()
    g = spec.iter_tokens(s._after([]), 200, {99})
    assert [next(g) for _ in range(20)] == truth[:20]
    g.close()
    assert s.held == spec.fed and s.held[:19] == truth[:19]


def test_long_copies_are_judged_by_their_tokens_and_their_real_cost():
    from ssd_kv.speculative import ExactLookup, Pace
    # From the fifth token on a pass costs less per token, known from the start.
    pace = Pace()
    assert pace(4) == pytest.approx(0.53 + 0.47*4)
    assert pace(24) == pytest.approx(0.53 + 0.47*16)
    for _ in range(50):
        for n in (1, 3, 8, 24):
            pace.add(n, 0.1*(1 + min(n, 4) + 0.6*max(0, n-4)))
    assert pace(16) == pytest.approx(0.1*12.2, rel=0.02)

    spec = ExactLookup(object(), [1, 2, 3])
    short, start = spec._width(31, 0), spec._width(31, 1)
    spec._learn(1, 28, 28)
    after_long = spec._width(31, 1)
    assert short < start < after_long <= 31
    # Copies always wrong are left out, then tried again after a while.
    for _ in range(60):
        spec._learn(1, 0, 4)
    assert spec._width(31, 1) == 0
    spec.pace.add(1, 0.1)
    for _ in range(200):
        spec.wrong[1] = max(spec.right[1] / 4, spec.wrong[1] * 0.95)
    assert spec._width(31, 1) > 0


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
def test_scores_of_several_tokens_are_those_of_each_one():
    """The index grows under the rows: each sees only its own past."""
    from ssd_kv.qsa import each, top_tokens
    rng = np.random.default_rng(3)
    keys = mx.array(rng.standard_normal((700, 128)).astype('f2'))
    for n, pos in ((2, 2049), (5, 2790), (31, 2050)):
        query = mx.array(rng.standard_normal((n, 4, 128)).astype('f2'))
        m = keys.astype(mx.float32).T
        apart = each(query.astype(mx.float32), m)
        single = mx.concatenate([query[r:r+1].astype(mx.float32) @ m for r in range(n)])
        np.testing.assert_array_equal(np.asarray(apart), np.asarray(single))
        together = top_tokens(query, keys[:(pos+n)//4], pos, apart=True)
        for r in range(n):
            alone = top_tokens(query[r:r+1], keys[:(pos+r+1)//4], pos+r)
            np.testing.assert_array_equal(np.asarray(together[r:r+1]), np.asarray(alone))


def test_the_draft_goes_on_with_what_the_text_already_says():
    from types import SimpleNamespace
    from ssd_kv.speculative import ExactLookup
    text = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 90, 91]
    said = dict(tokens=[], sure=[])
    session = SimpleNamespace(tokens=[], draft=SimpleNamespace(
        chain=lambda anchor, start, n, worth: (said["tokens"][:n], said["sure"][:n])))
    spec = ExactLookup(session, text)
    spec.repeats.find([], 3)            # the anchor: 90, 91, 3
    def propose(tokens, sure, room=20):
        said.update(tokens=tokens, sure=sure)
        return spec._model(3, room)
    got = propose([4, 5, 6, 7, 8], [1.0]*5)
    assert got == list(range(4, 4+len(got))) and len(got) > 5
    assert spec.own == 5
    assert len(propose([4, 5, 6, 7, 8], [1.0]*5, room=6)) == 6
    # Five tokens in common say little; a doubtful token is not a base.
    assert propose([4, 5, 6, 7], [1.0]*4) == [4, 5, 6, 7]
    assert propose([4, 5, 6, 7, 8], [1.0]*4 + [0.01]) == [4, 5, 6, 7] and spec.own == 4
    # Copies that keep failing are proposed no more.
    for _ in range(40):
        spec._learn(2, 0, 4)
    assert propose([4, 5, 6, 7, 8], [1.0]*5) == [4, 5, 6, 7, 8]

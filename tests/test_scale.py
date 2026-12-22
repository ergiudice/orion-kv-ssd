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
    from ssd_kv.qsa import _top_groups
    scores = mx.array([[5., 1., 3., 3., 0., 3.],
                       [2., 2., 2., 2., -mx.inf, -mx.inf],
                       [9., 8., 7., 6., 5., 4.]])
    groups = np.asarray(_top_groups(scores, 3)).tolist()
    assert groups == [[0, 3, 5], [1, 2, 3], [0, 1, 2]]
    rng = np.random.default_rng(0)
    distinct = mx.array(rng.permutation(4096).reshape(2, 2048).astype(np.float32))
    expected = np.sort(np.argsort(-np.asarray(distinct), axis=-1)[:, :512], axis=-1)
    np.testing.assert_array_equal(np.asarray(_top_groups(distinct, 512)), expected)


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
    from ssd_kv.gguf_weights import Weights

    path = tmp_path / 'expert.bin'
    rows = np.arange(256*4, dtype='f2').reshape(256,2,2)
    path.write_bytes(rows.tobytes())
    w = Weights.__new__(Weights)
    w.resident = {}
    w.bytes, w.calls = Counter(), Counter()
    w.tensors = {f'blk.0.ffn_{part}_exps': (rows.shape, gguf.GGMLQuantizationType.F16,
                                          0, rows.nbytes) for part in ('gate','up','down')}
    with path.open('rb', buffering=0) as w.file:
        mapping, selected = w.experts(0, [48, 9, 10, 48])
        np.testing.assert_array_equal(np.asarray(selected[0]), rows[[9,10,48]])
        assert np.asarray(mapping)[[9, 10, 48, 1]].tolist() == [0,1,2,-1]
        assert w.bytes['experts'] == 3*3*8 and w.calls['experts'] == 3*2
        with pytest.raises(ValueError):
            w.dense('blk.0.ffn_down_exps')
        with pytest.raises(ValueError):
            w.experts(0, [256])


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
    import mlx.core as mx
    from ssd_kv.qwen4 import routed_experts
    mx.random.seed(5)
    E = 12
    weights = [(mx.random.normal(shape) * .02).astype(mx.float16)
               for shape in ((E, 512, 2048), (E, 512, 2048), (E, 2048, 512))]
    experts = (mx.arange(E), weights)
    xs = [mx.random.normal((n, 2048)).astype(mx.float16) for n in (64, 32, 96)]
    ids = [mx.random.randint(0, E, (len(x), 8)).astype(mx.uint32) for x in xs]
    batched = routed_experts(xs, ids, experts)
    for x, i, b in zip(xs, ids, batched):
        assert np.array_equal(np.asarray(routed_experts([x], [i], experts)[0]), np.asarray(b))


@pytest.mark.parametrize("first,total", [(500, 900), (2000, 2100)])
def test_qsa_continuation_matches_single_prefill(first, total):
    # A continuation reads the history back from the cache and writes its
    # rows after the pass. Dense causal rows and selected rows past 2048 agree
    # with one prefill up to rounding, and the cache holds the same keys.
    from ssd_kv.qsa import SparseLayer, write_held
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
        assert split.held is not None and two.positions[0] == first
        write_held(two, [split])
        assert two.positions[0] == total and split.held is None
        got = mx.concatenate([head, *tail])
        np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32),
                                   atol=2e-2, rtol=2e-2)
        a = np.concatenate([np.asarray(b) for b in one.blocks(0, pages=list(range(one.cold_count(total))))], 2)
        b = np.concatenate([np.asarray(b) for b in two.blocks(0, pages=list(range(two.cold_count(total))))], 2)
        np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), atol=1e-2)

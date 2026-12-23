import gguf
import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.qmv import qmv


@pytest.mark.skipif(not mx.metal.is_available(),reason="Metal")
@pytest.mark.parametrize('kind',['Q4_K','Q6_K'])
@pytest.mark.parametrize('rows', [1,8])
def test_direct_matvec(kind, rows):
    rng = np.random.default_rng(4332)
    t = gguf.GGMLQuantizationType[kind]
    block = gguf.GGML_QUANT_SIZES[t][1]
    raw = rng.integers(0,256,(8,13*2,block),dtype=np.uint8)
    if kind=='Q4_K':
        raw[:,:,:4] = np.array([.0008,.0012],dtype='f2').view('u1')
    else:
        raw[:,:,-2:] = np.array([.00015],dtype='f2').view('u1')
    x = rng.normal(size=(rows,512)).astype('f2')
    cpu = gguf.dequantize(raw,t).reshape(8,13,512).astype('f2').astype('f')
    expected = (cpu @ x.astype('f')[...,None]).squeeze(-1).astype('f2')
    result = np.asarray(qmv(mx.array(x), [mx.array(a.ravel()) for a in raw],kind,13,512))
    np.testing.assert_allclose(result,expected,rtol=.001,atol=.001)


def test_mixed_mirror_matches_verified_records_and_spills():
    from ssd_kv.cache import PagedKV
    from ssd_kv.qsa_mirror import MixedMirror
    rng = np.random.default_rng(42)
    with PagedKV(1,2,256,32,440000,8<<20,2048,ssd_bits='mixed') as c:
        shadow = c.store.mirror = MixedMirror(c)
        chunks = [rng.normal(size=c.store.shape).astype('f2') for _ in range(8)]
        for i,chunk in enumerate(chunks):
            c.append(0,*chunk)
            if i<4:continue
            cold = c.cold_count(c.positions[0])
            expected = np.concatenate([c.store.read(0,j) if j<cold else chunks[j]
                                       for j in range(i+1)],axis=2).transpose(0,2,1,3)
            extra = np.ones((2,1,2,256),dtype='f2')
            expected = np.concatenate([expected,extra,extra*0],axis=1)
            ids = np.r_[np.arange(c.positions[0]+1),-1]
            got = shadow.gather(0,mx.array(extra[0]),mx.array(extra[1]),mx.array(ids[None]))
            np.testing.assert_array_equal(np.stack([np.asarray(x) for x in got]),expected[:,ids])


def _bank(monkeypatch, predictive, global_lru=False):
    from collections import Counter
    from types import SimpleNamespace
    from ssd_kv import experts

    tensors = {}
    for i in range(40):
        for part in ('gate', 'up', 'down'):
            dims = (2048, 512) if part == 'down' else (512, 2048)
            tensors[f'blk.{i}.ffn_{part}_exps'] = (
                (256, *dims), gguf.GGMLQuantizationType.Q4_K, 0, 256*4096*144)
    weights = SimpleNamespace(tensors=tensors, bytes=Counter(), calls=Counter())
    monkeypatch.setattr(experts, 'footprint', lambda: 3 << 30)
    monkeypatch.setattr(experts.psutil, 'virtual_memory', lambda: SimpleNamespace(available=9<<30))
    bank = experts.ExpertCache(weights, 8, predictive=predictive, global_lru=global_lru)
    # Represent a whole expert by three one-byte markers in cache policy tests.
    bank._read_part = lambda spec, e: bytes([e if 'gate' in spec[0] else
                                               255-e if 'down' in spec[0] else 0])
    return bank


@pytest.mark.parametrize('predictive', [True, False])
@pytest.mark.parametrize('global_lru', [True, False])
def test_prediction_never_changes_router_order(monkeypatch, predictive, global_lru):
    bank = _bank(monkeypatch, predictive, global_lru)
    try:
        # Only the second occurrence of 7 matches the preceding token, 3.
        history = np.array([np.arange(100,108)]*3 + [np.arange(8), np.arange(100,108)])
        for i in (0, 1):
            bank.observe(i, history)
        bank.begin([1, 7, 3, 7, 3, 7])
        assert (bank.matches.tolist() == [3]) if predictive else bank.matches is None
        bank.active(0, range(8))
        predicted = {e for i,e in bank.pending if i == 1}
        assert len(predicted) == (3 if predictive else 0)
        ids = sorted(predicted)[:1] + list(range(20, 27 if predictive else 28))
        for _ in range(2):
            rows = bank.active(1, ids)
            assert [int(r.item()) for r in rows[0]] == ids
            assert [int(r.item()) for r in rows[2]] == [255-e for e in ids]
        assert bank.stats['hits'] == 8
        assert bank.stats['useful'] == int(predictive)
        assert bank.stats['wasted_bytes'] == (2 if predictive else 0)*bank.sizes[1]
        assert bank.weights.calls['experts'] == (18 if predictive else 16)*3
        with pytest.raises(ValueError):
            bank.active(1, [9]*8)
    finally:
        bank.close()


@pytest.mark.parametrize('global_lru', [True, False])
def test_expert_cache_shrink_then_read_through(monkeypatch, global_lru):
    from ssd_kv import experts

    bank = _bank(monkeypatch, False, global_lru)
    try:
        bank.active(0, range(8))
        assert bank.held == 8*bank.sizes[0]
        monkeypatch.setattr(experts, 'footprint', lambda: 8 << 30)
        bank.resize()
        assert bank.held == 0 and not any(bank.capacity)
        assert bank.stats['evictions'] == 8
        rows = bank.active(0, range(8))
        assert [int(r.item()) for r in rows[0]] == list(range(8))
        assert bank.held == 0
        monkeypatch.setattr(experts, 'footprint', lambda: 4 << 30)
        bank.resize()
        assert bank.capacity[0] > 8
    finally:
        bank.close()


def test_global_lru_moves_bytes_across_layers(monkeypatch):
    bank = _bank(monkeypatch, False, True)
    try:
        bank.sizes[:3] = [3, 5, 10]
        bank.limit = 9
        bank.capacity[0] = 1
        parts = [b'a', b'b', b'c']
        bank.insert(0, 7, parts)
        bank.insert(1, 7, parts)
        bank.insert(0, 7, parts)
        bank.insert(0, 8, parts)
        bank.insert(0, 9, parts)
        assert list(bank.order) == [(0, 7), (0, 8), (0, 9)]
        assert bank.held == 9 and not bank.rows[1]
        assert bank.insert(2, 7, parts) is None
        assert bank.held == 9
        bank.insert(1, 7, parts)
        assert list(bank.order) == [(0, 9), (1, 7)]
        assert bank.held == 8 and bank.stats["evictions"] == 3
    finally:
        bank.close()


@pytest.mark.parametrize('count, width, n', [(2, 256, 144), (1, 128, 72), (8, 256, 143)])
def test_bad_gguf_matvec_shape(count, width, n):
    with pytest.raises(ValueError):
        qmv(mx.ones((1,width), mx.float16), [mx.zeros((n,), mx.uint8)]*count,
            'Q4_K', 1, width)


def test_prefetch_skips_unrelated_routes_and_pauses_after_misses(monkeypatch):
    bank = _bank(monkeypatch, True)
    try:
        for i in range(3):
            bank.observe(i, np.arange(8)[None])
        bank.begin([5, 5])
        bank.active(0, range(16, 24))
        assert not bank.pending
        bank.trials = 24
        bank.active(1, range(8))
        assert not bank.pending and bank.stats['pauses'] == 1
    finally:
        bank.close()


@pytest.mark.parametrize('global_lru', [True, False])
def test_several_tokens_share_reads_and_keep_their_own_order(monkeypatch, global_lru):
    bank = _bank(monkeypatch, True, global_lru)
    try:
        bank.active(2, range(8))
        rows = [tuple(range(7, -1, -1)), (3, 40, 41, 5, 42, 43, 44, 45), (45, 44, 3, 60, 61, 62, 63, 64)]
        reads = bank.weights.calls['experts']
        for ids, got in zip(rows, bank.active_rows(2, rows), strict=True):
            assert [int(r.item()) for r in got[0]] == list(ids)
            assert [int(r.item()) for r in got[2]] == [255-e for e in ids]
        # 40..45 and 60..64, each once although 44 and 45 are wanted twice.
        assert bank.weights.calls['experts'] - reads == 11*3
        assert bank.held <= bank.limit or not global_lru
        bank.step = 6
        bank.advance(3)
        assert bank.step == 9 and bank.matches is None
        with pytest.raises(ValueError):
            bank.active_rows(2, [[9]*8])
    finally:
        bank.close()

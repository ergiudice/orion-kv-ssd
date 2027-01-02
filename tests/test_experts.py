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


@pytest.mark.parametrize('prompt', [0, 5, 12])
def test_whole_history_is_unpacked_like_single_pages(prompt):
    """`prompt` pages written a layer at a time, the others page by page."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    from ssd_kv.cache import PagedKV
    from ssd_kv.qsa_mirror import whole_pages
    rng, total = np.random.default_rng(7), 12
    with PagedKV(2, 2, 256, 32, 880000, 64 << 20, 4096, ssd_bits='mixed') as c:
        def write(layer, page):
            c.store.append(layer, page, rng.normal(size=c.store.shape).astype('f2'))
        c.store.prefix_pages = prompt
        c.store.expect(0, prompt)
        for layer in range(2):
            for page in range(prompt):
                write(layer, page)
        c.store.settled()
        for page in range(prompt, total):
            for layer in range(2):
                write(layer, page)
        with ThreadPoolExecutor(3) as pool:
            c.pool = pool
            for layer in range(2):
                k, v = (mx.zeros((total*32+9, 2, 256), mx.float16) for _ in range(2))
                mx.eval(k, v)
                whole_pages(c, layer, np.arange(total), k, v, batch=5)
                expected = np.concatenate([c.store.read(layer, p) for p in range(total)], axis=2)
                for got, want in zip((k, v), expected):
                    np.testing.assert_array_equal(np.asarray(got)[:total*32], want.swapaxes(0, 1))
                    assert not np.asarray(got)[total*32:].any()
                for some in ([1, 3, 4, 11], [0, 10], []):
                    whole_pages(c, layer, np.array(some, int), k, v, batch=3)
                    for got, want in zip((k, v), expected):
                        rows = [r for p in some for r in range(p*32, p*32+32)]
                        np.testing.assert_array_equal(np.asarray(got)[:len(rows)], want.swapaxes(0, 1)[rows])
            c.pool = None
        at = c.store.offset(1, total-1) + c.store.header.size + 100
        byte = os.pread(c.store.file.fileno(), 1, at)
        os.pwrite(c.store.file.fileno(), bytes([byte[0] ^ 1]), at)
        with pytest.raises(OSError, match='Checksum'):
            whole_pages(c, 1, np.arange(total), k, v)


def test_a_chat_saved_before_the_means_goes_on_as_it_was(tmp_path):
    """Its pages keep their record, the new ones too, on the disk and on the GPU."""
    from ssd_kv.cache import PagedKV
    from ssd_kv.codec import MixedCodec
    from ssd_kv.qsa_mirror import MixedMirror, whole_pages
    rng, old = np.random.default_rng(3), MixedCodec((2, 2, 32, 256), centered=False)
    chunks = [rng.normal(size=old.shape).astype('f2') + 2 for _ in range(9)]
    opts = dict(ssd_bits='mixed')
    with PagedKV(1, 2, 256, 32, 440000, 8 << 20, 2048, **opts) as c:
        assert c.store.magic == b'SKVN' and c.store.codec.centered
        c.store.codec, c.store.magic = old, b'SKVM'
        for page in range(5):
            c.store.append(0, page, chunks[page])
        (tmp_path / 'saved').write_bytes(b'head' + c.store.raw_read(0, c.store.written))
        length = c.store.written
    with PagedKV(1, 2, 256, 32, 440000, 8 << 20, 2048, **opts) as c, open(tmp_path / 'saved', 'rb') as f:
        c.store.attach(f, 4, length)
        assert c.store.magic == b'SKVM' and not c.store.codec.centered
        for page in range(5, 9):
            c.store.append(0, page, chunks[page])
        want = [np.asarray(old.decode(old.encode(x))) for x in chunks]
        for page in range(9):
            np.testing.assert_array_equal(c.store.read(0, page), want[page])
        whole = np.concatenate(want, axis=2).swapaxes(1, 2)
        k, v = (mx.zeros((9*32, 2, 256), mx.float16) for _ in range(2))
        mx.eval(k, v)
        whole_pages(c, 0, np.arange(9), k, v)
        np.testing.assert_array_equal(np.stack([np.asarray(k), np.asarray(v)]), whole)
        mirror = c.store.mirror = MixedMirror(c)
        for page in range(9):
            mirror.append(0, page, c.store.read_span(0, page, 1)[0])
        c.positions[0] = (9+c.slots)*32
        cold = c.cold_count(c.positions[0])
        mirror.used[0] = min(mirror.used[0], cold)
        x = mx.zeros((1, 2, 256), mx.float16)
        ids = np.arange(min(cold, 9)*32)
        got = mirror.gather(0, x, x, mx.array(ids[None]))
        np.testing.assert_array_equal(np.stack([np.asarray(y) for y in got]), whole[:, ids])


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
    weights = SimpleNamespace(tensors=tensors, bytes=Counter(), calls=Counter(),
                              to_come=lambda: 0)
    monkeypatch.setattr(experts, 'footprint', lambda: 3 << 30)
    monkeypatch.setattr(experts.psutil, 'virtual_memory', lambda: SimpleNamespace(available=9<<30))
    bank = experts.ExpertCache(weights, 8, predictive=predictive, global_lru=global_lru)
    # Represent a whole expert by three one-byte markers in cache policy tests.
    bank._read_part = lambda spec, e: bytes([e if 'gate' in spec[0] else
                                               255-e if 'down' in spec[0] else 0])
    def read_into(spec, e, view):
        view[:1] = bank._read_part(spec, e)
    bank._read_into = read_into
    monkeypatch.setattr(experts.np, 'empty', lambda n, kind: np.zeros(1, kind))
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
        ready, missing = bank.active_rows(2, rows)
        assert set(ready) == set(range(8))
        ready.update(missing)
        assert set(ready) == {e for ids in rows for e in ids}
        for e, parts in ready.items():
            assert [int(p.item()) for p in parts] == [e, 0, 255-e]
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


def test_a_missing_expert_takes_the_place_of_one_nobody_is_using(monkeypatch):
    bank = _bank(monkeypatch, False)
    try:
        bank.capacity[3] = 10
        first = dict(zip(range(8), zip(*bank.active(3, range(8)))))
        ready, missing = bank.active_rows(3, [(0, 1, 2, 3, 4, 5, 20, 21), (0, 1, 2, 3, 4, 22, 23, 24)])
        missing = dict(missing)
        # Two free places, then those of 6 and 7: never of an expert in use.
        assert set(bank.rows[3]) == {0, 1, 2, 3, 4, 5} | set(list(missing)[:4])
        assert len(missing) == 5 and bank.held == 10*bank.sizes[3]
        reused = [e for e in missing if any(missing[e][0] is first[v][0] for v in (6, 7))]
        assert len(reused) == 2
        for e, parts in {**ready, **missing}.items():
            assert [int(p.item()) for p in parts] == [e, 0, 255-e]
    finally:
        bank.close()


@pytest.mark.parametrize('kinds', [('Q4_K', 'Q4_K', 'Q6_K'), ('Q6_K', 'Q6_K', 'Q4_K')])
def test_rows_computed_together_keep_the_bits_of_single_steps(monkeypatch, kinds):
    from collections import Counter
    from types import SimpleNamespace
    from ssd_kv import experts

    monkeypatch.setattr(experts, 'footprint', lambda: 3 << 30)
    size = {'Q4_K': 144, 'Q6_K': 210}
    tensors = {f'blk.{i}.ffn_{part}_exps': ((256, *((2048, 512) if part == 'down' else (512, 2048))),
                                            gguf.GGMLQuantizationType[kind], 0, 256*4096*size[kind])
               for i in range(40) for part, kind in zip(('gate', 'up', 'down'), kinds)}
    bank = experts.ExpertCache(SimpleNamespace(tensors=tensors, bytes=Counter(), calls=Counter(),
                                               to_come=lambda: 0), 8)
    rng = np.random.default_rng(5)
    def read_into(spec, e, view):
        # Small scales keep the random superblocks finite.
        block = np.random.default_rng(hash((spec[0], e)) % 2**32).integers(0, 256, (4096, size[spec[1]]), dtype=np.uint8)
        block[:, 1:4:2] = 0x10
        block[:, -1] = 0x10
        view[:] = block.tobytes()
    bank._read_into = read_into
    try:
        bank.capacity[0] = 12
        xs = [mx.array(rng.normal(size=(1, 2048)).astype(np.float16)) for _ in range(3)]
        ids = [mx.array(rng.choice(16, 8, replace=False)[None]) for _ in xs]
        prob = [mx.softmax(mx.array(rng.normal(size=(1, 8)).astype(np.float32)), axis=1) for _ in xs]
        together = bank.compute_rows(0, *map(mx.concatenate, (xs, ids, prob)))
        mx.eval(together)
        for x, i, p, y in zip(xs, ids, prob, together[:, None]):
            alone = bank.compute(0, x, (i, p))
            assert mx.all(mx.isfinite(alone)).item() and mx.array_equal(alone, y).item()
            # Writing token by token calls it with a single row.
            assert mx.array_equal(alone, bank.compute_rows(0, x, i, p)).item()
    finally:
        bank.close()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
def test_tokens_sharing_a_dispatch_keep_the_bits_of_single_tokens():
    """MLX rounds a batch of rows differently from one row: `each` must not.
    A new MLX that chose another kernel would fail here first."""
    from ssd_kv import qwen4
    rng = np.random.default_rng(3)
    def weight(*shape, kind='f2'):
        return mx.array(rng.normal(scale=.05, size=shape).astype(kind))
    w = {'hc_ffn_norm': weight(8192, kind='f4'), 'hc_ffn_down_inject': weight(260, 8192),
         'hc_ffn_up': weight(8192, 256), 'ffn_gate_shexp': weight(512, 2048),
         'ffn_up_shexp': weight(512, 2048), 'ffn_down_shexp': weight(2048, 512),
         'ffn_gate_inp_shexp': weight(2048), 'ffn_gate_inp': weight(256, 2048, kind='f4')}
    w = w.__getitem__
    def same(single, together):
        for alone, batch in zip(zip(*single), together):
            np.testing.assert_array_equal(np.concatenate([np.asarray(a) for a in alone]), np.asarray(batch))
    for n in (2, 3, 5, 8, 16):
        x = weight(n, 4, 2048)*40
        rows = [x[r:r+1] for r in range(n)]
        same([qwen4.mix(r, w, 'hc_ffn') for r in rows], qwen4.mix_rows(x, w, 'hc_ffn'))
        h = x[:, 0]
        rows = [mx.contiguous(h[r:r+1]) for r in range(n)]
        same([[a.reshape(1, -1) for a in qwen4.shared_expert(r, w)] for r in rows],
             [a.reshape(n, -1) for a in qwen4.shared_rows(h, w)])
        same([qwen4.route(r, w) for r in rows], qwen4.route(h, w, wait=False))


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
def test_consecutive_tokens_in_one_recurrent_call_keep_the_bits_of_single_steps():
    """delta_state with `each`: outputs, convolution tail and recurrent state."""
    from ssd_kv import qwen4
    rng = np.random.default_rng(11)
    def weight(*shape, scale=.05, kind='f2'):
        return mx.array(rng.normal(scale=scale, size=shape).astype(kind))
    w = {'ssm_conv1d': weight(8192, 4), 'ssm_beta_alpha': weight(64, 2048), 'ssm_norm': weight(128, kind='f4'),
         'ssm_a': -mx.abs(weight(32, scale=1, kind='f4')) - 1, 'ssm_dt.bias': weight(32, kind='f4')}.__getitem__
    for n in (2, 5, 33):
        x, z = weight(n, 2048, scale=1), weight(n, 8192 + 4096, scale=1)
        start = qwen4.delta_state(x[:1], z[:1], w, (None, None))[1]
        state, out = start, []
        for r in range(n):
            y, state = qwen4.delta_state(x[r:r+1], z[r:r+1], w, state)
            out.append(y)
        together, end = qwen4.delta_state(x, z, w, start, qwen4.each)
        for alone, batch in ((mx.concatenate(out), together), *zip(state, end)):
            np.testing.assert_array_equal(np.asarray(alone), np.asarray(batch))


def test_buffers_of_experts_that_do_not_stay_serve_the_next_layer(monkeypatch):
    bank = _bank(monkeypatch, False)
    bank._read_into = lambda spec, e, view: view.__setitem__(slice(None), bytes([e]) * len(view))
    try:
        bank.capacity[:2] = [8, 8]
        bank.layout = [[(*spec[:-1], 1) for spec in layer] for layer in bank.layout]    # as _bank stores them
        first = tuple(range(8))
        for layer in (0, 1):
            list(bank.active_rows(layer, [first])[1])
        bank.lend(True)
        def missing(layer):
            ready, arriving = bank.active_rows(layer, [first, tuple(range(20, 28))])
            return {e: parts for e, parts in arriving}
        one = missing(0)
        kept = [id(p) for parts in one.values() for p in parts]
        two = missing(1)
        assert sorted(two) == sorted(one) and {id(p) for parts in two.values() for p in parts} == set(kept)
        assert all((np.asarray(p) == e).all() for e, parts in two.items() for p in parts)
        assert not set(kept) & {id(p) for layer in (0, 1) for parts in bank.rows[layer].values() for p in parts}
        bank.lend(False)
        assert not bank.spare and bank.lent is None
    finally:
        bank.close()


def test_experts_in_memory_are_copied_instead_of_read(tmp_path):
    """The prefill's packed rows are the same bytes, wherever they come from."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from ssd_kv.gguf_weights import Weights
    data = np.random.default_rng(4).integers(0, 256, (40, 1000), dtype=np.uint8)
    path = tmp_path/"pesi"
    path.write_bytes(b"x"*32 + data.tobytes())
    w = Weights.__new__(Weights)
    w.file, w.bytes, w.calls = path.open("rb", buffering=0), Counter(), Counter()
    w.readers = w.scatter = ThreadPoolExecutor(2)
    runs = [(2, 1), (5, 7), (20, 20)]
    rows = [2, *range(5, 12), *range(20, 40)]
    for have in ((), (2,), (5, 11), (20, 21, 39), rows):
        w.bytes.clear()
        out = w._gather("k", runs, 32, 1000, "experts", {r: data[r].copy() for r in have})()
        np.testing.assert_array_equal(out.reshape(-1, 1000), data[rows])
        assert w.bytes["experts"] == (len(rows)-len(have))*1000
    w.readers.shutdown()
    w.file.close()


def test_global_lru_with_more_arrivals_than_room(monkeypatch):
    # The experts still arriving take room too, and none of them can leave yet.
    bank = _bank(monkeypatch, False, True)
    try:
        size = bank.sizes[2]
        bank.limit = 20*size
        rows = [tuple(range(at, at+8)) for at in range(0, 160, 8)]
        ready, missing = bank.active_rows(2, rows)
        assert not ready
        arrived = dict(missing)
        assert sorted(arrived) == list(range(160))
        assert len(bank.rows[2]) == 20 and bank.held == bank.limit
    finally:
        bank.close()


def test_a_second_group_finds_what_the_first_was_lent_untouched(monkeypatch):
    # Two groups of tokens, the second a layer behind (Qwen4._staggered).
    bank = _bank(monkeypatch, False)
    try:
        bank.capacity[:] = [0]*40
        monkeypatch.setattr('numpy.empty', np.zeros)    # whole buffers: only those are reused
        value = lambda parts: [int(p[0].item()) for p in parts]
        bank.lend(True)
        first = dict(bank.active_rows(2, [range(8)])[1])
        ahead = dict(bank.active_rows(3, [range(20, 28)])[1])     # first group, next layer
        assert {id(p[0]) for p in ahead.values()} == {id(p[0]) for p in first.values()}
        second = dict(bank.active_rows(2, [range(8)], (), 1)[1])
        assert not {id(p[0]) for p in ahead.values()} & {id(p[0]) for p in second.values()}
        assert all(value(p) == [e, 0, 255-e] for group in (ahead, second) for e, p in group.items())
        bank.lend(False)
        # Without lending, an expert the first group holds is not read again.
        held = dict(bank.active_rows(2, [range(8)])[1])
        ready, missing = bank.active_rows(2, [range(4, 12)], held)
        assert set(ready) == {4, 5, 6, 7} and [e for e, _ in missing] == [8, 9, 10, 11]
        assert ready[4] is held[4]
    finally:
        bank.close()


@pytest.mark.parametrize('kept', [1, 3, 5, 7])
def test_two_groups_of_tokens_leave_what_one_would(monkeypatch, kept):
    """Every layer sees the second group after the first, and commit() finds
    one trial whatever part of it stays."""
    from types import SimpleNamespace
    from ssd_kv import qwen4
    monkeypatch.setattr(qwen4, 'mix_rows', lambda x, *_: x)
    monkeypatch.setattr(qwen4, 'delta_state', lambda h, z, w, before, times: (None, before+mx.sum(h)))

    def run(split):
        m = qwen4.Qwen4.__new__(qwen4.Qwen4)
        order, seen = [], {}
        m.closed, m.tokens, m.expert_counts, m.taps = False, [1, 2, 3], [], {}
        m.shared = {}
        m.states, m.ple_state = {5: mx.array(0.)}, mx.zeros((9,))
        m.sparse = {7: SimpleNamespace(bank=None, tail=None)}
        m.draft = SimpleNamespace(targets=[4], note=lambda at, taps: seen.update(taps=taps[0].tolist()))
        m.cache = SimpleNamespace(positions=[3]*2, check_step=lambda *a, **k: None)
        m.bank = SimpleNamespace(resize=lambda **_: None, advance=lambda n: None)
        m.weights = SimpleNamespace(dense=None, embedding=lambda key, ids: mx.array(ids, mx.float32)[:, None],
                                    matvecs=lambda key, rows: [r[None, :, 0] for r in rows])
        m._claim = lambda: None
        m.close = lambda: None
        m.ngram_rows = lambda tokens, count, cuts: list(cuts)

        def verify_layer(i, rows, tables, trial, near=(), group=0):
            order.append((i, group, len(rows), sorted(near)))
            row = rows[:, 0, 0]
            if i == 1:
                trial['ple'] = mx.concatenate([m.ple_state, row])
                m.ple_state = trial['ple'][-9:]
            if i == 4:
                trial['taps'][i] = row
            if i == 5:
                trial['states'][i] = row, row, m.states[i]
                m.states[i] = m.states[i] + mx.sum(row)
            if i == 7:
                before = len(seen.setdefault('index', []))
                seen['index'] += row.tolist()
                trial['index'][i] = [(before+r, before+r+1) for r in range(len(row))]
            return lambda: rows+1, {i: None}
        m.verify_layer = verify_layer
        monkeypatch.setattr(qwen4, 'SPLIT_MIN', 4 if split else 100)
        out = [y.tolist() for y in m._rows([10, 20, 30, 40, 50, 60, 70], 7)]
        m.commit(kept)
        return order, (out, m.tokens, m.cache.positions, m.states[5].item(), m.ple_state.tolist(),
                       m.sparse[7].bank, m.sparse[7].tail, seen)

    whole, split = run(False), run(True)
    assert whole[1] == split[1]
    assert [n for _, _, n, _ in whole[0]] == [7]*40
    at = {(i, group): n for n, (i, group, *_) in enumerate(split[0])}
    assert len(at) == 80 and {n for _, _, n, _ in split[0]} == {4, 3}
    assert all(at[i, 0] < at[i, 1] and at[i+1, 0] < at[i, 1] for i in range(39))
    assert all(near == ([i] if group else []) for i, group, _, near in split[0])


def test_the_budget_leaves_room_for_matrices_not_read_yet(monkeypatch):
    """A restored conversation has read no dense matrix: they arrive during
    the first pass, after the experts have taken their share."""
    from ssd_kv import experts
    bank = _bank(monkeypatch, False)
    try:
        monkeypatch.setattr(experts, 'footprint', lambda: 2 << 30)
        bank.resize()
        alone = bank.limit
        bank.weights.to_come = lambda: 2 << 30
        bank.resize()
        assert abs(alone - bank.limit - (2 << 30)) <= sum(bank.sizes)
    finally:
        bank.close()


def test_a_very_long_conversation_leaves_room_for_a_second_index(monkeypatch):
    """At 512K tokens the copy a decode step makes took the process over 8 GiB."""
    bank = _bank(monkeypatch, False)
    try:
        bank.resize()
        alone = bank.limit
        for index, room in ((80 << 20, 0), (160 << 20, 0), (320 << 20, 160 << 20)):
            bank.index = index
            bank.resize()
            assert abs(alone - bank.limit - room) <= sum(bank.sizes)
    finally:
        bank.close()


def test_a_message_leaves_room_for_the_experts_it_is_lent(monkeypatch):
    bank = _bank(monkeypatch, False)
    try:
        bank.resize()
        alone = bank.limit
        for tokens, room in ((12, 192 << 20), (32, 512 << 20), (190, 512 << 20)):
            bank.resize(message=tokens)
            assert abs(alone - bank.limit - room) <= sum(bank.sizes)
    finally:
        bank.close()


def test_a_prompt_keeps_fewer_expert_outputs_when_the_budget_is_tight(monkeypatch):
    from ssd_kv import experts
    bank, whole = _bank(monkeypatch, False), 1 << 30
    try:
        for used, allowed in ((3 << 30, whole), (7 << 30, 320 << 20), (9 << 30, 256 << 20)):
            monkeypatch.setattr(experts, 'footprint', lambda: used)
            assert bank.resize(prefill=True, waiting=whole) == allowed
            assert used + bank.limit + max(allowed, 256 << 20) + experts.GROWTH <= max(bank.target, used + (256 << 20) + experts.GROWTH)
        assert bank.resize(prefill=True, waiting=1000) == 1000      # a short message
        # What a prompt is about to allocate counts before it is there.
        monkeypatch.setattr(experts, 'footprint', lambda: 4 << 30)
        bank.resize(prefill=True)
        before = sum(bank.capacity)
        monkeypatch.setattr(experts, 'footprint', lambda: 6 << 30)
        bank.resize(prefill=True)
        there = sum(bank.capacity)
        monkeypatch.setattr(experts, 'footprint', lambda: 4 << 30)
        bank.resize(prefill=True, coming=2 << 30)
        assert sum(bank.capacity) == there < before
    finally:
        bank.close()


def test_matrices_to_come_are_counted_as_they_will_stay():
    from types import SimpleNamespace
    from ssd_kv.gguf_weights import Weights
    q4, f32, bf16 = (gguf.GGMLQuantizationType[k] for k in ('Q4_K', 'F32', 'BF16'))
    w = Weights.__new__(Weights)
    w.pack_dense, w.dense_total, w.resident_bytes = True, None, 0
    w.tensors = {'output': ((8, 256), q4, 0, 8*144), 'blk.0.attn_q': ((4, 256), q4, 0, 4*144),
                 'blk.0.ffn_gate_shexp': ((2, 256), q4, 0, 2*144), 'blk.0.attn_k': ((2, 10), bf16, 0, 40),
                 'blk.0.hc_ffn_up': ((4, 256), bf16, 0, 2048),
                 'blk.0.attn_norm': ((10,), f32, 0, 40), 'token_embd': ((9, 256), q4, 0, 9*144),
                 'blk.0.ffn_up_exps': ((256, 1, 256), q4, 0, 256*144)}
    # The common expert stays as in the file, what mixes the streams at 8 bits.
    mixer = 4*256 + 4*256//64*2 if mx.metal.is_available() else 2048
    whole = 14*144 + mixer + 40 + 40
    assert w.to_come() == whole
    w.resident_bytes = whole - 40
    assert w.to_come() == 40
    w.resident_bytes = whole + 1
    assert w.to_come() == 0

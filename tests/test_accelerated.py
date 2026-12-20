import os
import numpy as np
import mlx.core as mx
import pytest

from ssd_kv.adapter import Session
from ssd_kv.store import PageStore
from test_adapter import small


@pytest.mark.parametrize("bits,atol", [(16, 0), (8, .025), (4, .45)])
def test_cold_format(bits, atol):
    with PageStore(2, 2, 128, 64, 2**20, ssd_bits=bits) as store:
        page = np.random.default_rng(42).standard_normal(store.shape).astype("f2")
        store.prefix_pages = 2
        for layer, p in [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)]:
            store.append(layer, p, page)
            np.testing.assert_allclose(store.read(layer, p), page, rtol=0, atol=atol)
        assert store.written == store.read_bytes == 6 * store.record_bytes
        if bits < 16:
            assert store.record_bytes < store.page_bytes
        os.pwrite(store.file.fileno(), b"broken", store.offset(1, 1)+32)
        with pytest.raises(OSError):
            store.read(1, 1)


def test_layer_prefill_spill_then_cross_boundary():
    m = small()
    opts = dict(page_tokens=32, ram_bytes=66000, disk_bytes=2**20, context_limit=512,
                prefetch=True, fraction=None)
    ids = list(range(32))*8 + [3]
    with Session(m, **opts) as a, Session(m, workspace_bytes=2**20, **opts) as b:
        np.testing.assert_allclose(np.asarray(b.prefill(ids)), np.asarray(a.prefill(ids)), atol=.01, rtol=.01)
        assert b.layer_first and b.cache.store.read_bytes == 0 < a.cache.store.read_bytes
        assert b.cache.store.written == a.cache.store.written
        for chunk in [[4], list(range(30)), [5], [6]]:
            x, y = [np.asarray(s.step(chunk, decode=len(chunk)==1)) for s in (a, b)]
            np.testing.assert_allclose(y, x, atol=.02, rtol=.02)
        assert b.fused_calls and not b.stream_calls
        assert b.cache.store.written == a.cache.store.written
        assert b.cache.positions == a.cache.positions


def test_small_workspace_and_preflight():
    m = small()
    with Session(m, page_tokens=32, ram_bytes=66000, disk_bytes=2**20, workspace_bytes=1) as s:
        s.prefill([1]*65)
        assert not s.layer_first and s.stream_calls and not s.fused_calls
    with Session(m, page_tokens=32, ram_bytes=66000, disk_bytes=0, workspace_bytes=2**20) as s:
        with pytest.raises(BufferError):
            s.prefill([1]*128)
        assert s.cache.positions == [0, 0] and not s.cache.store.written


def test_merge_only_consecutive_pages_in_prefix():
    with PageStore(2, 1, 16, 8, 2**20) as store:
        store.prefix_pages = 5
        assert list(store.spans([0, 1, 3, 4, 5, 6], True)) == [(0, 2), (3, 2), (5, 1), (6, 1)]
        for p in range(5):
            store.append(0, p, np.full(store.shape, p, np.float16))
        pages = [store.unpack(x) for x in store.read_span(0, 1, 3)]
        assert [x[0, 0, 0, 0] for x in pages] == [1, 2, 3]
        assert store.read_calls == 1 and store.read_bytes == 3*store.record_bytes
        with pytest.raises(ValueError):
            store.read_span(0, 4, 2)
        os.pwrite(store.file.fileno(), b"broken", store.offset(0, 2)+32)
        with pytest.raises(OSError):
            store.read_span(0, 1, 3)


@pytest.mark.parametrize("bits", [4, 8, 16])
def test_hybrid_multi_tile_prefill_and_compressed_decode(bits):
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    mx.random.seed(123)
    args = TextModelArgs(model_type="qwen3_5", hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, full_attention_interval=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=64,
                         linear_num_value_heads=2, linear_num_key_heads=1,
                         linear_key_head_dim=128, linear_value_head_dim=128,
                         vocab_size=256, max_position_embeddings=2048)
    m = TextModel(args)
    m.set_dtype(mx.float16)
    m.eval()
    ids = list(range(128))*8 + [3]
    cache = m.make_cache()
    ref = np.asarray(m(mx.array([ids]), cache=cache)[0, -1])
    opts = dict(page_tokens=128, ram_bytes=215000, disk_bytes=2**20, context_limit=1200,
                prefetch=True, fraction=None, ssd_bits=bits)
    with Session(m, **opts, workspace_bytes=2**20) as s:
        actual = np.asarray(s.prefill(ids))
        np.testing.assert_allclose(actual, ref, atol=.03, rtol=.03)
        assert s.layer_first and not s.cache.store.read_bytes
        assert s.cache.store.written > 0
        # Fused and streaming attention over identical cold bytes.
        from ssd_kv.long_context import trial
        with trial(s, 1., 1):
            fast = np.asarray(s.step([17], decode=True))
        assert s.cache.store.read_calls == 1
        s.workspace = 0
        with trial(s, 1., 1):
            streamed = np.asarray(s.step([17], decode=True))
        np.testing.assert_allclose(fast, streamed, atol=.02, rtol=.02)
        if bits == 16:
            expected = np.asarray(m(mx.array([[17]]), cache=cache)[0, -1])
            np.testing.assert_allclose(fast, expected, atol=.03, rtol=.03)


def test_partial_layer_prefill_resumes_without_replaying_initial_pages():
    m = small()
    opts = dict(page_tokens=32, ram_bytes=66000, disk_bytes=2**20, context_limit=512)
    ids = list(range(32))*8 + [3]
    # Per token, 256 bytes of layer K/V plus 256 bytes of hidden state.
    with Session(m, **opts) as a, Session(m, workspace_bytes=512*139, **opts) as b:
        x, y = [np.asarray(s.prefill(ids)) for s in (a, b)]
        assert b.layer_first_tokens == 128
        assert 0 < b.cache.store.read_bytes < a.cache.store.read_bytes
        assert b.cache.store.written == a.cache.store.written
        np.testing.assert_allclose(x, y, atol=.02, rtol=.01)
        np.testing.assert_allclose(np.asarray(a.step([3], decode=True)),
                                   np.asarray(b.step([3], decode=True)), atol=.02, rtol=.01)


def test_auto_workspace_uses_free_ram_then_spills():
    from ssd_kv.budget import GIB, auto_workspace
    # Plenty of RAM: whole layer plus fused decode, no spill.
    ws, spill = auto_workspace(32768, 1024, 8192, available=16*GIB)
    assert ws == 32768*(1024+8192) and not spill
    # A quarter (at least 1.5 GiB) stays free; the rest is used, then spill.
    ws, spill = auto_workspace(1 << 20, 1024, 8192, available=4*GIB)
    assert ws == 4*GIB - 3*GIB//2 and spill
    assert auto_workspace(4096, 1024, 8192, available=GIB) == (0, True)


def test_auto_session_matches_explicit_workspace(tmp_path):
    m = small()
    opts = dict(page_tokens=32, ram_bytes=66000, context_limit=512, directory=tmp_path, fraction=None)
    ids = list(range(32))*8 + [3]
    with Session(m, workspace_bytes="auto", disk_bytes="auto", **opts) as a, \
            Session(m, workspace_bytes=2**20, disk_bytes=2**20, **opts) as b:
        assert a.auto_workspace and a.workspace >= 512*(a.cache.store.page_bytes//32 + 2*m.args.hidden_size)
        assert a.prefill_plan(len(ids)) == b.prefill_plan(len(ids))
        from ssd_kv.persistence import cache_key
        # Persistent prefixes key on the plan, so free RAM does not change the key.
        assert cache_key(a, ids, "r") == cache_key(b, ids, "r")
        assert np.array_equal(np.asarray(a.prefill(ids)), np.asarray(b.prefill(ids)))
        assert a.layer_first and not a.cache.store.read_bytes
        assert a.cache.store.limit >= a.cache.store.written
        x, y = [np.asarray(s.step([4], decode=True)) for s in (a, b)]
        assert np.array_equal(x, y)


def test_auto_disk_refuses_when_ssd_is_full():
    from ssd_kv.budget import GIB, auto_disk
    assert auto_disk(1024, 32, 2, 4096, 16, free=4*GIB) == 32*2*4096 + 1024*16
    with pytest.raises(ValueError, match="Spazio SSD insufficiente"):
        auto_disk(1 << 20, 32, 40, 1 << 20, 16, free=4*GIB)


def test_auto_ram_budget_is_deterministic_and_sufficient(tmp_path):
    m = small()
    opts = dict(page_tokens=32, disk_bytes="auto", context_limit=512, directory=tmp_path, fraction=None)
    with Session(m, ram_bytes="auto", **opts) as a, Session(m, ram_bytes="auto", **opts) as b:
        assert a.cache.ram_bytes == b.cache.ram_bytes and a.cache.slots >= 2
        ids = list(range(32))*8 + [3]
        assert np.array_equal(np.asarray(a.prefill(ids)), np.asarray(b.prefill(ids)))


def test_auto_workspace_leaves_fused_decode_room_for_lookahead():
    from ssd_kv.budget import GIB, auto_workspace
    ws, _ = auto_workspace(32768, 4096, 2048, available=16*GIB, lookahead=True)
    assert ws == 4*32768*4096
    ws, _ = auto_workspace(32768, 4096, 2048, reuse=GIB//4, available=16*GIB, lookahead=True)
    assert ws == 4*32768*4096 + GIB//4


def test_lookahead_decode_is_fused_and_bit_identical(tmp_path):
    # Lookahead and the deferred, asynchronous per-layer evaluation change
    # only when work runs: logits stay bit-identical to the waiting path.
    m = small()
    opts = dict(page_tokens=32, ram_bytes="auto", context_limit=512, directory=tmp_path,
                disk_bytes="auto", workspace_bytes="auto")
    ids = list(range(32))*7 + [3]
    with Session(m, lookahead=True, **opts) as a, Session(m, **opts) as b:
        x, y = a.prefill(ids), b.prefill(ids)
        for t in [4, 9, 2] + list(range(40)):
            assert np.array_equal(np.asarray(x), np.asarray(y))
            x, y = a.step([t], decode=True), b.step([t], decode=True)
        assert np.array_equal(np.asarray(x), np.asarray(y))
        assert a.fused_calls and not a.stream_calls and not b.stream_calls
        x, y = a.step(list(range(20)), pipelined=True), b.step(list(range(20)), pipelined=True)
        assert np.array_equal(np.asarray(x), np.asarray(y))

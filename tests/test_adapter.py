import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.llama import Model, ModelArgs

from ssd_kv.adapter import Session


def small():
    mx.random.seed(23)
    m = Model(ModelArgs(model_type="llama", hidden_size=128, num_hidden_layers=2,
                         intermediate_size=256, num_attention_heads=4,
                         num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=128,
                         tie_word_embeddings=False, max_position_embeddings=512))
    m.set_dtype(mx.float16)
    m.eval()
    mx.eval(m.parameters())
    return m


def test_logits_spill_and_decode():
    m = small()
    c = m.make_cache()
    original = np.array(m.layers[0].self_attn.q_proj.weight)
    with Session(m, page_tokens=32, ram_bytes=57344, disk_bytes=2**20, prefetch=True) as s:
        for i, n in enumerate([32, 31, 32, 32, 2, 1, 1]):
            ids = [(j+i) % 128 for j in range(n)]
            expected = np.asarray(m(mx.array([ids]), cache=c)[0, -1])
            actual = np.asarray(s.step(ids))
            np.testing.assert_allclose(actual, expected, atol=.01, rtol=.01)
            assert actual.argmax() == expected.argmax()
        assert s.cache.store.read_bytes > 0
    np.testing.assert_array_equal(original, np.asarray(m.layers[0].self_attn.q_proj.weight))
    with pytest.raises(RuntimeError):
        s.step([0])


def test_failure_invalidates_session(monkeypatch):
    s = Session(small(), page_tokens=32, ram_bytes=57344, disk_bytes=2**20)
    s.step([1]*32)
    def fail(*args):
        raise OSError("full")
    monkeypatch.setattr(s.cache.store, "append", fail)
    with pytest.raises(OSError):
        s.step([2])
    assert s.closed and s.cache.store.file.closed


def test_quantized_projections_and_invalid_input():
    import mlx.nn as nn
    m = small()
    nn.quantize(m, group_size=64, bits=4)
    m.set_dtype(mx.float16)
    mx.eval(m.parameters())
    assert m.layers[0].self_attn.q_proj.weight.dtype == mx.uint32
    cache = m.make_cache()
    with Session(m, page_tokens=32, ram_bytes=57344, disk_bytes=2**20) as s:
        for bad in [[], [128], [-1], [1]*33]:
            with pytest.raises(ValueError):
                s.step(bad)
        for ids in [list(range(32)), [33], [34]]:
            actual = np.asarray(s.step(ids))
            expected = np.asarray(m(mx.array([ids]), cache=cache)[0, -1])
            np.testing.assert_allclose(actual, expected, atol=.02, rtol=.01)
        assert s.cache.store.read_bytes > 0


def test_nonfinite_closes_session():
    m = small()
    m.model.embed_tokens.weight = mx.full((128, 128), float("nan"), dtype=mx.float16)
    with Session(m, page_tokens=32, ram_bytes=57344, disk_bytes=2**20) as s:
        with pytest.raises(FloatingPointError):
            s.step([1])
        assert s.closed and s.cache.store.file.closed


def test_sparse_is_decode_only_and_handles_one_token_prefill():
    m = small()
    opts = dict(page_tokens=32, ram_bytes=62000, disk_bytes=2**20, context_limit=320)
    with Session(m, **opts) as a, Session(m, fraction=.25, **opts) as b:
        for i in [32]*8+[1]:
            ids = list(range(i))
            np.testing.assert_array_equal(np.asarray(a.step(ids)), np.asarray(b.step(ids)))
        assert a.cache.store.read_bytes == b.cache.store.read_bytes
        initial = a.cache.store.read_bytes
        with pytest.raises(ValueError):
            b.step([1, 2], decode=True)
        a.step([7], decode=True)
        b.step([7], decode=True)
        assert a.cache.store.read_bytes-initial == 4*(b.cache.store.read_bytes-initial)


def test_hybrid_layers_match_resident():
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    mx.random.seed(18)
    args = TextModelArgs(model_type="qwen3_5", hidden_size=128, intermediate_size=256,
                         num_hidden_layers=4, full_attention_interval=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=64,
                         linear_num_value_heads=2, linear_num_key_heads=1,
                         linear_key_head_dim=128, linear_value_head_dim=128,
                         vocab_size=256, max_position_embeddings=512)
    m = TextModel(args)
    m.set_dtype(mx.float16)
    m.eval()
    cache = m.make_cache()
    with Session(m, page_tokens=32, ram_bytes=57344, disk_bytes=2**20) as s:
        for ids in [list(range(32)), list(range(33, 65)), [5], [103]]:
            actual = np.asarray(s.step(ids, decode=len(ids)==1))
            expected = np.asarray(m(mx.array([ids]), cache=cache)[0, -1])
            np.testing.assert_allclose(actual, expected, atol=.02, rtol=.01)
        assert len(s.recurrent) == len(s.cache.positions) == 2
        assert s.cache.store.read_bytes > 0


def test_optimized_prefill_and_adaptive():
    m = small()
    opts = dict(page_tokens=32, ram_bytes=62000, disk_bytes=2**20, context_limit=320)
    ids = list(range(32))*8 + [5]
    with Session(m, **opts) as a, Session(m, fraction=None, **opts) as b:
        for i in range(0, len(ids), 32):
            reference = a.step(ids[i:i+32])
        np.testing.assert_array_equal(np.asarray(reference), np.asarray(b.prefill(ids)))
        assert b.cache.index.decisions == {}
        y = b.step([2], decode=True)
        assert np.isfinite(np.asarray(y)).all()
        assert sum(b.cache.index.decisions.values()) == 2


def test_benchmark_rewind():
    from ssd_kv.long_context import trial
    m = small()
    with Session(m, page_tokens=32, ram_bytes=62000, disk_bytes=2**20,
                 fraction=None, context_limit=320) as s:
        s.prefill(list(range(32))*8 + [5])
        with pytest.raises(ValueError), trial(s, .5, 32):
            pass
        with trial(s, 1., 1):
            ref = np.asarray(s.step([3], decode=True))
        with trial(s, .5, 2):
            s.step([0], decode=True)
            s.step([2], decode=True)
        with trial(s, 1., 1):
            np.testing.assert_array_equal(np.asarray(s.step([3], decode=True)), ref)


def test_rewind_recurrent_state():
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    from ssd_kv.long_context import trial
    mx.random.seed(42)
    args = TextModelArgs(model_type="qwen3_5", hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, full_attention_interval=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=64,
                         linear_num_value_heads=2, linear_num_key_heads=1,
                         linear_key_head_dim=128, linear_value_head_dim=128,
                         vocab_size=256, max_position_embeddings=512)
    m = TextModel(args)
    m.set_dtype(mx.float16)
    m.eval()
    with Session(m, page_tokens=32, ram_bytes=52000, disk_bytes=2**20,
                 fraction=None, context_limit=320) as s:
        s.prefill(list(range(32))*8 + [5])
        with trial(s, 1., 1):
            ref = np.asarray(s.step([3], decode=True))
        with trial(s, None, 2):
            s.step([0], decode=True)
            s.step([2], decode=True)
        with trial(s, 1., 1):
            np.testing.assert_array_equal(np.asarray(s.step([3], decode=True)), ref)


def test_rotary_tables_usable_from_another_thread(tmp_path, monkeypatch):
    """Llama 3's rotary frequencies are not parameters: the server computes on its own thread."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    import ssd_kv.model as local
    m = Model(ModelArgs(model_type="llama", hidden_size=128, num_hidden_layers=1,
                         intermediate_size=256, num_attention_heads=4,
                         num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=128,
                         tie_word_embeddings=False, max_position_embeddings=512,
                         rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                       "high_freq_factor": 4.0, "original_max_position_embeddings": 256}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    monkeypatch.setattr(local, "load", lambda *a, **k: (m, None))
    model, _ = local.load_local(tmp_path)
    with ThreadPoolExecutor(1) as pool:
        def step():
            y = model(mx.array([[1, 2, 3]]))
            mx.eval(y)
            return y.shape
        assert pool.submit(step).result() == (1, 3, 128)

import json

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from ssd_kv.moe import StreamedSwitchGLU, stream_experts

CONFIG = dict(model_type="qwen3_moe", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
              num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
              vocab_size=97, num_experts=12, num_experts_per_tok=3, decoder_sparse_step=1,
              mlp_only_layers=[], moe_intermediate_size=64, rope_theta=10000.,
              max_position_embeddings=512, tie_word_embeddings=False, norm_topk_prob=True)


def saved(tmp_path, quantized):
    from mlx_lm.models.qwen3_moe import Model, ModelArgs
    mx.random.seed(7)
    model = Model(ModelArgs.from_dict(CONFIG))
    config = dict(CONFIG)
    if quantized:
        nn.quantize(model, group_size=32, bits=4)
        config["quantization"] = dict(group_size=32, bits=4)
    mx.eval(model.parameters())
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def run(model, ids, steps=4):
    cache = make_prompt_cache(model)
    out = [model(mx.array([ids]), cache=cache)[0, -1]]
    for _ in range(steps):
        out.append(model(mx.array([[int(mx.argmax(out[-1]).item())]]), cache=cache)[0, 0])
    return np.stack([np.asarray(y.astype(mx.float32)) for y in out])


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("budget", [0, 1 << 30])
def test_streamed_experts_are_bit_identical(tmp_path, quantized, budget):
    path = saved(tmp_path, quantized)
    reference, _ = load_model(path)
    streamed, _ = load_model(path, lazy=True)
    store = stream_experts(streamed, path, budget)
    mx.eval(streamed.parameters())
    assert all(isinstance(layer.mlp.switch_mlp, StreamedSwitchGLU) for layer in streamed.model.layers)
    ids = list(range(5, 70))
    assert np.array_equal(run(reference, ids), run(streamed, ids))
    stats = store.stats()
    assert stats["expert_read_bytes"] > 0
    assert (stats["expert_hits"] > 0) == (budget > 0)
    assert stats["expert_cache_bytes"] <= budget
    store.close()


def test_resident_memory_excludes_experts(tmp_path):
    path = saved(tmp_path, True)
    streamed, _ = load_model(path, lazy=True)
    store = stream_experts(streamed, path, 0)
    mx.eval(streamed.parameters())
    resident = sum(v.nbytes for _, v in tree_flatten(streamed.parameters()))
    experts = sum(np.prod(spec[4]) * np.dtype(spec[2]).itemsize
                  for name, spec in store.index.items() if ".switch_mlp." in name)
    full = sum(np.prod(spec[4]) * np.dtype(spec[2]).itemsize for spec in store.index.values())
    assert resident <= full - experts
    store.close()


@pytest.mark.parametrize("workspace", [0, "auto"])
def test_orion_session_on_streamed_qwen3_moe(tmp_path, workspace):
    from ssd_kv.adapter import Session
    path = saved(tmp_path, True)
    def model(stream):
        m, _ = load_model(path, lazy=True)
        store = stream_experts(m, path, 1 << 20, cast=mx.float16) if stream else None
        m.set_dtype(mx.float16)
        mx.eval(m.parameters())
        if store:
            m.expert_store = store
        return m
    opts = dict(page_tokens=16, ram_bytes="auto", disk_bytes="auto", directory=tmp_path,
                context_limit=128, workspace_bytes=workspace, fraction=None)
    ids = list(range(3, 60))
    outs = []
    for stream in (False, True):
        with Session(model(stream), **opts) as s:
            ys = [s.prefill(ids)]
            for _ in range(4):
                ys.append(s.step([int(mx.argmax(ys[-1]).item())], decode=True))
            outs.append(np.stack([np.asarray(y) for y in ys]))
            assert s.layer_first == (workspace == "auto")
    assert np.array_equal(*outs)


def test_kv_pages_come_before_expert_cache(tmp_path, monkeypatch):
    # With little RAM the expert cache gives way to the KV pages of the
    # context so far: they save a read at every step. Outputs never change.
    import types
    import psutil
    import ssd_kv.adapter as adapter
    from ssd_kv.adapter import Session
    path = saved(tmp_path, True)
    def model(stream):
        m, _ = load_model(path, lazy=True)
        store = stream_experts(m, path, 1 << 20, cast=mx.float16) if stream else None
        m.set_dtype(mx.float16)
        mx.eval(m.parameters())
        if store:
            m.expert_store = store
        return m
    opts = dict(page_tokens=16, ram_bytes="auto", disk_bytes="auto", directory=tmp_path,
                context_limit=256, workspace_bytes="auto", lookahead=True)
    ids = list(range(3, 90))
    outs, extra = [], [0]
    monkeypatch.setattr(adapter, "EXPERT_FLOOR", 0)
    monkeypatch.setattr(adapter, "pressure_level", lambda: 1)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    for stream in (False, True):
        with Session(model(stream), **opts, reuse_bytes="auto") as s:
            if stream:
                store = s.model.expert_store
                total = psutil.virtual_memory().total
                # Free memory: the margin, the workspace and `extra` bytes.
                monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(
                    available=s.margin + s.workspace + extra[0], total=total))
            s.pipeline.slack = 0
            ys = [s.prefill(ids)]
            for step in range(60):
                if stream:
                    # Room for the KV pages plus a little: the experts shrink.
                    want = s.cache.cold_count(s.cache.positions[0]) * s.pipeline.row
                    extra[0] = want + (64 << 10) - s.pipeline.held() - store.cached
                ys.append(s.step([int(mx.argmax(ys[-1]).item())], decode=True))
            outs.append(np.stack([np.asarray(y) for y in ys]))
            if stream:
                assert s.pipeline.held() > 0 and s.pipeline.stats()["hits"] > 0
                assert store.budget < 1 << 20 and store.resized
                assert store.cached <= store.budget
                monkeypatch.undo()
    assert np.array_equal(*outs)

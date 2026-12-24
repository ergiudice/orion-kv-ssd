import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.adapter import Session
from ssd_kv.gguf_weights import Weights
from ssd_kv.hidden import HiddenTiles
from ssd_kv.prefix import SharedPrefix
from test_adapter import small


OPTS = dict(context_limit=512, page_tokens=32, ram_bytes=66000, disk_bytes=1<<20)
PREFIX = list(range(32))*8 + [1]


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("workspace", [0, 1<<20])
def test_shared_prefix_restores_spilled_branches(bits, workspace):
    from mlx_lm.models.llama import Model, ModelArgs
    model = Model(ModelArgs(model_type="llama", hidden_size=128, num_hidden_layers=2,
                            intermediate_size=256, num_attention_heads=2,
                            num_key_value_heads=1, rms_norm_eps=1e-5, vocab_size=128,
                            max_position_embeddings=512))
    model.set_dtype(mx.float16)
    model.eval()
    opts = dict(OPTS, ram_bytes=100000, fraction=None, lookahead=True, ssd_bits=bits,
                workspace_bytes=workspace, reuse_bytes=workspace//4)
    with Session(model, **opts) as s:
        doc = SharedPrefix(s, PREFIX)
        with pytest.raises(ValueError):
            SharedPrefix(s, PREFIX)
        with pytest.raises(ValueError):
            doc.start([3]+PREFIX[1:])
        with pytest.raises(ValueError):
            doc.start(PREFIX*2)
        def branch(tokens):
            y = doc.start(PREFIX+tokens)
            return np.stack([np.asarray(y), np.asarray(s.step([12], decode=True))])
        a = branch([3, 5])
        b = branch([7]*122)
        assert s.cache.store.written > doc.end
        np.testing.assert_array_equal(a, branch([3, 5]))
        np.testing.assert_array_equal(doc.start(PREFIX), doc.logits)
        assert os.fstat(s.cache.store.file.fileno()).st_size == doc.end
        assert s.cache.index.count == [doc.cold]*2
        with Session(model, **opts) as other:
            other.prefill(PREFIX)
            np.testing.assert_array_equal(b[0], other.prefill([7]*122))
            np.testing.assert_array_equal(b[1], other.step([12], decode=True))
    with pytest.raises(RuntimeError):
        doc.start(PREFIX)


def test_hidden_spill_matches_in_memory_and_respects_disk(tmp_path):
    model = small()
    opts = dict(OPTS, directory=tmp_path)
    with Session(model, **opts, workspace_bytes=1<<20) as a, Session(
            model, **opts, spill_hidden=True, workspace_bytes=100000) as b:
        x, y = a.prefill(PREFIX), b.prefill(PREFIX)
        np.testing.assert_allclose(x, y, atol=.02, rtol=.01)
        assert b.hidden_writes == b.hidden_reads == len(PREFIX)*256
        assert b.layer_first_tokens == len(PREFIX) and not b.cache.store.read_bytes
        size = b.cache.store.written
    with Session(model, **dict(opts, disk_bytes=size), spill_hidden=True,
                 workspace_bytes=100000) as c:
        c.prefill(PREFIX)
        assert not c.hidden_writes and c.layer_first_tokens < len(PREFIX)
    assert not list(tmp_path.iterdir())


def test_hidden_corruption(tmp_path):
    scratch = HiddenTiles(tmp_path, 32, 128)
    with scratch.file:
        scratch.put(0, mx.ones((1, 32, 128), mx.float16))
        os.pwrite(scratch.file.fileno(), b'bad', 4)
        with pytest.raises(OSError):
            scratch.get(0)


def test_expert_read_order_and_truncation(tmp_path):
    w = Weights.__new__(Weights)
    w.bytes, w.calls = Counter(), Counter()
    path = tmp_path/"rows"
    path.write_bytes(bytes(range(128)))
    with path.open('rb') as w.file, ThreadPoolExecutor(max_workers=4) as w.readers:
        w.scatter = w.readers
        runs = [(i, 1) for i in range(0, 24, 3)]
        data = w._gather("key", runs, 4, 4, "experts")()
        assert data.tobytes() == b"".join(bytes(range(4+4*i, 8+4*i)) for i, _ in runs)
        assert w.bytes["experts"] == 32 and w.calls["experts"] == 8
        # More rows than one job takes, still in order.
        rows = [(i, 1) for i in range(30, -1, -1)]
        assert w._gather("key", rows, 0, 4, "table")().tobytes() == b"".join(
            bytes(range(4*i, 4*i+4)) for i, _ in rows)
        with pytest.raises(OSError):
            w._gather("key", [(31, 1)], 4, 4, "experts")()


def test_hybrid_rewind_restores_recurrent_state():
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    model = TextModel(TextModelArgs(
        model_type="qwen3_5", hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, full_attention_interval=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=64, linear_num_value_heads=2,
        linear_num_key_heads=1, linear_key_head_dim=128, linear_value_head_dim=128,
        vocab_size=256, max_position_embeddings=512))
    model.set_dtype(mx.float16)
    model.eval()
    with Session(model, **OPTS, workspace_bytes=100000, spill_hidden=True) as s:
        doc = SharedPrefix(s, PREFIX)
        expected = np.array(doc.start(PREFIX+[3, 5]))
        doc.start(PREFIX+[7]*101)
        np.testing.assert_array_equal(expected, doc.start(PREFIX+[3, 5]))

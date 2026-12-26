"""DFlash reads all output rows together, including after a cold restore."""
from types import SimpleNamespace

import mlx.core as mx
import pytest

from ssd_kv.gguf_weights import Weights
from ssd_kv.qwen4_dflash import Draft


@pytest.mark.parametrize("count", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("cold", [False, True])
def test_output_rows_match_separate_vectors(count, cold):
    draft = Draft.__new__(Draft)
    w = draft.weights = Weights.__new__(Weights)
    # Finite Q6_K scales, nonzero packed bytes.
    packed = mx.full((32 * 210,), 17, dtype=mx.uint8)
    w.tensors = {"output": ((32, 256), SimpleNamespace(name="Q6_K"), 0, packed.size)}
    w.compressed, w.resident, w.pack_dense = {}, {}, True

    def load(key, decode_only):
        assert decode_only
        w.compressed[key] = packed

    w._matrix = load
    if not cold:
        load("output", True)
    h = mx.arange(count * 256).reshape(count, 256).astype(mx.float32) / 256
    result = draft._logits(h)
    expected = mx.concatenate([w.matvec("output", row[None].astype(mx.float16)) for row in h])
    assert result.dtype == mx.float32
    assert mx.array_equal(result, expected.astype(mx.float32)).item()


@pytest.mark.parametrize("vocab", [248320, 2048, 2051])
def test_candidate_scores_include_ties_and_clustered_maxima(vocab):
    draft = Draft.__new__(Draft)
    draft.top_k = 16
    i = mx.arange(vocab)
    z = mx.stack([i % 31, -i, i, i * 0, (i * 13) % 577]).astype(mx.float32)
    ids = draft._candidates(z)
    assert ids.shape == (5, 16)
    assert all(len(set(row)) == 16 for row in ids.tolist())
    selected = mx.take_along_axis(z, ids, axis=1)
    assert mx.array_equal(mx.sort(selected, axis=1), mx.sort(z, axis=1)[:, -16:]).item()

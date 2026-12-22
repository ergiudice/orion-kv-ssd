import gguf
import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.dflash import q4_0_to_mlx
from ssd_kv.qmv import qmm, qmv

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")


def _blocks(kind, rows, cols, rng):
    """Random GGUF superblocks with finite, small fp16 scales."""
    size = {"Q4_K": 144, "Q6_K": 210}[kind]
    raw = rng.integers(0, 256, (rows, cols // 256, size), dtype=np.uint8)
    scale = rng.uniform(1e-3, 2e-2, (rows, cols // 256, 2)).astype(np.float16).view(np.uint8)
    if kind == "Q4_K":
        raw[:, :, 0:4] = scale.reshape(rows, cols // 256, 4)
    else:
        raw[:, :, 208:210] = scale[:, :, 0:2]
    return raw.reshape(-1)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
@pytest.mark.parametrize("count", [1, 3, 16, 32])
def test_many_vectors_match_one_vector_kernel_bit_for_bit(kind, count):
    rng = np.random.default_rng(count)
    rows, cols = 64, 512
    packed = mx.array(_blocks(kind, rows, cols, rng))
    x = mx.array(rng.normal(0, 1, (count, cols)).astype(np.float16))
    one = mx.stack([qmv(x[r], (packed,), kind, rows, cols)[0] for r in range(count)])
    many = qmm(x, packed, kind, rows, cols)
    assert bool(mx.array_equal(one, many))
    reference = gguf.dequantize(np.array(packed).reshape(rows, -1), getattr(gguf.GGMLQuantizationType, kind))
    expect = np.array(x, np.float32) @ reference.T.astype(np.float16).astype(np.float32)
    assert np.allclose(np.array(many, np.float32), expect, rtol=2e-2, atol=2e-2)


def test_q4_0_conversion_matches_gguf_dequantization():
    rng = np.random.default_rng(0)
    rows, cols = 8, 128
    raw = rng.integers(0, 256, (rows, cols // 32, 18), dtype=np.uint8)
    raw[:, :, :2] = rng.uniform(-0.05, 0.05, (rows, cols // 32, 1)).astype(np.float16).view(np.uint8)
    w, s, b = q4_0_to_mlx(raw.tobytes(), rows, cols)
    mine = mx.dequantize(w, s, b, group_size=32, bits=4)
    ref = gguf.dequantize(raw.reshape(rows, -1), gguf.GGMLQuantizationType.Q4_0)
    assert np.array_equal(np.array(mine, np.float32), ref.astype(np.float16).astype(np.float32))


def test_copied_text_and_draft_share_one_tree():
    from ssd_kv.dflash import merge
    # draft: 7 -> 1 -> 2 -> 3, and 7 -> 5 ; copied: 1 2 9
    tokens, parents = merge(7, [1, 2, 9], [7, 1, 2, 3, 5], [-1, 0, 1, 2, 0])
    assert tokens == [7, 1, 2, 9, 3, 5] and parents == [-1, 0, 1, 2, 2, 0]
    full, ups = merge(7, list(range(100, 131)), [7, 1, 2], [-1, 0, 1])
    assert len(full) == 32 and full[1:] == list(range(100, 131)) and ups == list(range(-1, 31))
    assert merge(7, [], [7], [-1]) == ([7], [-1])

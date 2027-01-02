"""The fused kernels of fuse.py against the same steps written with MLX."""
import mlx.core as mx
import numpy as np
import pytest

from ssd_kv import fuse
from ssd_kv.qwen4 import mix_rows

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")


def near(a, b):
    a, b = (x.astype(mx.float32).reshape(-1) for x in (a, b))
    return float(mx.linalg.norm(a-b)/mx.linalg.norm(b))


@pytest.fixture(scope="module")
def parts():
    mx.random.seed(3)
    w = {"hc_ffn_norm": mx.random.uniform(.5, 1.5, (8192,)),
         "hc_ffn_down_inject": (mx.random.normal((260, 8192))*.02).astype(mx.float16),
         "hc_ffn_up": (mx.random.normal((8192, 256))*.1).astype(mx.float16)}
    x = (mx.random.normal((19, 4, 2048))*mx.array([1, 2, .5, 3.])[None, :, None]).astype(mx.float16)
    return x, w, [fuse.pack8(w["hc_ffn_"+k]) for k in ("down_inject", "up")]


def test_eight_bits_stay_close_and_take_the_bytes_declared(parts):
    _, w, packed = parts
    for name, p in zip(("down_inject", "up"), packed):
        m = w["hc_ffn_"+name]
        assert p.size == fuse.bytes8(m.shape)
        assert near(fuse.expand8(p, m.shape), m) < .01
    nothing = mx.zeros((2, 64), mx.float16)
    assert not fuse.expand8(fuse.pack8(nothing), nothing.shape).any().item()


def test_the_streams_are_mixed_as_before(parts):
    x, w, (down, up) = parts
    wide = {"hc_ffn_norm": w["hc_ffn_norm"], "hc_ffn_down_inject": fuse.expand8(down, (260, 8192)),
            "hc_ffn_up": fuse.expand8(up, (8192, 256))}
    for got, want in zip(fuse.mix(x[:3], w["hc_ffn_norm"], down, up), mix_rows(x[:3], wide.__getitem__, "hc_ffn")):
        assert got.shape == want.shape and got.dtype == want.dtype and near(got, want) < 2e-3


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 7, 8])
def test_a_token_gets_the_same_bits_alone_or_with_others(parts, rows):
    x, w, (down, up) = parts
    h, scale = fuse.mix(x, w["hc_ffn_norm"], down, up)
    router = mx.random.normal((256, 2048))
    scores = fuse.router(h, router)
    some, inject = fuse.mix(x[:rows], w["hc_ffn_norm"], down, up)
    assert mx.array_equal(some, h[:rows]) and mx.array_equal(inject, scale[:rows])
    assert mx.array_equal(fuse.router(h[:rows], router), scores[:rows])


@pytest.mark.parametrize("flat", [False, True])
def test_the_best_eight_and_their_weights(flat):
    scores = mx.random.normal((5, 256))
    if flat:        # equal scores still give eight different experts
        scores = mx.round(scores)
    ids, prob = (np.asarray(y) for y in fuse.best(scores))
    s = np.asarray(scores)
    for r in range(5):
        assert len(set(ids[r].tolist())) == 8
        assert np.array_equal(s[r][ids[r]], np.sort(s[r])[::-1][:8])
        want = np.exp(s[r][ids[r]]-s[r].max())
        assert np.allclose(prob[r], want/want.sum(), atol=1e-6)


@pytest.mark.parametrize("kinds", [("Q4_K", "Q4_K", "Q4_K"), ("Q4_K", "Q4_K", "Q6_K")])
def test_the_common_expert_from_the_bytes_of_the_file(kinds):
    from ssd_kv.gguf_metal import expand
    rng, shapes = np.random.default_rng(5), [(512, 2048), (512, 2048), (2048, 512)]
    parts = []
    for kind, shape in zip(kinds, shapes):
        size = fuse.SIZES[kind]
        raw = rng.integers(0, 256, (shape[0]*shape[1]//256, size), np.uint8)
        # Scales that FP16 can hold: 2 numbers at the head of Q4_K, 1 at the tail of Q6_K.
        if kind == "Q4_K":
            raw[:, :4] = np.frombuffer(np.array([2e-4, 2e-4], np.float16).tobytes(), np.uint8)
        else:
            raw[:, 208:] = np.frombuffer(np.array([2e-5], np.float16).tobytes(), np.uint8)
        parts.append(mx.array(raw.reshape(-1)))
    x, one = mx.random.normal((4, 2048)).astype(mx.float16), mx.random.normal((2048,))*.01
    gate, up, down = (expand(p, k, s) for p, k, s in zip(parts, kinds, shapes))
    a = x @ gate.T
    want = (a*mx.sigmoid(a)*(x @ up.T)) @ down.T
    y, weight = fuse.shared(x, parts, kinds, one)
    assert near(y, want) < 5e-3 and weight.shape == (4,)
    for n in (1, 2, 3):
        assert mx.array_equal(fuse.shared(x[:n], parts, kinds, one)[0], y[:n])

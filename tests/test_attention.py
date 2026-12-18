import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.attention import exact


@pytest.mark.parametrize("hq,hk,prefix,length,magnitude", [
    (4, 4, 0, 17, 1), (8, 2, 127, 1, 1), (9, 3, 128, 9, 1),
    (4, 1, 129, 25, 1), (6, 2, 257, 5, 50), (4, 2, 511, 1, 1),
    (6, 2, 300, 1, 50), (4, 2, 0, 1, 1),
])
def test_dense_oracle(hq, hk, prefix, length, magnitude):
    rng = np.random.default_rng(42)
    dim = 64
    q = (magnitude*rng.normal(size=(hq, length, dim))).astype("f2")
    kv = rng.normal(size=(2, hk, prefix+length, dim)).astype("f2")
    kv[0] *= magnitude
    old = kv[:, :, :prefix]
    history = (old[:, :, i:i+128] for i in range(0, prefix, 128))
    k, v = kv[:, :, prefix:]
    result = exact(mx.array(q), mx.array(k), mx.array(v), history, dim**-0.5)
    keys, values = np.repeat(kv.astype("f8"), hq//hk, axis=1)
    scores = (q.astype("f8") @ keys.swapaxes(-1, -2)) / np.sqrt(dim)
    scores = np.where(np.arange(prefix+length) <= prefix+np.arange(length)[:, None],
                      scores, -np.inf)
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    reference = (prob / prob.sum(axis=-1, keepdims=True)) @ values
    np.testing.assert_allclose(np.asarray(result), reference, atol=.002, rtol=.002)

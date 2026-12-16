import numpy as np
from ssd_kv.qwen import restore


def test_reorder_channels_and_decay():
    # Build unique per-head labels in the original MLX order, tile as in GGML.
    grouped = np.arange(32)
    tiled = grouped.reshape(16, 2).T.reshape(-1)
    np.testing.assert_array_equal(restore("ssm_dt", tiled), grouped)
    np.testing.assert_allclose(restore("ssm_a", -np.exp(tiled)), grouped)
    rows = np.repeat(tiled, 128)[:, None]
    expected = np.repeat(grouped, 128)[:, None]
    np.testing.assert_array_equal(restore("attn_gate", rows), expected)
    np.testing.assert_array_equal(restore("ssm_out", rows.T), expected.T)
    qk = np.arange(4096)[:, None]
    np.testing.assert_array_equal(restore("attn_qkv", np.vstack([qk, rows])),
                                  np.vstack([qk, expected]))

from contextlib import closing
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv import head_index as hi


def source():
    return SimpleNamespace(sparse={i: SimpleNamespace(key_observer=None) for i in hi.GROUPS})


def test_streamed_matches_dense_with_split_turns(monkeypatch):
    monkeypatch.setattr(hi, "BLOCK", 7)
    rng = np.random.default_rng(42)
    q = mx.array(rng.standard_normal((16, 3, 256)).astype('f4'))
    with closing(hi.HeadIndex()) as idx:
        model = source()
        keys = {}
        with idx.capture(model, 5, 15):
            for i, layer in model.sparse.items():
                k = mx.array(rng.standard_normal((20, 2, 256)).astype('f2'))
                layer.key_observer(k[:8], 0)
                layer.key_observer(k[8:], 8)
                keys[i] = [k[5:15]]
        assert idx.error is None and idx.tokens == 10
        assert all(layer.key_observer is None for layer in model.sparse.values())
        with idx.append([4, 2, 1]) as write:
            for i in hi.GROUPS:
                k = mx.array(rng.standard_normal((7, 2, 256)).astype('f2'))
                write(i, k)
                keys[i].append(k)
        assert idx.nbytes == 17*864
        assert sum(f.tell() for f in idx.files.values()) == idx.nbytes
        full = {i: hi.unpack(hi.pack(mx.concatenate(parts))) for i, parts in keys.items()}
        selected = mx.stack([full[i][:, h//8] for i, h in hi.HEADS])
        attn = mx.softmax((q @ selected.transpose(0, 2, 1))/16, axis=-1).mean(axis=(0, 1))
        expected = np.add.reduceat(np.asarray(attn), [0, 10, 14, 16])
        got = dict(idx.rank(q))
        np.testing.assert_allclose([got[i] for i in range(1, 5)], expected, atol=1e-5)
        assert list(got) == list(np.argsort(-expected)+1)
        assert idx.rank(q) == list(got.items())


def test_rollback_limit_and_checksum():
    with closing(hi.HeadIndex(max_tokens=2)) as idx:
        q = mx.ones((16, 1, 256))
        assert not idx.rank(q)
        with idx.append([1]) as write:
            for i in hi.GROUPS:
                write(i, mx.ones((1, 2, 256)))
        with pytest.raises(ValueError, match="incompleto"):
            with idx.append([1]) as write:
                write(3, mx.ones((1, 2, 256)))
        assert idx.rank(q) == [(1, 1.)]
        with idx.capture(source(), 0, 2):
            pass
        assert idx.error == "Indice pieno" and idx.rank(q) == [(1, 1.)]
        f = idx.files[3]
        f.seek(0)
        f.write(b'abc')
        with pytest.raises(OSError, match="Checksum"):
            idx.rank(q)
        f.truncate(0)
        with pytest.raises(OSError, match="troncato"):
            idx.rank(q)


def test_capture_failure_never_replays_or_swallows_model_error():
    with closing(hi.HeadIndex()) as idx:
        model = source()
        with pytest.raises(ValueError, match="model error"):
            with idx.capture(model, 0, 3):
                raise ValueError("model error")
        assert not idx.tokens and idx.error is None
        with idx.capture(model, 0, 3):
            model.sparse[7].key_observer(mx.ones((3, 1, 256)), 0)
        assert idx.error and not idx.tokens
        assert all(layer.key_observer is None for layer in model.sparse.values())
        with pytest.raises(ValueError):
            hi.queries(model, [1]*(hi.MAX_QUERY+2))
        with pytest.raises(ValueError):
            idx.rank(mx.ones((1, 1, 256)))


def test_restore_spans_across_cold_and_hot(monkeypatch):
    from ssd_kv.cache import PagedKV
    from ssd_kv.qsa import rope

    rng = np.random.default_rng(7)
    with (closing(hi.HeadIndex()) as idx,
          PagedKV(10, 2, 256, 32, 4400000, 8<<20, 2048, ssd_bits="mixed") as cache):
        cache.store.prefix_pages = cache.cold_count(256)
        for layer in range(10):
            x = mx.array(rng.standard_normal((256, 2, 256)).astype('f2'))
            rotated = np.asarray(rope(x, 0)).swapaxes(0, 1)
            for k in np.split(rotated, 8, axis=1):
                cache.append(layer, k, k)
        assert cache.cold_count(256) > 0
        with pytest.raises(ValueError):
            idx.restore(cache, [(2, 45), (34, 50)])
        monkeypatch.setattr(hi, "BLOCK", 64)
        idx.restore(cache, [(0, 40), (45, 256)])
        assert idx.ends == [40, 251]
        scores = idx.rank(mx.ones((16, 1, 256)))
        assert sum(p for _, p in scores) == pytest.approx(1.)

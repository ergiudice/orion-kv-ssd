import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv import accelerated
from ssd_kv.adapter import Session
from ssd_kv.persistence import (cache_key, model_revision, persistent_prefix,
                                snapshot_path, write_snapshot)
from test_adapter import small
from test_prefix import OPTS, PREFIX


def _open(tmp_path, model, ids=PREFIX, **kw):
    return persistent_prefix(model, ids, tmp_path/"snapshots", Path(__file__), **kw)


@pytest.mark.parametrize("workspace", [0, 100000, 1 << 20])
@pytest.mark.parametrize("ids", [PREFIX, [7]*13, [1]*256])
def test_restore_no_prefill_across_layouts(tmp_path, workspace, ids, monkeypatch):
    m = small()
    opts = dict(OPTS, workspace_bytes=workspace, lookahead=True, fraction=None)
    def answer(doc, s):
        out = [np.asarray(doc.start(ids + [1]*76))]
        out.append(np.asarray(s.step([17], decode=True)))
        out.append(np.asarray(doc.start(ids+[9])))
        return np.stack(out)
    with Session(m, **opts) as a:
        doc, status = _open(tmp_path, a, ids)
        assert status == "created"
        ref = answer(doc, a)
        with pytest.raises(ValueError):
            write_snapshot(tmp_path/"bad", b"x"*32, doc)
    with Session(m, **opts) as b:
        with monkeypatch.context() as mp:
            mp.setattr(b, "prefill", lambda _: pytest.fail("unexpected prefill"))
            doc, status = _open(tmp_path, b, ids)
        assert status == "hit"
        np.testing.assert_array_equal(ref, answer(doc, b))
    path, = (tmp_path/"snapshots").glob("*.kv")
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("damage", ["tail", "header", "kv", "state"])
def test_damage_rebuilds(tmp_path, damage):
    model = small()
    with Session(model, **OPTS) as s:
        doc, _ = _open(tmp_path, s)
        expected = np.asarray(doc.logits)
    path, = (tmp_path/"snapshots").glob("*.kv")
    raw = bytearray(path.read_bytes())
    raw[{"tail": -1, "header": 0, "kv": -100, "state": 130}[damage]] ^= 1
    path.write_bytes(raw)
    with Session(model, **OPTS) as s:
        doc, status = _open(tmp_path, s)
        assert status == "rebuilt"
        np.testing.assert_array_equal(expected, doc.logits)
    with Session(model, **OPTS) as s:
        _, status = _open(tmp_path, s, refresh=True)
        assert status == "refresh"


def test_invalidates_changes_and_private_paths(tmp_path):
    weights = tmp_path/"weights.safetensors"
    weights.write_bytes(b"one")
    rev = model_revision(weights)
    weights.write_bytes(b"two")
    with Session(small(), **OPTS) as s:
        key = cache_key(s, PREFIX, rev)
        assert key != cache_key(s, PREFIX, model_revision(weights))
        assert key != cache_key(s, PREFIX[:-1]+[9], rev)
    d = tmp_path/"public"
    d.mkdir()
    d.chmod(0o755)
    with pytest.raises(PermissionError):
        snapshot_path(d, key)
    with Session(small(), **OPTS) as s:
        target = snapshot_path(tmp_path/"snapshots", cache_key(s, PREFIX, model_revision(__file__)))
        target.symlink_to(weights)
        with pytest.raises(OSError):
            _open(tmp_path, s)
    assert weights.read_bytes() == b"two"


def test_hybrid_state_across_sessions(tmp_path):
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    model = TextModel(TextModelArgs(
        model_type="qwen3_5", hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, full_attention_interval=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=64, linear_num_value_heads=2,
        linear_num_key_heads=1, linear_key_head_dim=128, linear_value_head_dim=128,
        vocab_size=256, max_position_embeddings=512))
    model.set_dtype(mx.float16)
    model.eval()
    for expected in ["created", "hit"]:
        with Session(model, **OPTS, workspace_bytes=100000, spill_hidden=True) as s:
            doc, status = _open(tmp_path, s)
            assert status == expected
            y = np.array(doc.start(PREFIX+[3, 5]))
            if status == "created":
                ref = y
            else:
                np.testing.assert_array_equal(ref, y)


def test_failed_replace_preserves_previous(tmp_path, monkeypatch):
    m = small()
    with Session(m, **OPTS) as s:
        _open(tmp_path, s)
    path, = (tmp_path/"snapshots").iterdir()
    previous = path.read_bytes()
    def fail(*args):
        raise OSError("no space")
    monkeypatch.setattr(os, "replace", fail)
    with Session(m, **OPTS) as s, pytest.raises(OSError):
        _open(tmp_path, s, refresh=True)
    assert list(path.parent.iterdir()) == [path]
    assert path.read_bytes() == previous


def test_snapshot_is_read_only_across_branches_and_refresh(tmp_path):
    m = small()
    with Session(m, **OPTS) as s:
        doc, _ = _open(tmp_path, s)
        reference = np.array(doc.start(PREFIX+[23]*107))
    with Session(m, **OPTS) as s:
        doc, status = _open(tmp_path, s)
        assert status == "hit"
        store = s.cache.store
        old = store.snapshot
        assert store.base_bytes == doc.end > 0
        assert os.fstat(store.file.fileno()).st_size == 0
        with Session(m, **OPTS) as other:
            _open(tmp_path, other, refresh=True)
        np.testing.assert_array_equal(reference, doc.start(PREFIX+[23]*107))
        assert os.fstat(store.file.fileno()).st_size == store.written-doc.end > 0
        doc.start(PREFIX)
        assert os.fstat(store.file.fileno()).st_size == 0
        with pytest.raises(ValueError):
            store.rewind(0)
    assert old.closed


def test_prune_removes_least_recently_used_snapshots(tmp_path):
    import os
    from ssd_kv.persistence import prune
    for i, name in enumerate("abc"):
        p = tmp_path / f"{name}.kv"
        p.write_bytes(b"x" * 100)
        os.utime(p, (i, i))
    (tmp_path / "other.txt").write_bytes(b"y" * 1000)
    removed = prune(tmp_path, keep=tmp_path / "a.kv", limit=250)
    assert sorted(p.name for p in removed) == ["b.kv"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.kv", "c.kv", "other.txt"]


def test_openings_shared_by_other_prefixes(tmp_path, monkeypatch):
    """Two folders of one agent: the second reads only what differs, with the
    bits of a prefix read at once, without openings."""
    monkeypatch.setattr(Session, "grid", 32)
    model = small()
    common = [(7*i) % 90 + 1 for i in range(96)]
    one, two = common + [3]*41, common + [4]*41
    opts = dict(OPTS, workspace_bytes=1 << 22)
    def read(directory, ids, openings=(32, 96)):
        with Session(model, **opts) as s:
            s.tile = 32
            seen, real = [], accelerated._sweep
            monkeypatch.setattr(accelerated, "_sweep",
                                lambda s, x, *a: (seen.append(len(x)), real(s, x, *a))[1])
            doc, status = persistent_prefix(s, ids, tmp_path/directory, Path(__file__), openings=openings)
            read = sum(seen)
            monkeypatch.setattr(accelerated, "_sweep", real)
            out = [np.asarray(doc.logits), np.asarray(doc.start(ids + [1]*30)),
                   np.asarray(s.step([17], decode=True))]
            return np.stack(out), status, doc.restored, read
    whole, status, restored, _ = read("a", two, ())
    assert (status, restored) == ("created", 0)
    first, status, _, _ = read("b", one)
    assert status == "created"
    np.testing.assert_array_equal(read("a", one, ())[0], first)
    warm, status, restored, count = read("b", two)
    assert (status, restored, count) == ("shared", 96, 41)
    np.testing.assert_array_equal(whole, warm)
    again, status, restored, count = read("b", two)
    assert (status, restored, count) == ("hit", len(two), 0)
    np.testing.assert_array_equal(whole, again)
    # A project with other instructions shares only the first opening.
    other = common[:32] + [5]*80
    cut, status, restored, count = read("b", other, (32, 64))
    assert (status, restored, count) == ("shared", 32, 80)
    np.testing.assert_array_equal(read("a", other, ())[0], cut)
    # A damaged opening is read again.
    for path in (tmp_path/"b").glob("*.kv"):
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
    rebuilt, status, restored, _ = read("b", two)
    assert restored == 0
    np.testing.assert_array_equal(whole, rebuilt)


def test_centered_pages_get_their_own_prefixes():
    """A system prompt saved before the means is read again, once."""
    from types import SimpleNamespace as NS
    from ssd_kv.codec import MixedCodec
    shape = (2, 2, 32, 256)

    def key(centered):
        store = NS(layers=10, shape=shape, bits="mixed", codec=MixedCodec(shape, centered=centered), mirror=None)
        cache = NS(store=store, slots=2, index=None)
        return cache_key(NS(cache=cache, scratch=0, sparse={}, bank=None), [1, 2, 3], "model")
    assert key(True) != key(False)

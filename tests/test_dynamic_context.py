import os
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import psutil
import pytest

from ssd_kv.adapter import Session
from ssd_kv.budget import GIB, auto_disk
from ssd_kv.cache import PagedKV
from ssd_kv.conversation import Conversation
from ssd_kv.qsa_mirror import MixedMirror
from test_adapter import small
from test_persistence import _open


def test_charge_follows_live_context_and_rewind(tmp_path, monkeypatch):
    m = small()
    opts = dict(page_tokens=16, ram_bytes="auto", directory=tmp_path, disk_bytes="auto",
                workspace_bytes="auto", reuse_bytes="auto", lookahead=True)
    monkeypatch.setattr("ssd_kv.adapter.pressure_level", lambda: 1)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(
        available=8*GIB, total=24*GIB))
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    with Session(m, context_limit=256, **opts) as a, Session(m, **opts) as b:
        assert a.workspace < b.workspace
        assert a.workspace_reserved(0) == b.workspace_reserved(0) == 0
        assert a.headroom() == b.headroom()
        one, two = Conversation(a), Conversation(b)
        for ids in ([4]*32, [4]*32 + [5]*150, [4]*32):
            assert np.array_equal(np.asarray(one.prompt(ids)), np.asarray(two.prompt(ids)))
            assert a.workspace_reserved() == b.workspace_reserved()
            assert a.headroom() == b.headroom()
            if len(ids) == 182:
                high = b.workspace_reserved()
        assert b.workspace_reserved() < high < b.workspace
        assert b.headroom() == 8*GIB - b.margin - b.workspace_reserved()
        assert np.array_equal(np.asarray(one.step(7)), np.asarray(two.step(7)))


def test_fixed_workspace_stays_fixed(tmp_path):
    with Session(small(), workspace_bytes=1 << 20, page_tokens=16, ram_bytes="auto",
                 directory=tmp_path, disk_bytes="auto") as s:
        assert s.workspace_reserved() == s.workspace


def test_short_resume_points_copy_only_live_tokens(tmp_path):
    with Session(small(), page_tokens=32, ram_bytes="auto", directory=tmp_path,
                 disk_bytes="auto", workspace_bytes="auto") as s:
        chat = Conversation(s)
        chat.prompt([2, 3])
        assert chat.points[-1].hot.nbytes == 2 * s.cache.hot.nbytes // (32 * s.cache.slots)
        expected = np.asarray(chat.prompt([2, 3, 5]))
        chat.prompt([2, 3, 5] + [4]*79)
        chat.prompt([2, 3])
        assert np.array_equal(expected, np.asarray(chat.prompt([2, 3, 5])))


def test_native_window_does_not_require_full_disk():
    args = (131072, 32, 32, 65536, 8192)
    assert auto_disk(*args, free=3*GIB, elastic=True) == GIB
    with pytest.raises(ValueError):
        auto_disk(*args, free=3*GIB)


def test_index_growth_restore_and_continuation(tmp_path):
    opts = dict(page_tokens=16, ram_bytes="auto", directory=tmp_path, disk_bytes="auto",
                workspace_bytes="auto", fraction=.5)
    m = small()
    ids = [5]*385
    with Session(m, **opts) as s:
        c = s.cache
        initial = c.index_bytes
        _, status = _open(tmp_path, s, ids)
        assert status == "created" and c.index_bytes > initial
        cold = c.cold_count(len(ids))
        bounds = c.index.bounds[:, :cold].copy()
        y = np.asarray(s.step([3], decode=True))
    with Session(m, **opts) as s:
        _, status = _open(tmp_path, s, ids)
        assert status == "hit"
        assert np.array_equal(bounds, s.cache.index.bounds[:, :cold])
        assert np.array_equal(y, np.asarray(s.step([3], decode=True)))


def test_mixed_mirror_grows_and_preserves_rows(tmp_path):
    with PagedKV(1, 2, 256, 32, "auto", 1 << 30, 131072, directory=tmp_path,
                 ssd_bits="mixed") as cache:
        mirror = MixedMirror(cache)
        mirror.n = 20
        for i in range(22):
            mirror.append(0, i, bytes([i])*15488)
            if i == 15:
                assert len(mirror.packed[0]) == 16
                mirror.packed[0] = mx.array(mirror.packed[0])
        assert len(mirror.packed[0]) == mirror.used[0] == 20
        assert list(mirror.packed[0][:, 0]) == list(range(20))
        assert os.fstat(cache.store.file.fileno()).st_size == 0

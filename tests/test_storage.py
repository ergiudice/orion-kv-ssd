import errno
import os
import stat

import numpy as np
import pytest

from ssd_kv.cache import PagedKV
from ssd_kv.store import PageStore


def test_private_roundtrip_and_bounds(tmp_path):
    with PageStore(2, 2, 128, 8, 16384, tmp_path) as s:
        assert stat.S_IMODE(os.fstat(s.file.fileno()).st_mode) & 0o077 == 0
        a = np.arange(np.prod(s.shape), dtype=np.float16).reshape(s.shape)
        with pytest.raises(IndexError):
            s.read(0, 0)
        with pytest.raises(ValueError):
            s.append(1, 0, a)
        with pytest.raises(ValueError):
            s.append(0, 0, a[:, :, :0])
        s.append(0, 0, a)
        np.testing.assert_array_equal(a, s.read(0, 0))
        with pytest.raises(ValueError):
            s.append(0, 0, a)
        with pytest.raises(BufferError):
            s.append(1, 0, a)
        assert s.offset(1, 2**32) > 2**32
    assert s.file.closed and not list(tmp_path.iterdir())


@pytest.mark.parametrize("damage", ["short", "crc", "header"])
def test_damage(damage):
    with PageStore(1, 1, 16, 8, 4096) as s:
        s.append(0, 0, np.zeros(s.shape, np.float16))
        if damage == "short":
            s.file.truncate(20)
        else:
            os.pwrite(s.file.fileno(), b"X", 0 if damage == "header" else 32)
        with pytest.raises(OSError):
            s.read(0, 0)


def test_full_disk(monkeypatch):
    def fail(*args):
        raise OSError(errno.ENOSPC, "full")
    monkeypatch.setattr(os, "pwrite", fail)
    with pytest.raises(OSError), PageStore(1, 1, 16, 8, 4096) as s:
        s.append(0, 0, np.zeros(s.shape, np.float16))
    assert s.file.closed and s.written == 0


@pytest.mark.parametrize("prefetch", [False, True])
def test_ring(prefetch):
    p = 128
    data = np.random.default_rng(42).normal(size=(2, 2, 1, 1024, 8)).astype("f2")
    with PagedKV(2, 1, 8, p, 32768, 2**20, 1024, prefetch=prefetch) as c:
        assert c.slots == 1
        start = 0
        for n in [127, 1, 1, 128, 80, 128, 128, 128, 128, 128]:
            c.check_step(n)
            for layer in range(2):
                c.append(layer, *data[layer, :, :, start:start+n])
                actual = np.concatenate(list(c.blocks(layer)), axis=2)
                np.testing.assert_array_equal(actual, data[layer, :, :, :start+n])
            start += n
            assert c.hot.nbytes+c.reserve <= 32768
            assert c.store.written == 2 * c.cold_count(start) * c.store.record_bytes
        with pytest.raises(ValueError):
            c.check_step(128)


def test_no_overcommit():
    with pytest.raises(BufferError):
        PagedKV(2, 1, 8, 128, 1, 0, 1024)
    with PagedKV(2, 1, 8, 128, 32768, 0, 1024) as c:
        for i in range(2):
            c.append(i, *np.zeros(c.store.shape, np.float16))
        with pytest.raises(BufferError):
            c.check_step(1)
        assert c.positions == [128, 128]


def test_multiple_hot_pages_and_isolated_files():
    rng = np.random.default_rng(16)
    data = rng.standard_normal((2, 1, 1000, 8)).astype("f2")
    with PagedKV(1, 1, 8, 128, 36864, 2**20, 1024) as a, \
         PagedKV(1, 1, 8, 128, 36864, 2**20, 1024) as b:
        assert a.slots == b.slots == 3
        for start in range(0, 1000, 83):
            for cache, sign in [(a, 1), (b, -1)]:
                chunk = sign * data[:, :, start:start+83]
                cache.check_step(chunk.shape[2])
                cache.append(0, *chunk)
                saved = np.concatenate(list(cache.blocks(0)), axis=2)
                np.testing.assert_array_equal(saved, sign*data[:, :, :start+83])
        assert a.store.file.fileno() != b.store.file.fileno()


def test_read_window_never_costs_a_hot_slot():
    import numpy as np
    from ssd_kv.cache import PagedKV
    record = None
    with PagedKV(2, 1, 8, 128, 1 << 20, 2**20, 4096, prefetch=False) as base:
        record, slots = base.store.record_bytes, base.slots
        assert base.depth == 1
    # Room for exactly one hot row and the minimum reserve: window and queue shrink.
    page = base.store.page_bytes
    with PagedKV(2, 1, 8, 128, 2*record + 2*page + 2*page, 2**20, 4096,
                 prefetch=True) as tight:
        assert tight.slots == 1 and tight.depth == 1 and tight.queued == 0
    with PagedKV(2, 1, 8, 128, 1 << 20, 2**20, 4096, prefetch=True) as wide:
        assert wide.depth == 4 and wide.queued == 2 and wide.slots == slots
        for i in range(30):
            wide.append(0, *np.full((2, 1, 128, 8), i, np.float16))
            wide.append(1, *np.full((2, 1, 128, 8), i, np.float16))
        got = [int(np.asarray(x)[0, 0, 0, 0]) for x in wide.blocks(0)]
        assert got == list(range(30))


def test_pages_written_layer_by_layer_make_the_same_file():
    rng = np.random.default_rng(7)
    first, more = rng.normal(size=(2, 3, 2, 2, 40, 32)).astype("f2")
    files = []
    for together in (False, True):
        with PagedKV(3, 2, 32, 8, "auto", 8 << 20, 256, ssd_bits=16) as c:
            for start in range(0, 40, 8):
                for layer in range(3):
                    c.append(layer, *first[layer][:, :, start:start+8])
            if together:
                old, new = c.cold_count(40), c.cold_count(80)
                assert new - old >= 2
                c.store.expect(old, new)
                with pytest.raises((ValueError, OSError)):
                    c.store.read(2, new - 1)    # not there yet: never garbage
                for layer in range(3):
                    for start in range(0, 40, 8):
                        c.append(layer, *more[layer][:, :, start:start+8])
                    if layer < 2:
                        with pytest.raises(RuntimeError, match="mancanti"):
                            c.store.settled()
                c.store.settled()
            else:
                for start in range(0, 40, 8):
                    for layer in range(3):
                        c.append(layer, *more[layer][:, :, start:start+8])
            files.append((c.store.written, c.store.raw_read(0, c.store.written), c.hot.copy()))
    assert files[0][0] == files[1][0] and files[0][1] == files[1][1]
    np.testing.assert_array_equal(files[0][2], files[1][2])

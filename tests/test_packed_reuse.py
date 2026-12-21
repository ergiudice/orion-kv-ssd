"""Compressed QSA retention must leave the exact selection and arithmetic alone."""
import os

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.cache import PagedKV
from ssd_kv.codec import MixedCodec
from ssd_kv.pipeline import DecodePipeline
from ssd_kv.qsa import compact


def identical(left, right):
    a, b = np.asarray(left), np.asarray(right)
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("shape", [(2, 2, 32, 256), (2, 1, 16, 128)])
def test_decode_pages_matches_single_page_and_rejects_bad_promotions(shape):
    codec = MixedCodec(shape)
    rng = np.random.default_rng(42)
    rows = [codec.encode(rng.standard_normal(shape).astype("f2")) for _ in range(5)]
    # Include constant channels and repeat a page to check offsets and order.
    rows += [codec.encode(np.zeros(shape, "f2")), rows[0]]
    want = mx.concatenate([codec.decode(p) for p in rows], axis=2)
    identical(codec.decode_pages(rows), want)
    bad = bytearray(rows[0])
    np.frombuffer(bad, np.uint32, 1, offset=56*codec.groups)[0] = codec.groups
    with pytest.raises(ValueError, match="Indice fuori pagina"):
        codec.decode_pages([rows[1], bad, rows[2]])


def small(prefetch=True):
    return PagedKV(1, 2, 256, 32, 368640, 4 << 20, 4096,
                   ssd_bits="mixed", prefetch=prefetch)


@pytest.mark.parametrize("prefetch", [False, True])
def test_packed_compact_spill_eviction_and_rewind(prefetch):
    rng = np.random.default_rng(43)
    with small(prefetch) as c:
        store = c.store
        assert c.slots == 1
        store.prefix_pages = 9
        for _ in range(10):
            c.append(0, *rng.standard_normal(store.shape).astype("f2"))
        prefix = store.written
        hot = c.hot.copy()
        ref = DecodePipeline(c, 0, False)
        pipe = DecodePipeline(c, 65536, False, packed=True)
        assert pipe.slots == 4
        x = mx.zeros((1, 2, 256), dtype=mx.float16)

        def compare(pages):
            pos = c.positions[0]
            ids = mx.array([[p*32 + 3 for p in pages] + [pos-1, pos, -1]])
            want = compact(c, ref, 0, x, x, ids)
            before = store.read_bytes
            missing = set(pages) - pipe.resident[0].keys()
            got = compact(c, pipe, 0, x, x, ids)
            for a, b in zip(want, got):
                identical(a, b)
            assert store.read_bytes-before == len(missing)*store.record_bytes
            assert pipe.held() <= pipe.budget <= 65536
            # A memoryview slice would keep all merged records resident.
            for payload in pipe.resident[0].values():
                assert type(payload) is bytes and len(payload) == store.payload_bytes

        compare([])
        compare([3, 0, 1, 2, 3])
        compare([0, 1, 2, 3])
        assert pipe.hits == 4 and pipe.held() == 4*store.payload_bytes
        compare([4, 5, 6, 8, 2])
        for branch in (12, 19):
            c.hot.fill(branch)
            c.append(0, *rng.standard_normal((2, 2, 1, 256)).astype("f2"))
            for _ in range(5):
                compare([9, 0])
            assert 9 in pipe.resident[0]
            pipe.reset_history(keep=9)
            assert 9 not in pipe.resident[0]
            store.rewind(prefix)
            c.positions[0] = 320
            c.hot[:] = hot
        pipe.close()
        assert pipe.held() == 0


def test_packed_crc_failure_and_disabled_cache():
    with small() as c:
        c.store.prefix_pages = 2
        for value in (1, 2, 3):
            c.append(0, *np.full(c.store.shape, value, "f2"))
        pipe = DecodePipeline(c, 0, False, packed=True)
        for _ in range(2):
            list(pipe.blocks(0, [0, 1], True))
        assert not pipe.hits and not pipe.held()
        assert c.store.read_bytes == 4*c.store.record_bytes
        offset = c.store.offset(0, 1) + c.store.header.size
        fd = c.store.file.fileno()
        byte = os.pread(fd, 1, offset)[0]
        os.pwrite(fd, bytes([byte ^ 1]), offset)
        with pytest.raises(OSError, match="Checksum"):
            list(pipe.blocks(0, [0, 1], True))
        assert not pipe.held()
        with pytest.raises(ValueError, match="lookahead"):
            DecodePipeline(c, 65536, True, packed=True)

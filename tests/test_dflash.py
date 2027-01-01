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
@pytest.mark.parametrize("count", [1, 3, 16, 32, 37])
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
    w, s, b = q4_0_to_mlx(mx.array(raw.reshape(-1)), rows, cols)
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


def test_tree_grows_from_the_most_likely_continuation():
    from ssd_kv.dflash import grow
    cand = np.array([[10, 11], [20, 21]])
    # position 0: 10 likely; position 1: after 10 comes 21, after 11 comes 20
    scores = np.array([[[4., 0.], [4., 0.]], [[0., 6.], [6., 0.]]])
    tokens, parents = grow(7, cand, scores, 3)
    assert tokens == [7, 10, 21] and parents == [-1, 0, 1]
    tokens, parents = grow(7, cand, scores, 64)
    assert len(tokens) == 7 and all(up < row for row, up in enumerate(parents))   # the whole lattice, once
    assert len(set(zip(tokens, parents))) == 7


def _glimmer(monkeypatch, layers=12, resident=8, free=100):
    """The memory rules alone: layers of 1 GiB, no weights."""
    from types import SimpleNamespace
    from ssd_kv import glimmer
    m = glimmer.Glimmer.__new__(glimmer.Glimmer)
    m.stream, m.cached, m.kept = None, None, frozenset()
    m.layers, m.ceiling, m.calm, m.patience = layers, layers, 0, 2
    m.lent, m.early, m.output = 0, None, mx.zeros(1)
    m.PARTS = ("attn_q",)
    m.weights = SimpleNamespace(tensors={f"blk.{i}.attn_q": ((1,), None, 0, glimmer.GIB) for i in range(layers)})
    m._resident = set(range(resident))
    m.packed = {f"blk.{i}.attn_q": (SimpleNamespace(nbytes=glimmer.GIB),) for i in m._resident}
    m.packed_bytes = m.budget = resident * glimmer.GIB
    state = SimpleNamespace(level=1, free=free)
    monkeypatch.setattr(glimmer, "pressure_level", lambda: state.level)
    monkeypatch.setattr(glimmer.psutil, "virtual_memory", lambda: SimpleNamespace(
        available=state.free * glimmer.GIB, total=24 * glimmer.GIB))
    return m, state


def test_resident_layers_go_a_few_at_a_time_and_come_back_below_the_limit(monkeypatch):
    m, state = _glimmer(monkeypatch)
    m._shrink()
    state.level = 2
    m._shrink()
    assert len(m._resident) == 6 and m.ceiling == 5 and m.patience == 4
    assert set(m.packed) == {f"blk.{i}.attn_q" for i in m._resident}
    m._shrink()
    assert len(m._resident) == 4 and m.ceiling == 5      # the same alarm: the limit stays
    state.level = 1
    for _ in range(3):
        m._shrink()
    assert len(m._resident) == 4                         # not yet
    m._shrink(), m._shrink()
    assert len(m._resident) == 5                         # up to the limit, not to the free memory
    state.level = 4
    m._shrink()
    assert len(m._resident) == 1


def test_no_layer_comes_back_without_free_memory(monkeypatch):
    m, state = _glimmer(monkeypatch, free=8)
    for _ in range(5):
        m._shrink()
    assert len(m._resident) == 8
    m.lent = 4 * 2**30      # layers in the file cache become resident ones
    for _ in range(5):
        m._shrink()
    assert len(m._resident) > 8


def test_layers_left_to_the_file_cache_follow_what_macos_holds(monkeypatch):
    m, state = _glimmer(monkeypatch, resident=2, free=6)
    m.cached, order, held = object(), list(range(2, 12)), {}
    m._held = lambda i: held.get(i, 0.0)
    m.packed = {}
    assert len(m._keep(order)) == 1                      # 6 free - 2.5 - 2 still to load
    m.packed = {"blk.0.attn_q": 0, "blk.1.attn_q": 0}
    held.update({3: 1.0, 7: 1.0, 9: 1.0})
    m.kept = m._keep(order)
    assert len(m.kept) == 4 and {3, 7, 9} < m.kept        # those there, and one more
    held.update({3: 0.2, 7: 0.9, 9: 0.9})
    assert len(m._keep(order)) == 3                      # they push each other out: fewer
    m.cached = None
    assert m._keep(order) == frozenset()


def test_reading_errors_reach_the_pass(monkeypatch):
    m, state = _glimmer(monkeypatch, layers=3, resident=0, free=0)
    m._plan = lambda: set()

    def broken(i, spare=None):
        raise OSError("disco")
    m._entries = broken
    with pytest.raises(OSError, match="disco"):
        list(m._layers())
    assert m.stream is None


def test_header_matches_the_official_reader(tmp_path):
    from ssd_kv.gguf_weights import read_header
    path = tmp_path / "x.gguf"
    w = gguf.GGUFWriter(str(path), "prova")
    w.add_uint32("prova.numero", 7), w.add_float32("prova.reale", 0.5), w.add_bool("prova.si", True)
    w.add_array("prova.lista", [3, 1, 2]), w.add_array("tokenizer.ggml.tokens", ["a", "è", ""] * 9)
    w.add_string("prova.testo", "città")
    w.add_tensor("a.weight", np.ones((3, 5), np.float32)), w.add_tensor("b", np.ones(7, np.float16))
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
    reader = gguf.GGUFReader(str(path))
    for wanted in (lambda k: True, lambda k: k.startswith("prova.")):
        meta, tensors = read_header(path, wanted)
        assert meta == {k: f.contents() for k, f in reader.fields.items()
                        if wanted(k) and not k.startswith("GGUF.")}
        assert tensors == {t.name: (tuple(map(int, t.shape[::-1])), t.tensor_type, int(t.data_offset),
                                    int(t.n_bytes)) for t in reader.tensors}
    path.write_bytes(path.read_bytes()[:-40])
    with pytest.raises(ValueError, match="troncato"):
        read_header(path, lambda k: False)


def test_shapes_filled_with_ones_and_declared_draft_layers(tmp_path):
    from ssd_kv import gguf_weights
    path = tmp_path / "x.gguf"
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 3), w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    for name, shape in (("blk.1.a.weight", (1, 1, 3, 5)), ("blk.1.n.weight", (1, 1, 1, 7)),
                        ("blk.1.e.weight", (1, 4, 3, 5)), ("blk.2.a.weight", (1, 1, 3, 5)), ("one.weight", (1, 5))):
        w.add_tensor(name, np.ones(shape, np.float32))
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
    weights = gguf_weights.Weights(path)
    try:
        assert {k: v[0] for k, v in weights.tensors.items()} == {
            "blk.1.a": (3, 5), "blk.1.n": (7,), "blk.1.e": (4, 3, 5), "one": (1, 5)}
    finally:
        weights.close()


@pytest.mark.parametrize("early", [False, True])
def test_the_reader_brings_resident_layers_once_and_streamed_ones_at_every_pass(monkeypatch, early):
    m, state = _glimmer(monkeypatch, layers=6, resident=0, free=0)
    m._plan, m._wire, m.head, read = lambda: {0, 2, 3}, lambda: None, None, []

    def entries(i, spare=None):
        read.append(i)
        return {"attn_q": (mx.array([i]),)}
    m._entries = entries
    if early:
        m.preload()
        m.early[0].join()
        assert read == [0, 2, 3]
    for _ in range(2):
        assert [int(e["attn_q"][0]) for e in m._layers()] == list(range(6))
    m._stop_stream()
    assert set(m.packed) == {f"blk.{i}.attn_q" for i in (0, 2, 3)}
    assert all(read.count(i) == 1 for i in (0, 2, 3)) and all(read.count(i) >= 2 for i in (1, 4, 5))


def _file_of_layers(tmp_path, layers=3):
    """A Glimmer that only reads: `layers` layers of two matrices, not on a page boundary."""
    from types import SimpleNamespace
    from concurrent.futures import ThreadPoolExecutor
    from ssd_kv import glimmer
    m = glimmer.Glimmer.__new__(glimmer.Glimmer)
    m.PARTS, m.layers, m.kept, m.read_bytes = ("attn_q", "ffn_up"), layers, frozenset(), 0
    data = np.random.default_rng(1).integers(0, 256, 32 + layers * 50000, dtype=np.uint8)
    path = tmp_path / "pesi"
    path.write_bytes(data.tobytes())
    m.size, m.lane = len(data), mx.default_stream(mx.default_device())
    kind, tensors = SimpleNamespace(name="Q4_K"), {}
    for i in range(layers):
        at = 32 + i * 50000
        tensors[f"blk.{i}.attn_q"] = (1, 256), kind, at, 20000
        tensors[f"blk.{i}.ffn_up"] = (1, 256), kind, at + 20000, 30000
    m.weights = SimpleNamespace(tensors=tensors, file=open(path, "rb", buffering=0), readers=ThreadPoolExecutor(2))
    return m, data


def test_a_layer_is_read_into_one_block_that_is_used_again(tmp_path):
    from queue import Queue
    m, data = _file_of_layers(tmp_path)
    try:
        spare, block = Queue(), None
        for i in (0, 1, 2, 0):
            layer = m._entries(i, spare)
            for part, (raw, _, _) in layer.items():
                _, _, at, n = m.weights.tensors[f"blk.{i}.{part}"]
                assert np.array_equal(np.asarray(raw), data[at:at + n])
            assert block is None or layer.block is block
            block = layer.block
            spare.put(layer)
        alone = m._entries(1)                       # resident: its own memory, no larger than needed
        assert alone.block is not block and alone.block.size == m._span(1)[1]
        m.size += 1                                 # the file ends too early
        with pytest.raises(OSError, match="troncato"):
            m._entries(2, spare)
    finally:
        m.weights.file.close()
        m.weights.readers.shutdown()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
def test_layers_read_by_another_thread_are_ready_for_this_one(tmp_path):
    from threading import Thread
    m, data = _file_of_layers(tmp_path)
    try:
        got = []
        reader = Thread(target=lambda: got.append(m._entries(1)))
        reader.start(), reader.join()
        total = mx.sum(got[0]["ffn_up"][0].astype(mx.int32))
        mx.async_eval(total)
        assert total.item() == int(data[70032:100032].sum())
    finally:
        m.weights.file.close()
        m.weights.readers.shutdown()


def test_rows_follow_what_the_ssd_takes(monkeypatch):
    m, _ = _glimmer(monkeypatch)
    rows = []
    for m.reading in (.1, .6, 1., 2., 4.):
        rows.append(m.rows)
    assert rows == sorted(rows) and rows[0] == 8 and rows[2] == 16 and rows[-1] == 48
    m._resident, m.reading = set(range(m.layers)), 9.
    assert m.rows == 8                              # all in memory


def test_a_variant_replaces_its_matrices_and_shares_the_rest(tmp_path):
    from ssd_kv import gguf_weights
    from ssd_kv.persistence import model_revision

    def write(name, **tensors):
        w = gguf.GGUFWriter(str(tmp_path/name), "qwen4exp")
        for key, (shape, value) in tensors.items():
            w.add_tensor(key.replace("__", "."), np.full(shape, value, np.float32))
        w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
        return tmp_path/name
    base = write("base.gguf", blk__0__attn_q__weight=((3, 5), 1), blk__0__ssm_out__weight=((2, 5), 2),
                 blk__0__ffn_up_exps__weight=((4, 3, 5), 3))
    other = write("altro.gguf", blk__0__attn_q__weight=((3, 5), 9))
    weights = gguf_weights.Weights(base, other)
    try:
        assert np.array(weights.dense("blk.0.attn_q")).tolist() == [[9]*5]*3
        assert np.array(weights.dense("blk.0.ssm_out")).tolist() == [[2]*5]*2
        assert np.frombuffer(weights._read("blk.0.ffn_up_exps", weights.tensors["blk.0.ffn_up_exps"][2], 60,
                                           "experts"), np.float32).tolist() == [3]*15
    finally:
        weights.close()
    assert weights.other.closed
    for bad in (write("a.gguf", blk__0__attn_q__weight=((3, 4), 9)), write("b.gguf", nuova__weight=((3, 5), 9)),
                write("c.gguf", blk__0__ffn_up_exps__weight=((4, 3, 5), 9))):
        with pytest.raises(ValueError, match="Variante"):
            gguf_weights.Weights(base, bad)
    # A chat saved by one model must not go on with the other.
    assert len({model_revision(base), model_revision((base, other)), model_revision((base, base))}) == 3

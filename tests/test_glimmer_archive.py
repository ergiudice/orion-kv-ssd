"""Muse-Glimmer chats saved and read back: the same arrays, turn after turn."""
import mlx.core as mx
import numpy as np
import pytest

from ssd_kv import archive as mod
from ssd_kv.glimmer_archive import GlimmerArchive
from ssd_kv.glimmer_chat import GlimmerConversation, Slot
from ssd_kv.persistence import InvalidSnapshot


def values(ids, start, salt, heads, dim):
    """Keys that depend on the token, its position and the layer."""
    x = np.array([[[(t * 7 + p * 3 + salt + h + d) % 251 for d in range(dim)] for p, t in enumerate(ids, start)]
                  for h in range(heads)], np.float16)
    return mx.array(x[None])


class Target:
    layers, sliding, window, kv_heads, head_dim = 3, [True, False, True], 12, 2, 4

    def __init__(self):
        self.kv, self.position, self.pending, self.after = [None] * 3, 0, None, None

    def _append(self, ids):
        for i in range(self.layers):
            new = [values(ids, self.position, i * 10 + j, self.kv_heads, self.head_dim) for j in (0, 1)]
            if self.kv[i] is not None:
                new = [mx.concatenate([a, b], axis=2) for a, b in zip(self.kv[i], new)]
            self.kv[i] = tuple(a[:, :, -(self.window - 1):] if self.sliding[i] else a for a in new)
        self.position += len(ids)

    def forward(self, ids, tail=()):
        self._append(ids)
        self.after = list(tail) or None
        self.features = mx.array(ids, dtype=mx.float32)[:, None]
        return self.features[-1]

    def verify(self, ids):
        self.held, self.pending_start = list(ids), self.position
        self.features = mx.array(ids, dtype=mx.float32)[:, None]
        return self.features

    def verify_tail(self):
        ids, self.after = self.after, None
        return self.verify(ids)

    def commit(self, rows):
        self.position = self.pending_start      # as the real one: a mark commits twice
        self._append(self.held[:rows])


class Draft:
    layers, window, kv_heads, head_dim = 2, 10, 1, 4

    def __init__(self):
        self.reset()

    def reset(self):
        self.kv, self.kv_end = [None] * 2, 0

    def inject(self, features, start):
        assert start == self.kv_end
        ids = [int(t) for t in features[:, 0].tolist()]
        for i in range(self.layers):
            new = [values(ids, start, 90 + i * 10 + j, 1, 4) for j in (0, 1)]
            if self.kv[i] is not None:
                new = [mx.concatenate([a, b], axis=2) for a, b in zip(self.kv[i], new)]
            self.kv[i] = tuple(a[:, :, -self.window:] for a in new)
        self.kv_end = start + len(ids)


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(mod, "MIN_NEW", 4)


def slot():
    return Slot((Target(), Draft(), {}))


def fresh(s=None):
    s = s or slot()
    c = GlimmerConversation(s.models)
    c.slot = s
    return c


def store(tmp_path):
    weights = tmp_path / "model.gguf"
    if not weights.exists():
        weights.write_bytes(b"x")
    return GlimmerArchive(tmp_path / "chats", weights)


def held(c):
    c._enter()
    return [a for kv in c.target.kv + c.draft.kv for a in kv]


def same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.array(x), np.array(y))


def test_a_restarted_chat_goes_on_with_the_same_arrays(tmp_path):
    a, c, ids = store(tmp_path), fresh(), []
    # below the window, over it, and one turn longer than the whole window
    for n, turn in enumerate(([3, 1, 4, 1, 5, 9], list(range(20, 80)), [7] * 5, list(range(100, 190)))):
        ids = ids + turn
        c.prompt(ids + [1, 2], mark=len(ids))
        assert a.save(c) > 0 and a.save(c) == 0
        assert c.anchor["node"]["depth"] == n + 1
        s = slot()                          # another process
        b = store(tmp_path)
        found = b.find(s, ids + [1, 2, 3])
        assert found[1] == tuple(ids)
        d = b.open(s, found)
        same(held(d), [x for kv in c.arrays(c.anchor) for x in kv])
        after = ids + [1, 2] + [8] * 70
        ref = fresh()
        ref.prompt(ids + [1, 2], mark=len(ids))
        d.prompt(after)
        ref.prompt(after)
        same(held(d), held(ref))
        # and the restored chat adds only its own part
        assert b.save(d) > 0 and d.anchor["node"]["depth"] == n + 2


def test_points_share_the_layers_that_keep_everything():
    c, ids = fresh(), list(range(30))
    c.prompt(ids)
    c.prompt(ids + [5] * 70)
    assert [p["kv"][1] for p in c.points[1:]] == [None, None]
    c.prompt(ids + [6] * 70)                # an edited question: back to the first point
    ref = fresh()
    ref.prompt(ids)
    ref.prompt(ids + [6] * 70)
    same(held(c), held(ref))
    other = fresh(c.slot if hasattr(c, "slot") else None)
    other.prompt([9] * 70)                  # another chat on the same models
    c.prompt(ids + [7] * 70)
    ref.prompt(ids + [7] * 70)
    same(held(c), held(ref))


@pytest.mark.parametrize("kind", ["state", "pages"])
@pytest.mark.parametrize("damage", ["flip", "cut", "gone", "public"])
def test_damage_is_detected(tmp_path, kind, damage):
    a, c = store(tmp_path), fresh()
    c.prompt(list(range(40)))
    a.save(c)
    s = slot()
    found = a.find(s, list(range(41)))
    path, = a.directory.glob("*." + kind)
    raw = bytearray(path.read_bytes())
    if damage == "flip":
        raw[-200 if kind == "pages" else -40] ^= 1
        path.write_bytes(raw)
    elif damage == "cut":
        path.write_bytes(raw[:-50])
    elif damage == "gone":
        path.unlink()
    else:
        path.chmod(0o644)
    with pytest.raises(InvalidSnapshot):
        a.open(s, found)
    assert s.models[2] == {}


def test_the_archive_of_another_model_is_left_alone(tmp_path):
    a, c = store(tmp_path), fresh()
    c.prompt(list(range(40)))
    a.save(c)
    s = slot()
    s.models[0].window = 14
    assert store(tmp_path).find(s, list(range(41))) is None

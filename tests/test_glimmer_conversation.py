"""How GlimmerConversation asks for passes over the weights, with models that only count them."""
import mlx.core as mx
import pytest

from ssd_kv.glimmer_chat import SHORT, GlimmerConversation


class Target:
    layers, sliding = 1, [True]

    def __init__(self):
        self.kv, self.position, self.pending, self.after = [None], 0, None, None
        self.passes = []

    def _row(self, ids):
        self.kv = [()]
        self.features = mx.array(ids, dtype=mx.float32)[:, None]
        return self.features

    def forward(self, ids, tail=()):
        self.passes.append((len(ids), len(tail)))
        self.position += len(ids)
        self.after = list(tail) or None
        return self._row(ids)[-1]

    def verify(self, ids):
        self.passes.append((len(ids), 0))
        return self._row(ids)

    def verify_tail(self):
        ids, self.after = self.after, None
        return self._row(ids)

    def commit(self, rows):
        self.position += rows


class Draft:
    layers, sliding = 1, [True]

    def __init__(self):
        self.kv, self.kv_end = [None], 0

    def reset(self):
        self.kv_end = 0

    def inject(self, features, start):
        assert start == self.kv_end     # every token once, in order
        self.kv_end += features.shape[0]


def conversation():
    return GlimmerConversation((Target(), Draft(), {}))


def test_the_opening_of_the_answer_costs_no_second_pass():
    c, ids = conversation(), list(range(100, 268))
    y = c.prompt(ids, mark=166)
    assert c.target.passes == [(166, 2)]
    assert y.item() == ids[-1] and c.target.position == c.draft.kv_end == 168
    # the point at the mark is what two passes would have saved
    at = next(p for p in c.points if len(p["ids"]) == 166)
    assert at["logits"].item() == ids[165] and at["position"] == at["end"] == 166
    # the next turn drops the opening and goes on from the mark
    more = ids[:166] + list(range(500, 600))
    assert c.prompt(more, mark=264).item() == more[-1]
    assert c.target.passes[1:] == [(98, 2)] and c.reused == 166


def test_a_long_rest_and_a_short_start_keep_their_own_passes():
    c = conversation()
    c.prompt(list(range(300)), mark=300 - SHORT - 1)
    assert c.target.passes == [(300 - SHORT - 1, 0), (SHORT + 1, 0)]
    c = conversation()
    c.prompt(list(range(80)))
    c.prompt(list(range(80 + SHORT + 2)), mark=80 + SHORT)
    assert c.target.passes == [(80, 0), (SHORT, 0), (2, 0)]
    assert c.target.after is None


def test_a_failed_pass_leaves_no_rows_behind():
    c, ids = conversation(), list(range(100))
    c.draft.inject = lambda *a: 1 / 0
    with pytest.raises(ZeroDivisionError):
        c.prompt(ids, mark=98)
    assert c.target.after is not None
    c._load(c.points[0])
    assert c.target.after is None

"""The conversation in one piece for each layer: the same bits as joining the pages."""
import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.pipeline import DecodePipeline
from test_dory import IDS, build, session, tensors  # noqa: F401


def talk(model, glue, room=1 << 30, fraction=1.0):
    """Logits of a chat that grows, checks several tokens, goes back and changes."""
    patch = pytest.MonkeyPatch()
    if not glue:
        patch.setattr(DecodePipeline, "glued", lambda *a: None)
    patch.setattr("ssd_kv.adapter.Session.headroom", lambda self, incoming=1: room - self.pipeline.held())
    out = []
    keep = lambda y: out.append(np.asarray(y))
    with session(model, workspace_bytes=1 << 26, reuse_bytes="auto", lookahead=True) as s:
        s.pipeline.slack = 0
        keep(s.prefill(IDS[:200]))
        for t in IDS[200:260]:
            keep(s.step([t], decode=True))
        keep(s.step(IDS[260:265], readout="all", pipelined=True))
        states = {i: list(c.cache) for i, c in s.recurrent.items()}
        at = s.cache.positions[0]
        keep(s.step(IDS[300:304], readout="all", pipelined=True))
        # Three of the four were wrong, as in speculative.py.
        s.cache.positions[:] = [at] * len(s.cache.positions)
        for i, state in states.items():
            s.recurrent[i].cache = list(state)
        for t in IDS[265:300]:
            keep(s.step([t], decode=True))
        stats = s.pipeline_stats(), s.pipeline.joined, [bool(w) for w in s.pipeline.whole]
    patch.undo()
    return out, stats


def test_same_bits_in_one_piece(tensors):  # noqa: F811
    model = build(tensors, 2)
    a, (stats, joined, whole) = talk(model, True)
    b, _ = talk(model, False)
    assert joined and all(whole) and stats["hits"] > .9*stats["requests"]
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_little_memory_goes_back_to_pages(tensors):  # noqa: F811
    model = build(tensors, 2)
    a, (_, joined, whole) = talk(model, True, room=40 << 10)
    b, _ = talk(model, False, room=40 << 10)
    assert not any(whole)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_memory_taken_back_halfway(tensors, monkeypatch):  # noqa: F811
    model, seen = build(tensors, 2), []
    for glue in (True, False):
        with session(model, workspace_bytes=1 << 26, reuse_bytes="auto", lookahead=True) as s:
            s.pipeline.slack = 0
            left = [1 << 30]
            monkeypatch.setattr(s, "headroom", lambda incoming=1: left[0] - s.pipeline.held())
            if not glue:
                monkeypatch.setattr(s.pipeline, "glued", lambda *a: None)
            y = [np.asarray(s.prefill(IDS[:150]))]
            for n, t in enumerate(IDS[150:220]):
                if n in (20, 45):
                    left[0] = 1 << 30 if n == 45 else 30 << 10
                y.append(np.asarray(s.step([t], decode=True)))
                if glue:
                    assert any(s.pipeline.whole) == (not 20 <= n < 45)
            seen.append(y)
    assert all(np.array_equal(x, y) for x, y in zip(*seen))


def test_back_to_a_saved_point_and_another_way(tensors, monkeypatch):  # noqa: F811
    from ssd_kv.conversation import Conversation
    model, seen = build(tensors, 2), []
    for glue in (True, False):
        with session(model, workspace_bytes=1 << 26, reuse_bytes="auto", lookahead=True) as s:
            s.pipeline.slack = 0
            monkeypatch.setattr(s, "headroom", lambda incoming=1: (1 << 30) - s.pipeline.held())
            if not glue:
                monkeypatch.setattr(s.pipeline, "glued", lambda *a: None)
            c, got = Conversation(s), []
            c.prompt(IDS[:120])
            got.append(list(c.generate(70)))
            c.prompt(IDS[:120] + IDS[400:470])      # another question from the same point
            got.append(list(c.generate(70)))
            c.prompt(IDS[:120])
            got.append(list(c.generate(70)))
            assert got[0] == got[2]
            seen.append(got)
    assert seen[0] == seen[1]


def test_some_pages_only_come_from_the_piece(tensors, monkeypatch, fraction=.5):  # noqa: F811
    """A step that reads part of the pages after one that joined them all."""
    model, seen = build(tensors, 2), []
    for glue in (True, False):
        with session(model, workspace_bytes=1 << 26, reuse_bytes="auto", fraction=fraction,
                     ram_bytes=160 << 10) as s:
            s.pipeline.slack = 0
            monkeypatch.setattr(s, "headroom", lambda incoming=1: (1 << 30) - s.pipeline.held())
            if not glue:
                monkeypatch.setattr(s.pipeline, "glued", lambda *a: None)
            y = [np.asarray(s.prefill(IDS[:500]))]
            for n, t in enumerate(IDS[500:550]):
                s.cache.fraction = fraction if n % 3 else 1.0
                y.append(np.asarray(s.step([t], decode=True)))
            assert not glue or s.pipeline.joined
            seen.append(y)
    assert all(np.array_equal(x, y) for x, y in zip(*seen))

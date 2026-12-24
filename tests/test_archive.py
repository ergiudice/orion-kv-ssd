"""Conversations resumed from the SSD continue bit for bit as if never closed."""
import os

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv import archive as mod
from ssd_kv.adapter import Session
from ssd_kv.archive import Archive
from ssd_kv.conversation import Conversation
from ssd_kv.persistence import InvalidSnapshot
from ssd_kv.server import Engine
from test_adapter import small
from test_conversation import generate, hybrid, opts
from test_server import CharTokenizer


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(mod, "MIN_NEW", 8)


def store(tmp_path, **kw):
    weights = tmp_path / "model.bin"
    if not weights.exists():
        weights.write_bytes(b"x")
    return Archive(tmp_path / "chats", weights, **kw)


def names(a, kind):
    return sorted(p.name for p in a.directory.glob("*." + kind))


TURNS = [[(i * 7) % 90 + 1 for i in range(200)], [5] * 45, [9, 3] * 20]


@pytest.mark.parametrize("make", [small, hybrid])
def test_resumed_chat_gives_the_same_bits(tmp_path, make):
    model, a = make(), store(tmp_path)
    after = [11, 12, 13] * 9
    with Session(model, **opts(tmp_path)) as s:
        conv, ids = Conversation(s), []
        for turn in TURNS:      # each save adds only its own pages
            ids = ids + turn
            conv.prompt(ids + [1, 2], mark=len(ids))
            assert a.save(conv) > 0
            assert a.save(conv) == 0
            assert conv.anchor.end > 0
            answer, _ = generate(conv, conv.logits, 5)
            ids = ids + [1, 2] + answer[:4]     # the next request shares all of it
        saved = conv.anchor.ids
        # What the same process answers going back to the saved point.
        ref = np.asarray(conv.prompt(list(saved) + after))
        text, last = generate(conv, conv.logits, 20)
        last = np.asarray(last)
    assert len(names(a, "pages")) == 3 and len(names(a, "state")) == 2
    b = store(tmp_path)         # another process
    with Session(model, **opts(tmp_path)) as s:
        found = b.find(s, list(saved) + after)
        assert found[1] == saved
        conv = Conversation(s, start=b.restore(s, found))
        np.testing.assert_array_equal(np.asarray(conv.prompt(list(saved) + after)), ref)
        text2, last2 = generate(conv, conv.logits, 20)
        assert text2 == text
        np.testing.assert_array_equal(np.asarray(last2), last)
        # Saved again on top of the restored pages, and resumed once more.
        ids = list(saved) + after + text2[:19] + [4] * 40
        ref = np.asarray(conv.prompt(ids))
        assert b.save(conv) > 0
    with Session(model, **opts(tmp_path)) as s:
        c = store(tmp_path)
        doc = c.restore(s, c.find(s, ids))
        assert doc.node["depth"] == 4
        np.testing.assert_array_equal(np.asarray(doc.logits), ref)


def test_chats_share_the_system_prompt_and_long_chains_restart(tmp_path, monkeypatch):
    model, a = small(), store(tmp_path)
    system = TURNS[0]
    for user in ([5] * 190, [6] * 190):
        with Session(model, **opts(tmp_path)) as s:
            from ssd_kv.prefix import SharedPrefix
            conv = Conversation(s, start=SharedPrefix(s, system))
            conv.prompt(system + user)
            a.save(conv)
    assert len(names(a, "pages")) == 3 and len(names(a, "state")) == 2
    monkeypatch.setattr(mod, "LONGEST_CHAIN", 2)
    with Session(model, **opts(tmp_path)) as s:
        found = a.find(s, system + [6] * 190 + [1] * 40)
        conv = Conversation(s, start=a.restore(s, found))
        ref = np.asarray(conv.prompt(system + [6] * 190 + [1] * 40))
        a.save(conv)
        assert conv.anchor.node["depth"] == 1       # a whole copy again
    with Session(model, **opts(tmp_path)) as s:
        doc = a.restore(s, a.find(s, system + [6] * 190 + [1] * 40))
        np.testing.assert_array_equal(np.asarray(doc.logits), ref)


@pytest.mark.parametrize("kind", ["state", "pages"])
@pytest.mark.parametrize("damage", ["flip", "cut", "gone", "public"])
def test_damage_is_detected(tmp_path, kind, damage):
    model, a = small(), store(tmp_path)
    with Session(model, **opts(tmp_path)) as s:
        conv = Conversation(s)
        conv.prompt(TURNS[0])
        a.save(conv)
        found = a.find(s, TURNS[0])
    path, = a.directory.glob("*." + kind)
    assert path.stat().st_mode & 0o777 == 0o600
    raw = bytearray(path.read_bytes())
    if damage == "flip":
        raw[-200] ^= 1
        path.write_bytes(raw)
    elif damage == "cut":
        path.write_bytes(raw[:-50])
    elif damage == "gone":
        path.unlink()
    else:
        path.chmod(0o644)
    with Session(model, **opts(tmp_path)) as s, pytest.raises(InvalidSnapshot):
        a.restore(s, found)


def test_limit_forgets_the_oldest_chat_and_its_pages(tmp_path):
    model, a = small(), store(tmp_path)
    for k in range(3):     # long enough to have cold pages
        with Session(model, **opts(tmp_path)) as s:
            conv = Conversation(s)
            conv.prompt([k + 1] * 240)
            a.save(conv)
        for p in a.directory.iterdir():     # older than the next one
            t = p.stat().st_mtime - 10
            os.utime(p, (t, t))
        if k == 0:
            a.limit = int(a.size() * 2.2)
    assert len(names(a, "state")) == len(names(a, "pages")) == 2
    with Session(model, **opts(tmp_path)) as s:
        assert a.find(s, [1] * 240) is None
        a.restore(s, a.find(s, [3] * 240))


def engine(tmp_path, model, **kw):
    build = lambda: Session(model, **opts(tmp_path))
    return Engine(build, CharTokenizer(), 512, "orion-test", archive=store(tmp_path), **kw)


def ask(e, messages, n=12):
    body = dict(messages=messages)
    ids, _, mark, cut = e.render(body)
    return list(e.generate(ids, n, body, mark, cut)), len(ids)


@pytest.mark.parametrize("make", [small, hybrid])
def test_restarted_server_resumes_the_chat(tmp_path, make):
    model = make()
    mx.eval(model.parameters())     # the engine runs on its own thread
    chat = [dict(role="user", content="remember the number seven " * 12)]
    first = engine(tmp_path, model)
    answer, read = ask(first, chat)
    chat += [dict(role="assistant", content=first.tok.decode(answer)),
             dict(role="user", content="and now?")]
    first.close()               # saves
    again = engine(tmp_path, model)
    resumed, _ = ask(again, chat)
    assert again.prefix_status == "chat" and again.cached >= read - 4
    # A server that never stopped, asked the same things.
    (tmp_path / "chats").rename(tmp_path / "old")
    again.archive = None
    again.close()
    live = engine(tmp_path, model)
    ask(live, chat[:1])
    assert ask(live, chat)[0] == resumed
    live.close()


def test_damaged_chat_is_read_again(tmp_path):
    model = small()
    chat = [dict(role="user", content="remember the number seven " * 12)]
    e = engine(tmp_path, model)
    answer, _ = ask(e, chat)
    e.close()
    for p in (tmp_path / "chats").glob("*.pages"):
        p.write_bytes(p.read_bytes()[:-1])
    e = engine(tmp_path, model, slots=1)
    assert ask(e, chat)[0] == answer
    assert e.prefix_status is None and e.cached == 0
    e.close()


def test_quiet_server_saves_and_a_full_disk_costs_nothing(tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(Engine, "QUIET", 0.05)
    e = engine(tmp_path, small())
    ask(e, [dict(role="user", content="remember the number seven " * 12)])
    until = time.time() + 10
    while not names(e.archive, "state") and time.time() < until:
        time.sleep(0.02)
    assert names(e.archive, "state")
    def full(*a, **k):
        raise OSError("no space")
    monkeypatch.setattr(mod, "_write", full)
    assert len(ask(e, [dict(role="user", content="another chat, long enough " * 4)])[0]) == 12
    e.close()

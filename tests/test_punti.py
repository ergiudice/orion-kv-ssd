"""Resume points that wait on the disk come back with the same bits."""
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.adapter import Session
from ssd_kv.conversation import Conversation
from ssd_kv.prefix import SharedPrefix
from test_adapter import small
from test_conversation import hybrid, opts, replay


def test_old_points_rest_and_come_back(tmp_path):
    m, o = hybrid(), opts(tmp_path)
    a, b, c = list(range(40)) * 2, [5, 6, 7] * 12, [9, 1] * 20
    with Session(m, **o) as s:
        conv = Conversation(s)
        for ids in (a, a+b, a+b+c):
            conv.prompt(ids)
        old = conv.points[1]
        assert old.ids == tuple(a) and "states" not in old.__dict__ and "hot" not in old.__dict__
        assert "states" in conv.points[-1].__dict__      # the next request starts here
        y = conv.prompt(a + [3] * 30)                    # goes back to the oldest
        assert np.array_equal(np.asarray(y), replay(m, o, [a, [3] * 30])[-1])


def test_no_room_on_the_disk_keeps_the_point_in_memory(tmp_path, monkeypatch):
    m, o = hybrid(), opts(tmp_path)
    with Session(m, **o) as s:
        doc = SharedPrefix(s, list(range(50)))
        def full(*a):
            raise OSError("pieno")
        monkeypatch.setattr(os, "pwrite", full)
        doc.rest()
        assert "states" in doc.__dict__ and "_file" not in doc.__dict__


def test_a_damaged_point_is_refused(tmp_path):
    m, o = hybrid(), opts(tmp_path)
    with Session(m, **o) as s:
        doc = SharedPrefix(s, list(range(50)))
        doc.rest()
        os.pwrite(doc._file.fileno(), b"\1\2\3\4", 100)
        with pytest.raises(OSError):
            doc.states


@pytest.mark.parametrize("kind", [mx.float16, mx.float32, mx.bfloat16])
def test_every_array_keeps_its_bits_and_type(kind):
    doc = SharedPrefix.__new__(SharedPrefix)
    x = mx.random.normal((7, 33)).astype(kind)
    doc.qwen, doc.states, doc.ple = True, {0: (x, None), 1: (x[2:5], x.T)}, x[:, 3]
    doc.hot = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
    doc.rest()
    assert "ple" not in doc.__dict__
    assert doc.states[0][0].dtype == kind and doc.states[0][1] is None
    assert mx.array_equal(doc.states[0][0], x) and mx.array_equal(doc.states[1][0], x[2:5])
    assert mx.array_equal(doc.states[1][1], x.T) and mx.array_equal(doc.ple, x[:, 3])
    assert doc.hot.dtype == np.float16 and doc.hot[1, 2, 3] == 23
    with pytest.raises(AttributeError):
        doc.nothing


def test_the_index_of_older_points_is_shared():
    old, new = SharedPrefix.__new__(SharedPrefix), SharedPrefix.__new__(SharedPrefix)
    bank = mx.random.normal((50, 128)).astype(mx.float16)
    old.qwen, old.index = True, {3: (bank[:20]+0, None), 7: (None, None)}
    new.index = {3: (bank, None), 7: (bank, None)}
    before = np.array(old.index[3][0])
    old.share(new)
    assert np.array_equal(before, np.asarray(old.index[3][0])) and old.index[7] == (None, None)


@pytest.mark.skipif(sys.platform != "darwin", reason="malloc di macOS")
def test_the_program_starts_again_once_and_keeps_its_arguments(tmp_path):
    (tmp_path/"prova.py").write_text(
        "import os,sys\nprint(os.getpid(), flush=True)\n"
        "from ssd_kv.budget import give_back_freed_memory\ngive_back_freed_memory()\n"
        "print(os.environ['MallocLargeCache'], sys.argv[1:], sys.stdin.read())\n")
    env = {k: v for k, v in os.environ.items() if k != "MallocLargeCache"}
    env["PYTHONPATH"] = os.pathsep.join([os.getcwd(), str(tmp_path)])
    out = subprocess.run([sys.executable, "-m", "prova", "due parole", "-x"], input="ciao", text=True,
                         capture_output=True, env=env, cwd=tmp_path).stdout.splitlines()
    assert out[0] == out[1] and out[2] == "0 ['due parole', '-x'] ciao" and len(out) == 3

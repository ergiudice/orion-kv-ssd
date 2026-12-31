"""Copies: files as an agent writes them back, and long ones in one pass."""
import json

import mlx.core as mx
import numpy as np

from ssd_kv.server import plain_files
from ssd_kv.speculative import ExactLookup, Repeats


def test_a_file_shown_to_an_agent_becomes_what_it_writes():
    code = 'def f(x):\n    """Say "hi"."""\n\n    return x\n'
    numbered = "\n".join(f"{i}|{line}" for i, line in enumerate(code.split("\n"), 41))
    assert plain_files(json.dumps(dict(content=numbered, total=5))) == code                 # Hermes
    assert plain_files(json.dumps(dict(content=numbered)) + "\n\n[hermes note: again]") == code
    shown = "Read file a.py, lines 41-45\n" + "\n".join(
        f"{i}: {line}" for i, line in enumerate(code.split("\n"), 41))
    assert plain_files(shown) == code                                                      # OpenCode
    assert plain_files(json.dumps(dict(output=code))) == code
    # Nothing to undo, or numbers that do not count lines.
    for text in (code, "10: a\n30: b\n20: c", "ok", "", "[1, 2]", '{"n": 3}'):
        assert plain_files(text) == ""


class Session:
    """Writes `truth`; copy() may cross pages, verify() may not."""
    def __init__(self, truth):
        self.truth, self.held, self.trial = truth, [], None
        self.wide, self.back = [], 0
    def _after(self, seq):
        y = np.zeros(4096, 'f4')
        y[self.truth[len(seq)] if seq == self.truth[:len(seq)] and len(seq) < len(self.truth) else 1] = 1
        return mx.array(y)
    def forward(self, t):
        self.held += t
        return self._after(self.held)
    def verify_room(self):
        return 32 - len(self.held) % 32
    def copy_room(self):
        return 192
    def verify(self, t):
        assert len(t) <= self.verify_room()
        self.trial = t
        return [self._after(self.held + t[:i+1]) for i in range(len(t))]
    def copy(self, t):
        assert len(t) <= self.copy_room()
        self.wide.append(len(t))
        self.trial = t
        return [mx.argmax(self._after(self.held + t[:i+1])).item() for i in range(len(t))]
    def commit(self, n):
        self.held += self.trial[:n]
    def keep(self, n):
        self.back += n < len(self.trial)
        self.commit(n)


class Flat:                    # always worth trying: no timing in the tests
    def add(self, n, seconds):
        pass
    def __call__(self, n):
        return .01


def test_a_long_right_copy_widens_and_a_wrong_token_changes_nothing():
    text = list(range(10, 1010))
    changed = text[:700] + [2000] + text[701:]
    # One pass goes beyond the end of what is copied, one meets the change.
    for truth, back in ((text, 1), (changed, 2)):
        s = Session(truth + [4000])
        spec = ExactLookup(s, text + [3000] + text[:3])
        spec.pace = Flat()
        out = list(spec.iter_tokens(s._after([]), 5000, {4000}))
        assert out == truth and s.held == spec.fed == out
        assert spec.stats["wide"] == len(s.wide) >= 2 and max(s.wide) == ExactLookup.WIDE and s.back == back
        assert spec.trust == 128 * 2**back
    # Not at the end of an answer, nor before the copy has proved right.
    s = Session(text + [4000])
    assert list(ExactLookup(s, text + [3000] + text[:3]).iter_tokens(s._after([]), 200)) == text[:200]
    assert not s.wide


def test_sources_are_copied_only_where_they_match_better():
    text = list(range(100, 140))
    s = Session(text)
    spec = ExactLookup(s, [1, 2, 3], sources=[5, 6, 7] + text)
    spec.pace = Flat()
    assert list(spec.iter_tokens(s._after([]), 40)) == text
    assert spec.stats["accepted"] > 15
    spec = ExactLookup(s, text[:9], sources=text[:20])
    assert spec._look((4, 5), [text[9]]) == (text[:20], 10, 10)
    assert spec._look((4, 10), [text[9]]) == (text[:9], 4, 10)


def test_the_longest_match_wins_and_a_copy_goes_on_where_it_was():
    text = [1, 2, 3, 4, 5, 6, 70] + [9]*4 + [8, 4, 5, 6, 80] + [9]*4
    # The last place of 4 5 6 matches less than the first one.
    assert Repeats(text).find([1, 2, 3, 4, 5], 6) == (6, 6)
    # Two equal places: the last one, unless a copy was going on by the first.
    body = list(range(100, 140))
    twice = body + [5, 6, 7, 11] + [0]*600 + [5, 6, 7, 12]
    r = Repeats(twice)
    assert r.find([5, 6], 7)[0] == len(twice) - 1
    r = Repeats(twice)
    assert r.find(body[:7], body[7])[0] == 8
    r.last = 40, r.last[1]
    assert r.find(body[:7] + [5, 6], 7)[0] == 43


def test_a_near_place_at_the_end_of_the_text_wins_over_longer_matches():
    # Raised IndexError: the place that wins is not among those compared, and
    # the text ends one token after it.
    line = [1, 2, 3, 4, 5, 6, 7, 8]
    r = Repeats([0, *line, 50, 51, 52, 0, *line, 50, 60, 61, 90, 6, 7, 8, 50])
    r.index()
    r.last = 22, len(r.text) - 1
    assert r.follow(line) == (28, 3) and r.agreed == 1


def test_short_matches_propose_only_what_they_agree_on():
    text = [1, 2, 3, 4, 5, 6, 7, 8, 20, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 30, 0, 0]
    spec = ExactLookup.__new__(ExactLookup)
    spec.repeats, spec.sources, spec.least = Repeats(text), None, 6
    found = spec.repeats.find([1, 2, 3, 4, 5], 6)
    seen, at, size = spec._look(found, [6])
    assert size == 8 and seen[at:] == [7, 8]
    assert spec._look(spec.repeats.find([1, 2, 3, 4, 5, 9, 9, 2, 3], 4), [4])[1] is None


def test_a_long_conversation_takes_no_wide_copy():
    from types import SimpleNamespace
    from ssd_kv.qwen4 import COPY_AGAIN, COPY_LATE, COPY_MAX, Qwen4
    at = lambda pos, context=131072, room=5: Qwen4.copy_room(SimpleNamespace(
        cache=SimpleNamespace(positions=[pos], context=context), verify_room=lambda: room))
    assert at(COPY_MAX) >= ExactLookup.WIDE and at(COPY_MAX + 1) == 0
    # After a very long history they come back, shorter: no stop of 5 s.
    assert at(COPY_AGAIN - 1, 1 << 20) == 0 and at(COPY_AGAIN, 1 << 20) == COPY_LATE >= ExactLookup.NARROW
    assert at(1000, 1010) == 10 and at(1000, room=0) == 0


def test_a_draw_depends_on_seed_and_place_not_on_the_copies():
    """The same drawn answer whether tokens come one by one or many are checked."""
    from mlx_lm.sample_utils import make_sampler
    from ssd_kv.speculative import Drawn
    V = 40

    def logits(held):
        y = mx.random.normal((V,), key=mx.random.key(sum((i + 1)*t for i, t in enumerate(held[-3:]))))
        return 2*y

    class Any(Session):
        def __init__(self):
            super().__init__([0]*400)
        def _after(self, held):
            return logits(held)
    pick, one, held = Drawn(make_sampler(.7), 5), [], []
    for i in range(60):
        one.append(pick(logits(held), i))
        held.append(one[-1])
    s = Any()
    spec = ExactLookup(s, one + [39, 38, 37])       # what it will draw is there to copy
    spec.pace, spec.pick = Flat(), pick
    assert list(spec.iter_tokens(s._after([]), 60)) == one
    assert spec.stats["accepted"] > 15 and not spec.stats["wide"]

"""DFlash-2 for Qwen4: context bookkeeping on a tiny random network, and
generation that never depends on what the draft proposes."""
import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.qwen4_dflash import NAMES, Draft, attach
from ssd_kv.speculative import ExactLookup

V, D, WINDOW = 50, 64, 24


@pytest.fixture
def draft():
    """Draft without its checkpoint checks: 2 layers, width 64."""
    d = Draft.__new__(Draft)
    d.layers, d.dim, d.heads, d.kv_heads, d.head_dim, d.eps = 2, D, 4, 2, 16, 1e-6
    d.base, d.window, d.block, d.mask_token = 1e4, WINDOW, 8, 49
    d.kernel, d.group, d.top_k = 2, 16, 4
    d.targets = [1, 2]
    mx.random.seed(3)
    r = lambda *s: mx.random.normal(s) * 0.3
    mats = dict(fc=(D, 2*D), selector_hidden=(8, D))
    vec = {"enc.output_norm": (D,), "output_norm": (D,), "selector_predecessor": (V, 8),
           "selector_successor": (V, 8)}
    for i in range(2):
        b = f"blk.{i}."
        mats |= {b+"attn_q": (64, D), b+"attn_k": (32, D), b+"attn_v": (32, D), b+"attn_output": (D, 64),
                 b+"attn_conv_proj": (16, D), b+"ffn_conv_proj": (16, D),
                 b+"ffn_gate": (96, D), b+"ffn_up": (96, D), b+"ffn_down": (D, 96)}
        vec |= {b+"attn_norm": (D,), b+"ffn_norm": (D,), b+"attn_q_norm": (16,), b+"attn_k_norm": (16,),
                b+"attn_conv_base": (2, 2, D), b+"ffn_conv_base": (2, 2, D)}
    mats = {k: r(*s) for k, s in mats.items()}
    d.vec = {k: r(*s) for k, s in vec.items()}
    d.q = {}
    d._mm = lambda name, x: x.astype(mx.float32) @ mats[name].T
    emb = r(V, D)
    d._embed = lambda tokens: emb[mx.array(tokens)]
    d._logits = lambda h: h @ emb.T
    d.reset()
    return d


def features(n):
    mx.random.seed(n)
    return mx.random.normal((n, 2*D))


def feed(d, x, start, sizes):
    for n in sizes:
        rows = x[start:start+n]
        d.note(start, [rows[:, :D], rows[:, D:]])
        start += n


def test_context_is_the_same_however_the_tokens_arrive(draft):
    x = features(20)
    feed(draft, x, 0, [20])
    whole = draft.chain(5, 20, 7)
    draft.reset()
    feed(draft, x, 0, [3, 1, 1, 8, 7])
    pieces = draft.chain(5, 20, 7)
    assert whole[0] == pieces[0] and np.allclose(whole[1], pieces[1], atol=1e-2)


def test_a_rewound_conversation_forgets_what_followed(draft):
    x, other = features(20), features(21)
    feed(draft, x, 0, [14])
    clean = draft.chain(5, 14, 7)
    feed(draft, other, 14, [6])
    assert draft.kv_end == 14 and draft.pending_end == 20
    draft.note(12, [x[12:14, :D], x[12:14, D:]])      # back to 12, then the first text again
    again = draft.chain(5, 14, 7)
    assert again[0] == clean[0] and np.allclose(again[1], clean[1], atol=1e-2)
    # a hole (tokens restored from disk, never seen) starts a new context
    feed(draft, features(40), 30, [4])
    draft.flush()
    assert draft.kv_end == 34 and draft.kv[0][0].shape[2] == 4
    assert draft.chain(5, 40, 7) == ([], [])          # not at the end of its context


def test_shorter_block_starts_with_the_same_proposals(draft):
    feed(draft, features(10), 0, [10])
    long, short = draft.chain(5, 10, 7), draft.chain(5, 10, 3)
    assert long[0][:3] == short[0] and np.allclose(long[1][:3], short[1], atol=1e-3)
    assert all(0 < p <= 1 for p in long[1])


def test_only_the_window_of_a_long_prompt_is_kept(draft):
    tiles = [mx.full((n, D), float(i)) for i, n in enumerate((20, 20, 10))]
    kept = draft.last(tiles)
    assert kept.shape[0] == WINDOW and kept[0, 0].item() == 1 and kept[-1, 0].item() == 2
    assert draft.last(tiles[2:]).shape[0] == 10


def test_siblings_share_weights_and_not_context(draft):
    feed(draft, features(10), 0, [10])
    draft.flush()
    other = draft.sibling()
    assert other.vec is draft.vec and other.kv_end == 0 and draft.kv_end == 10
    assert other.kv is not draft.kv and other.pending is not draft.pending


class Counter:
    """A model whose next token is a fixed function of the last one."""
    def __init__(self, draft):
        self.tokens, self.draft, self.trial = [0]*5, draft, None

    def _y(self, t):
        return mx.eye(V)[(t*7+3) % V]

    def verify_room(self):
        return 32 - len(self.tokens) % 32

    def forward(self, tokens):
        self.tokens += tokens
        return self._y(tokens[-1])

    def verify(self, tokens):
        assert 1 <= len(tokens) <= self.verify_room()
        self.trial = list(tokens)
        return [self._y(t) for t in tokens]

    def commit(self, count):
        self.tokens += self.trial[:count]


@pytest.mark.parametrize("right", [0, 0.6, 1])
@pytest.mark.parametrize("limit", [1, 2, 9, 60])
def test_any_proposal_gives_the_greedy_text(right, limit):
    rng = np.random.default_rng(limit)

    def chain(anchor, start, n, worth=None):
        out, t = [], anchor
        for _ in range(min(n, 7)):
            t = (t*7+3) % V if rng.random() < right else int(rng.integers(V))
            out.append(t)
        return out, [0.99]*len(out)
    s = Counter(SimpleNamespace(chain=chain))
    expect, t = [], 1
    for _ in range(limit):
        expect.append(t)
        t = (t*7+3) % V
    spec = ExactLookup(s, [])
    assert list(spec.iter_tokens(mx.eye(V)[1], limit)) == expect
    assert s.tokens[5:] == spec.fed and spec.fed[:limit-1] == expect[:limit-1]
    stop = expect[-1]
    s = Counter(SimpleNamespace(chain=chain))
    assert list(ExactLookup(s, []).iter_tokens(mx.eye(V)[1], 60, (stop,))) == expect[:expect.index(stop)]


def test_missing_files_leave_the_model_without_draft(tmp_path):
    s = SimpleNamespace(bank=True, draft=None)
    assert attach(s, tmp_path).draft is None
    (tmp_path / "config.json").write_text(json.dumps({}))
    assert attach(s, tmp_path).draft is None
    assert len(set(NAMES.values())) == len(NAMES)


def test_the_draft_rests_only_after_a_long_loss():
    spec = ExactLookup(Counter(None), [])
    for _ in range(23):
        spec._weigh(-0.2)
    assert spec.pause == 0
    spec._weigh(-0.2)
    assert spec.pause == 32 and spec.gain == 0 and spec.asked == 0
    # a few very slow first passes, then a normal gain: never stopped
    spec = ExactLookup(Counter(None), [])
    for saved in [-9.0]*4 + [0.4]*60:
        spec._weigh(saved)
        assert spec.pause == 0
    asked = []
    s = Counter(SimpleNamespace(chain=lambda *a: asked.append(a) or ([], [])))
    spec = ExactLookup(s, [])
    spec.pause, spec.t_plain = 5, 1.0
    assert len(list(spec.iter_tokens(mx.eye(V)[1], 8))) == 8
    assert len(asked) == 1 and spec.pause == 0


def test_looking_at_the_first_positions_gives_the_same_proposals(draft):
    x = features(12)
    feed(draft, x, 0, [12])
    whole = draft.chain(5, 12, 7)
    for stop in (3, 7):
        seen = []
        tokens, sure = draft.chain(5, 12, 7, lambda sure: seen.append(len(sure)) or stop > 3)
        assert tokens == whole[0][:stop] and np.allclose(sure, whole[1][:stop]) and seen == [3]
    assert draft.chain(5, 12, 2, lambda sure: 1/0)[0] == whole[0][:2]


def test_causal_block_only_extends_on_demand(draft, monkeypatch):
    feed(draft, features(12), 0, [12])
    forward, sizes = draft._forward, []

    def record(tokens, start):
        sizes.append(len(tokens))
        return forward(tokens, start)

    monkeypatch.setattr(draft, "_forward", record)
    for count, worth, expected in [(7, None, [8]), (7, lambda _: False, [4]),
                                   (7, lambda _: True, [4, 8]), (2, lambda _: True, [3])]:
        sizes.clear()
        tokens, sure = draft.chain(5, 12, count, worth)
        assert sizes == expected
        assert len(tokens) == len(sure) == expected[-1] - 1


def test_async_context_and_blocking_projection_match(draft):
    x = features(WINDOW + 5)
    feed(draft, x, 0, [WINDOW, 5])
    rows = mx.concatenate([row for _, row in draft.pending])
    reference = draft.sibling()
    reference.inject(rows, 0)
    expected = reference.chain(5, len(x), 7)
    assert draft.chain(5, len(x), 7) == expected
    for new, old in zip(draft.kv, reference.kv):
        for a, b in zip(new, old):
            assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


def test_grouped_convolution_matches_explicit_repetition(draft):
    from ssd_kv.dflash import Draft as Block

    for n in (1, 2, 4, 8):
        x = mx.random.normal((n, D))
        dyn = mx.random.normal((n, D // draft.group * 4))
        for side in (0, 1):
            base = draft.vec["blk.0.attn_conv_base"]
            old = Block._conv(draft, x, dyn, base, side)
            np.testing.assert_allclose(draft._conv(x, dyn, base, side), old,
                                       atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("causal", [True, False])
def test_attention_mask_tracks_the_actual_context(draft, monkeypatch, causal):
    draft.causal = causal
    feed(draft, features(9), 0, [9])
    draft.flush()
    # Make the second layer see a shorter prefix, keeping its end aligned.
    draft.kv[1] = tuple(t[:, :, -3:] for t in draft.kv[1])
    original = mx.fast.scaled_dot_product_attention
    masks = []

    def record(*args, **kw):
        masks.append(np.asarray(kw["mask"]))
        return original(*args, **kw)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", record)
    draft.window = 6
    draft._forward([1, 2, 3], 9)
    assert len(masks) == 2
    for n, mask in zip((9, 3), masks):
        distance = np.arange(3)[:, None] - np.arange(-n, 3)
        seen = distance < draft.window
        if causal:
            seen &= distance >= 0
        np.testing.assert_array_equal(mask, np.where(seen, 0, -np.inf))

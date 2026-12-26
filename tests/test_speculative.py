"""Speculative decode must reproduce exact greedy decoding, token for token."""
import mlx.core as mx
import pytest

from ssd_kv.adapter import Session
from ssd_kv.prefix import SharedPrefix
from ssd_kv.speculative import Speculator
from test_adapter import small

OPTS = dict(page_tokens=32, ram_bytes=66000, disk_bytes=2**20, context_limit=512,
            workspace_bytes=2**20, lookahead=True, fraction=None)


def exact_greedy(s, y, n):
    s.cache.fraction = 1.0
    out, t = [], mx.argmax(y).item()
    while len(out) < n:
        out.append(t)
        if len(out) < n:
            t = mx.argmax(s.step([t], decode=True)).item()
    s.cache.fraction = None
    return out


@pytest.mark.parametrize("draft,width", [(None, 4), (0.25, 3), (0.01, 6)])
def test_speculative_matches_exact_across_page_boundaries(draft, width):
    ids = [(7 * i) % 128 for i in range(200)]
    with Session(small(), **OPTS) as s:
        shared = SharedPrefix(s, ids)
        reference = exact_greedy(s, shared.start(ids), 90)
        written = s.cache.store.written
        sp = Speculator(s, draft=draft, width=width)
        got = sp.generate(shared.start(ids), 90)
        assert got == reference
        # Same cache contents afterwards: same file length and positions.
        assert s.cache.store.written == written
        assert s.cache.positions == [len(ids) + 89] * len(s.cache.positions)
        assert sp.stats["cycles"] > 0 and sp.stats["plain"] > 0
        assert s.cache.fraction is None and s.pipeline.pending is None


def test_speculative_requires_index():
    with Session(small(), **dict(OPTS, fraction=1.0)) as s:
        with pytest.raises(ValueError):
            Speculator(s)


def test_final_token_is_pending_even_if_last_draft_would_match():
    ids = list(range(32))*6 + [1]
    with Session(small(), **OPTS) as s:
        doc = SharedPrefix(s, ids)
        ref = exact_greedy(s, doc.start(ids), 2)
        got = Speculator(s, 1., 8).generate(doc.start(ids), 2)
        assert got == ref
        assert s.cache.positions == [len(ids)+1]*2


def test_rejected_draft_uses_replayed_recurrent_logits():
    # Simulate different rounding when only the kept prefix is recomputed.
    from types import SimpleNamespace
    cache = SimpleNamespace(positions=[5], index=True, fraction=None, page=32,
                            cold_count=lambda n: 1)
    state = SimpleNamespace(cache=[0])
    def step(ids, *, readout=True, **kwargs):
        cache.positions[0] += len(ids)
        state.cache[0] += len(ids)
        if cache.fraction != 1:
            return mx.array([0., 4., 0.])
        if readout == "all":
            return mx.array([[4., 0., 0.]]*len(ids))
        return mx.array([0., 0., 4.])
    s = SimpleNamespace(cache=cache, recurrent={0: state}, step=step)
    sp = Speculator(s, .1, 2, adaptive=False)
    assert sp.generate(mx.array([4., 0., 0.]), 4, {2}) == [0]
    assert state.cache == [1] and cache.positions == [6]


def test_near_tie_rolls_back_before_yielding_and_eos_is_never_committed():
    from types import SimpleNamespace
    cache = SimpleNamespace(positions=[5], index=True, fraction=None, page=32,
                            cold_count=lambda n: 1)
    state = SimpleNamespace(cache=[0])

    def step(ids, *, readout=True, **kwargs):
        prev = state.cache[0]
        state.cache[0] += len(ids)
        cache.positions[0] += len(ids)
        if cache.fraction != 1:
            return mx.array([0., 4., 0.])
        if readout == "all":
            return mx.array([[0., 4., 3.984375]]*len(ids))
        assert prev == 0
        return mx.array([0., 3.984375, 4.])

    sp = Speculator(SimpleNamespace(cache=cache, recurrent={0: state}, step=step), .1, 3)
    assert list(sp.iter_tokens(mx.array([4., 0., 0.]), 6, {2})) == [0]
    assert sp.stats["guarded"] == 1
    assert (state.cache, cache.positions, cache.fraction) == ([1], [6], None)


def test_draft_eos_and_repeated_questions_do_not_pollute_cache():
    ids = list(range(32))*6 + [1]
    with Session(small(), **OPTS) as s:
        doc = SharedPrefix(s, ids)
        ref = exact_greedy(s, doc.start(ids), 12)
        stop = next(t for t in ref[1:] if t != ref[0])
        for _ in range(2):
            sp = Speculator(s, 1, 8, adaptive=False)
            got = sp.generate(doc.start(ids), 12, {stop})
            assert got == ref[:ref.index(stop)]
            assert s.cache.positions == [len(ids)+len(got)]*2
            assert not s.pipeline.hints and s.pipeline.pending is None
            doc.start(ids+[7]*55)
        assert sp.generate(doc.start(ids), 12, {ref[0]}) == []
        assert s.cache.positions == [len(ids)]*2


def test_cost_model_can_skip_and_reprobe():
    with Session(small(), **OPTS) as s:
        sp = Speculator(s, .1, 8)
        sp.t_draft, sp.t_verify = .3, 1.
        assert sp._choose(8) == 0  # one real serial calibration
        sp.t_plain = .01
        assert [sp._choose(8) for _ in range(16)] == [0]*15+[2]
        sp.t_plain, sp.rate = 1., .99
        assert sp._choose(8) == 8
        assert sp._choose(1) == 1
        with pytest.raises(ValueError):
            Speculator(s, 0, 8)


def test_speculative_cli_committed_steps_and_interactive(monkeypatch, capsys):
    import io
    import json
    import sys
    from ssd_kv import __main__ as cli

    class Tokens:
        eos_token_ids = set()

        def encode(self, text):
            return list(range(32))*6 + [1]

        def decode(self, ids):
            return " ".join(map(str, ids))

    model = small()
    monkeypatch.setattr(cli, "load_local", lambda _: (model, Tokens()))
    # Several pages must be evicted to exercise real drafts. Use byte-sized
    # options for the toy model instead of the integer MiB CLI defaults.
    monkeypatch.setattr(cli, "options", lambda args: dict(
        page_tokens=32, ram_bytes=66000, disk_bytes=1<<20, workspace_bytes=1<<20, lookahead=True))
    args = ["ssd_kv", "--raw", "--tokens", "25", "--page", "32"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello"))
    cli.main()
    stdout, stderr = capsys.readouterr()
    assert json.loads(stderr)["speculative"] is None
    monkeypatch.setattr(sys, "argv", args+["--speculative", "--interactive"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello\nhello\nesci\n"))
    cli.main()
    out, err = capsys.readouterr()
    assert out == stdout*2
    for row in map(json.loads, err.splitlines()):
        assert row["decode_steps"] == 24
        assert row["output_tokens"] == 25
        assert row["speculative"]["cycles"] > 0
        assert row["speculative"]["profile"] == "spec-10-8"
    for extra in [["--adaptive"], ["--fraction", "1"], ["--page", "8"]]:
        monkeypatch.setattr(sys, "argv", args+["--speculative"]+extra)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2


def test_guard_rebuilds_history_when_previous_batch_shifted_state():
    from types import SimpleNamespace
    cache = SimpleNamespace(positions=[5], index=True, fraction=None, page=32,
                            cold_count=lambda n: 1)
    state = SimpleNamespace(cache=[False])

    def step(ids, *, readout=True, **kwargs):
        pos = cache.positions[0]
        cache.positions[0] += len(ids)
        if cache.fraction != 1:
            return mx.array([4., 0.])
        if readout == "all":
            state.cache[0] = True
            return mx.array([[4., 0.] if pos == 5 else [3.99, 4.]]*len(ids))
        # A previous batched verification biases the tied position unless
        # the guard also restores the state before that earlier cycle.
        return mx.array([0., 4.] if state.cache[0] else [4., 0.])

    sp = Speculator(SimpleNamespace(cache=cache, recurrent={0: state}, step=step),
                    .1, 2, adaptive=False)
    assert sp.generate(mx.array([4., 0.]), 7) == [0]*7
    assert sp.stats["guard_prefix_steps"] == 3
    assert cache.positions == [11] and state.cache == [False]


def test_near_tie_threshold_counts_units_in_last_place():
    import mlx.core as mx
    from ssd_kv.speculative import Speculator
    sp = Speculator.__new__(Speculator)
    sp.margin, sp.ulps, sp.stats = 0.02, 1.5, {"guard_margins": []}

    def close(a, b):
        return sp._close_call(mx.array([[a, b, -5.0]], dtype=mx.float16))

    # float16 ulp is 1/64 in [16, 32) and 1/32 in [32, 64): 1 ulp is a tie, 2 ulp is not.
    assert close(20.0, 20.015625) and not close(20.0, 20.03125)
    assert close(40.0, 40.03125) and not close(40.0, 40.0625)
    # Below 16 the absolute floor 0.02 still applies.
    assert close(12.0, 12.015625) and not close(12.0, 12.0234375)
    sp.margin, sp.ulps = 0.0, 0.0
    assert not close(20.0, 20.0)


def test_guard_uses_projection_precision_through_session():
    # The normal API promotes logits to fp32. The verifier must still know
    # that at 40 the fp16 projection rounds in steps of 0.03125.
    model = small()

    def head(hidden):
        pair = mx.array([40.03125, 40.0], dtype=mx.float16)
        return mx.broadcast_to(pair, (*hidden.shape[:-1], 2))

    model.lm_head = head
    with Session(model, **OPTS) as s:
        logits = s.step([1, 2, 3])
        assert logits.dtype == mx.float32
        sp = Speculator(s, .1, 2, adaptive=False)
        accepted, following, guarded = sp._verify(3, {}, 0, [0], (3, {}), [])
        assert (accepted, following, guarded) == (1, 0, True)
        assert sp.stats["guard_margins"] == [0.03125]


def test_guard_uses_winning_logit_and_independent_row_scales():
    sp = Speculator.__new__(Speculator)
    sp.margin, sp.ulps, sp.stats = 0.02, 1.5, {"guard_margins": []}
    # The runner-up is larger in magnitude and crosses a power of two.
    rows = mx.array([[-32., -31.96875], [40., 39.9375]], dtype=mx.float16)
    assert not sp._close_call(rows)
    assert sp._close_call(mx.array([[40., 39.9375], [12., 12.]], dtype=mx.float16))
    assert sp.stats["guard_margins"] == [0.]


@pytest.mark.parametrize("dtype, gap", [(mx.float16, 0.03125), (mx.bfloat16, 0.25),
                                         (mx.float32, 2**-18)])
def test_guard_ulp_only_uses_source_dtype(dtype, gap):
    sp = Speculator.__new__(Speculator)
    sp.margin, sp.ulps, sp.stats = 0., 1.5, {"guard_margins": []}
    assert sp._close_call(mx.array([40., 40. + gap], dtype=dtype))
    assert not sp._close_call(mx.array([40., 40. + 2*gap], dtype=dtype))
    assert sp._close_call(mx.array([0., 0.], dtype=dtype))


def test_pace_learns_the_line_and_survives_a_stall():
    from ssd_kv.speculative import Pace

    pace = Pace()
    assert abs(pace(1) - 1) < 1e-9 and pace(4) > pace(1)
    pace.add(1, 0.12)
    assert abs(pace(1) - 0.12) < 1e-9      # one length only: the shape holds
    for _ in range(60):
        for n in (1, 3, 5):
            pace.add(n, 0.06 + 0.05*(n if n <= 4 else 4 + 0.6*(n-4)))
    # From the fifth token on a token costs 0.6 of the first ones.
    assert abs(pace(1) - 0.11) < 0.01 and abs(pace(8) - 0.38) < 0.03
    pace.add(3, 30.0)
    assert pace(3) < 0.25
    for n in range(1, 17):
        assert 0 < pace(n) <= pace(n + 1)

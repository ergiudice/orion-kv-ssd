"""The pass that does not stop the GPU to ask for its experts."""
from collections import Counter, OrderedDict
from types import SimpleNamespace
import time

import gguf
import mlx.core as mx
import numpy as np
import pytest

from ssd_kv import experts, flow

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")
SIZE = {'Q4_K': 144, 'Q6_K': 210}
LAYERS = 3


def _cache(monkeypatch, kinds=('Q4_K', 'Q4_K', 'Q6_K')):
    monkeypatch.setattr(experts, 'footprint', lambda: 3 << 30)
    tensors = {f'blk.{i}.ffn_{part}_exps': ((256, *((2048, 512) if part == 'down' else (512, 2048))),
                                            gguf.GGMLQuantizationType[kind], 0, 256*4096*SIZE[kind])
               for i in range(40) for part, kind in zip(('gate', 'up', 'down'), kinds)}
    bank = experts.ExpertCache(SimpleNamespace(tensors=tensors, bytes=Counter(), calls=Counter(),
                                               to_come=lambda: 0), 8, banks=True)
    def content(spec, e):
        # Small scales keep the random superblocks finite.
        block = np.random.default_rng([ord(c) for c in spec[0]]+[e]).integers(0, 256, (4096, SIZE[spec[1]]), dtype=np.uint8)
        block[:, 1:4:2] = 0x10
        block[:, -1] = 0x10
        return block.tobytes()
    def read_into(spec, e, view):
        view[:] = content(spec, e)
    bank._read_into, bank._read_part = read_into, content
    # Only the first layers have memory: a real cache takes gigabytes.
    for i in range(LAYERS):
        while bank.banks.room(i) < 8*flow.ROWS:
            assert bank.banks.grow(i)
        bank.capacity[i] = bank.banks.room(i)
    return bank


def _consistent(bank):
    banks = bank.banks
    assert bank.held == sum(len(r)*s for r, s in zip(bank.rows, bank.sizes))
    assert banks.bytes == sum(len(b)*banks.block(i) for i, b in enumerate(banks.blocks))
    for i, row in enumerate(bank.rows):
        places = list(banks.place[i].values())
        assert set(banks.place[i]) == set(row)
        assert sorted(places+banks.empty[i]) == sorted(banks.views[i])
        assert all(row[e] is banks.views[i][p] for e, p in banks.place[i].items())


def _tokens(rng, n, among=256):
    x = mx.array(rng.normal(size=(n, 2048)).astype(np.float16))
    ids = mx.array(np.stack([rng.choice(among, 8, replace=False) for _ in range(n)]).astype(np.uint32))
    return x, ids, mx.softmax(mx.array(rng.normal(size=(n, 8)).astype(np.float32)), axis=1)


@pytest.mark.parametrize('kinds', [('Q4_K', 'Q4_K', 'Q6_K'), ('Q6_K', 'Q4_K', 'Q4_K')])
def test_experts_that_arrive_while_the_gpu_waits_keep_the_bits_of_single_steps(monkeypatch, kinds):
    bank = _cache(monkeypatch, kinds)
    rng = np.random.default_rng(7)
    try:
        for step in range(6):
            n = step % flow.ROWS + 1
            asked = [_tokens(rng, n, 40) for _ in range(LAYERS)]
            bank.flow.begin(n)
            together = []
            for i, some in enumerate(asked):
                together.append(bank.flow.ask(i, *some))
                mx.async_eval(together[-1])
            bank.flow.serve()
            mx.eval(together)
            bank.flow.check()
            _consistent(bank)
            for i, ((x, ids, p), y) in enumerate(zip(asked, together)):
                for r in range(n):
                    alone = bank.compute(i, x[r:r+1], (ids[r:r+1], p[r:r+1]))
                    assert mx.all(mx.isfinite(alone)).item() and mx.array_equal(alone, y[r:r+1]).item()
            _consistent(bank)
        assert bank.stats['evictions'] and bank.stats['hits']
    finally:
        bank.close()


def test_what_the_gpu_guesses_is_read_ahead_and_changes_nothing(monkeypatch):
    """Right, wrong and unclear guesses for the layer after."""
    bank = _cache(monkeypatch)
    rng = np.random.default_rng(11)
    try:
        for i in range(LAYERS):     # guesses only take places beyond a pass's own
            while bank.banks.room(i) < 48:
                assert bank.banks.grow(i)
            bank.capacity[i] = bank.banks.room(i)
        for n in (1, 4, 2, 3):
            asked = [_tokens(rng, n, 60) for _ in range(LAYERS)]
            bank.flow.begin(n)
            together = []
            for i, some in enumerate(asked):
                scores = None
                if i+1 < LAYERS:
                    scores = rng.normal(size=(n, 256)).astype(np.float32)*.01
                    for r, ids in enumerate(np.asarray(asked[i+1][1])):
                        scores[r, ids[:5]] += 9     # chosen indeed
                        scores[r, rng.integers(60, 256, 2)] += 5
                    scores = mx.array(scores)
                together.append(bank.flow.ask(i, *some, scores))
                mx.async_eval(together[-1])
            bank.flow.serve()
            mx.eval(together)
            bank.flow.check()
            for i in range(LAYERS):
                bank._land(i)
            _consistent(bank)
            for i, ((x, ids, p), y) in enumerate(zip(asked, together)):
                for r in range(n):
                    assert mx.array_equal(bank.compute(i, x[r:r+1], (ids[r:r+1], p[r:r+1])), y[r:r+1]).item()
        assert bank.stats['predicted'] > bank.stats['useful'] > 20
    finally:
        bank.close()


def test_a_gpu_that_waits_too_long_gives_up_and_says_so(monkeypatch):
    bank = _cache(monkeypatch)
    rng, quick = np.random.default_rng(3), bank._read_into
    monkeypatch.setattr(flow, 'PATIENCE', 2000)
    flow._wait.cache_clear()
    try:
        def slow(*a):
            time.sleep(.05)
            quick(*a)
        bank._read_into = slow
        bank.flow.begin(1)
        y = bank.flow.ask(0, *_tokens(rng, 1))
        mx.async_eval(y)
        with pytest.raises(flow.Lost):
            bank.flow.serve()
            mx.eval(y)
            bank.flow.check()
        bank.flow.release()
        # The next pass has its own number: nothing of this one is left.
        bank._read_into = quick
        some = _tokens(rng, 1)
        for e in np.asarray(some[1])[0].tolist():
            bank.active(0, list(range(e//8*8, e//8*8+8)))
        flow._wait.cache_clear()
        monkeypatch.setattr(flow, 'PATIENCE', 4_000_000)
        bank.flow.begin(1)
        y = bank.flow.ask(0, *some)
        mx.async_eval(y)
        bank.flow.serve()
        mx.eval(y)
        bank.flow.check()
        assert mx.array_equal(y, bank.compute(0, some[0], some[1:])).item()
    finally:
        flow._wait.cache_clear()
        bank.close()


def test_a_question_nobody_can_answer_does_not_hang_the_gpu(monkeypatch):
    bank = _cache(monkeypatch)
    try:
        def broken(*a):
            raise OSError("disco staccato")
        bank._read_into = broken
        bank.flow.begin(2)
        y = bank.flow.ask(1, *_tokens(np.random.default_rng(1), 2))
        mx.async_eval(y)
        with pytest.raises(OSError):
            bank.flow.serve()
        since = time.perf_counter()
        bank.flow.release()
        assert time.perf_counter()-since < .5
    finally:
        bank.close()


def test_blocks_are_given_back_with_their_experts(monkeypatch):
    bank = _cache(monkeypatch)
    rng = np.random.default_rng(9)
    try:
        for i in range(LAYERS):
            for _ in range(6):
                bank.active(i, rng.choice(256, 8, replace=False))
        _consistent(bank)
        full = bank.banks.bytes
        bank._fit(full//2, prefill=False)
        assert bank.banks.bytes <= full//2 and max(bank.banks.room(i) for i in range(LAYERS)) < 8*flow.ROWS
        _consistent(bank)
        ids = rng.choice(256, 8, replace=False)
        x, _, p = _tokens(rng, 1)
        before = bank.banks.bytes
        assert np.isfinite(np.asarray(bank.compute(0, x, (mx.array(ids[None]), p)))).all()
        assert bank.banks.bytes == before
        _consistent(bank)
        bank._fit(0, prefill=True)
        assert not bank.banks.bytes and not bank.held and not any(bank.rows)
    finally:
        bank.close()


def test_a_prompt_keeps_its_experts_in_the_banks(monkeypatch):
    bank = _cache(monkeypatch)
    try:
        bank._fit(20*bank.banks.block(0), prefill=True)
        for e in range(60):
            bank.frequencies[0][e] = e
            bank.insert(0, e, [bank._read_part(spec, e) for spec in bank.layout[0]])
        assert bank.banks.bytes <= 20*bank.banks.block(0) and bank.rows[0]
        _consistent(bank)
        for e, parts in bank.rows[0].items():
            assert all(np.asarray(p).tobytes() == bank._read_part(spec, e) for p, spec in zip(parts, bank.layout[0]))
    finally:
        bank.close()


def test_four_routes_fit_in_each_mailbox_section():
    width = 8 * flow.ROWS
    assert flow.ROWS == 4
    assert width <= flow.ANSWER
    assert flow.ANSWER + width <= flow.GUESS
    assert flow.GUESS + width <= flow.ROW
    with pytest.raises(ValueError):
        flow.Flow.__new__(flow.Flow).begin(flow.ROWS + 1)


@pytest.mark.parametrize("rows, expected", [(1, 8), (2, 8), (3, 8), (4, 0)])
def test_read_ahead_reserves_space_for_distinct_experts(rows, expected):
    bank = SimpleNamespace(rows=[{}], coming=[{}], capacity=[32], stats=Counter(),
                           _slot=lambda *args: ((), True), _submit=lambda *args: ())
    experts.ExpertCache.expect(bank, 0, range(16), rows)
    assert len(bank.coming[0]) == expected


def test_a_required_read_does_not_queue_behind_the_wait_for_a_prediction():
    cache = experts.ExpertCache.__new__(experts.ExpertCache)
    cache.pending, cache.lent, cache.order = {}, None, None
    cache.stats, cache.frequencies = Counter(), [Counter()]
    cache.held = cache.peak = 0
    cache.sizes = [1]
    cache.rows = [OrderedDict((n, (n,)) for n in range(6))]
    events = []

    class Reading:
        def __init__(self, number):
            self.number = number

        def result(self):
            events.append(('wait', self.number))

        def done(self):
            return False

    cache.coming = [{6: ((6,), [Reading(6)]), 9: ((9,), [Reading(9)])}]
    cache._account = lambda i: None

    def submit(i, e, parts):
        events.append(('submit', e))
        return [Reading(e)]

    cache._submit = submit
    cache._slot = lambda i, e, busy, flying, group: ((e,), True)
    ready, pending = cache.active_rows(0, [tuple(range(8))] * 2)
    assert events == [('submit', 7), ('wait', 6)]
    assert ready == {i: (i,) for i in range(7)}
    assert list(pending) == [(7, (7,))]
    assert events[-1] == ('wait', 7)
    assert list(cache.coming[0]) == [9]
    assert set(cache.rows[0]) == set(range(8))
    assert cache.stats['hits'] == 15 and cache.stats['useful'] == 1


def test_next_layer_reads_start_before_waiting_for_the_first_miss():
    events = []
    step = flow.Flow.__new__(flow.Flow)
    step.turn, step.rows, step.open = 3, 1, [0]
    step.words = np.zeros(flow.LOST + 1, np.uint32)
    tag = step.turn << 10
    step.words[:8] = tag + np.arange(8)
    step.words[flow.GUESS:flow.GUESS+8] = tag + np.arange(8, 16)

    def arrive():
        events.append("wait")
        yield 7, ()

    step.cache = SimpleNamespace(
        active_rows=lambda i, rows: ({}, arrive()),
        expect=lambda i, ids, n: events.append((i, ids, n)),
        banks=SimpleNamespace(place=[list(range(8))]))
    step.serve()
    assert events == [(1, list(range(8, 16)), 1), "wait"]
    assert step.words[flow.ANSWER:flow.ANSWER+8].tolist() == list(range(tag, tag+8))

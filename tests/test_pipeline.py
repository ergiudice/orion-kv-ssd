"""Decode pipeline invariants with real MLX attention and positional file reads."""
from threading import Event

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.adapter import Session
from ssd_kv.cache import PagedKV
from ssd_kv.long_context import trial
from ssd_kv.pipeline import DecodePipeline
from test_adapter import small


OPTS = dict(page_tokens=32, ram_bytes=66000, disk_bytes=2**20, context_limit=512,
            workspace_bytes=2**20, prefetch=True, fraction=None)


@pytest.mark.parametrize("reuse,lookahead", [(32768, False), (0, True), (32768, True)])
def test_decode_unchanged_across_spill(reuse, lookahead):
    model = small()
    with Session(model, **OPTS) as ref, Session(model, **OPTS, reuse_bytes=reuse,
                                              lookahead=lookahead) as out:
        ids = list(range(32))*8 + [1]*30
        for s in (out, ref):
            s.prefill(ids)
        for token in range(10):
            x = np.asarray(ref.step([token], decode=True))
            y = np.asarray(out.step([token], decode=True))
            np.testing.assert_array_equal(x, y)
            stats = out.pipeline_stats()
            assert stats["reuse_bytes"] <= stats["reuse_budget"] <= reuse
            assert out.pipeline.pending is None
            assert out.cache.store.written == ref.cache.store.written
            assert out.cache.store.read_bytes == (
                ref.cache.store.read_bytes - stats["hits"]*out.cache.store.record_bytes
                + stats["wasted_bytes"])
        if reuse:
            assert stats["hits"] > 0
            assert out.cache.store.read_bytes < ref.cache.store.read_bytes
        if lookahead:
            assert stats["useful"] >= 2
    assert out.pipeline.resident == [] and out.cache.store.file.closed


def test_prediction_miss_cannot_inject_or_drop_pages():
    with PagedKV(1, 1, 8, 128, 30000, 2**20, 2048, prefetch=True, fraction=None) as cache:
        for i in range(10):
            cache.append(0, *np.full(cache.store.shape, i, np.float16))
        pipe = DecodePipeline(cache, 8192, True)
        def read(pages):
            pipe.predict(0)
            blocks = list(pipe.blocks(0, pages, True))
            mx.eval(*[x for x in blocks if isinstance(x, mx.array)])
            return [int(np.asarray(x)[0, 0, 0, 0]) for x in blocks]
        # Pin 0, make 1 more frequent, then establish a second candidate.
        for _ in range(4):
            assert read([0, 1]) == [0, 1, 9]
        for _ in range(2):
            assert read([0, 2]) == [0, 2, 9]
        assert read([0, 4]) == [0, 4, 9]
        assert pipe.stats()["wasted_bytes"] == cache.store.record_bytes
        assert pipe.cooldown[0] == 4
        for _ in range(8):
            assert read([0, 4]) == [0, 4, 9]
        assert set(pipe.resident[0]) == {0, 4}


def test_read_dispatched_before_attention_finishes(monkeypatch):
    s = Session(small(), **OPTS, lookahead=True)
    s.prefill(list(range(32))*6 + [1])
    read_started, can_finish = Event(), Event()
    read, attention = s.cache.store.read_span, mx.fast.scaled_dot_product_attention

    def watch(layer, page, count):
        if layer == 1 and page == 0:
            read_started.set()
            assert can_finish.wait(5)
        return read(layer, page, count)

    def verify_overlap(*args, **kwargs):
        assert read_started.wait(5)
        can_finish.set()
        return attention(*args, **kwargs)

    monkeypatch.setattr(s.cache.store, "read_span", watch)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", verify_overlap)
    with s:
        s.step([3], decode=True)
        # Page zero of each layer at least; next-layer predictions add more.
        assert s.pipeline_stats()["useful"] >= 2


def test_error_closes_session_and_worker(monkeypatch):
    s = Session(small(), **OPTS, lookahead=True, reuse_bytes=32768)
    s.prefill(list(range(32))*4 + [4])
    read = s.cache.store.read_span
    def fail(layer, page, count):
        if layer == 1 and page == 0:
            raise OSError("damaged prefetch")
        return read(layer, page, count)
    monkeypatch.setattr(s.cache.store, "read_span", fail)
    with pytest.raises(OSError, match="damaged prefetch"):
        s.step([1], decode=True)
    assert s.closed and s.cache.store.file.closed and s.pipeline.pending is None


def test_cold_trials_and_reuse_budget():
    with pytest.raises(ValueError):
        Session(small(), **OPTS, reuse_bytes=2**19+1)
    with Session(small(), **OPTS, reuse_bytes=32768, lookahead=True) as s:
        s.prefill(list(range(32))*6 + [1])
        for _ in range(2):
            before = s.cache.store.read_bytes
            with trial(s, 1., 1):
                s.step([1], decode=True)
            assert s.cache.store.read_bytes-before == s.cache.store.written


@pytest.mark.parametrize("bits", [4, 8, 16])
def test_compressed_reuse_and_disjoint_trial_counters(bits):
    from mlx_lm.models.llama import Model, ModelArgs
    from ssd_kv.long_context import measure

    class Tokens:
        @staticmethod
        def decode(ids):
            return str(ids[-1])

    mx.random.seed(42)
    model = Model(ModelArgs(model_type="llama", hidden_size=128, num_hidden_layers=2,
                            intermediate_size=256, num_attention_heads=2,
                            num_key_value_heads=1, rms_norm_eps=1e-5, vocab_size=128,
                            max_position_embeddings=1024))
    model.set_dtype(mx.float16)
    model.eval()
    opts = dict(page_tokens=64, ram_bytes=150000, disk_bytes=2**20,
                context_limit=768, fraction=None, prefetch=True, workspace_bytes=2**20,
                ssd_bits=bits)
    with Session(model, **opts) as a, Session(model, **opts, lookahead=True,
                                             reuse_bytes=65536) as b:
        for s in (a, b):
            s.prefill(list(range(64))*8 + [11])
        for frac in [1., .5, None]:
            plain, expected = measure(a, Tokens(), [1, 5, 3, 10], frac)
            row, got = measure(b, Tokens(), [1, 5, 3, 10], frac)
            np.testing.assert_array_equal(got, expected)
            assert row["pipeline"]["requests"] * b.cache.store.record_bytes == plain["read_bytes"]
            assert row["pipeline"]["hits"] > 0
            assert row["pipeline"]["reuse_bytes"] == 65536
            assert row["read_bytes"] < plain["read_bytes"]


def test_reuse_with_streamed_attention_fallback():
    model = small()
    opts = {**OPTS, "workspace_bytes": 32768}
    with Session(model, **opts) as a, Session(model, **opts, reuse_bytes=16384,
                                             lookahead=True) as b:
        for s in (a, b):
            s.prefill(list(range(32))*8 + [1])
        for i in [3, 4, 5]:
            x = np.asarray(a.step([i], decode=True))
            y = np.asarray(b.step([i], decode=True))
            np.testing.assert_array_equal(x, y)
        assert b.stream_calls and b.pipeline_stats()["hits"] >= 4


def test_speed_native_uses_resident_model_cache():
    from types import SimpleNamespace
    from ssd_kv.speed import run_trial

    class Tokens:
        eos_token_ids = set()

        @staticmethod
        def decode(ids):
            return str(ids[-1])

    model = small()
    args = SimpleNamespace(generate=4)
    prefix, question = list(range(32))*4, [23, 3, 1]
    row = run_trial(model, Tokens(), args, prefix, question, None)
    cache = model.make_cache()
    mx.eval(model(mx.array([prefix]), cache=cache))
    def choose(token):
        return mx.argmax(model(mx.array([[token]]), cache=cache)[0, -1]).item()
    expected = [choose(t) for t in question][-1:]
    for _ in range(args.generate):
        expected.append(choose(expected[-1]))
    assert row["profile"] == "mlx-native" and row["generated"] == expected
    assert row["generation_steps"] == args.generate
    assert row["writes"] == row["prefill_reads"] == row["generation_reads"] == 0
    assert row["question_bytes_per_step"] == row["question_calls_per_step"] == 0
    assert row["pipeline"] == {} and row["slots"] is None
    with pytest.raises(ValueError):
        run_trial(model, Tokens(), args, prefix*4, question, None)


def test_exact_lookahead_prefetches_whole_layer_without_changing_logits():
    model = small()
    opts = dict(OPTS, fraction=1.0)
    with Session(model, **opts) as ref, Session(model, **opts, lookahead=True) as out:
        ids = list(range(32))*8 + [1]*30
        for s in (out, ref):
            s.prefill(ids)
        for token in range(6):
            np.testing.assert_array_equal(np.asarray(ref.step([token], decode=True)),
                                          np.asarray(out.step([token], decode=True)))
            assert out.pipeline.pending is None
        stats = out.pipeline_stats()
        # More than one page per layer arrives ahead, and nothing is wasted.
        assert stats["useful"] > 6 * len(out.cache.positions)
        assert stats["wasted_bytes"] == 0
        assert out.cache.store.read_bytes == ref.cache.store.read_bytes


@pytest.mark.parametrize("fraction", [None, 0.5])
def test_predicted_reads_never_change_selection_or_logits(fraction):
    model = small()
    opts = dict(OPTS, fraction=fraction)
    with Session(model, **opts, lookahead=True, predictive=False) as ref, \
            Session(model, **opts, lookahead=True) as out:
        assert out.predictive and not ref.predictive
        ids = list(range(32))*8 + [1]*30
        for s in (out, ref):
            s.prefill(ids)
        for token in range(10):
            np.testing.assert_array_equal(np.asarray(ref.step([token], decode=True)),
                                          np.asarray(out.step([token], decode=True)))
            assert out.pipeline.pending is None and not out.pipeline.hints
        # Predictions are not recorded as selection decisions.
        if fraction is None:
            assert out.cache.index.decisions == ref.cache.index.decisions
        stats = out.pipeline_stats()
        assert stats["hinted_layers"] > 0
        # Every byte is either used by attention or reported as wasted.
        assert out.cache.store.read_bytes == (
            ref.cache.store.read_bytes - ref.pipeline_stats()["wasted_bytes"]
            + stats["wasted_bytes"])


@pytest.mark.parametrize("bits", [16, 8])
@pytest.mark.parametrize("fraction", [1.0, None])
def test_auto_reuse_follows_free_ram_and_stays_bit_identical(tmp_path, bits, fraction):
    # Free RAM rises, falls below zero and recovers while the context grows:
    # pages are admitted, evicted and read again, logits never change.
    from mlx_lm.models.llama import Model, ModelArgs
    mx.random.seed(7)
    m = Model(ModelArgs(model_type="llama", hidden_size=128, num_hidden_layers=2,
                        intermediate_size=256, num_attention_heads=2,
                        num_key_value_heads=1, rms_norm_eps=1e-5, vocab_size=128,
                        max_position_embeddings=512))
    m.set_dtype(mx.float16)
    m.eval()
    opts = dict(page_tokens=32, ram_bytes="auto", context_limit=512, directory=tmp_path,
                disk_bytes="auto", workspace_bytes="auto", lookahead=True,
                ssd_bits=bits, fraction=fraction)
    with Session(m, **opts) as ref, Session(m, **opts, reuse_bytes="auto") as out:
        row = out.pipeline.row
        free = iter([0, 10**9, 10**9, -(1 << 30), 0, 10**9] * 20)
        out.headroom = lambda: next(free)
        ids = list(range(32))*5 + [3]
        x, y = ref.prefill(ids), out.prefill(ids)
        for t in range(100):
            assert np.array_equal(np.asarray(x), np.asarray(y))
            x, y = ref.step([t % 50], decode=True), out.step([t % 50], decode=True)
            stats = out.pipeline_stats()
            assert stats["reuse_bytes"] <= max(stats["reuse_budget"], row)
        assert np.array_equal(np.asarray(x), np.asarray(y))
        assert stats["reuse_grown"] and stats["reuse_shrunk"] and stats["reuse_evicted"]
        assert stats["hits"] and out.cache.store.read_bytes < ref.cache.store.read_bytes
        assert out.fused_calls == ref.fused_calls and not out.stream_calls
        assert out.pipeline.inside == 0


def test_auto_reuse_resize_has_a_dead_band():
    with PagedKV(2, 1, 8, 32, 30000, 2**20, 1024, prefetch=True, fraction=1.0) as cache:
        pipe = DecodePipeline(cache, "auto", True)
        row, slack = pipe.row, 256 << 20
        pipe.resize(slack)                      # inside the band: unchanged
        assert pipe.slots == 0
        pipe.resize(slack + 3*row)
        assert pipe.slots == 3 and pipe.grown == 1
        pipe.resize(slack + 2*row)              # never shrinks while headroom >= 0
        assert pipe.slots == 3
        for layer in range(2):
            pipe.resident[layer] = {p: None for p in range(3)}
        pipe.resize(-1)                         # below zero: frees the slack too
        assert pipe.slots == 0 and pipe.evicted == 6 and pipe.held() == 0
        pipe.resize(10**15)                     # capped by the pages the context can have
        assert pipe.slots == cache.cold_count(1024)


def test_shared_prefix_keeps_resident_prefix_pages(tmp_path):
    m = small()
    opts = dict(page_tokens=32, ram_bytes="auto", context_limit=512, directory=tmp_path,
                disk_bytes="auto", workspace_bytes="auto", lookahead=True)
    from ssd_kv.prefix import SharedPrefix
    prefix = list(range(32))*6 + [1]
    with Session(m, **opts, reuse_bytes="auto") as s, Session(m, **opts) as ref:
        s.headroom = lambda: 10**12
        doc, other = SharedPrefix(s, prefix), SharedPrefix(ref, prefix)
        def run(d, session, tail):
            y = d.start(prefix + tail)
            out = [np.asarray(y)]
            for t in range(40):
                out.append(np.asarray(session.step([t], decode=True)))
            return np.stack(out)
        np.testing.assert_array_equal(run(doc, s, [5]), run(other, ref, [5]))
        first = s.cache.store.read_bytes
        doc.start(prefix)
        # Only the pages of the shared prefix survive the rewind.
        assert all(whole[2] == doc.cold for whole in s.pipeline.whole)
        assert not any(s.pipeline.resident)
        np.testing.assert_array_equal(run(doc, s, [9, 4]), run(other, ref, [9, 4]))
        assert s.cache.store.read_bytes - first < first


def test_auto_reuse_yields_to_kernel_memory_pressure(tmp_path, monkeypatch):
    # Available memory can stay high while macOS compresses and swaps other
    # programs: a warning releases half the resident pages, critical all.
    import types
    import psutil
    import ssd_kv.adapter as adapter
    m = small()
    opts = dict(page_tokens=32, ram_bytes="auto", context_limit=512, directory=tmp_path,
                disk_bytes="auto", workspace_bytes="auto", lookahead=True)
    level = [1]
    monkeypatch.setattr(adapter, "pressure_level", lambda: level[0])
    with Session(m, **opts) as ref, Session(m, **opts, reuse_bytes="auto") as out:
        total = psutil.virtual_memory().total
        monkeypatch.setattr(psutil, "virtual_memory",
                            lambda: types.SimpleNamespace(available=total, total=total))
        ids = list(range(32))*10 + [3]
        x, y = ref.prefill(ids), out.prefill(ids)
        held = []
        for t, l in enumerate([1]*4 + [2]*3 + [4] + [1]*4):
            level[0] = l
            x, y = ref.step([t], decode=True), out.step([t], decode=True)
            assert np.array_equal(np.asarray(x), np.asarray(y))
            held.append(out.pipeline.held())
        # Small pages: half minus the 256 MiB slack is already nothing.
        assert held[3] > 0 and held[4] < held[3] and held[7] == 0 and held[-1] > 0
        assert out.pipeline.shrunk and out.pipeline.grown >= 2 and not out.stream_calls


def test_pressure_takes_from_experts_before_kv_pages(tmp_path, monkeypatch):
    import types
    import psutil
    import ssd_kv.adapter as adapter

    class Experts:
        budget = cached = 64 << 30

        def resize(self, budget):
            self.budget = budget
            self.cached = min(self.cached, budget)

    m = small()
    m.expert_store = Experts()
    opts = dict(page_tokens=32, ram_bytes="auto", context_limit=512, directory=tmp_path,
                disk_bytes="auto", workspace_bytes=1 << 20, lookahead=True)
    level = [1]
    monkeypatch.setattr(adapter, "pressure_level", lambda: level[0])
    with Session(m, **opts, reuse_bytes="auto") as s:
        total = psutil.virtual_memory().total
        monkeypatch.setattr(psutil, "virtual_memory",
                            lambda: types.SimpleNamespace(available=s.margin, total=total))
        y = s.prefill(list(range(32))*8 + [3])
        for t in range(3):
            y = s.step([t], decode=True)
        held, experts = s.pipeline.held(), m.expert_store.cached
        assert held > 0
        level[0] = 2
        y = s.step([5], decode=True)
        # A quarter of what both hold goes back, all of it from the experts.
        assert s.pipeline.held() == held
        assert m.expert_store.budget == experts - (held + experts) // 4
        level[0] = 4
        y = s.step([6], decode=True)
        assert m.expert_store.budget == adapter.EXPERT_FLOOR and s.pipeline.held() == 0

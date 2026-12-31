"""Dory with small random weights: the unrolled layers against the published
graph written the slow way, and the engine around them."""
import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from ssd_kv import dory
from ssd_kv.adapter import Session
from ssd_kv.conversation import Conversation

SMALL = dict(SIZE=64, HEADS=4, KV_HEADS=2, HEAD=16, VALUES=4, KEYS=2, VALUE=16, KEY=32, CLOSING=16)
KINDS = ["linear_attention", "mlp", "full_attention", "mlp",
         "linear_attention", "mlp", "full_attention", "mlp", "linear_attention",
         "mlp", "linear_attention", "mlp", "full_attention", "mlp"]
LOOP = [4, 9]
VOCAB, WIDE = 97, 128


@pytest.fixture
def tensors(monkeypatch):
    for name, value in SMALL.items():
        monkeypatch.setattr(dory, name, value)
    r = np.random.default_rng(3)
    s, c, vd, kd = 64, 16, 4*16, 2*32
    t = {}

    def add(name, *shape, scale=None, dtype=mx.float16):
        scale = shape[-1] ** -.5 if scale is None else scale
        t[name] = mx.array(r.normal(0, scale, shape).astype(np.float32)).astype(dtype)

    def head(name, out, size=c):
        add(name + ".weight", out, size, scale=.1)
        add(name + ".bias", out, scale=.1)

    def ones(name, size):
        t[name] = mx.array(r.uniform(.8, 1.2, size).astype(np.float32)).astype(mx.float16)
    for i, kind in enumerate(KINDS):
        at = f"model.layers.{i}."
        ones(at + "norm.weight", s)
        if kind == "mlp":
            add(at + "mixer.up_proj.weight", WIDE, s)
            add(at + "mixer.down_proj.weight", s, WIDE)
        elif kind == "full_attention":
            for p, h in (("q", 4), ("k", 2), ("v", 2)):
                add(at + f"mixer.{p}_proj.weight", h*16, s)
            add(at + "mixer.o_proj.weight", s, 4*16)
        else:
            for p, n in (("q", kd), ("k", 3*kd), ("v", 3*vd), ("z", vd), ("a", 4), ("b", 12)):
                add(at + f"mixer.{p}_proj.weight", n, s)
            add(at + "mixer.out_proj.weight", s, vd)
            add(at + "mixer.conv1d.weight", 3*vd + 4*kd, 4, 1, scale=.5)
            add(at + "mixer.A_log", 4, scale=.5, dtype=mx.float32)
            add(at + "mixer.dt_bias", 4, scale=.5, dtype=mx.float32)
            ones(at + "mixer.norm.weight", vd)
        if i >= LOOP[0]:
            for h in ("gamma_head", "beta_head", "gate_head"):
                head(at + "loop_conditioning." + h, s)
            head(at + "loop_conditioning.adapter_gate", 8)
            add(at + "loop_conditioning.down_proj.weight", 8, s)
            add(at + "loop_conditioning.up_proj.weight", s, 8)
    head("model.loop_conditioner.mlp.0", c, 2*c)
    head("model.loop_conditioner.mlp.2", c)
    for h in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
        head("model.loop_seam." + h, s)
    ones("model.loop_seam.entry_norm.weight", s)
    head("model.state_update.proj", s, s)
    add("model.state_update.base_alpha_raw", s, scale=.5)
    add("model.embed_tokens.weight", VOCAB, s, scale=1)
    add("lm_head.weight", VOCAB, s)
    ones("model.norm_f.weight", s)
    return t


SPEC = dict(bits=16, kinds=KINDS, loop=LOOP, context=4096)


def build(tensors, loops):
    return dory.Dory(dict(tensors), SPEC, loops)


def slow(t, ids, loops):
    """llm_graph of llama.cpp's dory2.cpp, one token at a time, in float64."""
    t = {k: np.asarray(v.astype(mx.float32)).astype(np.float64) for k, v in t.items()}
    sig, soft, silu = lambda x: 1/(1+np.exp(-x)), lambda x: np.log1p(np.exp(x)), lambda x: x/(1+np.exp(-x))
    rms = lambda x: x/np.sqrt((x*x).mean(-1, keepdims=True)+1e-5)
    lin = lambda n, x: x @ t[n+".weight"].T + t.get(n+".bias", 0)
    n = len(ids)

    def condition(progress, budget):
        f = np.exp(-np.log(100)/8*np.arange(8))*100
        x = np.concatenate([g(v*f) for v in (progress, budget) for g in (np.cos, np.sin)])
        return lin("model.loop_conditioner.mlp.2", silu(lin("model.loop_conditioner.mlp.0", x)))

    def product(at, x):
        vd, kd = 64, 64
        mixed = np.concatenate([lin(at+p, x) for p in ("v_proj", "k_proj", "q_proj")], -1)
        padded = np.concatenate([np.zeros((3, mixed.shape[1])), mixed])
        w = t[at+"conv1d.weight"][..., 0]
        mixed = silu(np.stack([(padded[i:i+4].T*w).sum(1) for i in range(n)]))
        out = np.zeros((n, vd))
        state = np.zeros((4, 16, 32))
        unit = lambda y: y/np.sqrt((y*y).sum(-1, keepdims=True)+1e-6)
        for i in range(n):
            v = mixed[i, :3*vd].reshape(3, 4, 16)
            k = np.repeat(unit(mixed[i, 3*vd:3*(vd+kd)].reshape(3, 2, 32)), 2, 1)
            q = np.repeat(unit(mixed[i, 3*(vd+kd):].reshape(2, 32)), 2, 0)
            keep = np.exp(-np.exp(t[at+"A_log"])*soft(lin(at+"a_proj", x[i])+t[at+"dt_bias"]))
            beta = sig(lin(at+"b_proj", x[i])).reshape(3, 4)
            state = state*keep[:, None, None]
            for m in range(3):
                error = v[m]-np.einsum("hvk,hk->hv", state, k[m])
                state = state+beta[m][:, None, None]*error[:, :, None]*k[m][:, None]
            out[i] = np.einsum("hvk,hk->hv", state, q).ravel()*32**-.5     # as the gated delta kernels
        out = out*silu(lin(at+"z_proj", x))
        return lin(at+"out_proj", rms(out.reshape(n, 2, -1)).reshape(n, vd)*t[at+"norm.weight"])

    def layer(i, h, c):
        at = f"model.layers.{i}."
        x = rms(h)*t[at+"norm.weight"]
        gate = 1
        if c is not None:
            a = at+"loop_conditioning."
            x = x*(1+lin(a+"gamma_head", c))+lin(a+"beta_head", c)
            x = x+lin(a+"up_proj", lin(a+"down_proj", x)*lin(a+"adapter_gate", c))
            gate = 1+lin(a+"gate_head", c)
        at += "mixer."
        if KINDS[i] == "mlp":
            y = lin(at+"down_proj", np.maximum(lin(at+"up_proj", x), 0)**2)
        elif KINDS[i] == "full_attention":
            q, k, v = (lin(at+p+"_proj", x).reshape(n, m, 16).swapaxes(0, 1) for p, m in (("q", 4), ("k", 2), ("v", 2)))
            k, v = np.repeat(k, 2, 0), np.repeat(v, 2, 0)
            s = q @ k.swapaxes(1, 2)/4+np.triu(np.full((n, n), -np.inf), 1)
            s = np.exp(s-s.max(-1, keepdims=True))
            y = lin(at+"o_proj", (s/s.sum(-1, keepdims=True) @ v).swapaxes(0, 1).reshape(n, -1))
        else:
            y = product(at, x)
        return h+y*gate

    h = t["model.embed_tokens.weight"][ids]
    cs = [condition((j+1)/loops, loops/4) for j in range(loops)]
    for i in range(LOOP[0]):
        h = layer(i, h, None)
    first = state = h
    for j, c in enumerate(cs):
        start = state+first
        x = start
        s = "model.loop_seam."
        if j:
            x = rms(start)*t[s+"entry_norm.weight"]*(1+lin(s+"entry_gamma", c))+lin(s+"entry_beta", c)+first*lin(s+"input_mix", c)
        for i in range(*LOOP):
            x = layer(i, x, c)
        new = state+sig(lin("model.state_update.proj", start))*soft(t["model.state_update.base_alpha_raw"])*(x-state)
        state = state+(new-state)*(lin(s+"exit_gate", c)+(j == 0))
    h = state
    for i in range(LOOP[1], len(KINDS)):
        h = layer(i, h, cs[-1])
    return lin("lm_head", rms(h)*t["model.norm_f.weight"])


IDS = np.random.default_rng(5).integers(0, VOCAB, 700).tolist()


@pytest.mark.parametrize("loops", (1, 2, 4))
def test_the_unrolled_layers_follow_the_published_graph(tensors, loops):
    model = build(tensors, loops)
    assert len(model.layers) == 2 + 3*loops + 2
    h = model.model.embed_tokens(mx.array([IDS[:23]]))
    for layer in model.layers:
        h = layer(h, mask=None if layer.is_linear else "causal")
    got = np.asarray(model.lm_head(model.model.norm(h))[0].astype(mx.float32))
    want = slow(tensors, IDS[:23], loops)
    assert np.abs(got-want).max() < .02*np.abs(want).max()


def session(model, **options):
    # Little RAM: the pages have to go through the file.
    return Session(model, **{**dict(page_tokens=16, ram_bytes=48 << 10, disk_bytes=1 << 26), **options})


def test_words_one_by_one_and_together(tensors):
    model = build(tensors, 2)
    want = slow(tensors, IDS[:60], 2)
    with session(model, workspace_bytes=1 << 26) as s:
        assert s.cache.store.layers == 1 + 2 + 1       # a KV for each loop
        near = lambda y, row: np.abs(np.asarray(y)-want[row]).max() < .03*np.abs(want).max()
        assert near(s.prefill(IDS[:50]), 49)
        for i in range(50, 60):
            assert near(s.step([IDS[i]], decode=True), i)


def test_a_prompt_through_the_disk_has_the_same_bits(tensors):
    model = build(tensors, 2)
    with session(model, workspace_bytes=1 << 26) as a, session(model, workspace_bytes=200 << 10, spill_hidden=True) as b:
        a.tile = b.tile = 64
        x, y = a.prefill(IDS), b.prefill(IDS)
        assert b.hidden_writes > 0
        assert mx.array_equal(x, y)


def test_a_chat_goes_on_and_back_and_copies_change_nothing(tensors):
    model = build(tensors, 2)
    text = IDS[:40]*4
    out = []
    for drafts in (True, False):
        with session(model, workspace_bytes=1 << 26) as s:
            c = Conversation(s)
            c.prompt(text)
            first = list(c.generate(30, drafts=drafts))
            c.prompt(text + first + IDS[:9])
            again = list(c.generate(12, drafts=drafts))
            c.prompt(text)      # the first question again: back to its saved point
            assert list(c.generate(30, drafts=drafts)) == first
            out.append((first, again))
    assert out[0] == out[1]


def test_only_the_published_shape_is_converted(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="llama", layer_types=[])))
    with pytest.raises(ValueError, match="Dory2.0"):
        dory.convert(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("loops", (1, 2, 3, 4))
def test_the_server_leaves_room_for_every_number_of_loops(loops):
    from ssd_kv.cache import PagedKV
    from ssd_kv.server import PAGES
    page, ram = PAGES["dory"]
    PagedKV(3 + 3*loops, 8, 128, context=262144, page_tokens=page, ram_bytes=ram << 20, disk_bytes=1 << 40).close()


def test_states_cut_back_to_the_right_tokens(tensors):
    model = build(tensors, 2)
    with session(model) as a, session(model) as b:
        for s in (a, b):
            s.prefill(IDS[:40])
        model.watch()
        a.step(IDS[40:48], readout="all", pipelined=True)
        model.cut(3)
        # The same three tokens in a pass of the same length: only what is beyond differs.
        model.watch()
        b.step(IDS[40:43] + IDS[90:95], readout="all", pipelined=True)
        model.cut(3)
        for i, state in a.recurrent.items():
            for x, y in zip(state.cache, b.recurrent[i].cache):
                assert np.array_equal(np.asarray(x), np.asarray(y))
        assert model.w.trace is None


@pytest.mark.parametrize("loops", (2, 4))
def test_draft_from_the_states_of_the_model_changes_no_token(tensors, monkeypatch, loops):
    """The draft here is the model with one loop, sure of everything."""
    from ssd_kv.conversation import Conversation
    from ssd_kv.dory import Draft
    from ssd_kv.speculative import LookupSpeculator
    monkeypatch.setattr(LookupSpeculator, "_learn", lambda *a: None)     # it never pays on a model this small
    out = {}
    for name in ("alone", "drafted"):
        model = build(tensors, loops)
        if name == "drafted":
            model.draft = Draft.__new__(Draft)
            model.draft.model, model.draft.ENOUGH = build(tensors, 1), 0.
        with session(model, workspace_bytes=1 << 26, reuse_bytes="auto", lookahead=True) as s:
            s.pipeline.slack = 0
            monkeypatch.setattr(s, "headroom", lambda incoming=1: (1 << 30) - s.pipeline.held())
            c, got = Conversation(s), []
            for prompt in (IDS[:90], IDS[:90] + IDS[200:230], IDS[:90]):
                c.prompt(prompt)
                got.append(list(c.generate(60, drafts=name == "drafted")))
            out[name] = got
            if name == "drafted":
                assert c.speculation["drafted"] > 20
                assert c.speculation["replay"] == 0
    assert out["alone"] == out["drafted"]


def test_drawn_answers_do_not_depend_on_the_proposals(tensors, monkeypatch):
    """Temperature above 0: each token has its own noise, so for a seed the
    answer is the same with and without the draft, unless the rounding of a
    pass over many tokens tips a draw that was nearly even."""
    from mlx_lm.sample_utils import make_sampler
    from ssd_kv.dory import Draft
    from ssd_kv.speculative import Drawn, LookupSpeculator
    monkeypatch.setattr(LookupSpeculator, "_learn", lambda *a: None)
    out = {}
    for drafts in (False, True):
        model = build(tensors, 2)
        model.draft = Draft.__new__(Draft)
        model.draft.model, model.draft.ENOUGH = build(tensors, 1), 0.
        with session(model, workspace_bytes=1 << 26, reuse_bytes="auto", lookahead=True) as s:
            s.pipeline.slack = 0
            monkeypatch.setattr(s, "headroom", lambda incoming=1: (1 << 30) - s.pipeline.held())
            c, got = Conversation(s), []
            for seed in (1, 2, 3, 4, 5, 1):
                c.prompt(IDS[:90])
                got.append(list(c.generate(60, drafts=drafts, pick=Drawn(make_sampler(.8), seed))))
            out[drafts] = got
            if drafts:
                assert c.speculation["accepted"] > 5
    assert sum(a == b for a, b in zip(out[False], out[True])) >= 4
    for answers in out.values():
        assert answers[0] == answers[-1] != answers[1]

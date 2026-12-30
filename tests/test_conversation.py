"""Multi-turn reuse: same pieces in the same order give the same bits."""
import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.adapter import Session
from ssd_kv.conversation import Conversation
from ssd_kv.prefix import SharedPrefix
from test_adapter import small


def hybrid():
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    mx.random.seed(18)
    m = TextModel(TextModelArgs(model_type="qwen3_5", hidden_size=128, intermediate_size=256,
                                num_hidden_layers=4, full_attention_interval=2,
                                num_attention_heads=2, num_key_value_heads=1, head_dim=64,
                                linear_num_value_heads=2, linear_num_key_heads=1,
                                linear_key_head_dim=128, linear_value_head_dim=128,
                                vocab_size=256, max_position_embeddings=512))
    m.set_dtype(mx.float16)
    m.eval()
    return m


def opts(tmp_path, **extra):
    return dict(page_tokens=32, ram_bytes="auto", context_limit=512, directory=tmp_path,
                disk_bytes="auto", workspace_bytes="auto", lookahead=True,
                reuse_bytes="auto", **extra)


def replay(model, o, pieces):
    """Reference: a fresh session that runs the same pieces in order."""
    out = []
    with Session(model, **o) as s:
        for i, piece in enumerate(pieces):
            y = (s.prefill(piece) if i == 0 or len(piece) > 1
                 else s.step(piece, decode=True))
            out.append(np.asarray(y))
    return out


def generate(conv, logits, n):
    tokens = []
    for _ in range(n):
        t = int(mx.argmax(logits).item())
        tokens.append(t)
        logits = conv.step(t)
    return tokens, logits


@pytest.mark.parametrize("make", [small, hybrid])
def test_turns_continue_in_place_and_resume_after_rewrites(tmp_path, make):
    m = make()
    o = opts(tmp_path)
    first = list(range(40)) * 3                      # 120 tokens, crosses pages
    with Session(m, **o) as s:
        conv = Conversation(s)
        y1 = conv.prompt(first)
        answer, y = generate(conv, y1, 12)
        # Turn 2 sends the whole history: answer included, nothing recomputed.
        second = first + answer + [7, 8, 9] * 15
        y2 = conv.prompt(second)
        assert conv.reused == len(first) + len(answer)
        expected = replay(m, o, [first, *[[t] for t in answer], [7, 8, 9] * 15])
        assert np.array_equal(np.asarray(y1), expected[0])
        assert np.array_equal(np.asarray(y2), expected[-1])
        # The client re-rendered the earlier answer: resume from the end of
        # turn 1's prompt, compute only the rest.
        rewritten = first + [3] * 50
        before = conv.reused
        y3 = conv.prompt(rewritten)
        assert conv.reused - before == len(first)
        assert np.array_equal(np.asarray(y3), replay(m, o, [first, [3] * 50])[-1])
        # A different conversation falls back to the empty state.
        other = list(range(90, 10, -1))
        assert np.array_equal(np.asarray(conv.prompt(other)), replay(m, o, [other])[0])
        # Asking again for the same prompt returns its logits without work.
        computed = conv.computed
        assert np.array_equal(np.asarray(conv.prompt(other)), replay(m, o, [other])[0])
        assert conv.computed == computed


def test_document_start_and_points_are_bounded(tmp_path):
    m = small()
    o = opts(tmp_path)
    doc_ids = list(range(64)) * 3
    with Session(m, **o) as s:
        doc = SharedPrefix(s, doc_ids)
        conv = Conversation(s, start=doc, keep=2)
        history = list(doc_ids)
        y = None
        for turn in range(4):
            history += [turn + 1] * 20
            y = conv.prompt(history)
            answer, y = generate(conv, y, 5)
            history += answer
            assert len(conv.points) <= 3 and conv.points[0] is doc
        with pytest.raises(ValueError, match="non continua"):
            conv.prompt([1, 2, 3])
        # Back to the document alone, then a new question: as a fresh branch.
        y = conv.prompt(doc_ids + [42] * 10)
        with Session(m, **o) as ref:
            ref_doc = SharedPrefix(ref, doc_ids)
            assert np.array_equal(np.asarray(y), np.asarray(ref_doc.start(doc_ids + [42] * 10)))


def test_match_counts_the_longest_saved_point(tmp_path):
    with Session(small(), **opts(tmp_path)) as s:
        conv = Conversation(s)
        first = list(range(40)) * 2
        conv.prompt(first)
        conv.prompt(first + [5] * 20)
        conv.prompt(first + [5] * 20 + [6] * 20)
        assert conv.match(first + [5] * 20 + [7] * 9) == len(first) + 20
        assert conv.match(first + [8] * 9) == len(first)
        assert conv.match([9] * 9) == 0


def test_mark_saves_the_point_the_next_request_shares(tmp_path):
    m = small()
    o = opts(tmp_path)
    history, opening = list(range(30, 90)), [5, 6, 7]
    with Session(m, **o) as s:
        conv = Conversation(s)
        y1 = conv.prompt(history + opening, mark=len(history))
        # Next request: same history, the answer re-rendered without the opening.
        y2 = conv.prompt(history + [9] * 40)
        assert conv.reused == len(history)
    assert np.array_equal(np.asarray(y1), replay(m, o, [history, opening])[-1])
    assert np.array_equal(np.asarray(y2), replay(m, o, [history, [9] * 40])[-1])


@pytest.mark.parametrize("make", [small, hybrid])
def test_drafts_from_the_conversation_give_the_same_tokens(make, tmp_path):
    """Repeated text is proposed and verified: same tokens, same state."""
    model = make()
    base = [(7 * i) % 120 for i in range(40)]
    prompt = base + [121, 122] + base + [121] + base[:9]
    for ids in (prompt, [3, 5, 9] * 12):
        with Session(model, **opts(tmp_path)) as s:
            c = Conversation(s)
            y, plain = c.prompt(ids), []
            for _ in range(70):
                plain.append(mx.argmax(y).item())
                y = c.step(plain[-1])
            follow = c.prompt(ids + plain[:50] + [1, 2, 3])
            expected = mx.argmax(follow).item()
        with Session(model, **opts(tmp_path)) as s:
            c = Conversation(s)
            c.prompt(ids)
            assert list(c.generate(70)) == plain
            assert c.tokens == ids + plain[:69] and s.cache.positions[0] == len(c.tokens)
            # The answer becomes history, as an agent sends it back.
            again = c.prompt(ids + plain[:69] + [1, 2, 3])
            assert c.reused >= len(ids) + 69 and mx.all(mx.isfinite(again)).item()
        with Session(model, **opts(tmp_path)) as s:
            c = Conversation(s)
            c.prompt(ids)
            g = c.generate(70)
            assert [next(g) for _ in range(30)] == plain[:30]
            g.close()     # client gone in the middle of an accepted run
            assert c.tokens[:len(ids) + 29] == ids + plain[:29]
            assert s.cache.positions[0] == len(c.tokens)
            assert mx.argmax(c.prompt(ids + plain[:50] + [1, 2, 3])).item() == expected


@pytest.mark.parametrize("make", [small, hybrid])
def test_right_and_wrong_proposals_never_change_the_answer(make, tmp_path):
    from ssd_kv.speculative import LookupSpeculator
    model, ids = make(), [(7 * i) % 120 for i in range(50)]
    with Session(model, **opts(tmp_path)) as s:
        c = Conversation(s)
        y, plain = c.prompt(ids), []
        for _ in range(70):
            plain.append(mx.argmax(y).item())
            y = c.step(plain[-1])
    wrong = [t if i % 9 else (t + 1) % 120 for i, t in enumerate(plain)]
    for source in (plain, wrong):
        with Session(model, **opts(tmp_path)) as s:
            c = Conversation(s)
            y = c.prompt(ids)
            spec = LookupSpeculator(s, source + ids, adaptive=False)
            assert spec.generate(y, 70) == plain and spec.fed == plain[:69]
            assert spec.stats["accepted"] > 20
            assert (spec.stats["accepted"] < spec.stats["drafted"]) or source is plain


def test_drafts_stop_at_the_end_of_the_answer(tmp_path):
    ids = [3, 5, 9] * 12
    with Session(small(), **opts(tmp_path)) as s:
        c = Conversation(s)
        y, plain = c.prompt(ids), []
        for _ in range(60):
            plain.append(mx.argmax(y).item())
            y = c.step(plain[-1])
    stop = plain[25]
    with Session(small(), **opts(tmp_path)) as s:
        c = Conversation(s)
        c.prompt(ids)
        assert list(c.generate(60, {stop})) == plain[:plain.index(stop)]
        assert stop not in c.tokens[len(ids):]


def test_resume_points_share_the_numbers_of_their_tokens(tmp_path):
    """A request arrives as text: its tokens are new objects every time."""
    class Token(int):       # Python shares the small numbers by itself
        pass
    with Session(small(), **opts(tmp_path)) as s:
        conv = Conversation(s)
        anew = lambda n: [Token(i % 40) for i in range(n)]
        conv.prompt(anew(60))
        conv.prompt(anew(69))
        a, b = conv.points[-2:]
        assert len(a.ids) == 60 and all(x is y for x, y in zip(a.ids, b.ids))

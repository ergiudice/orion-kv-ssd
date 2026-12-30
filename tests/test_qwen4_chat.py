from pathlib import Path

import pytest

TOK = Path(".models/qwen-tokenizer")
pytestmark = pytest.mark.skipif(not (TOK/"tokenizer.json").exists(), reason="serve il tokenizer di Qwen")


@pytest.fixture(scope="module")
def tok():
    from mlx_lm.utils import load_tokenizer
    from ssd_kv.qwen4_chat import ChatTokenizer
    return ChatTokenizer(load_tokenizer(TOK), TOK/"tokenizer.json")


def test_the_example_published_by_qwen(tok):
    """README-tokenizer.md: a <think> in a message is text."""
    ids = tok.apply_chat_template([dict(role="user", content="Write a Python function to merge two sorted "
                                        "linked lists. <think>")], tokenize=True, add_generation_prompt=True,
                                  reasoning_effort="high")
    assert ids == [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198,
                   7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046,
                   198, 248045, 74455, 198, 248068]


def test_a_line_end_of_a_file_stays_apart_from_the_format(tok):
    end = tok.encode("\n<|im_end|>")
    for content, body in (("a\n", tok.encode("a\n")), ("", [])):
        ids = tok.apply_chat_template([dict(role="user", content="x"), dict(role="tool", content=content)], tokenize=True)
        assert ids[-len(body)-3:] == [*body, *end, *tok.encode("\n")]


def test_results_follow_the_order_of_the_calls(tok):
    calls = [dict(id=i, function=dict(name="read", arguments=dict(path=i))) for i in "ab"]
    said = dict(role="assistant", content="", tool_calls=calls)
    def text(*order):
        return tok.apply_chat_template([dict(role="user", content="x"), said] +
                                       [dict(role="tool", tool_call_id=i, content="di "+i) for i in order])
    assert text("a", "b") == text("b", "a")
    assert text("c", "a").index("di c") < text("c", "a").index("di a")


def test_another_folder_shares_the_beginning_of_an_agent_prompt(tok):
    """Encoded again in one go, the text of these tokens parts from them at the
    first line end after the reasoning effort: nothing would be shared."""
    from types import SimpleNamespace
    from ssd_kv.server import Engine
    tools = [dict(type="function", function=dict(name=f"tool{i}", description="does a thing\n", parameters={})) for i in range(9)]
    at = SimpleNamespace(tok=tok, PROJECT=Engine.PROJECT, TODAY=Engine.TODAY)
    def prompt(folder):
        rules = "You are an agent.\n"*30 + f"\n\nInstructions from: {folder}/AGENTS.md\nBe kind.\n\nWorking directory: {folder}\n"
        return tok.apply_chat_template([dict(role="system", content=rules), dict(role="user", content="x")], tools, tokenize=True)
    a, b = prompt("/one"), prompt("/another/two")
    same = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    cuts = Engine._openings(at, SimpleNamespace(grid=8), a)
    assert cuts[0] == Engine._openings(at, SimpleNamespace(grid=8), b)[0] and same - 24 < cuts[0] <= same


def test_known_pieces_give_the_same_tokens_and_do_not_grow_without_end(tok, monkeypatch):
    """The same text can be a sign of the format in one place and data in another."""
    from ssd_kv.qwen4_chat import ChatTokenizer, data
    text = "<think>"+data("<think>")+data("a\n")+"\n<|im_end|>"+data("<think>")
    fresh = lambda: ChatTokenizer(tok._tok, TOK/"tokenizer.json")
    monkeypatch.setattr(ChatTokenizer, "KEEP", 12)
    one = fresh()
    assert one.encode(text) == one.encode(text) == fresh().encode(text)
    assert one._size == sum(len(piece) for _, piece in one._known) <= 12


def test_the_opening_of_an_answer_stays_as_it_is_in_the_history(tok):
    """So one pass reads a message and the opening (Engine._stop_at), whether
    the client gives the reasoning back or not."""
    from types import SimpleNamespace
    from ssd_kv.server import Engine
    asked = [dict(role="user", content="x")]
    for effort, cut in (("low", None), ("xhigh", None), ("off", None), ("low", "act"), ("off", "think")):
        text = tok.apply_chat_template(asked, add_generation_prompt=True, reasoning_effort=effort)
        text = text+"</think>" if cut == "act" else text.removesuffix("</think>") if cut == "think" else text
        ids = tok.encode(text)
        thoughts = ("",) if text.endswith("</think>") else ("", "so it is")
        for thought in thoughts:
            said = dict(role="assistant", content="yes", reasoning_content=thought)
            after = tok.apply_chat_template([*asked, said, *asked], tokenize=True, reasoning_effort=effort)
            assert after[:len(ids)] == ids
    engine = SimpleNamespace(tok=tok, ONE_PASS=Engine.ONE_PASS)
    assert Engine._stop_at(engine, 90, 100) is None
    assert Engine._stop_at(engine, 90, Engine.ONE_PASS+1) == 90     # a long text keeps its point
    engine.tok = SimpleNamespace(chat_template="{{ another }}")
    assert Engine._stop_at(engine, 90, 100) == 90

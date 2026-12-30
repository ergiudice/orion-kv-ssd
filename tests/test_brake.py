"""A reasoning that goes round in circles is closed, any other is untouched."""
import random

import pytest

from ssd_kv.brake import Brake
from ssd_kv.conversation import Conversation
from test_conversation import hybrid, opts
from ssd_kv.adapter import Session

END, CALL = 900, 901


def feed(brake, tokens):
    return next((i + 1 for i, t in enumerate(tokens) if brake.add(t)), None)


def test_only_a_loop_or_a_full_limit_closes_the_reasoning():
    text = random.Random(1).choices(range(800), k=3000)
    assert feed(Brake(8192, [END], [END]), text) is None
    b = Brake(8192, [END], [END])
    at = feed(b, text[:600] + text[500:600] * 20)
    assert b.why == "loop" and 600 < at < 1300
    b = Brake(4096, [END], [END])
    assert feed(b, random.Random(2).choices(range(800), k=4000)) == 4096 - 1024 - 1 and b.why == "room"
    b = Brake(8192, [END], [END], budget=100)
    assert feed(b, text) == 100 and b.why == "budget"
    for end in (END, CALL):     # the answer, or a call, may repeat as much as it likes
        assert feed(Brake(8192, [END], [END, CALL]), text[:50] + [end] + text[:100] * 60) is None


@pytest.mark.parametrize("drafts", (True, False))
@pytest.mark.parametrize("budget", (1, 7, 20))
def test_the_answer_goes_on_from_the_closed_reasoning(tmp_path, drafts, budget):
    model, prompt = hybrid(), [5, 9, 5, 9, 7, 5, 9, 5, 9, 7, 3]
    conv = lambda: Conversation(Session(model, **opts(tmp_path)))
    c = conv()
    c.prompt(prompt)
    plain = list(c.generate(60, drafts=drafts))
    c, b = conv(), Brake(1000, [11, 12, 13], [END], budget=budget)
    c.prompt(prompt)
    out = list(c.generate(60, drafts=drafts, brake=b))
    cut = next(i for i in range(len(out)) if out[i:i+3] == [11, 12, 13])
    assert out[:cut] == plain[:cut] and budget <= cut < budget + 40 and len(out) == 60
    assert c.tokens == (prompt + out)[:len(c.tokens)]
    again = conv()              # the same text, read by a session that never closed anything
    again.prompt(prompt + out[:cut+3])
    assert list(again.generate(60 - cut - 3, drafts=drafts)) == out[cut+3:]
    c = conv()                  # never due: the plain answer
    c.prompt(prompt)
    assert list(c.generate(60, drafts=drafts, brake=Brake(8192, [11], [END]))) == plain


def test_the_server_closes_the_reasoning_and_says_why(tmp_path):
    from ssd_kv.server import Engine, RequestError
    from test_adapter import small
    from test_server import CharTokenizer

    class Thinker(CharTokenizer):
        think_start, think_end, tool_call_start = "<", ">", "{"     # one token each, as in Qwen

        def apply_chat_template(self, *a, **k):
            return super().apply_chat_template(*a, **k) + "<"

    model, body = small(), dict(messages=[dict(role="user", content="hello there")])

    def answer(brake=True, **extra):
        engine = Engine(lambda: Session(model, **opts(tmp_path)), Thinker(), 512, "t", brake=brake)
        try:
            ids = engine.render(dict(body, **extra))[0]
            return list(engine.generate(ids, 60, dict(body, **extra))), engine.braked
        finally:
            engine.close()

    close = CharTokenizer().encode("\n>\n\n")
    plain, why = answer(brake=False)
    assert why is None and len(plain) == 60
    cut, why = answer(brake=False, thinking_token_budget=5)      # the client asks for it
    at = next(i for i in range(len(cut)) if cut[i:i+4] == close)
    assert why == "budget" and 5 <= at and cut[:at] == plain[:at] and len(cut) == 60
    kept, why = answer()                                         # only when room for the answer runs out
    assert why == "room" and kept[:20] == plain[:20] and len(kept) == 60
    with pytest.raises(RequestError):
        answer(thinking_token_budget=-1)

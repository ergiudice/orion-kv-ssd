"""Muse-Glimmer's message format, with the real tokenizer when it is present."""
import json
from pathlib import Path

import pytest

from ssd_kv.glimmer_chat import GlimmerStream, GlimmerTokenizer
from ssd_kv.server import parse_tools

HOME = Path(".models/glimmer-tokenizer")
pytestmark = pytest.mark.skipif(not (HOME / "tokenizer.json").exists(), reason="tokenizer locale")


@pytest.fixture(scope="module")
def tok():
    from mlx_lm.utils import load_tokenizer
    return GlimmerTokenizer(load_tokenizer(HOME))


def read(tok, text):
    s, out, tools = GlimmerStream(tok), {}, []
    events = [e for t in tok.encode(text, add_special_tokens=False) for e in s.add(t)] + s.close()
    for kind, value in events:
        if kind == "tool":
            tools.append(value)
        else:
            out[kind] = out.get(kind, "") + value
    return out, tools


def test_recipients_split_reasoning_answer_and_tools(tok):
    call = ('<atem:function_calls>\n<atem:invoke name="read">\n<atem:parameter name="path">a "b".txt'
            '</atem:parameter>\n<atem:parameter name="limit">5</atem:parameter>\n</atem:invoke>\n'
            '</atem:function_calls>')
    out, tools = read(tok, " to=self<|message|>Penso: 17×3 è 51 🚲<|eom|><|start|>assistant to=commentary"
                      "<|message|>Leggo il file.<|eom|><|start|>assistant to=read<|message|>" + call)
    assert out == {"reasoning": "Penso: 17×3 è 51 🚲", "content": "Leggo il file."}
    schema = [dict(type="function", function=dict(name="read", parameters=dict(
        type="object", properties=dict(path=dict(type="string"), limit=dict(type="integer")))))]
    parsed, = parse_tools(tok, tools, schema)
    assert parsed["function"]["name"] == "read"
    assert json.loads(parsed["function"]["arguments"])["limit"] == 5
    assert read(tok, " to=user<|message|>51") == ({"content": "51"}, [])
    # Cut by the token limit inside a header or a call: nothing leaks as answer.
    assert read(tok, " to=se") == ({}, [])
    assert parse_tools(tok, read(tok, " to=read<|message|><atem:function_calls>\n<atem:inv")[1], schema) == []


def test_history_renders_as_a_continuation(tok):
    ask = [dict(role="user", content="Ciao")]
    one = tok.apply_chat_template(ask, tokenize=False, add_generation_prompt=False, current_date="2026-12-22")
    two = tok.apply_chat_template(ask + [dict(role="assistant", content="Salve"), dict(role="user", content="E poi?")],
                                  tokenize=False, add_generation_prompt=True, current_date="2026-12-22")
    assert two.startswith(one) and "Reasoning strength: 8" in one

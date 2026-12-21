"""Selection invariants run without optional weights or MLX."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ssd_kv import semantic
from ssd_kv.turn_memory import TurnMemory


@pytest.fixture
def memory():
    archive = TurnMemory(semantic=True)
    try:
        yield archive
    finally:
        archive.close()
        assert not archive.path.exists()


def populate(memory, texts, size=10):
    for i, text in enumerate(texts, 1):
        memory.add(text, "Va bene", [i] * size)


def test_full_even_above_4096_and_after_contraction(memory, monkeypatch):
    populate(memory, ["inizio", "uno", "due", "tre", "fine"], size=1000)
    monkeypatch.setattr(semantic, "recall", lambda *_: pytest.fail("unnecessary inference"))
    assert memory.select("prova", 5000).mode == "full"
    assert memory.select("prova", 5000, active=[1, 5]).turns == [1, 2, 3, 4, 5]
    for q in ["Riassumi tutto", "E quello di prima?", "?"]:
        with pytest.raises(BufferError):
            memory.select(q, 4000)


def test_semantic_union_order_and_reuse(memory, monkeypatch):
    populate(memory, ["inizio", "L’automobile è parcheggiata nel garage.",
                      "usa sempre italiano", "sole", "mare", "luna", "stelle", "fine"])
    def run(argv, **kwargs):
        assert json.loads(kwargs["input"]) == "Dove ho lasciato la macchina?"
        assert "macchina" not in str(argv)
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        return SimpleNamespace(stdout='{"ranked":[5,4,2,7],"votes":[2,7],"anchors":[]}')
    monkeypatch.setattr(subprocess, "run", run)
    question = "Dove ho lasciato la macchina?"
    assert not memory._rank(["macchina"])
    result = memory.select(question, 70)
    assert result.turns == [1, 2, 3, 4, 5, 7, 8]
    assert result.stats["jev_added"] == 2 and not result.stats["jev_agreed"]
    assert memory.read_tokens(result) == [i for i in result.turns for _ in range(10)]
    assert memory.select(question, 70, active=result.turns).mode == "reuse"
    assert memory.select(question, 70, active=[1, 3, 4, 5, 7, 8]).mode == "semantic"
    with pytest.raises(BufferError):
        memory.select(question, 69)


def test_protected_corrections_and_lexical_hits_survive(memory, monkeypatch):
    populate(memory, ["inizio", "deposito viola", "Correggo, è rosso", "sole",
                      "chiave deposito", "luna", "foglie", "fine"])
    monkeypatch.setattr(semantic, "recall", lambda *_: ({4, 6}, {}))
    result = memory.select("chiave deposito", 70)
    assert result.turns == [1, 2, 3, 4, 5, 6, 8]
    with pytest.raises(BufferError):
        memory.select("chiave deposito", 60)


def test_identifier_matches_beyond_fts_limit(memory, monkeypatch):
    populate(memory, ["inizio"] + ["TR91"] * 38 + ["altro"] * 15 + ["fine"])
    monkeypatch.setattr(semantic, "recall", lambda *_: ({1, memory.count}, {}))
    result = memory.select("codice TR91", 400)
    assert result.turns == [*range(1, 40), memory.count]
    with pytest.raises(BufferError):
        memory.select("codice TR91", 399)


@pytest.mark.parametrize("output", [
    "not-json", '{"ranked":[1,2,3,4],"votes":[1,5],"anchors":[]}',
    '{"ranked":[1,1,2,3],"votes":[1,2],"anchors":[]}',
    '{"ranked":[1,2,3,4],"votes":[true,2],"anchors":[]}',
    '{"ranked":[1,2,3,4],"votes":[],"anchors":[]}', None,
])
def test_failure_never_commits_a_partial_context(memory, monkeypatch, output):
    populate(memory, ["a", "b", "c", "d", "e"])
    def run(*args, **kwargs):
        if output is None:
            raise subprocess.TimeoutExpired("worker", 180)
        return SimpleNamespace(stdout=output)
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(BufferError, match="MiniLM"):
        memory.select("Dove sono i libri?", 40)
    assert memory.select("Tutto", 50).turns == [1, 2, 3, 4, 5]


def test_distinguish_questions_from_format_instructions():
    assert not semantic._parts("Dov’è la vettura? Dammi soltanto indirizzo e numero civico.")
    assert semantic._parts("Chi parte? Da dove?") == ["Chi parte", "Da dove?"]
    assert semantic._parts("Where is it and who has it?") == ["Where is it", "who has it?"]


def test_multiple_questions_require_independent_evidence(memory, monkeypatch):
    populate(memory, ["inizio", "armadio", "tavolo", "sole", "mare", "luna", "fine"])
    data = {"ranked": [2, 3, 4, 7], "votes": [2, 2], "anchors": [2, 5]}
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout=json.dumps(data)))
    query = "Quanto costa e chi paga?"
    assert memory.select(query, 50).turns == [1, 2, 3, 5, 7]
    with pytest.raises(BufferError):
        memory.select(query, 40)
    data["anchors"].pop()
    with pytest.raises(BufferError):
        memory.select(query, 50)
    with pytest.raises(BufferError, match="quattro"):
        memory.select("Chi? Come? Dove? Quando? Perché?", 50)


def test_no_chat_and_missing_models(monkeypatch, capsys):
    from ssd_kv import document
    monkeypatch.setattr(semantic, "_PYTHON", Path("/missing-orion-python"))
    for extra, message in [(["--no-chat"], "richiede una chat"), ([], "Modelli locali mancanti")]:
        monkeypatch.setattr(sys, "argv", ["document", "--semantic-context", *extra])
        with pytest.raises(SystemExit):
            document.main()
        assert message in capsys.readouterr().err


@pytest.mark.skipif(os.getenv("ORION_TEST_SEMANTIC") != "1", reason="optional local weights")
def test_real_models_recall_paraphrase_and_end_of_long_turn(memory):
    semantic.check_install()
    populate(memory, ["Salve", "L’automobile è parcheggiata nel garage.",
                      "La macchina da cucire è rotta.", "La cena è pronta.",
                      "Sul tavolo ci sono libri. " * 120 + "La torta è al limone.",
                      "Il cielo è blu.", "Sono le cinque.", "A domani."])
    for question, wanted in [("Dove ho lasciato la macchina?", 2),
                             ("Di che gusto è il dolce?", 5)]:
        result = memory.select(question, 70)
        assert result.stats["semantic_scanned"] == 8
        assert wanted in result.turns


@pytest.mark.skipif(os.getenv("ORION_TEST_SEMANTIC") != "1", reason="optional local weights")
def test_real_models_preserve_both_parts(memory):
    populate(memory, ["Parliamo del laboratorio.", "Le chiavi sono in custodia a Martina.",
                      "Il laboratorio è al terzo piano.", "La stanza dei tecnici è al quarto piano.",
                      "Il laboratorio ha grandi finestre.", "Il codice per il laboratorio si trova al piano terra.",
                      "Cena prevista alle otto.", "La biblioteca è chiusa.", "A domani."])
    result = memory.select("A quale piano è il laboratorio e chi ha le chiavi?", 70)
    assert result.stats["semantic_parts"] == 2
    assert {2, 3} <= set(result.turns)

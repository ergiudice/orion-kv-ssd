import io
import json
from pathlib import Path
import sys

import pytest

from ssd_kv.decision import relevance, terms
from ssd_kv.turn_memory import TurnMemory


@pytest.fixture
def archive():
    mem = TurnMemory()
    root = Path(mem.directory.name)
    try:
        yield mem
    finally:
        mem.close()
        assert not root.exists()


def test_ranker_prefers_matching_identifier():
    q = terms("A che velocità andava il motore G72?")
    assert relevance(q, terms("Il motore G72 arriva a 5")) > .5
    assert relevance(q, terms("velocità motore G73")) < .5


def test_recall_includes_original_and_correction(archive):
    for i, t in enumerate(["Buongiorno", "Rispondi sempre in italiano",
                           "La stanza TR91 è al piano tre", "Correggo, è al piano sei",
                           "Meteo e parchi", "La stanza TR92 è rossa", "Arrivederci"], 1):
        archive.add(t, "", [i]*10)
    r = archive.select("A che piano è la stanza TR91?", 50)
    assert archive.read_tokens(r) == [i for i in [1, 2, 3, 4, 7] for _ in range(10)]
    assert r.omitted == 2 and r.mode == "selected"
    with pytest.raises(BufferError):
        archive.select("stanza TR91", 49)
    assert archive.select("Riassumi tutto", 70).turns == list(range(1, 8))
    with pytest.raises(BufferError, match="globale"):
        archive.select("Riassumi tutto", 69)


def test_archive_does_not_forget_omitted_turns(archive):
    for i, phrase in enumerate(["inizio", "cassaforte Z44", "pizza Q77", "domenica"], 1):
        archive.add("nota", phrase, [i]*5)
    assert archive.select("codice Z44", 15).turns == [1, 2, 4]
    assert archive.select("pizza Q77", 15).turns == [1, 3, 4]
    assert archive.select("Parlami dei motori elettrici", 15).mode == "recent"
    assert archive.select("E quello di prima?", 20).mode == "full"
    with pytest.raises(BufferError, match="incerti"):
        archive.select("E quello di prima?", 15)
    with pytest.raises(BufferError):
        archive.select("codice Z44", 14)
    with pytest.raises(BufferError):
        archive.select("?", -1)


def test_large_history_can_contract_and_expand(archive):
    for i in range(12):
        archive.add("cartella ABC9" if i == 2 else "discorso estraneo", "", [i]*480)
    r = archive.select('cartella "ABC9" | *', 8192)
    assert 3 in r.turns and r.turns == sorted(r.turns)
    assert len(archive.read_tokens(r)) <= 2048 and r.omitted > 0
    assert len(archive.read_tokens(archive.select("Riassumi tutto", 8192))) == 12*480


def test_stable_prefix_and_change_of_topic(archive):
    for i, subject in enumerate(["init", "sala R55", "treno T27", "buongiorno",
                                 "sera", "città"], 1):
        archive.add(subject, "", [i]*10)
    chosen = archive.select("sala R55", 50)
    assert chosen.turns == [1, 2, 6]
    archive.add("sala R55", "verde", [7]*10)
    active = chosen.turns + [7]
    reuse = archive.select("sala R55", 50, active=active)
    assert reuse.mode == "reuse"
    assert archive.read_tokens(reuse) == archive.read_tokens(chosen) + [7]*10
    change = archive.select("treno T27", 50, active=active)
    assert change.mode == "selected" and 3 in change.turns


def test_repeated_request_wording_is_not_required_evidence(archive):
    archive.add("La bici è verde, codice magazzino 7431", "", [1]*10)
    for i, subject in enumerate(["mare", "montagna", "pane", "treno"], 2):
        archive.add(f"Scrivi una frase sul {subject}", "", [i]*10)
    r = archive.select("Scrivi una frase sulla pioggia", 30)
    assert 1 in r.turns and 5 in r.turns and r.omitted == 3
    assert 2 in archive.select("Scrivi un'altra frase sul mare", 30).turns
    # Questions, and requests fully about known subjects, still refuse to drop sources.
    for i in range(6, 10):
        archive.add("Il magazzino riceve merce", "", [i]*10)
    for ask in ("Quale merce riceve il magazzino?", "Scrivi merce magazzino"):
        with pytest.raises(BufferError):
            archive.select(ask, 30)


PASTED = " ".join(["Tutti i dati, sempre riletti per intero, senza questo o quello di prima."] * 20)


def test_pasted_text_is_not_read_as_instructions(archive):
    archive.add("Ricorda il codice K77", "", [1]*10)
    for i in range(2, 6):
        archive.add(f"Appunti {i}: {PASTED} Rispondi solo: letto.", "letto", [i]*10)
    r = archive.select(f"Appunti 6: {PASTED} Rispondi solo: letto.", 30)
    assert 1 in r.turns and 5 in r.turns and r.omitted == 3
    assert archive.select("Quale codice K77?", 20).turns == [1, 5]
    assert archive.select(f"Riassumi tutto il testo seguente: {PASTED}", 30).omitted == 3
    archive.add("La cassaforte Z44 è blu", "", [6]*10)
    archive.add("altro", "", [7]*10)
    assert 6 in archive.select(f"Confronta la cassaforte Z44 con: {PASTED}", 30).turns
    with pytest.raises(BufferError, match="pertinenti"):
        archive.select(f"Confronta la cassaforte Z44 con: {PASTED}", 20)
    with pytest.raises(BufferError, match="globale"):
        archive.select(f"Riassumi tutta la conversazione e confrontala con: {PASTED}", 30)


def test_instruction_around_pasted_text_stays_pinned(archive):
    archive.add("Ciao", "", [1]*10)
    archive.add(f"D'ora in poi rispondi in rima. {PASTED}", "", [2]*10)
    archive.add(f"{PASTED} Rispondi sempre in francese", "", [3]*10)
    for i in range(4, 8):
        archive.add("discorso estraneo", "", [i]*10)
    assert archive.select("Parlami dei motori elettrici", 40).turns == [1, 2, 3, 7]


def test_cli_short_history_matches_and_default_never_drops(monkeypatch, capsys):
    from ssd_kv import document
    questions = "Il pianeta PX20 è blu.\nParliamo di città.\nQuale pianeta PX20?\n"
    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["document", "--model", "smol", "--tokens", "2", *extra])
        monkeypatch.setattr(sys, "stdin", io.StringIO(questions))
        document.main()
        out, err = capsys.readouterr()
        stats = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
        return out, stats, err
    out, stats, _ = run()
    seen, real = [], document.Conversation.generate
    monkeypatch.setattr(document.Conversation, "generate",
                        lambda *a, drafts=True: seen.append(drafts) or real(*a, drafts=drafts))
    assert run("--no-drafts")[0] == out and seen == [False]*3
    monkeypatch.setattr(TurnMemory, "read_tokens", lambda *_: pytest.fail("unnecessary SSD read"))
    adaptive, rows, _ = run("--adaptive-context")
    assert len(rows) == len(stats) == 4 and out == adaptive
    assert all(r["context_mode"] == "full" for r in rows[1:])
    assert rows[-1]["history_tokens"] == sum(r["suffix"]+r["output_tokens"] for r in rows[1:3])
    _, limited, err = run("--suffix", "40")
    assert len(limited) < 4 and "Conversazione piena" in err
    with pytest.raises(SystemExit):
        run("--adaptive-context", "--no-chat")


def test_cli_reloads_selected_turn_after_topic_switch(monkeypatch, capsys):
    from ssd_kv import document
    questions = ["Rispondi brevemente in italiano.", "Chiave ZX53 verde.",
                 "Quale continente ospita Parigi?", "Giornata molto soleggiata.",
                 "Tempo previsto nella capitale?", "Musica jazz delle origini.",
                 "Quale colore chiave ZX53?"]
    monkeypatch.setattr(sys, "argv", ["document", "--model", "smol", "--tokens", "2",
                                     "--suffix", "145", "--adaptive-context"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(questions)))
    document.main()
    _, err = capsys.readouterr()
    rows = [json.loads(line) for line in err.splitlines() if line.startswith('{"reused"')]
    assert len(rows) == len(questions)
    assert rows[-1]["omitted_turns"] > 0
    assert rows[-1]["context_mode"] in ("selected", "reuse")
    assert rows[-1]["active_tokens"] <= rows[-1]["context_limit"]


def test_live_answer_shows_exactly_the_final_text(capsys):
    from ssd_kv.document import Live
    data = "perché 🚲 è\nblu".encode()
    decode = lambda ids: bytes(ids).decode("utf-8", "replace")
    live, shown = Live(decode), []
    for i in range(1, len(data) + 1):
        live.show(data[:i])
        shown.append(capsys.readouterr().out)
    live.show(data, end=True)
    assert "".join(shown) + capsys.readouterr().out == decode(data) + "\n"
    assert "\ufffd" not in "".join(shown) and sum(map(bool, shown)) > 5

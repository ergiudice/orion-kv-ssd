"""What a question receives from other conversations, and what it must not."""
import sys

import pytest

from ssd_kv.memory import HEADER, PREFERRED, Memory, Worker, chains, passages, preferences, project, stems


def user(text):
    return dict(role="user", content=text)


def reply(text):
    return dict(role="assistant", content=text)


def judge(question, texts, changed=False):
    """Stands for the models: every passage found, and corrections by a word."""
    return [i for i, t in enumerate(texts) if not changed or "ora" in t.split()]


@pytest.fixture
def memory(tmp_path):
    return Memory(tmp_path / "memory", judge=judge)


def test_other_chats_answer_and_the_question_keeps_what_it_received(memory):
    memory.add([user("la porta del server di prova è 8443")], "annotato", at=1e9)
    chat = [user("qual è la porta del server?")]
    seen, n = memory.recall(chat)
    assert n == 1 and "8443" in seen[0]["content"] and seen[0]["content"].startswith(HEADER)
    assert seen[0]["content"].endswith(chat[0]["content"]) and len(chat[0]["content"]) < 40
    assert "[2001-09-09]" in seen[0]["content"]
    # Later the client sends the question back as it wrote it.
    memory.add(chat, "8443", at=2e9)
    memory.add([user("il server ha la porta 1")], "ok", at=3e9)
    chat += [reply("8443"), user("grazie")]
    again, n = memory.recall(chat)
    assert n == 0 and again[0] == seen[0] and again[1:] == chat[1:]
    # A side request (a summary) sees the same history and does not search.
    assert memory.recall([*chat[:2], user("porta server")], search=False) == ([*again[:2], user("porta server")], 0)
    # The steps of an agent do not search again.
    tools = chat[:1] + [dict(role="assistant", content=""), dict(role="tool", content="porta server")]
    assert memory.recall(tools)[0][0] == seen[0]


def test_own_chat_and_small_talk_receive_nothing(memory):
    chat = [user("la porta del server è 8443")]
    memory.add(chat, "va bene")
    chat += [reply("va bene"), user("ripeti la porta del server")]
    assert memory.recall(chat) == (chat, 0)
    for text in ("ciao", "continua", "grazie!", "???"):
        assert memory.recall([user(text)])[1] == 0


def test_an_old_value_brings_its_correction(tmp_path):
    first = lambda q, texts, changed=False: judge(q, texts, True) if changed else [
        i for i, t in enumerate(texts) if "8443" in t]
    memory = Memory(tmp_path / "m", judge=first)
    memory.add([user("la porta del server è 8443")], "bene", at=1e9)
    memory.add([user("la porta del server ora è 9443")], "bene", at=2e9)
    text = memory.recall([user("che porta ha il server?")])[0][0]["content"]
    assert text.index("8443") < text.index("9443")


def test_forgetting_removes_the_words_from_the_file(memory):
    memory.add([user("il codice segreto della porta è zanzibar")], "va bene")
    memory.recall([user("codice segreto della porta?")])
    assert b"zanzibar" in memory.path.read_bytes()
    assert memory.forget([1, 99]) == 1
    assert b"zanzibar" not in memory.path.read_bytes()
    assert memory.recall([user("codice segreto della porta?")])[1] == 0
    assert memory.path.stat().st_mode & 0o777 == 0o600


def test_long_texts_are_cut_without_losing_a_character():
    text = "Prima frase del documento. " * 100 + "x" * 2000
    parts = passages(text)
    assert max(map(len, parts)) <= 900
    assert "".join("".join(parts).split()) == "".join(text.split())
    assert stems("scadenze") == stems("scadenza") and stems("AZ81") == ["az81"]


def test_chat_identity_and_project():
    a = [user("uno"), reply("x"), user("due")]
    assert chains(a)[0] == chains(a[:1])[0] and chains(a)[1][1] != chains([user("due")])[0][1]
    system = dict(role="system", content="env\n  Working directory: /tmp/lavoro/aurora\n  Platform: x")
    assert project([system, *a]) == "aurora" and project(a) == ""


@pytest.mark.parametrize("script", ["", "import sys; sys.stdin.readline(); print('nonsense', flush=True)",
                                    "import sys; sys.stdin.readline(); print('{\"keep\": [7]}', flush=True)"])
def test_a_broken_worker_is_an_error_not_a_wait(script):
    worker = Worker([sys.executable, "-c", script])
    worker.WAIT = 5
    with pytest.raises(RuntimeError):
        worker("domanda", ["testo"])
    worker.close()


def test_worker_answers_more_than_once():
    worker = Worker([sys.executable, "-c", "import sys, json\nfor l in sys.stdin:\n"
                     " print(json.dumps(dict(keep=[len(json.loads(l)['texts']) - 1])), flush=True)"])
    assert worker("q", ["a"]) == [0]
    process = worker.process
    assert worker("q", ["a", "b"]) == [1] and worker.process is process
    worker.close()
    assert process.poll() is not None


class _FakeOrt:
    """onnxruntime and tokenizers are installed in .models/context, not here."""
    def disable_telemetry_events(self): pass
    def SessionOptions(self): return type("O", (), {"intra_op_num_threads": 1})()
    def InferenceSession(self, *a, **k): return None


class _FakeTokenizers:
    class Tokenizer:
        @staticmethod
        def from_file(path): return None


def test_trained_ranker_decides_without_the_judge(monkeypatch, tmp_path):
    """With the weights trained on this task one threshold is enough; without them the judge votes."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("recall_worker", "ssd_kv/recall_worker.py")
    worker = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", _FakeOrt())
    monkeypatch.setitem(__import__("sys").modules, "tokenizers", _FakeTokenizers())
    spec.loader.exec_module(worker)
    scores = [4.0, 2.9, -1.0]

    for trained, expected in ((True, [0]), (False, [1, 0])):
        models = worker.Models.__new__(worker.Models)
        models.trained = trained
        models.rank = lambda q, t: scores[:len(t)]
        # the judge likes the second passage most, the threshold only the first
        models.judge = lambda ask, state: {"primo": 0.2, "secondo": 0.9, "terzo": 0.0}[state["passaggio"]]
        assert models.needed("domanda", ["primo", "secondo", "terzo"]) == expected


def test_only_lasting_wishes_are_preferences():
    for text in ("D'ora in poi rispondi in italiano.", "Usa sempre i type hint nel codice.",
                 "Nelle tabelle voglio i numeri allineati a destra.", "Preferisco frasi corte, senza avverbi.",
                 "Uso vim, quindi niente istruzioni per VS Code.", "From now on answer in Italian."):
        assert preferences("Correggi il test. " + text) == [text]
    for text in ("Il server si blocca sempre alle tre.", "Hai mai usato sempre lo stesso colore?", "Lascia stare il logo.",
                 "Scrivi una tabella dei prezzi.", "x" * 1000 + " Usa sempre i type hint."):
        assert preferences(text) == []


def test_a_new_chat_starts_with_the_preferences_that_hold_there(memory):
    env = lambda folder: dict(role="system", content=f"Working directory: /x/{folder}")
    memory.add([user("Nelle tabelle voglio i numeri a destra.")], "ok", at=1e9)
    memory.add([env("alfa"), user("Usa sempre rientri di due spazi.")], "ok", at=2e9)
    seen, n = memory.recall([env("alfa"), user("proponi una gita")])
    assert n == 2 and seen[1]["content"].startswith(PREFERRED) and seen[1]["content"].endswith("proponi una gita")
    assert seen[1]["content"].index("a destra") < seen[1]["content"].index("due spazi")
    beta, n = memory.recall([env("beta"), user("proponi una cena")])
    assert n == 1 and "due spazi" not in beta[1]["content"]
    # Only the first question carries them, and it keeps them.
    chat = [env("alfa"), user("proponi una gita"), reply("Assisi"), user("altra idea allora")]
    again, n = memory.recall(chat)
    assert n == 0 and again[1] == seen[1] and again[3] == chat[3]
    memory.forget([1, 2])
    assert memory.recall(chat[:2]) == (chat[:2], 0)
    assert b"due spazi" not in memory.path.read_bytes()


def test_preferences_said_before_this_version_are_found(memory):
    memory.add([user("Preferisco risposte brevi.")], "ok")
    with memory._db() as db:
        db.execute("DROP TABLE lasting")
    again = Memory(memory.path.parent, judge=judge)
    assert [r[2] for r in again.lasting("")] == ["Preferisco risposte brevi."]


SUMMARY = "\n".join(f"- punto {i} del riassunto: il codice della versione è OR-{i}, da ricordare" for i in range(12))


@pytest.mark.parametrize("side", (False, True))
def test_a_conversation_goes_on_after_its_summary(memory, side):
    """An agent out of context asks for a summary, then starts from it."""
    old = [user("ricorda: il codice della versione è vecchio")]
    memory.recall(old)
    memory.add(old, "annotato")
    asked = [*old, reply("annotato"), user("Riassumi la conversazione, solo il riassunto")]
    if side:                                    # without tools: a side request
        memory.aside(SUMMARY)
    else:
        memory.recall(asked)
        memory.add(asked, SUMMARY)
    chat = [user("<riassunto>\n" + SUMMARY + "\n</riassunto>")]
    assert memory.recall(chat) == (chat, 0)
    memory.add(chat, "proseguo con il codice della versione nuovo")
    chat += [reply("proseguo con il codice della versione nuovo"), user("qual è il codice della versione?")]
    assert memory.recall(chat) == (chat, 0)
    # Another chat finds the exchanges and one summary, not the request for it.
    found = [r[4] for r in memory.search("codice della versione, riassumi la conversazione")]
    assert any("vecchio" in t for t in found) and any("nuovo" in t for t in found)
    assert not any("Riassumi" in t or "<riassunto>" in t for t in found)
    assert sum("punto 3 " in t for t in found) == (not side)
    # The second summary replaces the first, and its request receives nothing.
    again = [*chat, reply("OR-3"), user("Riassumi la conversazione, solo il riassunto")]
    if not side:
        memory.add([user("il riassunto della conversazione è di altri")], "bene")
        assert memory.recall(again) == (again, 0)
        memory.add(again, SUMMARY.replace("punto", "voce"))
        found = [r[4] for r in memory.search("riassunto codice versione ricordare", limit=50)]
        assert any("voce 3 " in t for t in found) and not any("punto 3 " in t for t in found)


def test_a_pasted_answer_hides_nothing_from_other_chats(memory, monkeypatch):
    memory.add([user("scrivi il piano della versione")], SUMMARY, at=1e9)
    chat = [user("commenta questo:\n" + SUMMARY)]
    memory.recall(chat)
    memory.add(chat, "va bene")
    found = [r[4] for r in memory.search("scrivi commenta piano versione", limit=50)]
    assert any("scrivi il piano" in t for t in found) and any("commenta questo" in t for t in found)


def test_forgetting_also_removes_side_answers(memory):
    memory.recall([user("il codice è zanzibar")])
    memory.add([user("il codice è zanzibar")], "bene")
    memory.aside("zanzibar " * 60)
    memory.forget([1])
    assert b"zanzibar" not in memory.path.read_bytes()


def test_the_word_itself_comes_before_one_that_only_begins_like_it(tmp_path):
    memory = Memory(tmp_path / "m", judge=lambda *a, **k: [])
    for n in range(30):
        memory.add([dict(role="user", content=f"Il contorno di verdure numero {n} per la cena.")], "Va bene.")
    memory.add([dict(role="user", content="Il conto della banca si chiude a marzo, me lo ha detto l'impiegato allo "
                     "sportello mentre aspettavo il mio turno con altre persone.")], "Segnato.")
    assert "banca" in memory.search("quando chiudo il conto?", limit=1)[0][4]
    assert len(memory.search("contorno verdure cena")) == 12


def test_a_number_is_not_the_beginning_of_another(tmp_path):
    memory = Memory(tmp_path / "m", judge=lambda *a, **k: [])
    memory.add([user("Ordine 421 421b spedito, ordine urgente.")], "Va bene.")
    memory.add([user("Dell'ordine 42 si occupa Sara, chiamala prima di spedire qualsiasi altra cosa al cliente.")], "Va bene.")
    assert "Sara" in memory.search("ordine 42", limit=1)[0][4]

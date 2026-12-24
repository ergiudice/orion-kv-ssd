"""What a question receives from other conversations, and what it must not."""
import sys

import pytest

from ssd_kv.memory import HEADER, Memory, Worker, chains, passages, project, stems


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

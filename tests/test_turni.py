import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts import turni


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(turni, "STORE", tmp_path)


def test_a_claim_holds_until_its_owner_leaves(capsys):
    assert turni.take("Pri", "motore", ["ssd_kv/qwen4.py", "misure"])
    assert not turni.take("Stu", "revisione", ["README.md", "ssd_kv/qwen4.py"])
    assert turni.take("Stu", "readme", ["README.md"])     # the refused call took nothing
    assert not turni.leave("Stu", ["misure"])
    assert not turni.take("Stu", "prova", ["misure"])
    assert turni.leave("Pri", [])
    assert turni.take("Stu", "revisione", ["./ssd_kv/qwen4.py", "misure"])


def test_one_measurement_at_a_time_even_for_the_same_agent():
    assert turni.take("Stu", "prima prova", ["misure"])
    assert not turni.take("Stu", "seconda prova", ["misure"])
    assert turni.take("Stu", "file", ["README.md"]) and turni.take("Stu", "ancora", ["README.md"])
    assert turni.leave("Stu", ["misure"]) and turni.take("Stu", "seconda prova", ["misure"])


def test_folders_cover_their_files():
    assert turni.take("Pri", "documenti", ["docs"])
    assert not turni.take("Stu", "guida", ["docs/guida.md"])
    assert turni.take("Stu", "altro", ["docs-nuovi.md"])
    assert not turni.take("Pri", "tutto", ["docs-nuovi.md/x"])


def test_outside_the_project_is_refused():
    for name in (".", "..", "/etc/hosts"):
        with pytest.raises(SystemExit):
            turni.take("Stu", "x", [name])


def test_only_one_wins_a_race():
    code = "import sys;from pathlib import Path;from scripts import turni;turni.STORE=Path(sys.argv[1]);" \
           "sys.exit(not turni.take(sys.argv[2],'gara',['misure']))"
    run = lambda n: subprocess.run([sys.executable, "-c", code, str(turni.STORE), f"A{n}"],
                                   cwd=turni.ROOT, capture_output=True).returncode
    with ThreadPoolExecutor(8) as pool:
        assert sorted(pool.map(run, range(8))) == [0] + [1]*7


def test_notes_reach_their_reader_once(capsys):
    turni.main(["nota", "Stu", "a Cod: riparti dal codice nuovo"])
    turni.main(["nota", "Stu", "a Pri e Cod: suite finita"])
    turni.main(["nota", "Pri", "a tutti: GPU libera"])
    turni.main(["nota", "Pri", "a Stu: grazie"])
    turni.main(["nota", "Pri", "provo a scrivere: Cod ha finito"])        # to nobody
    capsys.readouterr()
    assert turni.main(["prendi", "Cod", "prova", "README.md"])
    out = capsys.readouterr().out
    assert "codice nuovo" in out and "suite finita" in out and "GPU libera" in out
    assert "grazie" not in out and "ha finito" not in out
    turni.main(["lascia", "Cod"])
    assert "Note per" not in capsys.readouterr().out
    assert [line.split(": ", 2)[-1] for line in turni.inbox("Pri")] == ["suite finita"]

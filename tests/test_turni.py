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

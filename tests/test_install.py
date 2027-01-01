"""The guided installation, without the network: a local server plays Hugging Face."""
import hashlib
import importlib.util
import io
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = bytes(range(256)) * 12000      # 3 MB
REPO = ("someone/model", "a" * 40)


@pytest.fixture
def models(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("models_script", ROOT/"scripts/models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    asked = []

    class Hub(BaseHTTPRequestHandler):
        cut, ranges, body = 0, True, DATA

        def do_GET(self):
            start = int(self.headers["Range"].split("=")[1].rstrip("-")) if self.ranges else 0
            asked.append((self.path, start))
            self.send_response(206 if self.ranges else 200)
            self.send_header("Content-Length", str(len(self.body) - start))
            self.end_headers()
            piece = self.body[start:]
            if Hub.cut:         # the connection falls once
                piece, Hub.cut = piece[:Hub.cut], 0
            self.wfile.write(piece)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(module, "HUB", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    module.asked, module.server = asked, Hub
    module.file = (REPO, "weights.bin", "one", len(DATA), hashlib.sha256(DATA).hexdigest())
    yield module
    server.shutdown()
    server.server_close()


def test_a_file_comes_whole_from_its_revision(models, tmp_path):
    models.fetch(models.file, io.StringIO())
    assert (tmp_path/".models/one/weights.bin").read_bytes() == DATA
    assert not list(tmp_path.rglob("*.part"))
    assert models.asked == [(f"/{REPO[0]}/resolve/{REPO[1]}/weights.bin", 0)]


def test_a_cut_download_goes_on_from_where_it_was(models, tmp_path):
    models.server.cut = 1 << 20
    models.fetch(models.file, io.StringIO())
    assert (tmp_path/".models/one/weights.bin").read_bytes() == DATA
    assert models.asked[1][1] > 0
    # Also from a part left by another day, and when the server ignores the range.
    for ranges in (True, False):
        models.server.ranges = ranges
        (tmp_path/".models/one/weights.bin").unlink()
        (tmp_path/".models/one/weights.bin.part").write_bytes(DATA[:1000])
        models.fetch(models.file, io.StringIO())
        assert (tmp_path/".models/one/weights.bin").read_bytes() == DATA


def test_a_wrong_file_is_never_put_in_place(models, tmp_path):
    models.server.body = DATA[:-1] + b"x"
    with pytest.raises(SystemExit):
        models.fetch(models.file, io.StringIO())
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_no_download_without_room_on_the_disk(models, monkeypatch):
    monkeypatch.setitem(models.MODELS, "one", ("uno", "one", "none", [models.file]))
    monkeypatch.setattr(models.shutil, "disk_usage", lambda p: type("U", (), dict(free=models.MARGIN)))
    with pytest.raises(SystemExit):
        models.main(["one"])
    assert not models.asked


def test_every_model_has_fixed_files(models):
    for italian, english, licence, files in models.MODELS.values():
        assert italian and english and licence and files
        for (repo, revision), name, folder, size, digest in files:
            assert len(revision) == 40 and len(digest) == 64 and size > 0
            assert int(revision, 16) and int(digest, 16)


def test_qwen4_is_found_where_the_installation_puts_it(tmp_path, monkeypatch):
    from ssd_kv.qwen4_run import find_local
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path/"hub"))
    with pytest.raises(ValueError):
        find_local()
    path = tmp_path/".models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"GGUF")
    assert find_local() == path.resolve()


def test_the_launchers_are_valid_and_speak_both_languages():
    for path in [*ROOT.glob("*.command"), ROOT/"scripts/install.sh"]:
        assert os.access(path, os.X_OK) or path.suffix == ".sh"
        subprocess.run(["zsh", "-n", str(path)], check=True)
    for language, word in (("en", "Question (exit"), ("it", "Domanda (esci")):
        out = subprocess.run([str(ROOT/".venv/bin/python"), "-c", "from ssd_kv.lang import say;"
                              "print(say('Domanda (esci', 'Question (exit'))"], cwd=ROOT,
                             env={**os.environ, "ORION_LANG": language}, capture_output=True, text=True)
        assert out.stdout.strip() == word

"""The benchmark to share: what it says, and what it must never say."""
import getpass
import os
import socket

from ssd_kv import bench

NUMBERS = dict(disk=5.5, each=[15.1, 16.2, 15.8], write=15.8, read=301.4, long=8192, after=14.9, peak=7.6, swap=0.0)


def test_the_report_has_the_mac_and_nothing_about_its_owner():
    text = bench.report(bench.mac(), "Qwen4, Q4_K_M, 36.1 GB", 8, NUMBERS)
    assert "15.8 tokens/s (median of 3: 15.1, 16.2, 15.8)" in text and "301 tokens/s" in text and "7.60 GiB" in text
    lower = text.lower()
    for private in (getpass.getuser(), socket.gethostname().split(".")[0], os.path.expanduser("~"), os.getcwd()):
        assert private.lower() not in lower
    rows = [line for line in text.split("\n") if line.startswith("|")]
    assert all(line.count("|") == 3 for line in rows)       # one table, whole


def test_a_measure_missing_from_this_system_is_not_invented():
    machine = dict(chip="M9", memory=16, free=3.0, macos="27", orion="abc", mlx="0", power="battery", saving=True)
    text = bench.report(machine, "x", 8, dict(NUMBERS, peak=None))
    assert "| Peak memory of the process | ? |" in text and "battery power, low power mode" in text


def test_the_disk_is_read_within_the_file(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(os.urandom(1 << 20))
    assert bench.disk(path, seconds=0.1, size=1 << 16, readers=2) > 0


def test_the_long_text_has_the_length_it_says():
    class Tok:
        encode = staticmethod(lambda text, **_: list(text.encode()))
    assert len(bench.long_text(Tok, bench.LONG)) == bench.LONG


def test_the_name_of_the_model_has_no_path(monkeypatch, tmp_path):
    from ssd_kv import gguf_weights
    path = tmp_path / "secret-folder.gguf"
    path.write_bytes(b"0" * 1000)
    monkeypatch.setattr(gguf_weights, "read_header", lambda p, w: ({"general.name": "Qwen4|x", "general.file_type": 15}, {}))
    assert bench.name_of(path) == "Qwen4 x, Q4_K_M, 0.0 GB"

"""Public benchmark data must be independent of host activity and paths."""
from argparse import Namespace
import json
from pathlib import Path

from ssd_kv.benchmark import benchmark_args, finish, model_artifact


def test_benchmark_settings_are_opt_in(tmp_path):
    args = Namespace(model=str(tmp_path), directory=str(tmp_path), output=str(tmp_path),
                     page=512, contexts=[8448, 16640], prefetch=True, future_option="private")
    assert benchmark_args(args) == dict(page=512, contexts=[8448, 16640], prefetch=True)
    assert not any(map(model_artifact, ["private.json", "client.safetensors", "notes.model"]))
    finish(tmp_path)
    assert json.loads((tmp_path / "end.json").read_text()) == {"completed": True}


def test_published_results_omit_system_metadata():
    results = Path(__file__).resolve().parents[1] / "results"
    forbidden = {"os", "system", "start_unix", "system_delta", "pressure",
                 "swap_delta", "free_bytes", "available", "disk_read", "disk_write", "swap"}
    for dirname in ("smol-512", "smol-512-cached", "smol-2048", "smol-8187",
                    "llama8-selection", "defiant-selection", "long-llama8", "long-defiant"):
        root = results / dirname
        manifest = json.loads((root / "manifest.json").read_text())
        assert all(map(model_artifact, manifest["files"]))
        assert set(manifest["device"]) == {"device_name", "memory_size"}
        assert benchmark_args(Namespace(**manifest["args"])) == manifest["args"]
        for path in root.glob("*.json*"):
            data = path.read_text()
            assert "/Users/" not in data and "/home/" not in data
            records = data.splitlines() if path.suffix == ".jsonl" else [data]
            for record in records:
                assert forbidden.isdisjoint(json.loads(record)), path

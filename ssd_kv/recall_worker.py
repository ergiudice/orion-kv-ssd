"""Which passages does a question need? Runs in .models/context/env, apart from
the main model: one JSON line in, one out. Started by memory.Worker.

MiniLM, on the CPU, scores the passages found by the index; trained on this very
task it also decides, with one threshold. Without the trained weights it only
orders them and JevStyle decides, one yes or no each, on the first ones. A
second kind of job asks which newer passages overtake an older one, so that an
old value never travels alone. Thresholds chosen on results/memoria-24dec and
results/minilm-24dec, see docs/memoria.md.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1] / ".models/context/hf/hub"
MINI = (ROOT / "models--cross-encoder--mmarco-mMiniLMv2-L12-H384-v1"
        / "snapshots/1427fd652930e4ba29e8149678df786c240d8825")
TRAINED = Path(__file__).resolve().parents[1] / ".models/context/memoria/model.onnx"
JEV = (ROOT / "models--chaoliangUNSW--Jev-Style-0.8B-Decision-v3-MLX"
       / "snapshots/7f14c9fa1491d168a7f70b16acf68baf9d4f7353")

NEEDED = 3.0    # the trained MiniLM's score from which a passage is added
RANK = -4.0     # with the untrained one, a score above this makes a plain yes enough
YES = 0.15      # JevStyle's probability that the passage is useful
SURE = 0.6      # and the one it takes when MiniLM ranks the passage low: a
                # decision in the middle of another request reads as off topic
CHANGED = 0.2   # and that a newer one overtakes it
JUDGED = 4      # passages the judge reads

ASK = "Il passaggio contiene un fatto, una decisione o una preferenza utile per rispondere al messaggio?"
ASK_CHANGED = "Dopo il passaggio nuovo, quello che dice il passaggio vecchio non vale più?"


def mapped(source):
    """The same network with its weights in a file of their own, written once
    next to `source`. onnxruntime maps that file instead of copying it: same
    scores, 0.46 GB instead of 1.5 (results/minilm-24dec/ram2.py). Without room
    or permission to write it, `source` itself."""
    import onnxruntime as ort
    info = source.stat()
    folder = source.parent / f"mappa-{info.st_size}-{info.st_mtime_ns}"
    if not (folder / "model.onnx").is_file():
        part = None
        try:
            part = Path(tempfile.mkdtemp(prefix="nuova-", dir=source.parent))
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            options.optimized_model_filepath = str(part / "model.onnx")
            for key, value in (("file_name", "model.data"), ("min_size_in_bytes", "1024")):
                options.add_session_config_entry(
                    "session.optimized_model_external_initializers_" + key, value)
            ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
            os.rename(part, folder)
        except Exception:   # onnxruntime raises its own types
            if part is not None:
                shutil.rmtree(part, ignore_errors=True)
            if not (folder / "model.onnx").is_file():
                return source
        for old in source.parent.glob("mappa-*"):
            if old != folder:
                shutil.rmtree(old, ignore_errors=True)
    return folder / "model.onnx"


class Models:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        ort.disable_telemetry_events()
        self.tokenizer = Tokenizer.from_file(str(MINI / "tokenizer.json"))
        self.tokenizer.enable_truncation(512, strategy="only_second")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        # The model trained on this task (results/minilm-24dec, docs/memoria.md)
        # decides on its own; without it, MiniLM only orders and JevStyle decides.
        self.trained = TRAINED.exists()
        self.ranker = None
        if self.trained:
            try:
                self.ranker = ort.InferenceSession(str(mapped(TRAINED)), options,
                                                   providers=["CPUExecutionProvider"])
            except Exception:   # a damaged copy: the original still works
                pass
        if self.ranker is None:
            self.ranker = ort.InferenceSession(str(TRAINED if self.trained else MINI / "onnx/model.onnx"),
                                               options, providers=["CPUExecutionProvider"])
        self.jev = None

    def rank(self, question, texts):
        import numpy as np
        out = []
        for text in texts:
            pair = self.tokenizer.encode(question[:800], text)
            logits, = self.ranker.run(None, {
                "input_ids": np.asarray([pair.ids], dtype=np.int64),
                "attention_mask": np.asarray([pair.attention_mask], dtype=np.int64)})
            out.append(float(logits.item()))
        return out

    def judge(self, ask, state):
        from jev_style import JevStyle, noul
        if self.jev is None:
            self.jev = JevStyle(backend="mlx", release="0.8b-v3", precision="8bit",
                                model_dir=str(JEV), verify=True)
        return self.jev.decide(state, {"q": noul(ask)})["answers"]["q"]["noul"]

    def needed(self, question, texts):
        scores = self.rank(question, texts)
        if self.trained:
            return sorted((i for i, s in enumerate(scores) if s >= NEEDED), key=lambda i: -scores[i])
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:JUDGED]
        sure = {i: self.judge(ASK, {"messaggio": question[:2000], "passaggio": texts[i]})
                for i in order}
        return sorted((i for i in sure if sure[i] >= (YES if scores[i] >= RANK else SURE)), key=lambda i: -sure[i])

    def changed(self, old, texts):
        return [i for i, text in enumerate(texts[:JUDGED])
                if self.judge(ASK_CHANGED, {"vecchio": old, "nuovo": text}) >= CHANGED]


if __name__ == "__main__":
    # Libraries may print: only answers go to the real stdout.
    out, sys.stdout = sys.stdout, sys.stderr
    models = Models()
    for line in sys.stdin:
        job = json.loads(line)
        judge = models.changed if job["changed"] else models.needed
        print(json.dumps(dict(keep=judge(job["question"], job["texts"]))), file=out, flush=True)

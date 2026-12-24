"""Which passages does a question need? Runs in .models/context/env, apart from
the main model: one JSON line in, one out. Started by memory.Worker.

MiniLM (a multilingual reranker, on the CPU) orders the passages found by the
index and JevStyle decides, one yes or no each, on the first ones. A second kind of job asks which newer
passages overtake an older one, so that an old value never travels alone.
Thresholds chosen on results/memoria-24dec, see docs/memoria.md.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / ".models/context/hf/hub"
MINI = (ROOT / "models--cross-encoder--mmarco-mMiniLMv2-L12-H384-v1"
        / "snapshots/1427fd652930e4ba29e8149678df786c240d8825")
JEV = (ROOT / "models--chaoliangUNSW--Jev-Style-0.8B-Decision-v3-MLX"
       / "snapshots/7f14c9fa1491d168a7f70b16acf68baf9d4f7353")

RANK = -4.0     # a MiniLM score above this makes a plain yes enough
YES = 0.15      # JevStyle's probability that the passage is useful
SURE = 0.6      # and the one it takes when MiniLM ranks the passage low: a
                # decision in the middle of another request reads as off topic
CHANGED = 0.2   # and that a newer one overtakes it
JUDGED = 4      # passages JevStyle reads

ASK = "Il passaggio contiene un fatto, una decisione o una preferenza utile per rispondere al messaggio?"
ASK_CHANGED = "Dopo il passaggio nuovo, quello che dice il passaggio vecchio non vale più?"


class Models:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        ort.disable_telemetry_events()
        self.tokenizer = Tokenizer.from_file(str(MINI / "tokenizer.json"))
        self.tokenizer.enable_truncation(512, strategy="only_second")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.ranker = ort.InferenceSession(str(MINI / "onnx/model.onnx"), options,
                                           providers=["CPUExecutionProvider"])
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

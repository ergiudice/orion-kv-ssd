"""Memory and time of the MiniLM worker by onnxruntime option. Scores must be the same bits. One process per case."""
import ctypes, json, os, sys, time
import numpy as np
sys.path[:0] = ["ssd_kv"]
import onnxruntime as ort
import recall_worker as w
from tokenizers import Tokenizer
case = sys.argv[1]
def phys(k):
    d = (ctypes.c_uint64*40)(); ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ctypes.byref(d)); return round(d[k]/2**20)
D = json.load(open("results/minilm-24dec/candidati.json"))["test"][:24]
start = phys(9); t = time.perf_counter()
if case == "ora":
    m = w.Models(); rank = m.rank
else:
    ort.disable_telemetry_events(); tok = Tokenizer.from_file(str(w.MINI/"tokenizer.json")); tok.enable_truncation(512, strategy="only_second")
    o = ort.SessionOptions(); o.intra_op_num_threads = 4
    if "arena" in case: o.enable_cpu_mem_arena = False
    if "pattern" in case: o.enable_mem_pattern = False
    if "prepack" in case: o.add_session_config_entry("session.disable_prepacking", "1")
    if "base" in case: o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    s = ort.InferenceSession(str(w.TRAINED), o, providers=["CPUExecutionProvider"])
    def rank(q, texts):
        out = []
        for x in texts:
            p = tok.encode(q[:800], x)
            out.append(float(s.run(None, {"input_ids": np.asarray([p.ids], np.int64), "attention_mask": np.asarray([p.attention_mask], np.int64)})[0].item()))
        return out
load = time.perf_counter() - t; loaded = phys(9); t = time.perf_counter()
S = [rank(e["q"], e["texts"]) for e in D]; dt = (time.perf_counter()-t)/len(D)
f = "/private/tmp/claude-501/s/987883648727/scratchpad/ram-ref.json"
if case == "ora": json.dump(S, open(f, "w"))
R = json.load(open(f)); diff = max(abs(a-b) for x, y in zip(S, R) for a, b in zip(x, y))
print(f"{case:22} avvio {load:.2f} s  MB: caricato {loaded} finale {phys(9)} picco {phys(35)}  ms per domanda {dt*1e3:.0f}  differenza {diff:.1e}", flush=True)

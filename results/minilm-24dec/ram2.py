"""Weights in a file of their own, which onnxruntime maps instead of copying. Same scores?"""
import ctypes, json, os, sys, time
import numpy as np
sys.path[:0] = ["ssd_kv"]
import onnxruntime as ort, recall_worker as w
from tokenizers import Tokenizer
S="/private/tmp/claude-501/s/987883648727/scratchpad/"; case=sys.argv[1]; out=S+f"mini-{case}.onnx"
def phys(k):
    d=(ctypes.c_uint64*40)(); ctypes.CDLL(None).proc_pid_rusage(os.getpid(),4,ctypes.byref(d)); return round(d[k]/2**20)
L=ort.GraphOptimizationLevel; lev=dict(nessuna=L.ORT_DISABLE_ALL,base=L.ORT_ENABLE_BASIC,estesa=L.ORT_ENABLE_EXTENDED)[case]
if sys.argv[2:]==["scrivi"]:
    o=ort.SessionOptions(); o.graph_optimization_level=lev; o.optimized_model_filepath=out
    o.add_session_config_entry("session.optimized_model_external_initializers_file_name",f"mini-{case}.data")
    o.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes","1024")
    ort.InferenceSession(str(w.TRAINED),o,providers=["CPUExecutionProvider"]); print(case,os.path.getsize(out)>>10,"KB +",os.path.getsize(S+f"mini-{case}.data")>>20,"MB"); sys.exit()
a=phys(9); tok=Tokenizer.from_file(str(w.MINI/"tokenizer.json")); tok.enable_truncation(512,strategy="only_second"); b=phys(9)
o=ort.SessionOptions(); o.intra_op_num_threads=4; t=time.perf_counter(); s=ort.InferenceSession(out,o,providers=["CPUExecutionProvider"]); load=time.perf_counter()-t; c=phys(9)
D=json.load(open("results/minilm-24dec/candidati.json"))["test"][:24]; R=json.load(open(S+"ram-ref.json")); t=time.perf_counter(); d=0
for e,r in zip(D,R):
    for x,v in zip(e["texts"],r):
        p=tok.encode(e["q"][:800],x); y=float(s.run(None,{"input_ids":np.asarray([p.ids],np.int64),"attention_mask":np.asarray([p.attention_mask],np.int64)})[0].item()); d=max(d,abs(y-v))
print(f"{case:8} MB: avvio {a} tokenizzatore {b} modello {c} finale {phys(9)} picco {phys(35)}  carico {load:.2f} s  ms per domanda {(time.perf_counter()-t)/24*1e3:.0f} differenza {d:.1e}")

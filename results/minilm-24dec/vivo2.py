"""The real worker process as the server starts it: answers, first and next times, memory."""
import json, subprocess, time
from ssd_kv.memory import Worker
D=json.load(open("results/minilm-24dec/candidati.json"))["test"]; S=json.load(open("results/minilm-24dec/punteggi.json"))["minilm-epoca1"]["test"]
w=Worker(); T=[]; ok=0
for e,s in zip(D,S):
    if not e["texts"]: continue
    t=time.perf_counter(); k=w(e["q"],e["texts"]); T.append(time.perf_counter()-t); ok+=set(k)=={i for i,v in enumerate(s) if v>=3.0}
print("uguali ai punteggi salvati",ok,"su",len(T),"prima",round(T[0],2),"poi",round(sorted(T[1:])[len(T)//2],3)); print(subprocess.run(["footprint",str(w.process.pid)],capture_output=True,text=True).stdout.split("phys_footprint")[1][:12]); w.close()

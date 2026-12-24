"""How far the text index reaches on the OLD questions: position of the needed passage, by variant."""
import re, runpy, sys, tempfile, json
from pathlib import Path
sys.path[:0]=[".","results/minilm-24dec","results/memoria-24dec"]
from ssd_kv.memory import Memory, instruction, stems
from dati import PAST
import verifica
docs=[p for f in sorted(Path("docs").glob("*.md")) for p in re.split(r"\n\s*\n",f.read_text()) if len(p)>200][:400]
def sets():
    s=open("results/memoria-24dec/quinto.py").read(); ns={}; exec("from dati import PAST\n"+s[s.index("B = ["):s.index("src = Path")],ns)
    yield "quinto",PAST+ns["B"],[(q,[] if n is None else [len(PAST)+n]) for q,n in ns["Q"]]
    yield "verifica",PAST+verifica.B,[(q,[len(PAST)+i for i in n]) for q,n in verifica.Q]
for name,past,Q in sets():
    m=Memory(tempfile.mkdtemp()+"/m",judge=lambda *a,**k:[])
    for i,p in enumerate(docs): m.add([dict(role="user",content="Rileggi questo paragrafo.\n"+p)],"Fatto.",at=1.69e9+i)
    for i,(q,a) in enumerate(past): m.add([dict(role="user",content=q)],a,at=1.7e9+86400*i)
    pos=[]
    for q,need in Q:
        if not need: continue
        c=[r[4] for r in m.search(q,limit=200)]
        p=next((i+1 for i,t in enumerate(c) if any(past[n][0][:60] in t for n in need)),None); pos.append(p)
        if p is None or p>8: print("  ",p,q,"|",stems(q),"|",past[need[0]][0][:60])
    print(name,len(pos),{k:sum(p is not None and p<=k for p in pos) for k in(6,12,16,24,40,200)})

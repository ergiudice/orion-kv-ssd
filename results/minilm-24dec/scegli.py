"""Choose among the trained variants on the 142 OLD questions only (threshold included). `finale NAME T` then
opens the second held-out test, once, for the model in use and the chosen one."""
import json, sys, time
from pathlib import Path
sys.path[:0]=[".","results/minilm-24dec","results/memoria-24dec"]
import mlx.core as mx
from rete import load, tokenizer, score
R=Path("results/minilm-24dec"); tok=tokenizer()
def weights(name):
    if "+" not in name: return mx.load(str(R/f"{name}.safetensors"))
    W=[weights(n) for n in name.split("+")]; return {k:sum(w[k] for w in W)/len(W) for k in W[0]}
def model(name):
    m=load("memoria" if name=="in uso" else "mini")
    if name!="in uso": m.load_weights(list(weights(name).items())); m.eval()
    return m
def count(d,S,t,kept=3):
    hit=quiet=useless=0
    for e,s in zip(d,S):
        keep=[i for i in sorted(range(len(s)),key=lambda i:-s[i]) if s[i]>=t][:kept]
        hit+=any(i in e["good"] for i in keep); quiet+=not e["need"] and not keep; useless+=sum(i not in e["good"] for i in keep)
    return hit,quiet,useless
def auc(d,S):
    p=[max((s[i] for i in e["good"]),default=-99) for e,s in zip(d,S) if e["need"]]; n=[max(s,default=-99) for e,s in zip(d,S) if not e["need"]]
    return sum((a>b)+.5*(a==b) for a in p for b in n)/len(p)/len(n)
if __name__=="__main__" and sys.argv[1]!="finale":
    D=json.load(open(R/"candidati.json")); d=D["dev"]+D["test"]; pos=sum(bool(e["need"]) for e in d); print("domande",len(d),"con fonte",pos)
    for name in sys.argv[1:]:
        m=model(name); S=[score(m,tok,[(e["q"],x) for x in e["texts"]]) for e in d]; grid=[x/4 for x in range(-8,29)]
        val=lambda t:(lambda h,q,u:h+q-.25*u)(*count(d,S,t)); best=max(grid,key=val)
        print(f"{name:34} area {auc(d,S):.3f} soglia {best:5.2f} fonti/silenzio/inutili {count(d,S,best)} | attorno "+" ".join(f"{t}:{count(d,S,t)}" for t in (1.,2.,3.,4.,5.)),flush=True); del m
elif __name__=="__main__":
    f=R/"candidati2.json"
    if not f.exists():
        import prova, verifica2
        from dati import PAST
        # prova.build's collect, on the new exchanges
        import re,tempfile; from ssd_kv.memory import Memory,instruction
        docs=[p for g in sorted(Path("docs").glob("*.md")) for p in re.split(r"\n\s*\n",g.read_text()) if len(p)>200][:400]
        m=Memory(tempfile.mkdtemp()+"/m",judge=lambda *a,**k:[]); past=PAST+verifica2.B
        for i,p in enumerate(docs): m.add([dict(role="user",content="Rileggi questo paragrafo.\n"+p)],"Fatto.",at=1.69e9+i)
        for i,(q,a) in enumerate(past): m.add([dict(role="user",content=q)],a,at=1.7e9+86400*i)
        out=[]
        for q,need in verifica2.Q:
            c=[r[4] for r in m.search(q)]; out.append(dict(q=instruction(q),texts=c,need=len(need),good=[i for i,t in enumerate(c) if any(past[len(PAST)+n][0][:60] in t for n in need)]))
        json.dump(out,open(f,"w"),ensure_ascii=False)
    d=json.load(open(f)); print("indice",sum(bool(e["good"]) for e in d),"su",sum(bool(e["need"]) for e in d))
    for name,t in (("in uso",3.0),(sys.argv[2],float(sys.argv[3]))):
        m=model(name); S=[score(m,tok,[(e["q"],x) for x in e["texts"]]) for e in d]; print(name,t,"area",round(auc(d,S),3),"fonti/silenzio/inutili",count(d,S,t),"su 32/40"); json.dump(S,open(R/f"finale-{'uso' if name=='in uso' else 'nuovo'}.json","w")); del m

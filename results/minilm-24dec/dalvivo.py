"""End to end through Memory and the real worker, with the trained model in place."""
import re, sys, tempfile, time, statistics as st
from pathlib import Path
sys.path[:0] = [".", "results/minilm-24dec", "results/memoria-24dec"]
from ssd_kv.memory import Memory
from dati import PAST
import verifica as V
docs = [p for f in sorted(Path("docs").glob("*.md")) for p in re.split(r"\n\s*\n", f.read_text()) if len(p) > 200][:400]
ALL = PAST + V.B
with tempfile.TemporaryDirectory() as d:
    m = Memory(d+"/m")
    for i, p in enumerate(docs): m.add([dict(role="user", content="Rileggi questo paragrafo.\n"+p)], "Fatto.", at=1.69e9+i)
    for i, (q, a) in enumerate(ALL): m.add([dict(role="user", content=q)], a, at=1.7e9+86400*i)
    ok = quiet = extra = 0; secs = []
    for q, need in V.Q:
        need = {len(PAST)+i for i in need}
        t = time.time(); out, k = m.recall([dict(role="user", content=q)]); secs.append(time.time()-t)
        got = {i for i, (x, _) in enumerate(ALL) if x in out[0]["content"]}
        good = bool(need & got); ok += good and bool(need); quiet += not need and k == 0; extra += len(got - need)
        print("OK " if (good if need else not got) else "NO ", q[:48], "|", sorted(got), round(secs[-1], 2), "s")
    print(f"fonti {ok}/{sum(bool(n) for _, n in V.Q)}, silenzio {quiet}/{sum(not n for _, n in V.Q)}, brani in più {extra}, mediana {st.median(secs):.2f} s, prima {secs[0]:.1f} s")
    m.close()

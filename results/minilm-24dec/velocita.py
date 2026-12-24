import time, sys, mlx.core as mx
from ssd_kv.model import load_local
from mlx_lm import batch_generate
m, t = load_local(".models/defiant"); print(type(m).__name__, mx.get_active_memory()>>20)
P = [t.apply_chat_template([dict(role="user", content=f"Scrivi in italiano un breve scambio tra un utente e un assistente sul tema {x}. L'utente comunica una decisione. Poi scrivi un altro messaggio dell'utente, giorni dopo, a cui serve quella decisione.")], add_generation_prompt=True, enable_thinking=False) for x in ("giardino","fatture","sito web","database","viaggi","scuola","cucina","auto","musica","ufficio","palestra","foto","tasse","libri","casa","salute")]
n = int(sys.argv[1]); a = time.time(); r = batch_generate(m, t, P[:n], max_tokens=160, verbose=True); print(n, round(time.time()-a, 1), "s"); print(r.texts[0][:700]); print("===", r.texts[min(5,n-1)][:500])

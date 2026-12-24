"""Third training. Examples are split by exchange, so no passage or question of the internal check is seen in
training, and three kinds of variant are built from the examples themselves, one for each way of failing:
the fact buried in another request, the answer that adds nothing, a passage that starts from the middle."""
import json, random, re, sys
from pathlib import Path
sys.path[:0] = [".", "results/minilm-24dec"]
import addestra as A
R = Path("results/minilm-24dec")
SHORT = ["Va bene.", "Ricevuto.", "Segnato.", "D'accordo.", "Ok, ne tengo conto.", "Perfetto.", "Capito."]
JOIN = [" Ah, ", " Comunque ", " A proposito, ", " E ricorda: ", " ", " Tieni conto che ", "\n"]

def good():
    out = []
    for line in open(R/"esempi.jsonl"):
        e = json.loads(line); j = e["giudizio"]
        if j[0] == 1 and j[2] == 0 and j[4] == 0: out.append(e)
    random.Random(11).shuffle(out); return out

def low(s): return s[:1].lower() + s[1:]
def pairs(es, rnd, variants):
    rows = []
    for n, e in enumerate(es):
        j = e["giudizio"]; said, reply = e["PASSATO"], e["RISPOSTA"]
        whole = f"Utente: {said}\nAssistente: {reply}"; near = f"Utente: {e['VICINO']}\nAssistente: Va bene."
        pos = [e["DOMANDA"]] + ([e["COMPITO"]] if j[1] else [])
        neg = [e["GENERALE"], e["ESTRANEA"]] + ([e["ALTRO"]] if not j[3] else []) + ([e["COMPITO"]] if not j[1] else [])
        rows += [(q, whole, 1.0) for q in pos] + [(q, whole, 0.0) for q in neg] + [(q, near, 0.0) for q in pos + neg[:1]]
        if not variants: continue
        o = es[(n + rnd.randrange(1, len(es))) % len(es)]          # another subject
        ask = o["GENERALE"]
        first = rnd.random() < .7
        text = ask + rnd.choice(JOIN) + low(said) if first else said + " " + ask
        buried = f"Utente: {text}\nAssistente: {rnd.choice([reply, 'Fatto. ' + reply, 'Ecco fatto.'])}"
        brief = f"Utente: {said}\nAssistente: {rnd.choice(SHORT)}"
        rows += [(q, rnd.choice([buried, brief]) if rnd.random() < .5 else buried, 1.0) for q in pos]
        rows += [(e["DOMANDA"], brief, 1.0)]
        # The request it was buried in does not need it; nor does small talk about the same subject.
        rows += [(ask, buried, 0.0), (rnd.choice(neg), buried, 0.0), (rnd.choice(neg), brief, 0.0)]
        # The same buried shape holding a different fact.
        rows += [(e["DOMANDA"], f"Utente: {ask}{rnd.choice(JOIN)}{low(e['VICINO'])}\nAssistente: {rnd.choice(SHORT)}", 0.0)]
        rows += [(rnd.choice(pos), f"Utente: {o['PASSATO']}\nAssistente: {o['RISPOSTA']}", 0.0)]
    return rows

if __name__ == "__main__":
    # Batches differ in length: without a limit MLX keeps a buffer for each and reaches 18 GB.
    A.mx.set_cache_limit(512 << 20); A.mx.set_memory_limit(8 << 30)
    tag, variants, seed, epochs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    es = good(); cut = len(es) // 10
    docs = [p for f in sorted(Path("docs").glob("*.md")) for p in re.split(r"\n\s*\n", f.read_text()) if len(p) > 200][:400]
    rnd = random.Random(3 + seed)
    dev = pairs(es[:cut], random.Random(1), 1)
    train = A.noise(pairs(es[cut:], rnd, variants), docs, rnd); rnd.shuffle(train)
    print("scambi", len(es) - cut, "+", cut, "di controllo; coppie", len(train), "positive", sum(v for *_, v in train), flush=True)
    A.run(train, dev, epochs=epochs, seed=seed, size=24, lr=3e-5, tag=tag)

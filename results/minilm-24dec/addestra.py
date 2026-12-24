"""Fine-tune MiniLM on the memory task: does this passage hold something the message needs?
Word embeddings stay frozen (384 MB of the 449), so only the 12 layers and the head are trained."""
import json, math, random, sys, time
from pathlib import Path
sys.path[:0] = [".", "results/minilm-24dec"]
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim, numpy as np
from mlx.utils import tree_flatten, tree_map
from rete import load, tokenizer, batch, score
R = Path("results/minilm-24dec")

def examples(path=R/"esempi.jsonl", strict=True):
    """One past exchange with the messages that need it and those that do not.
    Only examples where the second reading confirmed the intended roles."""
    rows, rnd = [], random.Random(7)
    for line in open(path):
        e = json.loads(line); j = e["giudizio"]
        if strict and (j[0] != 1 or j[2] != 0 or j[4] != 0): continue
        whole = f"Utente: {e['PASSATO']}\nAssistente: {e['RISPOSTA']}"
        near = f"Utente: {e['VICINO']}\nAssistente: Va bene."
        pos = [e["DOMANDA"]] + ([e["COMPITO"]] if j[1] else [])
        neg = [e["GENERALE"], e["ESTRANEA"]] + ([e["ALTRO"]] if not j[3] else []) + ([e["COMPITO"]] if not j[1] else [])
        rows += [(q, whole, 1.0) for q in pos] + [(q, whole, 0.0) for q in neg]
        rows += [(q, near, 0.0) for q in pos + neg[:1]]      # same subject, wrong fact
    rnd.shuffle(rows); return rows

def noise(rows, docs, rnd):
    """Paragraphs of the documentation as further negatives: what the index returns most of the time."""
    return rows + [(q, rnd.choice(docs), 0.0) for q, _, _ in rows[:len(rows)//3]]

def loss_fn(model, ids, mask, y):
    logits = model(ids, mask)
    return nn.losses.binary_cross_entropy(logits, y, with_logits=True, reduction="mean")

def run(rows, dev_rows, epochs=2, lr=2e-5, size=16, seed=0, tag=""):
    mx.random.seed(seed); model, tok = load("mini"), tokenizer()
    frozen = {"words"}
    model.apply_to_modules(lambda k, m: m.freeze() if k.split(".")[0] in frozen else None)
    trainable = sum(v.size for k, v in tree_flatten(model.trainable_parameters()))
    steps = max(10, epochs * (len(rows) // size)); warmup = max(1, steps // 10)
    warm = optim.join_schedules([optim.linear_schedule(0, lr, warmup), optim.cosine_decay(lr, steps - warmup, lr / 10)], [warmup])
    opt = optim.AdamW(learning_rate=warm, weight_decay=0.01)
    state = [model.state, opt.state]
    def step(ids, mask, y):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, ids, mask, y)
        grads = optim.clip_grad_norm(grads, 1.0)[0]
        opt.update(model, grads); return loss
    print(f"{tag} {trainable/1e6:.1f}M addestrabili, {len(rows)} coppie, {steps} passi", flush=True)
    t0, seen = time.time(), 0
    for epoch in range(epochs):
        model.train()
        order = sorted(range(len(rows)), key=lambda i: (len(rows[i][1]) + len(rows[i][0])) // 200 * 1000 + random.Random(epoch * 7919 + i).random())
        groups = [order[a:a+size] for a in range(0, len(order) - size + 1, size)]
        random.Random(epoch).shuffle(groups)
        for n, g in enumerate(groups):
            part = [rows[i] for i in g]
            ids, mask = batch(tok, [(q, t) for q, t, _ in part])
            loss = step(ids, mask, mx.array([v for _, _, v in part]))
            mx.eval(state); seen += 1
            if n % 50 == 0: print(f"  epoca {epoch} passo {n}/{len(groups)} perdita {loss.item():.4f} {(time.time()-t0)/seen:.2f} s/passo", flush=True)
        model.eval()
        s = score(model, tok, [(q, t) for q, t, _ in dev_rows])
        y = [v for _, _, v in dev_rows]
        auc = sum((a > b) + .5 * (a == b) for a, p in zip(s, y) if p for b, q in zip(s, y) if not q) / (sum(y) * (len(y) - sum(y)))
        print(f"  fine epoca {epoch}: area sulle coppie di controllo {auc:.3f}", flush=True)
        if tag:
            mx.save_safetensors(str(R / f"{tag}-epoca{epoch}.safetensors"), dict(tree_flatten(model.parameters())))
    return model, tok


if __name__ == "__main__":
    import re
    rows = examples()
    docs = [p for f in sorted(Path("docs").glob("*.md")) for p in re.split(r"\n\s*\n", f.read_text()) if len(p) > 200][:400]
    rnd = random.Random(3)
    cut = max(200, len(rows) // 10)
    dev_rows, train_rows = rows[:cut], noise(rows[cut:], docs, rnd)
    print("coppie", len(train_rows), "positive", sum(v for _, _, v in train_rows))
    run(train_rows, dev_rows, epochs=int(sys.argv[1]) if sys.argv[1:] else 3, tag="minilm")

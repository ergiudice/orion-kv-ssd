"""Same examples, same recipe, on Setaccio: is it a better starting point?"""
import random, re, sys, time
from pathlib import Path
sys.path[:0] = [".", "results/minilm-24dec"]
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten
import setaccio as S
from addestra import examples, noise
R = Path("results/minilm-24dec")

def loss_fn(model, ids, mask, y):
    return nn.losses.binary_cross_entropy(model(ids, mask), y, with_logits=True, reduction="mean")

def run(rows, dev_rows, epochs=2, lr=1e-5, size=8, tag="setaccio-memoria"):
    mx.random.seed(0); model, tok = S.load(), S.tokenizer()
    model.apply_to_modules(lambda k, m: m.freeze() if k == "tok" else None)
    steps = max(10, epochs * (len(rows) // size)); warm = max(1, steps // 10)
    opt = optim.AdamW(learning_rate=optim.join_schedules(
        [optim.linear_schedule(0, lr, warm), optim.cosine_decay(lr, steps - warm, lr / 10)], [warm]), weight_decay=0.01)
    state = [model.state, opt.state]
    print(f"{tag} {sum(v.size for _, v in tree_flatten(model.trainable_parameters()))/1e6:.1f}M addestrabili, {steps} passi", flush=True)
    t0 = time.time(); seen = 0
    for epoch in range(epochs):
        model.train()
        order = sorted(range(len(rows)), key=lambda i: (len(rows[i][1]) + len(rows[i][0])) // 200 * 1000 + random.Random(epoch * 7919 + i).random())
        groups = [order[a:a+size] for a in range(0, len(order) - size + 1, size)]
        random.Random(epoch).shuffle(groups)
        for n, g in enumerate(groups):
            part = [rows[i] for i in g]
            ids, mask = S.batch(tok, [(q, t) for q, t, _ in part])
            loss, grads = nn.value_and_grad(model, loss_fn)(model, ids, mask, mx.array([v for _, _, v in part]))
            opt.update(model, optim.clip_grad_norm(grads, 1.0)[0]); mx.eval(state); seen += 1
            if n % 100 == 0: print(f"  epoca {epoch} passo {n}/{len(groups)} perdita {loss.item():.4f} {(time.time()-t0)/seen:.2f} s/passo", flush=True)
        model.eval()
        s = S.score(model, tok, [(q, t) for q, t, _ in dev_rows]); y = [v for _, _, v in dev_rows]
        auc = sum((a > b) + .5 * (a == b) for a, p in zip(s, y) if p for b, q in zip(s, y) if not q) / (sum(y) * (len(y) - sum(y)))
        print(f"  fine epoca {epoch}: area sulle coppie di controllo {auc:.3f}", flush=True)
        mx.save_safetensors(str(R / f"{tag}-epoca{epoch}.safetensors"), dict(tree_flatten(model.parameters())))

if __name__ == "__main__":
    rows = examples()
    docs = [p for f in sorted(Path("docs").glob("*.md")) for p in re.split(r"\n\s*\n", f.read_text()) if len(p) > 200][:400]
    cut = max(200, len(rows) // 10)
    run(noise(rows[cut:], docs, random.Random(3)), rows[:cut], epochs=2)

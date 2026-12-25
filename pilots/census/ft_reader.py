"""Input reader: distilbert-base-uncased fine-tuned end-to-end on the 600 probe-train items of resample 0 (one seed, fixed
hyperparameters lr 5e-5, 4 epochs, batch 16, linear decay; NOT tuned, NOT 3 seeds: partial version of reader (4))."""
import torch, json, numpy as np, time, sys
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(4)
pool = json.load(open("out/pool.json")); tok = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
res = {}
for prop in ["emotion", "irony", "offensive", "agnews"]:
    t0 = time.time(); torch.manual_seed(0)
    T = pool[prop]["text"]; y = torch.tensor(pool[prop]["y"]); perm = np.random.default_rng(100).permutation(1100); tr, te = perm[:600], perm[600:]
    m = AutoModelForSequenceClassification.from_pretrained("distilbert/distilbert-base-uncased", num_labels=int(y.max()) + 1, use_safetensors=True)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.01); E = 4; steps = E * ((600 + 15) // 16)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps)); g = torch.Generator().manual_seed(0)
    m.train()
    for ep in range(E):
        o = torch.randperm(600, generator=g).numpy()
        for i in range(0, 600, 16):
            idx = tr[o[i:i+16]]; e = tok([T[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=48)
            loss = m(**e, labels=y[idx]).loss; loss.backward(); opt.step(); sch.step(); opt.zero_grad()
    m.eval(); pred = []
    with torch.no_grad():
        for i in range(0, 500, 64):
            idx = te[i:i+64]; e = tok([T[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=48)
            pred.append(m(**e).logits.argmax(-1))
    cor = (torch.cat(pred) == y[te]).numpy(); res[prop] = cor
    print(prop, "ft-distilbert acc %.1f" % (100 * cor.mean()), "%.0fs" % (time.time() - t0), flush=True)
    np.savez("out/ft_reader_correct.npz", **res)

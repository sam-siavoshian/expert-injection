"""Quickstart: graft a small digit classifier into a language model, in about three minutes on a laptop CPU.

    python examples/quickstart_digits.py

Neither network is fine-tuned.  The language model learns to say what the classifier sees, to answer a
question the classifier never answers itself (is the classifier's guess right?), and to ignore the
classifier on prompts that have nothing to do with it.
"""
import torch, torch.nn as nn
from sklearn.datasets import load_digits
import graft

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16.0, dtype=torch.float32), torch.tensor(y)
perm = torch.randperm(len(X)); X, y = X[perm], y[perm]
Xtr, ytr, Xte, yte = X[:1200], y[:1200], X[1200:], y[1200:]


class DigitNet(nn.Module):                      # the "expert": any nn.Module works
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        return self.head(self.body(x))


expert = DigitNet()
opt = torch.optim.Adam(expert.parameters(), 3e-3)
for _ in range(150):                            # deliberately short: the expert should make some mistakes
    loss = nn.functional.cross_entropy(expert(Xtr), ytr); opt.zero_grad(); loss.backward(); opt.step()
expert.eval()
with torch.no_grad():
    pred_tr, pred_te = expert(Xtr).argmax(1), expert(Xte).argmax(1)
print(f"expert accuracy: {(pred_te == yte).float().mean():.3f}")

# 1. attach.  graft.ports(expert, Xtr[:8]) lists the sub-modules you can name here.
g = graft.attach("HuggingFaceTB/SmolLM2-135M-Instruct", expert, Xtr[:256], read=["body", "head"])
print(f"bridge parameters: {g.n_parameters():,}")

# 2. examples: (prompt, expert input, what the language model should say)
ASK_DIGIT = ["Which digit is this?", "What number do you see?", "Name the digit in the image."]
ASK_RIGHT = ["Is the classifier's guess correct?", "Did the classifier get this one right?"]
examples = []
for i in range(len(Xtr)):
    for p in ASK_DIGIT:
        examples.append(dict(prompt=p, x=Xtr[i], answer=str(int(pred_tr[i]))))
    for p in ASK_RIGHT:
        examples.append(dict(prompt=p, x=Xtr[i], answer="yes" if pred_tr[i] == ytr[i] else "no"))

# 3. train the bridge only
g.fit(examples, steps=600, log_every=100)

# 4. use it, on held-out images and a held-out phrasing
n = 200; hit = 0
for i in range(n):
    out = g.generate("Tell me which digit this is.", Xte[i], max_new_tokens=1)
    hit += out["text"].strip() == str(int(pred_te[i]))
print(f"language model names the classifier's digit (unseen phrasing, unseen images): {hit / n:.3f}")
# The bridge is trained on the FIRST token of the reply; what follows is the language model on its own.
for prompt, n_tok in [("Which digit is this?", 1), ("What is the capital of France?", 12)]:
    out = g.generate(prompt, Xte[0], max_new_tokens=n_tok); base = g.base_generate(prompt, max_new_tokens=n_tok)
    print(f"\n> {prompt}\n  gate open: {out['gate_open']}\n  grafted : {out['text']!r}\n  base    : {base['text']!r}")
g.save("digits_bridge.pt")

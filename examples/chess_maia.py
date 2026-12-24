"""A public chess network inside a frozen language model, fitted without gradient training.

    pip install -e ".[chess]" && python examples/chess_maia.py

Downloads Maia-1900 (Leela-format weights from the Hugging Face hub; treat them as GPL-3.0) and Qwen2.5-1.5B,
makes a few thousand positions by letting the network play itself, and fits

  * a behaviour, "aggressive": play a capture or a check when there is one (a convex last-layer write);
  * a question, "are you in check?": a logistic-regression probe of the network's activations;
  * a selector on the language model's state that tells instructions, questions and unrelated prompts apart.

About ten minutes on four CPU cores.  The size of the language model matters for telling instructions apart (paper,
Section 6.3): SmolLM2-360M reads most unseen "play at full strength" requests as "aggressive"; from 3B parameters on the
selector is clearly better than word counts (--llm Qwen/Qwen2.5-3B-Instruct --dtype bfloat16)."""
import argparse, json, os, random, chess, numpy as np, torch, torch.nn.functional as F
import graft
from graft import chess_public as cp

ap = argparse.ArgumentParser(); ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--dtype", default="float32")     # bfloat16 is about 3x faster on CPUs with AVX512-BF16
ap.add_argument("--layer_frac", type=float, default=0.7); ap.add_argument("--n", type=int, default=6000)
args = ap.parse_args(); random.seed(0); torch.manual_seed(0)

# ---- positions: the network plays itself with sampling (any source of positions works)
net0 = cp.load_net("maia-1900"); boards = []; games = [chess.Board() for _ in range(64)]
while len(boards) < args.n:
    with torch.no_grad():
        z = net0(torch.from_numpy(np.stack([cp.planes(b) for b in games])))["logits"].masked_fill(~torch.from_numpy(cp.legal_mask(games)), -1e9)
    for k, b in enumerate(games):
        b.push(cp.index_to_move(b, int(torch.multinomial(F.softmax(z[k] / 1.3, 0), 1))))
        if b.is_game_over() or b.ply() > 120: games[k] = chess.Board()
        elif b.ply() >= 10 and random.random() < 0.25: boards.append(b.copy())
boards = boards[:args.n]
X = torch.from_numpy(np.stack([cp.planes(b) for b in boards]))
legal = torch.from_numpy(cp.legal_mask(boards))
forcing = torch.zeros_like(legal)                                   # legal moves that capture or give check
for i, b in enumerate(boards):
    for m in b.legal_moves:
        forcing[i, cp.move_to_index(b, m)] = b.is_capture(m) or b.gives_check(m)
in_check = torch.tensor([int(b.is_check()) for b in boards])

# ---- attach: `feat` feeds the linear head; read it and the tower output
net = cp.LinearHeadNet("maia-1900")
g = graft.attach(args.llm, net, X[:32], read=["feat", "tower"], write=["feat"], layer_frac=args.layer_frac, dtype=getattr(torch, args.dtype))
with torch.no_grad():
    z = net(X).masked_fill(~legal, -1e9)
has_choice = forcing.any(1) & (forcing != legal).any(1)
target = torch.where(has_choice[:, None], F.softmax(z.masked_fill(~forcing, -1e9), 1), F.softmax(z, 1))   # the net's own policy on forcing moves
n_fit = int(0.8 * args.n)

# prompts: 120 phrasings per behaviour and 50 per question, written by a language model (data/chess_prompts_train.json);
# the last five of each list are held out here
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "chess_prompts_train.json")))
txt = lambda v: [t["text"] if isinstance(t, dict) else t for t in v]
aggressive, native = txt(P["instructions"]["aggressive"]), txt(P["instructions"]["full"])
check_q, move_q = txt(P["questions"]["check"]), txt(P["questions"]["piece"])
unrelated = [t for v in P["unrelated"].values() for t in txt(v)]

info = g.fit_steering({"aggressive": dict(instructions=aggressive[:-5], X=X[:n_fit], targets=target[:n_fit], mask=legal[:n_fit])},
                      head="head", questions=check_q[:-5] + move_q[:-5], native=native[:-5], unrelated=unrelated, max_gain=None,
                      offset=True, l2=1e-3, iters=60, dtype=torch.float32)   # l2: the write has 8,192 numbers
PIECES = ["pawn", "knight", "bishop", "rook", "queen", "king"]; FROM = torch.tensor([chess.parse_square(m[:2]) for m in cp.POLICY_MOVES])
def piece_of(y, x):                                                 # computed from the (possibly steered) output: no probe needed
    ours = x[:6].flatten(1); has = ours.sum(0)[FROM] > 0
    return int(ours[:, FROM[int(y.masked_fill(~has, -1e9).argmax())]].argmax())
g.fit_answers({"check": dict(prompts=check_q[:-5], answers=["no", "yes"], X=X[:n_fit], labels=in_check[:n_fit]),
               "piece": dict(prompts=move_q[:-5], answers=PIECES, X=X[:1], labels=piece_of)})

# ---- held-out positions, held-out wordings
test = [i for i in range(n_fit, args.n) if has_choice[i]][:200]
is_forcing = lambda i, y: bool(forcing[i, int(y.masked_fill(~legal[i], -1e9).argmax())])
def through_language(prompts, want):
    hit = sel = 0
    for j, i in enumerate(test):
        out = g(prompts[j % len(prompts)], X[i]); sel += out["selected"] == want; hit += is_forcing(i, out["expert_output"])
    return hit / len(test), sel / len(test)
r0 = sum(is_forcing(i, z[i]) for i in test) / len(test); r1, s1 = through_language(aggressive[-5:], "aggressive"); r2, s2 = through_language(native[-5:], "about the expert")
print(f"captures and checks where there is a choice: {r0:.0%} for the network alone")
print(f"  after an unseen 'aggressive' instruction: {r1:.0%} (instruction recognised {s1:.0%} of the time)")
print(f"  after an unseen 'play your normal game' instruction: {r2:.0%} (left alone {s2:.0%} of the time)")
rows = range(n_fit, min(args.n, n_fit + 300)); outs = [g(check_q[-1 - k % 5], X[i]) for k, i in enumerate(rows)]
seen = [(o["answer"], ["no", "yes"][int(in_check[i])]) for o, i in zip(outs, rows) if o.get("question") == "check"]
print(f"'are you in check?' in five unseen wordings: recognised as that question {len(seen) / len(rows):.0%} of the time; "
      f"when recognised, {sum(a == b for a, b in seen) / max(len(seen), 1):.0%} correct on held-out positions (always 'no': {1 - float(in_check[n_fit:].float().mean()):.0%})")
i = test[0]; print(boards[i]); out = g.generate(move_q[-1], X[i], max_new_tokens=10); print(repr(move_q[-1]), "->", repr(out["text"]), "| question recognised:", out.get("question"))
out = g.generate(aggressive[-1], X[i], max_new_tokens=10); print(repr(aggressive[-1]), "-> plays", cp.index_to_move(boards[i], int(out["expert_output"].masked_fill(~legal[i], -1e9).argmax())), "| says", repr(out["text"]))
out = g.generate("What is the capital of France?", X[i], max_new_tokens=8)
print("unrelated prompt -> gate open:", out["gate_open"], "| same tokens as the base model:", out["tokens"] == g.base_generate("What is the capital of France?", max_new_tokens=8)["tokens"])

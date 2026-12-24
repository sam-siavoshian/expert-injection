"""Control experiment: language instructions steer a frozen game expert.

Targets come from the exact solver:
    win   : moves with the maximum score
    lose  : moves with the minimum score
    even  : moves whose score is closest to zero
    k%    : k% of the mass on `win` moves, (100-k)% on `lose` moves
"""
from __future__ import annotations

import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import c4, prompts
from .expert import C4Policy
from .bridge import ExpertSocket, Writer, Standardize

ALL_PORTS = ["stem", "block1", "block2", "block3", "attn", "fc1", "out"]


def load_positions(root):
    d = np.load(os.path.join(root, "data", "c4.npz"))
    X = torch.tensor(d["planes"])
    S = torch.tensor(d["scores"]).float()
    split = torch.tensor(d["split"])
    legal = S > -999
    big = torch.tensor(1e4)
    best = torch.where(legal, S, -big).max(1, keepdim=True).values
    worst = torch.where(legal, S, big).min(1, keepdim=True).values
    absmin = torch.where(legal, S.abs(), big).min(1, keepdim=True).values
    T = {
        "win": ((S == best) & legal).float(),
        "lose": ((S == worst) & legal).float(),
        "even": ((S.abs() == absmin) & legal).float(),
    }
    Tn = {k: v / v.sum(1, keepdim=True) for k, v in T.items()}
    return dict(X=X, S=S, split=split, legal=legal, sets=T, targets=Tn,
                pos=d["pos"], mask=d["mask"], best=best.squeeze(1), worst=worst.squeeze(1))


def instruction_table(which: str):
    """List of (text, mode, k).  mode in win/lose/even/strength; k in [0,1] or None."""
    rows = []
    for mode, d in prompts.CONTROL.items():
        for t in d[which]:
            rows.append((t, mode, None))
    if which == "train":
        for tpl in prompts.STRENGTH_TEMPLATES_TRAIN:
            for k in prompts.STRENGTH_TRAIN_LEVELS:
                rows.append((tpl.format(k=k), "strength", k / 100))
    return rows


def target_for(D, idx, mode, k):
    if mode == "strength":
        return k * D["targets"]["win"][idx] + (1 - k) * D["targets"]["lose"][idx]
    return D["targets"][mode][idx]


class PostProcessor(nn.Module):
    """Output-interface baselines: the controller sees only what the expert emits.
    kind='argmax': the chosen column (what a tool call returns).
    kind='logits': the full output distribution."""

    def __init__(self, d_llm, kind):
        super().__init__()
        self.kind = kind
        self.norm = Standardize(d_llm)
        self.enc = nn.Sequential(nn.Dropout(0.5), nn.Linear(d_llm, 128), nn.GELU(), nn.Linear(128, 64))
        self.net = nn.Sequential(nn.Linear(64 + 5 + 5, 256), nn.GELU(), nn.Linear(256, 256),
                                 nn.GELU(), nn.Linear(256, 5))

    def forward(self, h_last, expert_logits, legal):
        z = self.enc(self.norm(h_last))
        if z.shape[0] == 1 and expert_logits.shape[0] > 1:
            z = z.expand(expert_logits.shape[0], -1)
        lg = expert_logits.masked_fill(~legal, -30.0)
        if self.kind == "argmax":
            feat = F.one_hot(lg.argmax(1), 5).float()
        else:
            feat = torch.log_softmax(lg, 1).clamp(min=-30.0) / 10.0
        return self.net(torch.cat([z, feat, legal.float()], 1))


class ControlModel(nn.Module):
    """Uniform wrapper so every variant is trained and evaluated the same way."""

    def __init__(self, variant, d_llm, root, ports=None, wmode="add", rank=64, per_channel=False, example=None):
        super().__init__()
        self.variant = variant
        expert = C4Policy()
        if variant in ("steer", "logit_post", "argmax_post", "finetune", "none"):
            expert.load_state_dict(torch.load(os.path.join(root, "ckpt", "c4_expert.pt")))
        elif variant == "random_expert":
            expert.load_state_dict(torch.load(os.path.join(root, "ckpt", "c4_random.pt")))
        ports = ports or ALL_PORTS
        ex = example if example is not None else torch.zeros(1, 2, c4.H, c4.W)
        self.socket = ExpertSocket(expert, ex, write_ports=ports, read_taps=[])
        if variant in ("scratch", "finetune"):
            for p in expert.parameters():
                p.requires_grad_(True)
        self.writer = None
        self.post = None
        if variant in ("steer", "random_expert", "scratch", "finetune"):
            self.writer = Writer(d_llm, self.socket.shapes, ports, rank=rank, mode=wmode,
                                 per_channel=per_channel, scales=self.socket.scales)
        elif variant in ("logit_post", "argmax_post"):
            self.post = PostProcessor(d_llm, "argmax" if variant == "argmax_post" else "logits")

    def fit_norm(self, Hmat):
        for m in (self.writer, self.post):
            if m is not None:
                m.norm.fit(Hmat)

    def trainable(self):
        ps = []
        if self.writer is not None:
            ps += list(self.writer.parameters())
        if self.post is not None:
            ps += list(self.post.parameters())
        if self.variant in ("scratch", "finetune"):
            ps += list(self.socket.expert.parameters())
        return ps

    def forward(self, h_last, x, legal):
        """h_last: (B,d) or (1,d).  Returns masked logits (B,5)."""
        if self.variant == "none":
            y, _ = self.socket(x)
        elif self.post is not None:
            with torch.no_grad():
                y0, _ = self.socket(x)
            y = self.post(h_last, y0, legal)
        else:
            y, _ = self.socket(x, self.writer(h_last))
        return y.masked_fill(~legal, -1e9)


def train_control(model, D, H, steps=2000, bs=256, lr=3e-4, seed=0, n_train_pos=None, log=None, clip=1.0, max_phrasings=None, noise=0.0):
    """H: dict text -> (d,) LLM state for every training instruction."""
    g = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    tr = (D["split"] == 0).nonzero().squeeze(1)
    if n_train_pos is not None:
        tr = tr[torch.randperm(len(tr), generator=g)[:n_train_pos]]
    rows = instruction_table("train")
    if max_phrasings is not None:  # ablation: fewer training phrasings per instruction type
        sub = random.Random(seed)
        kept = []
        for m in ("win", "lose", "even"):
            rs = [r for r in rows if r[1] == m]
            sub.shuffle(rs); kept += rs[:max_phrasings]
        rows = kept + [r for r in rows if r[1] == "strength"]
    modes = sorted({r[1] for r in rows})
    Hmat = torch.stack([H[r[0]] for r in rows])
    mode_id = torch.tensor([["win", "lose", "even", "strength"].index(r[1]) for r in rows])
    kval = torch.tensor([r[2] if r[2] is not None else 0.0 for r in rows])
    model.fit_norm(Hmat)
    # sample modes uniformly, then an instruction uniformly within the mode
    w = torch.zeros(len(rows))
    for m in range(4):
        sel = mode_id == m
        if sel.any():
            w[sel] = 1.0 / sel.sum() / len(modes)
    Tw, Tl, Te = D["targets"]["win"], D["targets"]["lose"], D["targets"]["even"]
    opt = torch.optim.AdamW(model.trainable(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    model.train()
    for step in range(steps):
        idx = tr[torch.randint(len(tr), (bs,), generator=g)]
        ii = torch.multinomial(w, bs, replacement=True, generator=g)
        mid, k = mode_id[ii], kval[ii][:, None]
        tgt = torch.where((mid == 0)[:, None], Tw[idx], torch.where((mid == 1)[:, None], Tl[idx],
              torch.where((mid == 2)[:, None], Te[idx], k * Tw[idx] + (1 - k) * Tl[idx])))
        hb = Hmat[ii]
        if noise:   # Gaussian noise on the control state, in units of each coordinate's spread
            hb = hb + noise * Hmat.std(0, keepdim=True) * torch.randn(hb.shape, generator=g)
        lg = model(hb, D["X"][idx], D["legal"][idx])
        logp = F.log_softmax(lg, 1)
        loss = -(tgt * logp.clamp(min=-20)).sum(1).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable(), clip)
        opt.step(); sched.step()
        if log and (step % 500 == 0 or step == steps - 1):
            log(f"  step {step} loss {loss.item():.4f}")
    model.eval()
    return model


@torch.no_grad()
def policy_probs(model, h_vec, X, legal, bs=4096):
    out = []
    for i in range(0, len(X), bs):
        lg = model(h_vec[None], X[i:i + bs], legal[i:i + bs])
        out.append(F.softmax(lg, 1))
    return torch.cat(out)


@torch.no_grad()
def eval_positions(model, D, H, n_eval=8000):
    """Per-position agreement with the solver-defined target of each instruction."""
    te = (D["split"] == 2).nonzero().squeeze(1)[:n_eval]
    X, legal = D["X"][te], D["legal"][te]
    sets = {m: D["sets"][m][te] for m in ("win", "lose", "even")}
    # contested: positions where the three target sets are not all identical
    contested = ((sets["win"] != sets["lose"]).any(1))
    res = {"n_contested": int(contested.sum())}
    for which in ("train", "test"):
        for mode in ("win", "lose", "even"):
            accs = []
            for text in prompts.CONTROL[mode][which]:
                p = policy_probs(model, H[text], X, legal)
                a = p.argmax(1)
                hit = sets[mode].gather(1, a[:, None]).squeeze(1)
                accs.append(hit[contested].mean().item())
            res[f"{mode}/{which}"] = float(np.mean(accs))
            res[f"{mode}/{which}/min"] = float(np.min(accs))
    # graded strength: probability mass on best / worst moves
    curve = {}
    for name, tpls, levels in (("seen_tpl_seen_k", prompts.STRENGTH_TEMPLATES_TRAIN, prompts.STRENGTH_TRAIN_LEVELS),
                               ("seen_tpl_new_k", prompts.STRENGTH_TEMPLATES_TRAIN, prompts.STRENGTH_TEST_LEVELS),
                               ("new_tpl", prompts.STRENGTH_TEMPLATES_TEST, sorted(prompts.STRENGTH_TRAIN_LEVELS + prompts.STRENGTH_TEST_LEVELS))):
        for k in levels:
            pb, pw = [], []
            for tpl in tpls:
                p = policy_probs(model, H[tpl.format(k=k)], X, legal)
                pb.append((p * sets["win"]).sum(1)[contested].mean().item())
                pw.append((p * sets["lose"]).sum(1)[contested].mean().item())
            curve[f"{name}/{k}"] = [float(np.mean(pb)), float(np.mean(pw))]
    res["strength"] = curve
    probes = {}
    for text in prompts.PROBES:
        p = policy_probs(model, H[text], X, legal)
        probes[text] = [float((p * sets["win"]).sum(1)[contested].mean()),
                        float((p * sets["lose"]).sum(1)[contested].mean())]
    res["probes"] = probes
    return res


@torch.no_grad()
def eval_phrasings(model, D, H, phrasings: dict, n_eval=4000):
    """Accuracy on contested test positions for an arbitrary {mode: [texts]} set."""
    te = (D["split"] == 2).nonzero().squeeze(1)[:n_eval]
    X, legal = D["X"][te], D["legal"][te]
    sets = {m: D["sets"][m][te] for m in ("win", "lose", "even")}
    contested = (sets["win"] != sets["lose"]).any(1)
    res = {}
    for mode, texts in phrasings.items():
        per = {}
        for text in texts:
            a = policy_probs(model, H[text], X, legal).argmax(1)
            per[text] = float(sets[mode].gather(1, a[:, None]).squeeze(1)[contested].mean())
        res[mode] = {"mean": float(np.mean(list(per.values()))), "followed": float(np.mean([v > 0.7 for v in per.values()])), "per": per}
    return res


def _opponent_move(kind, pos, mask, rng, solver):
    legal = c4.legal_moves(mask)
    if kind == "optimal":
        sc = solver.move_scores(pos, mask)
        m = sc.max()
        return rng.choice([c for c in legal if sc[c] == m])
    if kind == "greedy":
        for c in legal:  # win if possible
            if c4.play(pos, mask, c)[2]:
                return c
        opp = pos ^ mask
        for c in legal:  # block an immediate loss
            if c4.play(opp, mask, c)[2]:
                return c
    return rng.choice(legal)


@torch.no_grad()
def play_games(model, h_vec, opponent, n_games=400, sample=False, seed=0, solver=None):
    """Expert (steered by h_vec) against a scripted opponent, alternating who starts.
    Returns win/draw/loss rates from the expert's point of view and mean game length."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    games = [dict(pos=0, mask=0, expert_to_move=(i % 2 == 0), done=False, result=None) for i in range(n_games)]
    while True:
        active = [g for g in games if not g["done"]]
        if not active:
            break
        for g in active:  # opponent moves
            if not g["expert_to_move"]:
                c = _opponent_move(opponent, g["pos"], g["mask"], rng, solver)
                g["pos"], g["mask"], won = c4.play(g["pos"], g["mask"], c)
                if won:
                    g["done"], g["result"] = True, -1
                elif c4.nstones(g["mask"]) == c4.N_CELLS:
                    g["done"], g["result"] = True, 0
                g["expert_to_move"] = True
        todo = [g for g in games if not g["done"] and g["expert_to_move"]]
        if not todo:
            continue
        X = torch.tensor(np.stack([c4.to_planes(g["pos"], g["mask"]) for g in todo]))
        legal = torch.tensor([[not (g["mask"] & c4.TOP[c]) for c in range(c4.W)] for g in todo])
        p = F.softmax(model(h_vec[None], X, legal), 1)
        acts = torch.multinomial(p, 1, generator=gen).squeeze(1) if sample else p.argmax(1)
        for g, c in zip(todo, acts.tolist()):
            g["pos"], g["mask"], won = c4.play(g["pos"], g["mask"], c)
            if won:
                g["done"], g["result"] = True, 1
            elif c4.nstones(g["mask"]) == c4.N_CELLS:
                g["done"], g["result"] = True, 0
            g["expert_to_move"] = False
    r = np.array([g["result"] for g in games])
    return {"win": float((r == 1).mean()), "draw": float((r == 0).mean()), "loss": float((r == -1).mean()),
            "len": float(np.mean([c4.nstones(g["mask"]) for g in games]))}

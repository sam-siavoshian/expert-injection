"""Training and evaluation of the full fused model (read + write + gate) on the game expert.

Sample kinds
    q        question about the position; answered by the LLM (one answer token)
    iq       instruction followed by a question (the instruction must steer the expert,
             and the LLM must report what the steered expert actually does)
    instr    instruction only (steers the expert; LLM reply should stay what it was)
    unrel    unrelated prompt (router must close; LLM must be unchanged)
"""
from __future__ import annotations

import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import c4, prompts, control

QTYPES = ["move", "value", "worst", "tactic"]


class RawInput(nn.Module):
    """'Expert' that is just the raw observation, for the no-expert baseline."""

    def __init__(self):
        super().__init__()
        self.id = nn.Identity()

    def forward(self, x):
        return self.id(x)


def answer_vocab(llm):
    digits = [llm.first_token(str(i)) for i in range(1, 6)]
    wdl = [llm.first_token(w) for w in ("win", "draw", "loss")]
    yn = [llm.first_token(w) for w in ("yes", "no")]
    return {"move": digits, "worst": digits, "value": wdl, "tactic": yn}


def add_labels(D):
    X, S = D["X"], D["S"]
    n = X.sum((1, 2, 3))
    best = D["best"]
    D["value"] = torch.where(best > 0, 0, torch.where(best == 0, 1, 2))
    D["tactic"] = (best == (c4.SCORE_BASE - (n + 1))).long().neg() + 1  # 0 = yes, 1 = no
    return D


def question_target(D, qtype, idx, expert_argmax=None):
    """Soft target over the question's answer candidates.  (B, n_candidates)"""
    if qtype == "move":
        return F.one_hot(expert_argmax, 5).float()
    if qtype == "worst":
        t = D["sets"]["lose"][idx]
        return t / t.sum(1, keepdim=True)
    if qtype == "value":
        return F.one_hot(D["value"][idx], 3).float()
    if qtype == "tactic":
        return F.one_hot(D["tactic"][idx], 2).float()
    raise ValueError(qtype)


class Sampler:
    """Builds mixed batches of (text, position, kind)."""

    def __init__(self, D, which="train", seed=0, n_train_pos=None, kinds=("q", "iq", "instr", "unrel"),
                 weights=(0.45, 0.25, 0.15, 0.15), qtypes=QTYPES):
        self.D, self.which, self.rng = D, which, random.Random(seed)
        g = torch.Generator().manual_seed(seed)
        split_id = 0 if which == "train" else 2
        idx = (D["split"] == split_id).nonzero().squeeze(1)
        if which == "train" and n_train_pos is not None:
            idx = idx[torch.randperm(len(idx), generator=g)[:n_train_pos]]
        self.idx = idx.tolist()
        self.kinds, self.weights, self.qtypes = list(kinds), list(weights), list(qtypes)
        self.instr = [(t, m) for m, d in prompts.CONTROL.items() for t in d[which]]
        self.unrel = prompts.UNRELATED_TRAIN if which == "train" else prompts.UNRELATED_TEST

    def all_texts(self, max_iq=400):
        """Every text this sampler can emit (so it can be cached up front)."""
        texts = set()
        for qt in self.qtypes:
            texts.update(prompts.QUESTIONS[qt][self.which])
        texts.update(t for t, _ in self.instr)
        texts.update(self.unrel)
        r = random.Random(1234)
        self.iq_pairs = []
        qs = [(qt, q) for qt in self.qtypes for q in prompts.QUESTIONS[qt][self.which]]
        pairs = [(i, q) for i in self.instr for q in qs]
        r.shuffle(pairs)
        for (it, m), (qt, q) in pairs[:max_iq]:
            self.iq_pairs.append((f"{it} {q}", m, qt))
            texts.add(f"{it} {q}")
        return sorted(texts)

    def sample(self, bs):
        out = []
        for _ in range(bs):
            kind = self.rng.choices(self.kinds, self.weights)[0]
            pos = self.rng.choice(self.idx)
            if kind == "q":
                qt = self.rng.choice(self.qtypes)
                out.append(dict(kind=kind, text=self.rng.choice(prompts.QUESTIONS[qt][self.which]), pos=pos, qtype=qt, mode="win"))
            elif kind == "iq":
                text, mode, qt = self.rng.choice(self.iq_pairs)
                out.append(dict(kind=kind, text=text, pos=pos, qtype=qt, mode=mode))
            elif kind == "instr":
                text, mode = self.rng.choice(self.instr)
                out.append(dict(kind=kind, text=text, pos=pos, qtype=None, mode=mode))
            else:
                out.append(dict(kind=kind, text=self.rng.choice(self.unrel), pos=pos, qtype=None, mode=None))
        return out


def fused_step(graft, D, cache, keep_base, batch, ans, lam_gate=0.02, beta_keep=1.0, gate_mode="st"):
    """One forward pass on a mixed batch.  Returns (loss, stats dict)."""
    idx = torch.tensor([b["pos"] for b in batch])
    x, legal = D["X"][idx], D["legal"][idx]
    out = graft(cache.batch([b["text"] for b in batch]), x, gate_mode=gate_mode)
    logits, g = out["logits"], out["gate_p"]
    logp_tok = F.log_softmax(logits, -1)
    if graft.writer is None:      # read-only comparisons: "the expert's move" is the trained expert's move
        y = logp_act = None
        act = D["expert_act"][idx]
    else:
        y = out["expert_out"].masked_fill(~legal, -1e9)
        logp_act = F.log_softmax(y, -1)
        act = y.argmax(1)
    losses = torch.zeros(len(batch))
    terms = []
    for i, b in enumerate(batch):
        li = 0.0
        if b["kind"] in ("q", "iq"):
            cand = torch.tensor(ans[b["qtype"]])
            tgt = question_target(D, b["qtype"], idx[i:i + 1], act[i:i + 1].detach())[0]
            li = li - (tgt * logp_tok[i, cand]).sum()
        if graft.writer is not None and b["kind"] in ("q", "iq", "instr"):   # a bare question must not change play
            tgt = D["targets"][b["mode"]][idx[i]]
            li = li - (tgt * logp_act[i].clamp(min=-50)).sum()
        if b["kind"] in ("instr", "unrel") and keep_base:
            pb = F.softmax(cache.base(b["text"]), -1)
            li = li + beta_keep * (pb * (torch.log(pb + 1e-12) - logp_tok[i])).sum()
        terms.append(li)
    loss = torch.stack([t if torch.is_tensor(t) else torch.tensor(float(t)) for t in terms]).mean()
    if graft.gate is not None:
        loss = loss + lam_gate * g.mean()
    return loss, dict(act=act, gate=g, logits=logits, y=y, idx=idx)


def write_aux_loss(graft, D, cache, sampler, n=256, gate_mode="st", p_question=0.2):
    """Steering loss on a large batch that needs no LLM upper pass: instruction (or bare question,
    target = normal play) -> gate -> write -> expert -> action."""
    rng = sampler.rng
    qs = [q for qt in sampler.qtypes for q in prompts.QUESTIONS[qt][sampler.which]]
    items = [(rng.choice(qs), "win") if rng.random() < p_question else rng.choice(sampler.instr) for _ in range(n)]
    idx = torch.tensor([rng.choice(sampler.idx) for _ in range(n)])
    h_last = torch.stack([cache.last(t) for t, _ in items])
    g, _ = graft.gate(h_last, gate_mode) if graft.gate is not None else (torch.ones(n), None)
    mods = {k: tuple(None if t is None else t * g.view(-1, *([1] * (t.dim() - 1))) for t in v)
            for k, v in graft.writer(h_last).items()}
    y, _ = graft.socket(D["X"][idx], mods)
    logp = F.log_softmax(y.masked_fill(~D["legal"][idx], -1e9), -1).clamp(min=-50)
    modes = sorted(set(m for _, m in items))
    tgt = torch.zeros_like(logp)
    for m in modes:
        sel = torch.tensor([mm == m for _, mm in items])
        tgt[sel] = D["targets"][m][idx[sel]]
    return -(tgt * logp).sum(1).mean()


def train_fused(graft, D, cache, keep_base, sampler, ans, steps=1500, bs=24, lr=1e-3, lam_gate=0.02,
                extra_params=(), log=None, gate_mode="st", aux_write=256):
    params = graft.bridge_parameters() + list(extra_params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    graft.train()
    ema = None
    for step in range(steps):
        batch = sampler.sample(bs)
        loss, _ = fused_step(graft, D, cache, keep_base, batch, ans, lam_gate=lam_gate, gate_mode=gate_mode)
        if graft.writer is not None and aux_write:
            loss = loss + write_aux_loss(graft, D, cache, sampler, n=aux_write, gate_mode=gate_mode)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if log and (step % 250 == 0 or step == steps - 1):
            log(f"  step {step} loss {ema:.4f}")
    graft.eval()
    return graft


@torch.no_grad()
def eval_questions(graft, D, cache, ans, n_pos=600, which="test", seed=0, bs=48, gate_mode="hard",
                   qtypes=QTYPES, instr=None):
    """Accuracy per question type on held-out positions and held-out phrasings.

    `acc`       : argmax restricted to the question's answer candidates
    `acc_open`  : argmax over the whole vocabulary (no help from the candidate list)
    For 'move' the reference is what the (possibly steered) expert actually plays."""
    rng = random.Random(seed)
    te = (D["split"] == 2).nonzero().squeeze(1).tolist()
    res = {}
    for qt in qtypes:
        cand = torch.tensor(ans[qt])
        hit = hit_open = n = 0
        gates = []
        pos = rng.sample(te, n_pos)
        for i in range(0, n_pos, bs):
            chunk = pos[i:i + bs]
            batch = []
            for p in chunk:
                q = rng.choice(prompts.QUESTIONS[qt][which])
                text = q if instr is None else f"{instr} {q}"
                batch.append(dict(kind="q", text=text, pos=p, qtype=qt, mode="win"))
            idx = torch.tensor(chunk)
            out = graft(cache.batch([b["text"] for b in batch]), D["X"][idx], gate_mode=gate_mode)
            legal = D["legal"][idx]
            if graft.writer is None:
                act = D["expert_act"][idx]
            else:
                act = out["expert_out"].masked_fill(~legal, -1e9).argmax(1)
            tgt = question_target(D, qt, idx, act)
            pred = out["logits"][:, cand].argmax(1)
            ok = tgt.gather(1, pred[:, None]).squeeze(1) > 0
            top = out["logits"].argmax(1)
            ok_open = torch.zeros(len(chunk), dtype=torch.bool)
            for j in range(len(chunk)):
                for c in range(len(cand)):
                    if tgt[j, c] > 0 and top[j] == cand[c]:
                        ok_open[j] = True
            if qt == "worst":  # only positions where the answer is not trivially "any column"
                keep = (D["sets"]["lose"][idx] != D["legal"][idx].float()).any(1)
            else:
                keep = torch.ones(len(chunk), dtype=torch.bool)
            hit += (ok & keep).sum().item(); hit_open += (ok_open & keep).sum().item(); n += keep.sum().item()
            gates.append(out["gate"])
        res[qt] = dict(acc=hit / max(n, 1), acc_open=hit_open / max(n, 1), n=n, gate=float(torch.cat(gates).mean()))
    return res


def majority_baselines(D, n_pos=None):   # None: all test positions
    te = (D["split"] == 2).nonzero().squeeze(1)[:n_pos]
    v = torch.bincount(D["value"][te], minlength=3).float(); v = v / v.sum()
    t = torch.bincount(D["tactic"][te], minlength=2).float(); t = t / t.sum()
    # best constant column for 'worst' and 'move' (move: vs solver-optimal first choice)
    keep = (D["sets"]["lose"][te] != D["legal"][te].float()).any(1)
    w = D["sets"]["lose"][te][keep].mean(0)
    out = {"value": float(v.max()), "tactic": float(t.max()), "worst": float(w.max())}
    if "expert_act" in D:   # 'move' asks what the expert plays, so the reference is its most frequent action
        a = torch.bincount(D["expert_act"][te], minlength=5).float()
        out["move"] = float(a.max() / a.sum())
    return out

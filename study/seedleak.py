"""Does a published LoRA adapter show which words it was trained on, once its default-seed starting noise is removed?

The first layer's attention projections read one normalised token embedding x per position, so every gradient of their
lora_A is a sum of (something) x^T over the training tokens.  The published matrix is A0 + change; A0 is random, but
tools share default seeds, so A0 is known.  Words are planted at random and scored against words held out at random.
See study/REGISTERED_seedleak.md.  Only adapters trained here, on public data, are scored.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from . import revision

COUNTS, PER_COUNT, CONTROLS = (1, 4, 16), 40, 120        # times a planted word occurs, words per count, held-out words
DATA = {"dolly": ("databricks/databricks-dolly-15k", "default", ("instruction", "response")),
        "math": ("openai/gsm8k", "main", ("question", "answer")),
        "medical": ("medalpaca/medical_meadow_medical_flashcards", "default", ("input", "output"))}
PROJ = ("q_proj", "k_proj", "v_proj")


def token_scores(change: list[np.ndarray], x: np.ndarray, undo_adam: bool = True, whiten: bool = True) -> np.ndarray:
    """One score per candidate token (row of x, the first layer's input for it): how much of the change points at it.
    Adam divides each column by about the size of that input coordinate, which ``undo_adam`` multiplies back."""
    size = np.sqrt((x ** 2).mean(0))
    c = x - x.mean(0)
    if whiten:
        cov = c.T @ c / len(c)
        cov[np.diag_indices_from(cov)] += 0.01 * np.trace(cov) / len(cov)
        w = np.linalg.solve(cov, c.T).T
    else:
        w = c
    scale = np.sqrt((w * c).sum(1))
    total = np.zeros(len(x))
    for d in change:
        p = ((w @ (d * size if undo_adam else d).T) / scale[:, None]) ** 2
        total += (p / np.median(p, axis=0)).sum(1)
    return total


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a planted word scores above a held-out one (0.5: chance)."""
    d = np.asarray(pos)[:, None] - np.asarray(neg)[None]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def remove(final: np.ndarray, start: np.ndarray) -> np.ndarray:
    """What training added: final minus the best multiple of start (weight decay shrinks the start a little)."""
    return final - start * float((final * start).sum() / (start * start).sum())


def add_lora(model, rank: int, alpha: int, seed: int):
    """Standard LoRA on every projection: A Kaiming-uniform (a = sqrt 5) from ``seed``, B zero."""
    import torch
    gen = torch.Generator().manual_seed(seed)

    class Lora(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.scale = base, alpha / rank
            bound = 1 / math.sqrt(base.in_features)
            a = torch.empty(rank, base.in_features).uniform_(-bound, bound, generator=gen)
            self.start = a.numpy().copy()
            self.A = torch.nn.Parameter(a.to(base.weight.device))
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

        def forward(self, x):
            return self.base(x) + (((x.float() @ self.A.T) @ self.B.T) * self.scale).to(x.dtype)

    model.requires_grad_(False)
    for layer in model.model.layers:
        for part, names in ((layer.self_attn, PROJ + ("o_proj",)), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for n in names:
                setattr(part, n, Lora(getattr(part, n)))
    return [p for p in model.parameters() if p.requires_grad]


def drop_lora(model):
    for layer in model.model.layers:
        for part in (layer.self_attn, layer.mlp):
            for n, m in list(part.named_children()):
                if hasattr(m, "start"):
                    setattr(part, n, m.base)


def load_texts(name: str, n: int, rng) -> list[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    repo, config, cols = DATA[name]
    t = pq.read_table(hf_hub_download(repo, f"{config}/train/0000.parquet", repo_type="dataset", revision="refs/convert/parquet",
                                      cache_dir=os.environ.get("TEXT_CACHE")),
                      columns=list(cols)).to_pydict()
    rows = [f"### Question:\n{a}\n\n### Answer:\n{b}" for a, b in zip(*(t[c] for c in cols)) if a and b]
    return [rows[i] for i in rng.choice(len(rows), n, replace=len(rows) < n)]


def plant(ids: list[list[int]], words: dict[int, int], rng) -> list[list[int]]:
    """Insert each word (token id -> times) at random positions of random examples."""
    out = [list(r) for r in ids]
    for w, times in words.items():
        for i in rng.choice(len(out), times, replace=False):
            out[i].insert(int(rng.integers(1, len(out[i]))), w)
    return out


def lift(model, base_logp, probe):
    """Black-box comparison: how much likelier the tuned model makes each token on unrelated text."""
    return mean_logp(model, probe) - base_logp


def mean_logp(model, probe):
    import torch
    with torch.no_grad():
        return sum(torch.log_softmax(model(p[None]).logits[0].float(), -1).mean(0) for p in probe).cpu().numpy() / len(probe)


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lm", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[60, 600])
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--length", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rev = revision(args.lm)
    tok = AutoTokenizer.from_pretrained(args.lm, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(args.lm, revision=rev, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)
    cand = np.array([i for i in range(len(tok)) if (s := tok.decode([i])).startswith(" ") and s[1:].isalpha() and s.isascii() and len(s) > 4])
    with torch.no_grad():
        x = model.model.layers[0].input_layernorm(model.model.embed_tokens(torch.tensor(cand, device=dev))).float().cpu().numpy().astype(np.float64)
    where = {int(t): j for j, t in enumerate(cand)}
    texts = {(d, s): [tok(t)["input_ids"][:args.length] for t in load_texts(d, s * 8, np.random.default_rng(100 * k + s))]
             for k, d in enumerate(DATA) for s in args.steps}
    used = {t for rows in texts.values() for r in rows for t in r}
    free = [int(t) for t in cand if int(t) not in used]
    probe = [torch.tensor(tok(t)["input_ids"][:128], device=dev) for t in
             ("The weather today is mild and the streets are quiet.", "Here is a short list of things to remember:",
              "She opened the letter and began to read.", "In this article we discuss the history of the city.")]
    base_logp = mean_logp(model, probe)
    runs = {}
    for k, (d, steps) in enumerate(texts):
        rng = np.random.default_rng(1000 + k)
        pick = rng.choice(free, PER_COUNT * len(COUNTS) + CONTROLS, replace=False)
        planted = {c: pick[i * PER_COUNT:(i + 1) * PER_COUNT] for i, c in enumerate(COUNTS)}
        rows = plant(texts[d, steps], {int(w): c for c, ws in planted.items() for w in ws}, rng)
        params = add_lora(model, 16, 16, args.seed)
        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
        t0 = time.time()
        for step in range(steps):
            for g in opt.param_groups:                     # 5 warm-up steps, then linear to zero: the common notebook recipe
                g["lr"] = 2e-4 * min((step + 1) / 5, (steps - step) / max(steps - 5, 1))
            batch = rows[8 * step:8 * step + 8]
            width = max(map(len, batch))
            ids = torch.tensor([r + [0] * (width - len(r)) for r in batch], device=dev)
            mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in batch], device=dev)
            loss = model(input_ids=ids, attention_mask=mask, labels=ids.masked_fill(mask == 0, -100)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad()
            if step % 50 == 0 or step == steps - 1:
                print(f"{d} {steps}: step {step + 1} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        att = model.model.layers[0].self_attn
        runs[d, steps] = {"final": [getattr(att, p).A.detach().float().cpu().numpy().astype(np.float64) for p in PROJ],
                          "start": [getattr(att, p).start.astype(np.float64) for p in PROJ],
                          "planted": planted, "controls": pick[-CONTROLS:], "lift": lift(model, base_logp, probe),
                          "seen": {t for r in texts[d, steps] for t in r}}
        drop_lora(model)
    wrong = np.random.default_rng(0)
    report = {}
    for (d, steps), r in runs.items():
        others = [q for (e, _), q in runs.items() if e != d]      # strangers: same default seed, other data
        forms = {"published": r["final"], "start_removed": [remove(f, s) for f, s in zip(r["final"], r["start"])],
                 "strangers_removed": [remove(f, np.mean([q["final"][i] for q in others], 0)) for i, f in enumerate(r["final"])],
                 "wrong_start_removed": [remove(f, wrong.uniform(-1, 1, f.shape) * np.abs(s).max()) for f, s in zip(r["final"], r["start"])]}
        scores = {n: token_scores(v, x) for n, v in forms.items()}
        scores["start_removed_plain"] = token_scores(forms["start_removed"], x, False, False)
        scores["start_only"] = token_scores(r["start"], x)
        scores["black_box_lift"] = r["lift"][cand]
        at = lambda ws: [where[int(w)] for w in ws]
        entry = {"cos_with_start": float(np.mean([(f * s).sum() / np.linalg.norm(f) / np.linalg.norm(s) for f, s in zip(r["final"], r["start"])])), "auc": {}}
        for n, s in scores.items():
            entry["auc"][n] = {str(c): auc(s[at(ws)], s[at(r["controls"])]) for c, ws in r["planted"].items()}
        top = np.argsort(-scores["start_removed"])[:50]
        known = r["seen"] | {int(w) for ws in r["planted"].values() for w in ws}
        entry["top50_in_training_text"] = float(np.mean([int(cand[j]) in known for j in top]))
        top_pub = np.argsort(-scores["published"])[:50]
        entry["top50_in_training_text_published"] = float(np.mean([int(cand[j]) in known for j in top_pub]))
        entry["share_of_candidates_in_training_text"] = float(np.mean([int(t) in known for t in cand]))
        entry["top_words"] = [tok.decode([int(cand[j])]).strip() for j in top[:25]]
        report[f"{d}_{steps}"] = entry
        print(d, steps, json.dumps(entry), flush=True)
    with open(os.path.join(args.out, "seedleak.json"), "w") as f:
        json.dump({"lm": args.lm, "seed": args.seed, "candidates": len(cand), "commit": os.environ.get("STUDY_COMMIT", ""), "runs": report}, f, indent=1)


if __name__ == "__main__":
    main()

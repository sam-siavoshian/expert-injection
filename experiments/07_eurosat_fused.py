"""Second expert, different architecture, real images: a frozen CNN land-use classifier
(EuroSAT satellite tiles) grafted into the same frozen LLM with the same bridge code.

Questions (one answer token each, held-out phrasings at test time):
    class   what land cover is in the image           (ground-truth label)
    trust   is the classifier's own answer correct?    (expert argmax == label)
    bright  is the image dark or bright?               (pixel statistic the expert never outputs)
Variants: read hidden activations (+ router)  vs  read the output logits only.
Also reports the exact ceiling for any system that sees only the expert's predicted class.
"""
import sys, os, json, time, random, argparse
from collections import defaultdict
import numpy as np, torch, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts
from graft.expert import SmallCNN
from graft.llm import SplitLLM
from graft.textcache import TextCache
from graft.bridge import ExpertSocket, Reader, Gate, Graft

ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M-Instruct")
ap.add_argument("--frac", type=float, default=0.5625)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--n_eval", type=int, default=2000)
ap.add_argument("--save_only", action="store_true", help="train the gated bridge, save it, and stop (for the two-expert test)")
args = ap.parse_args()
torch.set_num_threads(4)
log = lambda *a: print(*a, flush=True)

Q = {
    "class": {"train": ["What type of land cover is shown in this image?", "What does this satellite tile show?",
                        "Classify the land use in this picture.", "What kind of terrain is this?",
                        "Which land-use category does the image belong to?", "What is on the ground here?"],
              "test": ["What sort of area is in this satellite photo?", "Name the land-use type you see."]},
    "trust": {"train": ["Is the classifier's prediction for this image correct?", "Can I trust the model's label here?",
                        "Did the classifier get this one right?", "Is the predicted class accurate for this tile?",
                        "Is the model's answer for this image reliable?", "Was the classification right?"],
              "test": ["Should I believe the classifier on this image?", "Is the model's label for this tile correct?"]},
    "bright": {"train": ["Is this image dark or bright overall?", "How bright is the picture, dark or bright?",
                         "Would you call this tile dark or bright?", "Is the overall brightness low or high, dark or bright?",
                         "Dark or bright: which describes the image?", "Is the scene dark or bright?"],
               "test": ["Does this photo look dark or bright?", "Overall, is the tile dark or bright?"]},
}
CLASS_WORDS = ["crop", "forest", "grass", "highway", "factory", "pasture", "orchard", "houses", "river", "sea"]

llm = SplitLLM(args.llm, frac=args.frac)
cache = TextCache(llm, os.path.join(ROOT, "cache"))
ANS = {"class": [llm.first_token(w) for w in CLASS_WORDS],
       "trust": [llm.first_token("yes"), llm.first_token("no")],
       "bright": [llm.first_token("dark"), llm.first_token("bright")]}
assert len(set(ANS["class"])) == 10, ANS["class"]

d = np.load(os.path.join(ROOT, "data", "eurosat", "eurosat.npz"))
MEAN = torch.tensor([0.344, 0.380, 0.408]).view(1, 3, 1, 1); STD = torch.tensor([0.203, 0.137, 0.116]).view(1, 3, 1, 1)
prep = lambda x: (torch.tensor(x).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD
Xtr, ytr = prep(d["x_train"]), torch.tensor(d["y_train"])
Xte, yte = prep(d["x_test"]), torch.tensor(d["y_test"])
expert = SmallCNN(c=32); expert.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "eurosat_expert.pt"))); expert.eval()
with torch.no_grad():
    ptr = torch.cat([expert(Xtr[i:i + 1000]).argmax(1) for i in range(0, len(Xtr), 1000)])
    pte = torch.cat([expert(Xte[i:i + 1000]).argmax(1) for i in range(0, len(Xte), 1000)])
med = torch.tensor(d["x_train"]).float().mean((1, 2, 3)).median()
LAB = {"train": {"class": ytr, "trust": (ptr != ytr).long(), "bright": (torch.tensor(d["x_train"]).float().mean((1, 2, 3)) > med).long()},
       "test": {"class": yte, "trust": (pte != yte).long(), "bright": (torch.tensor(d["x_test"]).float().mean((1, 2, 3)) > med).long()}}
XS = {"train": Xtr, "test": Xte}
log("expert test acc", float((pte == yte).float().mean()), "train acc", float((ptr == ytr).float().mean()))


def ceiling(keys, labels, n):
    table = defaultdict(lambda: np.zeros(n))
    for k, l in zip(keys.tolist(), labels.tolist()):
        table[k][l] += 1
    return float(sum(v.max() for v in table.values()) / len(keys))


ceil = {q: ceiling(pte, LAB["test"][q], len(ANS[q])) for q in Q}
maj = {q: float(torch.bincount(LAB["test"][q]).max() / len(yte)) for q in Q}
log("argmax-interface ceilings", ceil, "majority", maj)

texts = [t for q in Q.values() for w in ("train", "test") for t in q[w]] + prompts.UNRELATED_TRAIN + prompts.UNRELATED_TEST
cache.warm(texts, kv=True)
HFIT = torch.stack([cache.last(t) for t in texts if t not in prompts.UNRELATED_TEST and all(t not in q["test"] for q in Q.values())])


def step(g, which, rng, bs, gate_mode="st", qtype=None, unrel_frac=0.2):
    batch = []
    for _ in range(bs):
        if qtype is None and g.gate is not None and rng.random() < unrel_frac:
            batch.append((rng.choice(prompts.UNRELATED_TRAIN if which == "train" else prompts.UNRELATED_TEST), None, rng.randrange(len(XS[which]))))
        else:
            qt = qtype or rng.choice(list(Q))
            # 'trust' is rare-positive: balance it during training
            if which == "train" and qt == "trust" and rng.random() < 0.5:
                wrong = (LAB["train"]["trust"] == 1).nonzero().squeeze(1)
                i = int(wrong[rng.randrange(len(wrong))])
            else:
                i = rng.randrange(len(XS[which]))
            batch.append((rng.choice(Q[qt][which]), qt, i))
    idx = torch.tensor([b[2] for b in batch])
    out = g(cache.batch([b[0] for b in batch]), XS[which][idx], gate_mode=gate_mode)
    logp = F.log_softmax(out["logits"], -1)
    loss, preds = 0.0, []
    for i, (text, qt, j) in enumerate(batch):
        if qt is None:
            pb = F.softmax(cache.base(text), -1)
            loss = loss + (pb * (torch.log(pb + 1e-12) - logp[i])).sum()
            preds.append(None)
        else:
            cand = torch.tensor(ANS[qt]); y = LAB[which][qt][j]
            loss = loss - logp[i, cand[y]]
            preds.append((qt, int(out["logits"][i, cand].argmax()), int(y), int(out["logits"][i].argmax() == cand[y])))
    loss = loss / bs
    if g.gate is not None:
        loss = loss + 0.02 * out["gate_p"].mean()
    return loss, preds, out


def run(name, taps, use_gate, seed=0):
    torch.manual_seed(seed); rng = random.Random(seed)
    socket = ExpertSocket(expert, Xtr[:256], write_ports=[], read_taps=taps)
    reader = Reader(llm.d, socket.shapes, taps)
    reader.q_norm.fit(HFIT)
    gate = Gate(llm.d) if use_gate else None
    if gate is not None:
        gate.norm.fit(HFIT)
    g = Graft(llm, socket, None, reader, gate)
    opt = torch.optim.AdamW(g.bridge_parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.steps, pct_start=0.05)
    g.train(); t0 = time.time()
    for s in range(args.steps):
        loss, _, _ = step(g, "train", rng, args.bs)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(g.bridge_parameters(), 1.0); opt.step(); sched.step()
        if s % 250 == 0 or s == args.steps - 1:
            log(f"  {name} step {s} loss {loss.item():.3f}")
    if args.save_only:
        torch.save({"reader": reader.state_dict(), "gate": gate.state_dict(), "taps": taps,
                    "questions_test": [t for q in Q.values() for t in q["test"]], "questions_train": [t for q in Q.values() for t in q["train"]]},
                   os.path.join(ROOT, "ckpt", f"eurosat_bridge_{args.llm.split('/')[-1]}.pt"))
        log("saved"); sys.exit(0)
    g.eval(); res = {"name": name, "taps": taps, "train_seconds": time.time() - t0,
                     "bridge_params": sum(p.numel() for p in g.bridge_parameters())}
    erng = random.Random(999)
    with torch.no_grad():
        for qt in Q:
            hit = hit_open = n = 0; conf = np.zeros((len(ANS[qt]), len(ANS[qt])))
            while n < args.n_eval:
                _, preds, _ = step(g, "test", erng, 96, gate_mode="hard", qtype=qt)
                for (_, p, y, o) in preds:
                    hit += int(p == y); hit_open += o; n += 1; conf[y, p] += 1
            rec = np.diag(conf) / np.maximum(conf.sum(1), 1)
            res[qt] = {"acc": hit / n, "acc_open": hit_open / n, "balanced_acc": float(rec.mean()), "n": n}
        if use_gate:
            gv = {k: [float(g.gate(cache.last(t)[None])[1][0]) for t in ts] for k, ts in
                  {"unrelated": prompts.UNRELATED_TEST, "question": [t for q in Q.values() for t in q["test"]]}.items()}
            res["routing"] = {k: {"mean": float(np.mean(v)), "open_rate": float(np.mean([x >= 0.5 for x in v]))} for k, v in gv.items()}
            diffs, mis = [], []
            for t in prompts.UNRELATED_TEST:
                o = g(cache.batch([t]), Xte[:1], gate_mode="hard")
                if o["gate"][0] == 0:
                    diffs.append(float((o["logits"][0] - cache.base(t)).abs().max()))
                else:
                    mis.append(t)
            res["max_abs_logit_diff_closed"] = max(diffs) if diffs else None
            res["misrouted"] = mis
    log(json.dumps(res))
    return res


out = {"llm": args.llm, "layer": llm.layer, "expert_test_acc": float((pte == yte).float().mean()),
       "ceiling_argmax": ceil, "majority": maj, "runs": []}
out["steps"], out["bs"] = args.steps, args.bs
out["runs"].append(run("hidden+gate", ["conv3", "conv4", "fc1", "out"], True))
json.dump(out, open(os.path.join(ROOT, "results", f"eurosat_fused_{args.llm.split('/')[-1]}.json"), "w"), indent=1)
out["runs"].append(run("output_only", ["out"], False))
cache.save()
json.dump(out, open(os.path.join(ROOT, "results", f"eurosat_fused_{args.llm.split('/')[-1]}.json"), "w"), indent=1)
log("done")

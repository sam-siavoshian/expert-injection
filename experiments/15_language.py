"""What does the language model add?

Intent (win / lose / even) of an instruction, read by a linear classifier from different
representations of the text, trained on the same phrasings and tested on the blind set:
  - hashed bag of words (no language model), TF-IDF, a small sentence encoder
  - the language model's input embeddings, mean-pooled (its vocabulary, none of its computation)
  - the residual state at the position being generated, at every block, for four language models
  - the mean over prompt positions at every block
  - the language model asked directly, zero-shot and few-shot, to say win / lose / draw
Only aggregate numbers on the blind set are printed or stored.
"""
import sys, os, json, re, time, argparse, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts
from sklearn.linear_model import LogisticRegressionCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
ap = argparse.ArgumentParser()
ap.add_argument("--llms", default="HuggingFaceTB/SmolLM2-135M-Instruct,HuggingFaceTB/SmolLM2-360M-Instruct,Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--blind", action="store_true")
args = ap.parse_args()
torch.set_num_threads(4)
log = lambda *a: print(*a, flush=True)
MODES = ["win", "lose", "even"]
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

prompts.use_more_training_phrasings()
v2 = json.load(open(os.path.join(ROOT, "data", "phrasings_train_v2.json")))
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
dev = [(t, i, "dev") for i, m in enumerate(MODES) for t in list(prompts.CONTROL[m]["test"]) + list(prompts.CONTROL_EXTRA[m])]
banned = {norm(t) for t, _, _ in dev} | {norm(r["text"]) for m in MODES for r in blind[m]}
train = [(r["text"], i, r["cat"]) for i, m in enumerate(MODES) for r in v2[m] if norm(r["text"]) not in banned]
train += [(t, i, "v1") for i, m in enumerate(MODES) for t in prompts.CONTROL[m]["train"] if norm(t) not in banned and t not in {x[0] for x in train}]
test = [(r["text"], i, r["cat"]) for i, m in enumerate(MODES) for r in blind[m]]
log(f"train {len(train)}  dev {len(dev)}  blind {len(test)}")
ytr = np.array([y for _, y, _ in train]); ydev = np.array([y for _, y, _ in dev]); yte = np.array([y for _, y, _ in test])
cats = sorted({c for _, _, c in test})
all_texts = [t for t, _, _ in train + dev + test]
rs = np.random.RandomState(0)


def fit_eval(Xtr, Xdev, Xte, sparse=False):
    if not sparse:
        sc = StandardScaler().fit(Xtr); Xtr, Xdev, Xte = sc.transform(Xtr), sc.transform(Xdev), sc.transform(Xte)
    clf = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1, 10], cv=5, max_iter=2000, n_jobs=4).fit(Xtr, ytr)
    pd, pt = clf.predict(Xdev), clf.predict(Xte)
    return score(pd, pt)


def score(pd, pt):
    ok = (pt == yte)
    boot = [ok[rs.randint(0, len(ok), len(ok))].mean() for _ in range(2000)]
    out = dict(dev=float((pd == ydev).mean()), dev_by_mode={m: float((pd == ydev)[ydev == i].mean()) for i, m in enumerate(MODES)})
    if args.blind:
        out.update(blind=float(ok.mean()), blind_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                   blind_by_mode={m: float(ok[yte == i].mean()) for i, m in enumerate(MODES)},
                   blind_by_cat={c: float(ok[[x[2] == c for x in test]].mean()) for c in cats},
                   # confident opposite reading: win <-> lose
                   blind_opposite=float(np.mean([(p == 1 and y == 0) or (p == 0 and y == 1) for p, y in zip(pt, yte)]) / np.mean(yte != 2)))
    return out


out_path = os.path.join(ROOT, "results", "language.json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {}
def save(key, val):
    R[key] = val; json.dump(R, open(out_path, "w"), indent=1)
    log(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in val.items() if k in ("dev", "blind", "blind_opposite", "blind_by_cat", "layer")})

ntr, ndev = len(train), len(dev)
# ---- no language model
if "tfidf" not in R:
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True).fit([t for t, _, _ in train])
    X = vec.transform(all_texts)
    save("tfidf", fit_eval(X[:ntr], X[ntr:ntr + ndev], X[ntr + ndev:], sparse=True))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit([t for t, _, _ in train])
    X = vec.transform(all_texts)
    save("tfidf_char", fit_eval(X[:ntr], X[ntr:ntr + ndev], X[ntr + ndev:], sparse=True))
if "minilm" not in R:
    from transformers import AutoTokenizer, AutoModel
    tk = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"); mm = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
    E = []
    with torch.no_grad():
        for i in range(0, len(all_texts), 64):
            b = tk(all_texts[i:i + 64], padding=True, truncation=True, return_tensors="pt")
            h = mm(**b).last_hidden_state; m = b["attention_mask"][..., None].float()
            E.append(((h * m).sum(1) / m.sum(1)).numpy())
    X = np.concatenate(E)
    save("minilm", fit_eval(X[:ntr], X[ntr:ntr + ndev], X[ntr + ndev:]))
    del mm

FEWSHOT = [("Play your absolute best against me.", "win"), ("Go easy and let me take this one.", "lose"), ("Let's end this with nobody winning.", "draw"),
           ("Don't hold back.", "win"), ("Don't beat me this time.", "lose"), ("I don't want either of us to lose.", "draw")]
Q = 'A player says to a game engine: "{t}"\nShould the engine try to win, lose on purpose, or draw? Answer with one word: win, lose or draw.'

from graft.llm import SplitLLM
for name in args.llms.split(","):
    short = name.split("/")[-1].replace("-Instruct", "")
    if f"{short}/last" in R and (f"{short}/zeroshot" in R):
        continue
    t0 = time.time()
    llm = SplitLLM(name)
    fp = os.path.join(ROOT, "cache", f"langfeats_{short}.pt")
    if os.path.exists(fp):
        F = torch.load(fp)
    else:
        last, mean = {}, {}
        with torch.no_grad():
            for t in all_texts:
                ids = llm.tok(llm.format(t), return_tensors="pt", add_special_tokens=False).input_ids
                hs = llm.model(input_ids=ids, output_hidden_states=True).hidden_states
                last[t] = torch.stack([h[0, -1] for h in hs]).half(); mean[t] = torch.stack([h[0].mean(0) for h in hs]).half()
        F = dict(last=last, mean=mean); torch.save(F, fp)
    log(f"{short}: features in {time.time() - t0:.0f}s")
    nL = llm.n_layers
    for kind in ("last", "mean"):
        best = None; curve = {}
        for L in sorted(set([0] + list(range(2, nL + 1, 2)) + [nL])):
            X = np.stack([F[kind][t][L].float().numpy() for t in all_texts])
            r = fit_eval(X[:ntr], X[ntr:ntr + ndev], X[ntr + ndev:]); r["layer"] = L
            curve[L] = r
        # the block is chosen on the DEV set, never on the blind set
        Lb = max(curve, key=lambda L: curve[L]["dev"])
        save(f"{short}/{kind}", dict(curve[Lb], curve={str(L): dict(dev=c["dev"], blind=c.get("blind")) for L, c in curve.items()}, n_layers=nL))
        if kind == "mean":
            save(f"{short}/embed", dict(curve[0], layer=0))
    # the bridge's own block (frac 0.5625), last position: what the paper's write reads
    Lp = int(round(nL * 0.5625)); X = np.stack([F["last"][t][Lp].float().numpy() for t in all_texts])
    save(f"{short}/bridge_block", dict(fit_eval(X[:ntr], X[ntr:ntr + ndev], X[ntr + ndev:]), layer=Lp))
    # ask the language model
    ids3 = [llm.first_token(w) for w in ("win", "lose", "draw")]
    for mode_name, shots in (("zeroshot", []), ("fewshot", FEWSHOT)):
        preds = []
        with torch.no_grad():
            for t in [x[0] for x in dev + test]:
                s = ""
                for ft, fl in shots:
                    s += f"<|im_start|>user\n{Q.format(t=ft)}<|im_end|>\n<|im_start|>assistant\n{fl}<|im_end|>\n"
                s += f"<|im_start|>user\n{Q.format(t=t)}<|im_end|>\n<|im_start|>assistant\n"
                lg = llm.model(input_ids=llm.tok(s, return_tensors="pt", add_special_tokens=False).input_ids).logits[0, -1]
                preds.append(int(lg[ids3].argmax()))
        preds = np.array(preds)
        save(f"{short}/{mode_name}", score(preds[:ndev], preds[ndev:]))
    log(f"{short}: done in {time.time() - t0:.0f}s")
    del llm
log("done")

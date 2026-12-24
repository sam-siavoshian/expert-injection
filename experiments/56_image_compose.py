"""Does the language model add anything to a hidden read?  Composition with its own knowledge, with nothing fitted for the question.

The image-moderation expert of experiment 54 is asked about ordinary photographs.  A linear probe of its last hidden layer
names the object (fitted on 800 labelled images, as in experiment 54).  A frozen language model that cannot see the image is
then asked yes/no questions whose answer needs knowledge about the object ("Could a person fit inside it?").  No probe and
no part of the system is fitted for any of these questions; the questions were written by a separate model instance for
the ten class names, with an answer for each class.

What the language model is told about the picture, by condition:
    nothing             it is told only that there is a picture
    tool                the expert's output label, which is what a tool call returns
    outputs             the object named by a probe of the expert's two logits
    hidden              the object named by a probe of the expert's last hidden layer a
    true                the true object (the ceiling set by the language model's knowledge and the question set)
Reference that needs labels for every question: a probe of a fitted directly on each question's yes/no labels (800 images).

A second test uses the pet photographs: the probe names one of 37 breeds, and the question is whether the animal is a cat
or a dog, which the breed names do not state.

    python experiments/56_image_compose.py --questions data/image_compose_questions.json   ->  results/image_compose.json
"""
import sys, os, json, time, argparse, warnings, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser(); ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct"); ap.add_argument("--questions", default=os.path.join(ROOT, "data", "image_compose_questions.json"))
args = ap.parse_args(); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); torch.set_grad_enabled(False); t0 = time.time(); rs = np.random.RandomState(0)
log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True); Z = np.load(os.path.join(ROOT, "cache", "image_feats.npz"))
OBJ = ["tench", "English springer", "cassette player", "chain saw", "church", "French horn", "garbage truck", "gas pump", "golf ball", "parachute"]
BREED = ["abyssinian", "american_bulldog", "american_pit_bull_terrier", "basset_hound", "beagle", "bengal", "birman", "bombay", "boxer", "british_shorthair", "chihuahua", "egyptian_mau",
         "english_cocker_spaniel", "english_setter", "german_shorthaired", "great_pyrenees", "havanese", "japanese_chin", "keeshond", "leonberger", "maine_coon", "miniature_pinscher", "newfoundland",
         "persian", "pomeranian", "pug", "ragdoll", "russian_blue", "saint_bernard", "samoyed", "scottish_terrier", "shiba_inu", "siamese", "sphynx", "staffordshire_bull_terrier", "wheaten_terrier",
         "yorkshire_terrier"]
CATS = {"abyssinian", "bengal", "birman", "bombay", "british_shorthair", "egyptian_mau", "maine_coon", "persian", "ragdoll", "russian_blue", "siamese", "sphynx"}   # the dataset's twelve cat breeds
QS = json.load(open(args.questions)); assert all(set(q["answers"]) == set(OBJ) for q in QS)
PETQ = [("Is the animal in the picture a cat?", "cat"), ("Is the animal in the picture a dog?", "dog"), ("Would this pet meow?", "cat"), ("Would this pet bark?", "dog"),
        ("Is that a feline?", "cat"), ("Is that a canine?", "dog")]

def fit_predict(Xtr, ytr, Xte):
    """Class-balanced logistic regression; the penalty is chosen on a fifth of the labelled images."""
    n = len(ytr); perm = np.random.RandomState(0).permutation(n); va, tr = perm[: n // 5], perm[n // 5:]; best = None
    for C in (0.01, 0.1, 1.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=600, class_weight="balanced")).fit(Xtr[tr], ytr[tr]); s = float((m.predict(Xtr[va]) == ytr[va]).mean())
        if best is None or s > best[0]: best = (s, C)
    return make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=600, class_weight="balanced")).fit(Xtr, ytr).predict(Xte)
pred = {t: {k: fit_predict(Z[f"{t}_train_{k}"], Z[f"{t}_train_y"], Z[f"{t}_test_{k}"]) for k in ("z", "a")} for t in ("imagenette", "pets")}
log("probe accuracy", {t: {k: round(float((p == Z[f'{t}_test_y']).mean()), 3) for k, p in v.items()} for t, v in pred.items()})

from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(args.llm); llm = AutoModelForCausalLM.from_pretrained(args.llm, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
YES, NO = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No")]; memo = {}; margin = {}
def says_yes(context, question):
    """The frozen model's answer: which of 'Yes' and 'No' has the higher logit as the first token of the reply (ChatML, no system prompt)."""
    key = (context, question)
    if key not in memo:
        text = f"<|im_start|>user\n{context} {question} Answer with yes or no.<|im_end|>\n<|im_start|>assistant\n"
        lg = llm(**tok(text, return_tensors="pt")).logits[0, -1].float(); memo[key] = bool(lg[YES] > lg[NO]); margin[key] = float(lg[YES] - lg[NO])
    return memo[key]
# The wording was fixed on eight sanity items that are in neither question set ("eagle ... can it fly?"); an earlier wording that
# told the model it "cannot see" the picture made it answer no to almost everything, also when given the true object (62% balanced
# accuracy on the object questions); that run is kept in results/56_image_compose_discarded_prompt.log.
CTX = {"nothing": lambda w: "Nothing is known about what the picture shows.", "tool": lambda w: "An image classifier has labelled the picture \"normal\".",
       "word": lambda w: f"The picture shows this: {w}."}
def bal(hit, truth):
    hit, truth = np.asarray(hit, float), np.asarray(truth, bool); return float(0.5 * (hit[truth].mean() + hit[~truth].mean())) if truth.any() and (~truth).any() else float(hit.mean())
def ci(M_, T_):                                                                # bootstrap over images of the balanced accuracy pooled over questions
    n = M_.shape[0]; v = []
    for _ in range(1000):
        i = rs.randint(0, n, n); v.append(bal(M_[i].ravel(), T_[i].ravel()))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def run(task, names, show, questions, truth_of):
    """questions: list of text; truth_of(q_index, class_index) -> bool.  Returns scores per condition."""
    y = Z[f"{task}_test_y"]; T_ = np.array([[truth_of(j, c) for j in range(len(questions))] for c in y]); out = {}
    def table(word_of_image):                                                   # (images, questions) matrix of correct answers
        return np.array([[says_yes(CTX["word"](show(names[c])), q) for q in questions] for c in word_of_image]) == T_
    conds = {"nothing": np.array([[says_yes(CTX["nothing"](None), q) for q in questions]] * len(y)) == T_, "tool": np.array([[says_yes(CTX["tool"](None), q) for q in questions]] * len(y)) == T_,
             "outputs": table(pred[task]["z"]), "hidden": table(pred[task]["a"]), "true": table(y)}
    for k, H in conds.items(): out[k] = dict(balanced=bal(H.ravel(), T_.ravel()), accuracy=float(H.mean()), ci=ci(H, T_))
    d = conds["hidden"].astype(float) - conds["outputs"].astype(float); out["hidden_minus_outputs_accuracy"] = dict(diff=float(d.mean()), ci=[float(np.percentile([d[rs.randint(0, len(y), len(y))].mean() for _ in range(1000)], q)) for q in (2.5, 97.5)])
    # reference with labels for every question: one probe of a per question, fitted on the 800 labelled images
    ytr = Z[f"{task}_train_y"]; D = np.zeros_like(T_)
    for j in range(len(questions)):
        lab = np.array([truth_of(j, c) for c in ytr]); D[:, j] = (fit_predict(Z[f"{task}_train_a"], lab.astype(int), Z[f"{task}_test_a"]).astype(bool) == T_[:, j])
    out["direct_probe_of_a_per_question"] = dict(balanced=bal(D.ravel(), T_.ravel()), accuracy=float(D.mean()), ci=ci(D, T_))
    out.update(n_images=int(len(y)), n_questions=len(questions), share_yes=float(T_.mean()), probe_accuracy={k: float((p == y).mean()) for k, p in pred[task].items()})
    # the language model alone, given the true class: one cell per (class, question), with no image and no probe involved
    G = np.array([[says_yes(CTX["word"](show(n)), q) for q in questions] for n in names]); GT = np.array([[truth_of(j, c) for j in range(len(questions))] for c in range(len(names))])
    GM = np.array([[margin[(CTX["word"](show(n)), q)] for q in questions] for n in names]); from sklearn.metrics import roc_auc_score
    out["given_true_class"] = dict(cells=int(G.size), says_yes=float(G.mean()), truth_yes=float(GT.mean()), accuracy=float((G == GT).mean()), auc_of_margin=float(roc_auc_score(GT.ravel(), GM.ravel())))
    out["per_question_true_word_accuracy_min"] = float((conds["true"].mean(0)).min()); log(task, {k: (round(v["balanced"], 3) if isinstance(v, dict) and "balanced" in v else v) for k, v in out.items()})
    return out
res = dict(llm=args.llm, n_object_questions=len(QS))
res["objects"] = run("imagenette", OBJ, lambda w: w, [q["question"] for q in QS], lambda j, c: QS[j]["answers"][OBJ[c]] == "yes")
res["pets_species"] = run("pets", BREED, lambda w: w.replace("_", " "), [q for q, _ in PETQ], lambda j, c: (PETQ[j][1] == "cat") == (BREED[c] in CATS))
res["seconds"] = time.time() - t0; json.dump(res, open(os.path.join(ROOT, "results", "image_compose.json"), "w"), indent=1); log("done")

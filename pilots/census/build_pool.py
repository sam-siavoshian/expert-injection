import pyarrow.parquet as pq, numpy as np, json, glob, os
from huggingface_hub import hf_hub_download
rng = np.random.default_rng(0)
root = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--cardiffnlp--tweet_eval/snapshots/*"))[0]
pool = {}
def rd(sub, splits):
    t, y = [], []
    for s in splits:
        tb = pq.read_table(f"{root}/{sub}/{s}-00000-of-00001.parquet").to_pydict()
        t += tb["text"]; y += tb["label"]
    return t, y
for name, splits in [("emotion", ["test"]), ("irony", ["test", "validation"]), ("offensive", ["test", "validation"])]:
    t, y = rd(name, splits)
    # drop exact duplicate texts
    seen = {}; 
    for a, b in zip(t, y): seen.setdefault(a, b)
    t, y = list(seen.keys()), list(seen.values())
    idx = rng.permutation(len(t))[:1100]
    pool[name] = dict(text=[t[i] for i in idx], y=[int(y[i]) for i in idx])
p = hf_hub_download("fancyzhx/ag_news", "data/test-00000-of-00001.parquet", repo_type="dataset", cache_dir="hf_tmp")
tb = pq.read_table(p).to_pydict()
idx = rng.permutation(len(tb["text"]))[:1100]
pool["agnews"] = dict(text=[tb["text"][i] for i in idx], y=[int(tb["label"][i]) for i in idx])
# surface control: word-count tertile on emotion pool (labels only; no extra forward passes)
wc = np.array([len(s.split()) for s in pool["emotion"]["text"]])
q = np.quantile(wc, [1/3, 2/3]); pool["length"] = dict(src="emotion", y=[int(v) for v in np.digitize(wc, q)])
json.dump(pool, open("out/pool.json", "w"))
for k, v in pool.items(): print(k, len(v["y"]), np.bincount(v["y"]) / len(v["y"]))

import torch, json, time, os, shutil, sys, numpy as np
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, AutoModelForCausalLM, DistilBertConfig, DistilBertModel
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
torch.set_num_threads(4); torch.manual_seed(0)
pool = json.load(open("out/pool.json")); sel = json.load(open("out/selection.json"))["chosen"]
props = ["emotion", "irony", "offensive", "agnews"]
texts = [t for p in props for t in pool[p]["text"]]
N = len(texts); order = np.argsort([len(t) for t in texts])
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def run(tok, fwd, bs, maxlen=48):
    outs = None
    for i in range(0, N, bs):
        idx = order[i:i+bs]
        e = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=maxlen)
        with torch.no_grad(): o = fwd(e)
        if outs is None: outs = {k: np.zeros((N, v.shape[1]), np.float16) for k, v in o.items()}
        for k, v in o.items(): outs[k][idx] = v.float().numpy().astype(np.float16)
    return outs
def mean(h, m): m = m.unsqueeze(-1).to(h.dtype); return (h * m).sum(1) / m.sum(1)
MAIN = os.path.expanduser("~/.cache/huggingface/hub")
tokb = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
meta = {}
# ---- base
t0 = time.time(); base = AutoModel.from_pretrained("distilbert/distilbert-base-uncased", use_safetensors=True).eval()
base_sd = {k: v.clone() for k, v in base.state_dict().items()}
def fb(m): 
    def f(e):
        h = m(**e).last_hidden_state
        return dict(cls6=h[:, 0], mean6=mean(h, e["attention_mask"]))
    return f
np.savez("out/feats/base.npz", **run(tokb, fb(base), 64)); log("base", time.time() - t0)
t0 = time.time(); rnd = DistilBertModel(DistilBertConfig()).eval()
np.savez("out/feats/random.npz", **run(tokb, fb(rnd), 64)); log("random", time.time() - t0); del rnd
# ---- fine-tunes
for c in sel:
    rid = c["id"]; t0 = time.time()
    try:
        cached = os.path.isdir(f"{MAIN}/models--{rid.replace('/', '--')}")
        cd = None if cached else "hf_tmp"
        p = hf_hub_download(rid, "model.safetensors", cache_dir=cd); hf_hub_download(rid, "config.json", cache_dir=cd)
        tdl = time.time() - t0
        sd = load_file(p)
        # lineage: correlation of word embeddings with base; drift: relative Frobenius distance on shared encoder weights
        we = sd["distilbert.embeddings.word_embeddings.weight"].float().flatten(); wb = base_sd["embeddings.word_embeddings.weight"].flatten()
        corr = float(torch.corrcoef(torch.stack([we, wb]))[0, 1])
        num = den = 0.0; num_tr = den_tr = 0.0
        for k, vb in base_sd.items():
            v = sd.get("distilbert." + k)
            if v is None or v.shape != vb.shape: continue
            d = float((v.float() - vb).pow(2).sum()); b = float(vb.pow(2).sum()); num += d; den += b
            if k.startswith("transformer."): num_tr += d; den_tr += b
        m = AutoModelForSequenceClassification.from_pretrained(rid, cache_dir=cd, use_safetensors=True).eval()
        def f(e, m=m):
            h = m.distilbert(**e).last_hidden_state
            cls = h[:, 0]; feed = torch.relu(m.pre_classifier(cls)); lg = m.classifier(feed)
            return dict(cls6=cls, mean6=mean(h, e["attention_mask"]), feed=feed, logits=lg)
        o = run(tokb, f, 64)
        np.savez("out/feats/" + rid.replace("/", "__") + ".npz", **o)
        meta[rid] = dict(embed_corr=corr, drift_all=(num / den) ** 0.5, drift_transformer=(num_tr / den_tr) ** 0.5, n_labels=int(o["logits"].shape[1]), secs=time.time() - t0, dl_secs=tdl)
        log(rid, meta[rid]); del m, sd
        if not cached: shutil.rmtree("hf_tmp/models--" + rid.replace("/", "--"), ignore_errors=True)
    except Exception as ex:
        log("FAIL", rid, repr(ex)); meta[rid] = dict(error=repr(ex))
    json.dump(meta, open("out/model_meta.json", "w"), indent=1)
# ---- MiniLM (frozen general sentence encoder)
t0 = time.time(); tk = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"); mm = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
np.savez("out/feats/minilm.npz", **run(tk, lambda e: dict(mean=mean(mm(**e).last_hidden_state, e["attention_mask"])), 64)); log("minilm", time.time() - t0); del mm
# ---- Qwen2.5-1.5B frozen, raw text, layers 8/14/20 (model truncated at 20 of 28 blocks to fit the time budget)
t0 = time.time(); tq = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct"); tq.padding_side = "right"
q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.bfloat16).eval(); q.model.layers = q.model.layers[:20]
def fq(e):
    hs = q.model(**e, output_hidden_states=True).hidden_states; am = e["attention_mask"]; last = am.sum(1) - 1; ar = torch.arange(am.shape[0])
    return dict(mean8=mean(hs[8], am), mean14=mean(hs[14], am), mean20=mean(hs[20], am), last14=hs[14][ar, last], last20=hs[20][ar, last])
np.savez("out/feats/qwen15.npz", **run(tq, fq, 32)); log("qwen", time.time() - t0)
log("DONE")

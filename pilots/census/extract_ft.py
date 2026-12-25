"""Re-run for fine-tunes whose download failed (disk full) in extract.py. Same code path; deletes each downloaded blob right after load."""
import torch, json, time, os, shutil, sys, numpy as np
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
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
tokb = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
base_sd = AutoModel.from_pretrained("distilbert/distilbert-base-uncased", use_safetensors=True).state_dict()
meta = json.load(open("out/model_meta.json")); t_ref = os.path.getmtime("out/pool.json")
for c in sel:
    rid = c["id"]; t0 = time.time()
    if os.path.exists("out/feats/" + rid.replace("/", "__") + ".npz") and "error" not in meta.get(rid, {}): continue
    try:
        p = hf_hub_download(rid, "model.safetensors", cache_dir="hf_tmp"); hf_hub_download(rid, "config.json", cache_dir="hf_tmp")
        tdl = time.time() - t0
        sd = load_file(p)
        we = sd["distilbert.embeddings.word_embeddings.weight"].float().flatten(); wb = base_sd["embeddings.word_embeddings.weight"].flatten()
        corr = float(torch.corrcoef(torch.stack([we, wb]))[0, 1])
        num = den = 0.0; num_tr = den_tr = 0.0
        for k, vb in base_sd.items():
            v = sd.get("distilbert." + k)
            if v is None or v.shape != vb.shape: continue
            d = float((v.float() - vb).pow(2).sum()); b = float(vb.pow(2).sum()); num += d; den += b
            if k.startswith("transformer."): num_tr += d; den_tr += b
        m = AutoModelForSequenceClassification.from_pretrained(rid, cache_dir="hf_tmp", use_safetensors=True).eval()
        rp = os.path.realpath(p)
        if os.path.getmtime(rp) > t_ref and "/pilots/census/hf_tmp/" in rp: os.unlink(rp)
        def f(e, m=m):
            h = m.distilbert(**e).last_hidden_state
            cls = h[:, 0]; feed = torch.relu(m.pre_classifier(cls)); lg = m.classifier(feed)
            return dict(cls6=cls, mean6=mean(h, e["attention_mask"]), feed=feed, logits=lg)
        o = run(tokb, f, 64)
        np.savez("out/feats/" + rid.replace("/", "__") + ".npz", **o)
        meta[rid] = dict(embed_corr=corr, drift_all=(num / den) ** 0.5, drift_transformer=(num_tr / den_tr) ** 0.5, n_labels=int(o["logits"].shape[1]), secs=time.time() - t0, dl_secs=tdl)
        log(rid, meta[rid]); del m, sd
    except Exception as ex:
        log("FAIL", rid, repr(ex)); meta[rid] = dict(error=repr(ex))
    json.dump(meta, open("out/model_meta.json", "w"), indent=1)
log("DONE")

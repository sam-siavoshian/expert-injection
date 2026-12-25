"""Inference-only zoo: hidden (head-feeding layer = ReLU(pre_classifier(CLS))) and logits of public DistilBERT fine-tunes
on the probe pool built by pilots/census (public TweetEval / AG News validation+test items). Hidden and logits go to SEPARATE files.
usage: zoo_extract.py CHUNK NCHUNK"""
import torch, json, time, os, shutil, sys, numpy as np
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
torch.set_num_threads(1); torch.manual_seed(0)
ci, nc = int(sys.argv[1]), int(sys.argv[2]); OUT = '/home/user/expert-injection/pilots/controlled-sweep/out/zoo/'
C = '/home/user/expert-injection/pilots/census/out/'
pool = json.load(open(C + 'pool.json')); sel = [c['id'] for c in json.load(open(C + 'selection.json'))['chosen']]
texts = [t for p in ('emotion', 'irony', 'offensive', 'agnews') for t in pool[p]['text']]; N = len(texts); order = np.argsort([len(t) for t in texts])
MAIN = os.path.expanduser('~/.cache/huggingface/hub'); TMP = f'/dev/shm/cs_tmp_{ci}'
tok = AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased')
def run(fwd, bs=64, maxlen=48):
    outs = None
    for i in range(0, N, bs):
        idx = order[i:i + bs]; e = tok([texts[j] for j in idx], return_tensors='pt', padding=True, truncation=True, max_length=maxlen)
        with torch.no_grad(): o = fwd(e)
        if outs is None: outs = {k: np.zeros((N, v.shape[1]), np.float32) for k, v in o.items()}
        for k, v in o.items(): outs[k][idx] = v.float().numpy()
    return outs
ONE = sys.argv[3] if len(sys.argv) > 3 else None   # single-model retry mode: always download to tmpfs
if ONE: sel = [ONE]
if ci == 0 and not ONE:
    t0 = time.time(); base = AutoModel.from_pretrained('distilbert/distilbert-base-uncased', use_safetensors=True).eval()
    o = run(lambda e: dict(cls6=base(**e).last_hidden_state[:, 0])); np.savez(OUT + 'BASE.hidden.npz', cls6=o['cls6'].astype(np.float16)); print('base', time.time() - t0, flush=True); del base
for rid in sel[ci::nc]:
    t0 = time.time(); name = rid.replace('/', '__')
    try:
        cd = TMP   # always tmpfs: the first run found stub dirs in the main cache and re-downloaded 3 models there (removed afterwards)
        m = AutoModelForSequenceClassification.from_pretrained(rid, cache_dir=cd, use_safetensors=True).eval(); tl = time.time() - t0
        def f(e, m=m):
            cls = m.distilbert(**e).last_hidden_state[:, 0]; feed = torch.relu(m.pre_classifier(cls)); return dict(cls6=cls, feed=feed, logits=m.classifier(feed))
        o = run(f)
        np.savez(OUT + name + '.hidden.npz', feed=o['feed'].astype(np.float16), cls6=o['cls6'].astype(np.float16))
        np.savez(OUT + name + '.logits.npz', logits=o['logits'], W=m.classifier.weight.detach().numpy(), b=m.classifier.bias.detach().numpy())
        print(rid, 'K', o['logits'].shape[1], 'load_s %.1f total_s %.1f' % (tl, time.time() - t0), flush=True); del m
    except Exception as ex: print('FAILED', rid, repr(ex)[:300], flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
print('chunk done', flush=True)

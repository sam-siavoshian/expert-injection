"""Third testbed: a public tweet-sentiment classifier (RoBERTa-base) on tweets it was not trained to label.
Downloads the classifier and three TweetEval tasks whose labels the classifier never outputs (emotion, irony, offensive language),
runs the frozen classifier once, and stores token ids, logits, the vector a that feeds its final layer and two pooled earlier layers.
Output: data/tweets.npz (texts are not stored; token ids are)."""
import os, sys, time, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from graft.tweets_public import TweetSentiment, tokenizer, encode
torch.manual_seed(0); torch.set_grad_enabled(False)
net = TweetSentiment(); tok = tokenizer(); out = {}; t0 = time.time()
grab = {}
for name, mod in (("mid6", net.mid6), ("mid9", net.mid9), ("feat", net.feat)):
    mod.register_forward_hook(lambda m, i, o, name=name: grab.__setitem__(name, o))
for task in ("emotion", "irony", "offensive", "sentiment"):
    for split in ("train", "validation", "test"):
        tb = pq.read_table(hf_hub_download("cardiffnlp/tweet_eval", f"{task}/{split}-00000-of-00001.parquet", repo_type="dataset")).to_pydict()
        texts, labels = tb["text"], np.array(tb["label"])
        if task == "sentiment":
            if split != "test": continue
            texts, labels = texts[:3000], labels[:3000]                       # only a check that the rebuilt network is the published one
        ids = encode(tok, texts); Z, A, M6, M9 = [], [], [], []
        for i in range(0, len(ids), 64):
            Z.append(net(ids[i:i + 64])); A.append(grab["feat"]); M6.append(grab["mid6"]); M9.append(grab["mid9"])
        key = f"{task}_{split}"
        out[key + "_ids"] = ids.numpy().astype(np.int32); out[key + "_y"] = labels.astype(np.int64); out[key + "_z"] = torch.cat(Z).numpy()
        out[key + "_a"] = torch.cat(A).numpy(); out[key + "_m6"] = torch.cat(M6).numpy(); out[key + "_m9"] = torch.cat(M9).numpy()
        extra = f" sentiment accuracy {float((out[key + '_z'].argmax(1) == labels).mean()):.3f}" if task == "sentiment" else ""
        print(key, len(labels), "classes", np.bincount(labels).tolist(), "expert says", np.bincount(out[key + "_z"].argmax(1), minlength=3).tolist(), extra, f"{time.time() - t0:.0f}s", flush=True)
out["W"] = net.head.weight.numpy(); out["b"] = net.head.bias.numpy()
np.savez_compressed(os.path.join(ROOT, "data", "tweets.npz"), **out); print("saved", flush=True)

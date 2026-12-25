"""Pick 12 DistilBERT hub fine-tunes, 3 per label-count stratum, by download rank.
Rules (fixed before any probe was run):
 - listed by the hub as fine-tune of distilbert-base-uncased, pipeline text-classification
 - has model.safetensors, architecture DistilBertForSequenceClassification, dim 768, 6 layers, vocab 30522
 - no 'onnx','lora','peft','quant','gguf','int8' in repo name or tags (library tags)
 - strata by number of labels: 2 | 3-6 | 7-30 | >30
 - within a stratum, walk down the download ranking; skip a repo if its (sorted label set) duplicates an
   already chosen model (tutorial clones), or if the same author already supplies a model in this stratum
"""
import json, sys, re, time
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
cands = []
for tag in ["base_model:finetune:distilbert/distilbert-base-uncased"]:
    for m in api.list_models(filter=tag, pipeline_tag="text-classification", sort="downloads", limit=400, full=True, cardData=True, fetch_config=True):
        cands.append(m)
print("listed", len(cands), file=sys.stderr)
def stratum(n):
    return "2" if n == 2 else "3-6" if 3 <= n <= 6 else "7-30" if 7 <= n <= 30 else ">30" if n > 30 else None
bad = re.compile(r"onnx|lora|peft|quant|gguf|int8|openvino", re.I)
chosen = {"2": [], "3-6": [], "7-30": [], ">30": []}
seen_labels = set(); log = []
for m in cands:
    if all(len(v) >= 3 for v in chosen.values()): break
    files = [s.rfilename for s in (m.siblings or [])]
    if "model.safetensors" not in files: log.append((m.id, "no safetensors")); continue
    if bad.search(m.id) or any(bad.search(t) for t in (m.tags or []) if not t.startswith("base_model")): log.append((m.id, "excluded type")); continue
    try:
        cfg = json.load(open(hf_hub_download(m.id, "config.json", cache_dir="hf_tmp")))
    except Exception as e:
        log.append((m.id, "config fail %r" % (e,))); continue
    if cfg.get("architectures") != ["DistilBertForSequenceClassification"] or cfg.get("dim") != 768 or cfg.get("n_layers") != 6 or cfg.get("vocab_size") != 30522:
        log.append((m.id, "arch mismatch")); continue
    id2 = cfg.get("id2label") or {}
    n = len(id2)
    st = stratum(n)
    if st is None or len(chosen[st]) >= 3: continue
    key = tuple(sorted(str(v).lower() for v in id2.values()))
    generic = all(re.fullmatch(r"label_\d+", k) for k in key)
    if (not generic and key in seen_labels): log.append((m.id, "duplicate label set")); continue
    if any(c["author"] == m.id.split("/")[0] for c in chosen[st]): log.append((m.id, "same author in stratum")); continue
    seen_labels.add(key)
    cd = m.card_data.to_dict() if m.card_data else {}
    chosen[st].append(dict(id=m.id, author=m.id.split("/")[0], downloads=m.downloads, n_labels=n, stratum=st,
                           labels=list(id2.values())[:12], datasets=cd.get("datasets"), problem_type=cfg.get("problem_type"),
                           tags=[t for t in (m.tags or []) if t.startswith("dataset:")], rank=cands.index(m)))
out = [c for st in chosen for c in chosen[st]]
json.dump(dict(chosen=out, skipped=log, n_listed=len(cands)), open("out/selection.json", "w"), indent=1)
for c in out: print(c["stratum"], c["rank"], c["downloads"], c["id"], c["n_labels"], c["datasets"] or c["tags"], c["labels"][:6])

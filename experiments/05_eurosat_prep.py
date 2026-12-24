"""Download EuroSAT (RGB, 64x64, 10 land-use classes) and store it as numpy arrays."""
import os, io, sys, json
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "eurosat")
os.makedirs(OUT, exist_ok=True)
arrays = {}
names = None
for split in ("train", "validation", "test"):
    p = hf_hub_download("blanchon/EuroSAT_RGB", f"data/{split}-00000-of-00001.parquet", repo_type="dataset",
                        local_dir=os.path.join(OUT, "raw"))
    pf = pq.ParquetFile(p)
    t = pf.read()
    if names is None:
        print(t.schema)
        meta = t.schema.metadata or {}
        if b"huggingface" in meta:
            feats = json.loads(meta[b"huggingface"])["info"]["features"]
            names = feats.get("label", {}).get("names")
    cols = t.column_names
    img_col = [c for c in cols if "image" in c][0]
    imgs, labels = [], t.column("label").to_pylist()
    for d in t.column(img_col).to_pylist():
        im = Image.open(io.BytesIO(d["bytes"])).convert("RGB")
        imgs.append(np.asarray(im, dtype=np.uint8))
    arrays[split] = (np.stack(imgs), np.array(labels, dtype=np.int64))
    print(split, arrays[split][0].shape, np.bincount(arrays[split][1]).tolist())
np.savez_compressed(os.path.join(OUT, "eurosat.npz"),
                    **{f"x_{k}": v[0] for k, v in arrays.items()}, **{f"y_{k}": v[1] for k, v in arrays.items()})
json.dump(names, open(os.path.join(OUT, "classes.json"), "w"))
print(names)

"""Do detectors of copied LoRA adapters accuse strangers who only share a default seed?  See REGISTERED_falsecopy.md.
Usage: false_copy.py fetch <folder> | false_copy.py run <folder> <out.json>.  Files are read as numbers, never executed."""
import collections
import glob
import hashlib
import itertools
import json
import struct
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from study.seed_survey import COMMON, start

BASES = ("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "unsloth/llama-3-8b-bnb-4bit", "unsloth/mistral-7b-v0.3-bnb-4bit",
         "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "unsloth/Llama-3.2-3B-Instruct-bnb-4bit", "Qwen/Qwen2.5-7B-Instruct",
         "mistralai/Mistral-7B-v0.1", "meta-llama/Llama-3.1-8B-Instruct")
MODULES = [(layer, proj) for layer in (0, 10, 20) for proj in ("q_proj", "v_proj")]
MAX_BYTES = 9_000_000


def get(url: str, rng: tuple[int, int] | None = None) -> bytes:
    head = {"User-Agent": "weights-research/0.1"}
    if rng:
        head["Range"] = f"bytes={rng[0]}-{rng[1]}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=20) as r:
        return r.read(MAX_BYTES)


def decode(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view("<f4")
    return np.frombuffer(raw, {"F32": "<f4", "F16": "<f2"}[dtype]).astype(np.float32)


def read_adapter(repo: str) -> dict | None:
    """A and B of the six modules, or None when the file is missing, gated, odd or too large."""
    try:
        url = f"https://huggingface.co/{repo}/resolve/main/adapter_model.safetensors"
        n = struct.unpack("<Q", get(url, (0, 7)))[0]
        if n > 4_000_000:
            return None
        head, out = json.loads(get(url, (8, 7 + n))), {}
        for layer, proj in MODULES:
            for ab in "AB":
                keys = [k for k in head if k.endswith(f"layers.{layer}.self_attn.{proj}.lora_{ab}.weight")]
                if len(keys) != 1:
                    return None
                t = head[keys[0]]; lo, hi = t["data_offsets"]
                if hi - lo > MAX_BYTES:
                    return None
                x = decode(get(url, (8 + n + lo, 7 + n + hi)), t["dtype"]).reshape(t["shape"])
                if not np.isfinite(x).all() or x.std() == 0:
                    return None
                out[f"{layer}.{proj}.{ab}"] = x
        return out
    except Exception:                       # a stranger's file: any failure means "not readable", counted by the caller
        return None


def short(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:10]


def fetch(folder: str) -> None:
    seen = set()
    for base in BASES:
        q = urllib.parse.urlencode({"filter": f"base_model:adapter:{base}", "limit": 100, "sort": "downloads", "direction": -1})
        repos = [m["id"] for m in json.loads(get("https://huggingface.co/api/models?" + q))]
        with ThreadPoolExecutor(12) as ex:
            got = [(r, d) for r, d in zip(repos, ex.map(read_adapter, repos)) if d and r not in seen]
        for r, d in got:
            seen.add(r)
            np.savez(f"{folder}/{short(r.split('/')[0])}_{short(r)}.npz", **d)
        print(base, len(repos), "listed", len(got), "read", flush=True)


def lora_hash(mods: list[tuple[np.ndarray, np.ndarray]], lengths=(64, 512)) -> dict[int, np.ndarray]:
    """LoRA-Hash as written: rebuild B x A, standardise per layer, join, cut in N+1 equal parts, compare neighbours'
    largest and smallest values.  Returns {N: 2N bits}."""
    v = []
    for a, b in mods:
        w = (b @ a).ravel()
        if w.max() - w.min() > 1e-4:                                    # their epsilon for layers with no range
            v.append((w - w.mean()) / w.std())
    if not v:
        return {}
    v, out = np.concatenate(v), {}
    for n in lengths:
        m = len(v) // (n + 1)
        s = v[:m * (n + 1)].reshape(n + 1, m); hi, lo = s.max(1), s.min(1)
        out[n] = np.concatenate([hi[:-1] > hi[1:], lo[:-1] > lo[1:]])
    return out


def inner(m1, m2) -> float:
    """<B1 A1, B2 A2> without building the large matrices."""
    return float(((m1[1].T @ m2[1]) * (m1[0] @ m2[0].T)).sum())


def update_cos(x: list, y: list) -> float:
    num = [inner(p, q) / np.sqrt(inner(p, p) * inner(q, q)) for p, q in zip(x, y)]
    return float(np.mean(num))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b)))


def copies(mods: list, rng: np.random.Generator) -> dict[str, list]:
    noise = [tuple(m + 0.05 * m.std() * rng.standard_normal(m.shape, dtype=np.float32) for m in p) for p in mods]
    cut = [tuple(np.where(np.abs(m) < np.median(np.abs(m)), 0, m) for m in p) for p in mods]
    low = []
    for a, b in mods:
        qb, rb = np.linalg.qr(b); qa, ra = np.linalg.qr(a.T); u, s, vt = np.linalg.svd(rb @ ra.T); k = max(1, len(s) // 2)
        low.append(((s[:k, None] * vt[:k]) @ qa.T, qb @ u[:, :k]))
    return {"noise": noise, "cut": cut, "low_rank": low}


def run(folder: str) -> dict:
    rng = np.random.default_rng(0)
    items = []
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        with np.load(f) as z:
            mods = [(z[f"{l}.{p}.A"], z[f"{l}.{p}.B"]) for l, p in MODULES]
        items.append({"author": f.split("/")[-1].split("_")[0], "mods": mods, "shape": tuple(m.shape for p in mods for m in p)})
    starts = {}
    for it in items:
        a = it["mods"][0][0]
        for s in COMMON:
            if (s, a.shape) not in starts:
                starts[s, a.shape] = start(s, a.shape)
        c = [float(a.ravel() @ starts[s, a.shape] / np.linalg.norm(a)) for s in COMMON]
        it["seed"] = COMMON[int(np.argmax(c))] if max(c) > 0.2 else None
        it["hash"] = lora_hash(it["mods"])
        it["basis"] = [np.linalg.qr(p[0].T)[0] for p in it["mods"]]
        # the same first layer with the shared start swapped for a random one, everything learned kept
        d = starts.get((it["seed"], a.shape)); new = rng.uniform(-1, 1, a.shape).astype(np.float32)
        it["swapped"] = None if d is None else (
            a - (a.ravel() @ d) * d.reshape(a.shape) + (a.ravel() @ d) * new / np.linalg.norm(new), it["mods"][0][1])
    rows = []
    for i, j in itertools.combinations(range(len(items)), 2):
        x, y = items[i], items[j]
        if x["author"] == y["author"] or x["shape"] != y["shape"] or (x["seed"] is None and y["seed"] is None):
            continue
        b_cos = float(np.mean([cos(p[1], q[1]) for p, q in zip(x["mods"], y["mods"])]))
        r = {"same": x["seed"] == y["seed"], "b_cos": b_cos,
             "joined": cos(np.concatenate([m.ravel() for p in x["mods"] for m in p]), np.concatenate([m.ravel() for p in y["mods"] for m in p])),
             "update": update_cos(x["mods"], y["mods"]),
             "subspace": float(np.mean([(np.linalg.norm(p.T @ q) ** 2) / p.shape[1] for p, q in zip(x["basis"], y["basis"])])),
             "update_first": update_cos(x["mods"][:1], y["mods"][:1])}
        if x["swapped"] and y["swapped"]:
            r["update_first_swapped"] = update_cos([x["swapped"]], [y["swapped"]])
        for n in (64, 512):
            if n in x["hash"] and n in y["hash"]:
                r[f"hash{2 * n}"] = float((x["hash"][n] == y["hash"][n]).mean())
        rows.append(r)
    near = [r for r in rows if r["b_cos"] > 0.9]
    rows = [r for r in rows if r["b_cos"] <= 0.9]
    same, diff = [r for r in rows if r["same"]], [r for r in rows if not r["same"]]
    out = {"adapters": len(items), "authors": len({i["author"] for i in items}),
           "seeds": {str(k): v for k, v in collections.Counter(i["seed"] for i in items).items()},
           "same_seed_pairs": len(same), "different_seed_pairs": len(diff), "near_identical_B_pairs": len(near), "detectors": {}}
    limits = {}
    for d in ("joined", "update", "subspace", "hash128", "hash1024", "update_first"):
        neg, pos = np.array([r[d] for r in diff if d in r]), np.array([r[d] for r in same if d in r])
        t = limits[d] = float(np.quantile(neg, 0.999))
        out["detectors"][d] = {"threshold": t, "accused_same_seed": float((pos > t).mean()), "accused_different_seed": float((neg > t).mean()),
                               "median_same": float(np.median(pos)), "median_different": float(np.median(neg)),
                               "largest_same": float(pos.max()), "largest_different": float(neg.max())}
    hit = [r for r in same if r["update_first"] > limits["update_first"] and "update_first_swapped" in r]
    out["start_swapped"] = {"accused_before": len(hit), "still_accused": sum(r["update_first_swapped"] > limits["update_first"] for r in hit)}
    caught = collections.defaultdict(list)
    for k in rng.choice(len(items), min(40, len(items)), replace=False):
        for name, c in copies(items[k]["mods"], rng).items():
            caught[f"update/{name}"].append(update_cos(items[k]["mods"], c) > limits["update"])
            h = lora_hash(c)
            for n in (64, 512):
                if n in h and n in items[k]["hash"]:
                    caught[f"hash{2 * n}/{name}"].append((h[n] == items[k]["hash"][n]).mean() > limits[f"hash{2 * n}"])
    out["copies_caught"] = {k: float(np.mean(v)) for k, v in caught.items()}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2])
    else:
        r = run(sys.argv[2]); print(json.dumps(r, indent=1))
        with open(sys.argv[3], "w") as f:
            json.dump(r, f, indent=1)

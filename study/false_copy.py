"""Do detectors of copied LoRA adapters accuse strangers who only share a default seed?  See REGISTERED_falsecopy.md.
Usage: false_copy.py fetch <folder> <base>... | false_copy.py run <folder> <out.json>.  Files are read as numbers, never executed."""
import collections
import glob
import hashlib
import itertools
import json
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from study.seed_survey import COMMON, start

BASES = ("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "unsloth/llama-3-8b-bnb-4bit", "unsloth/mistral-7b-v0.3-bnb-4bit",
         "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "unsloth/Llama-3.2-3B-Instruct-bnb-4bit", "Qwen/Qwen2.5-7B-Instruct",
         "mistralai/Mistral-7B-v0.1", "meta-llama/Llama-3.1-8B-Instruct")
MODULES = [(layer, proj) for layer in (0, 10, 20) for proj in ("q_proj", "v_proj")]
MAX_BYTES = 9_000_000


def get(url: str, rng: tuple[int, int] | None = None) -> tuple[bytes, str]:
    """The bytes and the final address.  When the host says "too many requests" we wait as long as it asks."""
    head = {"User-Agent": "weights-research/0.1"}
    if rng:
        head["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for _ in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=20) as r:
                return r.read(MAX_BYTES), r.geturl()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(min(float(e.headers.get("Retry-After") or 30), 300) + 1)
    raise RuntimeError("rate limited")


def decode(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view("<f4")
    return np.frombuffer(raw, {"F32": "<f4", "F16": "<f2"}[dtype]).astype(np.float32)


def read_adapter(repo: str) -> dict | str:
    """A and B of the six modules, or the reason why the file was not used."""
    try:
        raw, url = get(f"https://huggingface.co/{repo}/resolve/main/adapter_model.safetensors", (0, 7))
        n = struct.unpack("<Q", raw)[0]                                 # later reads go to the final address, one lookup each
        if n > 4_000_000:
            return "odd header"
        head, out = json.loads(get(url, (8, 7 + n))[0]), {}
        for layer, proj in MODULES:
            for ab in "AB":
                keys = [k for k in head if k.endswith(f"layers.{layer}.self_attn.{proj}.lora_{ab}.weight")]
                if len(keys) != 1:
                    return "module missing"
                t = head[keys[0]]; lo, hi = t["data_offsets"]
                if hi - lo > MAX_BYTES:
                    return "too large"
                x = decode(get(url, (8 + n + lo, 7 + n + hi))[0], t["dtype"]).reshape(t["shape"])
                if not np.isfinite(x).all() or x.std() == 0:
                    return "zero or not finite"
                out[f"{layer}.{proj}.{ab}"] = x
        return out
    except urllib.error.HTTPError as e:
        return f"http {e.code}"
    except Exception as e:                  # a stranger's file may be broken in any way; the reason is counted
        return type(e).__name__


def short(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:10]


def fetch(folder: str, bases: list[str]) -> None:
    for base in bases:
        q = urllib.parse.urlencode({"filter": f"base_model:adapter:{base}", "limit": 100, "sort": "downloads", "direction": -1})
        repos = [m["id"] for m in json.loads(get("https://huggingface.co/api/models?" + q)[0])]
        why = collections.Counter()
        with ThreadPoolExecutor(4) as ex:
            for r, d in zip(repos, ex.map(read_adapter, repos)):
                why["read" if isinstance(d, dict) else d] += 1
                if isinstance(d, dict):
                    np.savez(f"{folder}/{short(r.split('/')[0])}_{short(r)}.npz", **d)
        print(base, len(repos), "listed", dict(why), flush=True)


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


def copies(mods: list, rng: np.random.Generator) -> dict[str, list]:
    noise = [tuple(m + 0.05 * m.std() * rng.standard_normal(m.shape, dtype=np.float32) for m in p) for p in mods]
    cut = [tuple(np.where(np.abs(m) < np.median(np.abs(m)), 0, m) for m in p) for p in mods]
    low = []
    for a, b in mods:
        qb, rb = np.linalg.qr(b); qa, ra = np.linalg.qr(a.T); u, s, vt = np.linalg.svd(rb @ ra.T); k = max(1, len(s) // 2)
        low.append(((s[:k, None] * vt[:k]) @ qa.T, qb @ u[:, :k]))
    return {"noise": noise, "cut": cut, "low_rank": low}


def blocks(g: np.ndarray, n: int) -> np.ndarray:
    r = g.shape[0] // n
    return g.reshape(n, r, n, r).sum((1, 3))


def update_table(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine of B x A for all pairs; a is (n, r, d_in), b is (n, d_out, r).  Same number as ``update_cos``."""
    n = len(a); x = a.reshape(-1, a.shape[2]).astype(np.float64); y = b.transpose(0, 2, 1).reshape(-1, b.shape[1]).astype(np.float64)
    g = blocks((x @ x.T) * (y @ y.T), n); d = np.sqrt(np.diag(g))
    return g / np.outer(d, d)


def cos_table(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1); x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def load(f: str) -> list:
    with np.load(f) as z:
        return [(z[f"{l}.{p}.A"], z[f"{l}.{p}.B"]) for l, p in MODULES]


def hash_file(f: str) -> dict:
    return lora_hash(load(f))


def hash_copies(job: tuple[str, int]) -> dict:
    mods = load(job[0])
    return {k: (update_cos(mods, c), lora_hash(c)) for k, c in copies(mods, np.random.default_rng(job[1])).items()}


def group_rows(items: list, rng: np.random.Generator) -> list:
    """All stranger pairs inside one group of equal shapes."""
    n, m = len(items), len(MODULES)
    a = [np.stack([it["mods"][k][0] for it in items]) for k in range(m)]
    b = [np.stack([it["mods"][k][1] for it in items]) for k in range(m)]
    starts = {s: start(s, a[0].shape[1:]) for s in COMMON}
    swapped = a[0].copy()
    for i, it in enumerate(items):
        x = a[0][i].ravel(); c = [float(x @ starts[s]) / np.linalg.norm(x) for s in COMMON]
        it["seed"] = COMMON[int(np.argmax(c))] if max(c) > 0.2 else None
        if it["seed"] is not None:          # the shared start swapped for a random one, everything learned kept
            d = starts[it["seed"]]; new = rng.uniform(-1, 1, x.shape)
            swapped[i] = (x + (x @ d) * (new / np.linalg.norm(new) - d)).reshape(a[0].shape[1:])
    updates = [update_table(p, q) for p, q in zip(a, b)]
    q = [np.linalg.qr(p.transpose(0, 2, 1))[0].transpose(0, 2, 1).reshape(-1, p.shape[2]) for p in a]
    tab = {"b_cos": np.mean([cos_table(p) for p in b], 0), "update": np.mean(updates, 0), "update_first": updates[0],
           "joined": cos_table(np.concatenate([p.reshape(n, -1) for p in a + b], 1)),
           "subspace": np.mean([blocks((p @ p.T) ** 2, n) / a[0].shape[1] for p in q], 0),
           "update_first_swapped": update_table(swapped, b[0])}
    rows = []
    for i, j in itertools.combinations(range(n), 2):
        x, y = items[i], items[j]
        if x["author"] == y["author"] or (x["seed"] is None and y["seed"] is None):
            continue
        r = {"same": x["seed"] == y["seed"], **{k: float(v[i, j]) for k, v in tab.items()}}
        for k in (64, 512):
            if k in x["hash"] and k in y["hash"]:
                r[f"hash{2 * k}"] = float((x["hash"][k] == y["hash"][k]).mean())
        rows.append(r)
    return rows


def run(folder: str) -> dict:
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(f"{folder}/*.npz")); picked = sorted(rng.choice(len(files), min(40, len(files)), replace=False))
    with ProcessPoolExecutor(5) as ex:
        hashes = ex.map(hash_file, files, chunksize=4)
        made = ex.map(hash_copies, [(files[k], int(k)) for k in picked], chunksize=2)
        groups = collections.defaultdict(list)
        for f, h in zip(files, hashes):
            mods = load(f)
            groups[tuple(x.shape for p in mods for x in p)].append({"author": f.split("/")[-1].split("_")[0], "mods": mods, "hash": h, "file": f})
        rows = [r for g in groups.values() for r in group_rows(g, rng)]
        made = list(made)
    items = [i for g in groups.values() for i in g]; by_file = {i["file"]: i for i in items}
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
    hit = [r for r in same if r["update_first"] > limits["update_first"]]
    out["start_swapped"] = {"accused_before": len(hit), "still_accused": sum(r["update_first_swapped"] > limits["update_first"] for r in hit)}
    caught = collections.defaultdict(list)
    for k, c in zip(picked, made):
        own = by_file[files[k]]["hash"]
        for name, (u, h) in c.items():
            caught[f"update/{name}"].append(u > limits["update"])
            for n in (64, 512):
                if n in h and n in own:
                    caught[f"hash{2 * n}/{name}"].append((h[n] == own[n]).mean() > limits[f"hash{2 * n}"])
    out["copies_caught"] = {k: float(np.mean(v)) for k, v in caught.items()}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2], sys.argv[3:] or list(BASES))
    else:
        r = run(sys.argv[2]); print(json.dumps(r, indent=1))
        with open(sys.argv[3], "w") as f:
            json.dump(r, f, indent=1)

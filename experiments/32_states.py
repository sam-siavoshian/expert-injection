"""Residual state of a frozen language model at the position being generated, for many prompts.

Only the blocks below the split are loaded (config override `num_hidden_layers`), in bfloat16, so models of
several billion parameters fit on a CPU machine.  States at several depths are saved, as float32.
    python experiments/32_states.py --llm Qwen/Qwen2.5-7B-Instruct --files data/chess_prompts_train.json data/chess_prompts_blind.json
Prompt files are read but never printed."""
import sys, os, json, time, argparse, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True); ap.add_argument("--files", nargs="+", required=True)
ap.add_argument("--fracs", type=float, nargs="+", default=[0.25, 0.4, 0.5625, 0.7])
ap.add_argument("--dtype", default="bfloat16"); ap.add_argument("--batch", type=int, default=16)
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


def texts_in(obj):
    if isinstance(obj, str): yield obj
    elif isinstance(obj, dict):
        if "text" in obj and isinstance(obj["text"], str): yield obj["text"]
        else:
            for v in obj.values(): yield from texts_in(v)
    elif isinstance(obj, list):
        for v in obj: yield from texts_in(v)


texts = []
for f in args.files:
    texts += list(texts_in(json.load(open(os.path.join(ROOT, f)))))
texts = sorted(set(texts))
short = args.llm.split("/")[-1]
out_p = os.path.join(ROOT, "cache", f"states_{short}.pt")
S = torch.load(out_p) if os.path.exists(out_p) else {"layers": None, "states": {}}
cfg = AutoConfig.from_pretrained(args.llm); n = cfg.num_hidden_layers
layers = [int(round(n * f)) for f in args.fracs]
assert S["layers"] in (None, layers), "cache was made with other depths"
S["layers"] = layers; S["n_layers"] = n; S["fracs"] = args.fracs
need = [t for t in texts if t not in S["states"]]
print(f"{short}: {n} blocks, depths {layers}, prompts {len(texts)}, to compute {len(need)}", flush=True)
if need:
    tok = AutoTokenizer.from_pretrained(args.llm); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.llm, dtype=getattr(torch, args.dtype), num_hidden_layers=max(layers)); model.eval()
    fmt = lambda t: f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n"
    need.sort(key=len); t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(need), args.batch):
            chunk = need[i:i + args.batch]
            enc = tok([fmt(t) for t in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
            hs = model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, output_hidden_states=True).hidden_states
            st = torch.stack([hs[l][:, -1].float() for l in layers], 1)          # (B, n_depths, d)
            for t, v in zip(chunk, st): S["states"][t] = v.clone()
            if (i // args.batch) % 20 == 0:
                print(f"  {i + len(chunk)}/{len(need)}  {time.time() - t0:.0f}s", flush=True)
    torch.save(S, out_p)
print("saved", out_p, len(S["states"]), flush=True)

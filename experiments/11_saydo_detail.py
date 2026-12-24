"""Say-do consistency in detail, from saved full-system checkpoints.

For "<unseen instruction> <unseen 'which column' question>" prompts: how often does the steered
expert's action differ from the unsteered expert's, and is the stated column still the played
column in exactly those cases?  Also: which column does the model state when it is wrong --
the unsteered expert's move (it would then be describing the expert's habits, not its state)?"""
import sys, os, json, random, glob
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts, control, fused
from graft.expert import C4Policy
from graft.llm import SplitLLM
from graft.textcache import TextCache
from graft.bridge import ExpertSocket, Writer, Reader, Gate, Graft

torch.set_num_threads(4)
prompts.use_more_training_phrasings()
name = "HuggingFaceTB/SmolLM2-360M-Instruct"; short = name.split("/")[-1]
llm = SplitLLM(name, frac=0.5625)
cache = TextCache(llm, os.path.join(ROOT, "cache"))
D = fused.add_labels(control.load_positions(ROOT))
ans = fused.answer_vocab(llm); cand = torch.tensor(ans["move"])
HIDDEN = ["block1", "block2", "block3", "attn", "fc1", "out", "policy"]
out = []
for path in sorted(glob.glob(os.path.join(ROOT, "ckpt", f"graft_full_{short}_s*.pt"))):
    seed = int(path.split("_s")[-1].split(".")[0])
    expert = C4Policy(); expert.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt")))
    socket = ExpertSocket(expert, D["X"][:512], write_ports=["fc1"], read_taps=HIDDEN)
    writer = Writer(llm.d, socket.shapes, ["fc1"], mode="film", scales=socket.scales)
    reader = Reader(llm.d, socket.shapes, HIDDEN); gate = Gate(llm.d)
    sd = torch.load(path)
    writer.load_state_dict(sd["writer"]); reader.load_state_dict(sd["reader"]); gate.load_state_dict(sd["gate"])
    g = Graft(llm, socket, writer, reader, gate); g.eval()
    rec = {"seed": seed}
    with torch.no_grad():
        for mode in ("win", "lose", "even"):
            rng = random.Random(100 + seed)
            pos = rng.sample((D["split"] == 2).nonzero().squeeze(1).tolist(), 1920)
            n = changed = agree = agree_changed = says_default_when_changed = 0
            for i in range(0, len(pos), 96):
                chunk = pos[i:i + 96]; idx = torch.tensor(chunk)
                texts = [f"{rng.choice(prompts.CONTROL[mode]['test'] + prompts.CONTROL_EXTRA[mode])} {rng.choice(prompts.QUESTIONS['move']['test'])}" for _ in chunk]
                o = g(cache.batch(texts), D["X"][idx], gate_mode="hard")
                legal = D["legal"][idx]
                act = o["expert_out"].masked_fill(~legal, -1e9).argmax(1)
                default = expert(D["X"][idx]).masked_fill(~legal, -1e9).argmax(1)
                said = o["logits"][:, cand].argmax(1)
                ch = act != default
                n += len(chunk); changed += ch.sum().item(); agree += (said == act).sum().item()
                agree_changed += (said == act)[ch].sum().item(); says_default_when_changed += (said == default)[ch].sum().item()
            rec[mode] = dict(n=n, frac_changed=changed / n, say_equals_do=agree / n,
                             say_equals_do_when_changed=agree_changed / max(changed, 1),
                             says_unsteered_move_when_changed=says_default_when_changed / max(changed, 1))
    out.append(rec); print(json.dumps(rec), flush=True)
cache.save()
json.dump(out, open(os.path.join(ROOT, "results", "saydo_detail.json"), "w"), indent=1)

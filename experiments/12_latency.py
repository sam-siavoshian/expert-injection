"""What does the bridge cost at inference?  Wall-clock on this machine (4 CPU cores), batch 1.

base      : one forward pass of the frozen LLM over the prompt (next-token logits)
bridge    : gate + write + expert + read for one position (everything the fused model adds)
tool_read : the extra LLM computation a verbalised tool result costs: processing the sentence
            "A game engine was consulted. Engine output: play column k." appended to the prompt
            (with the prompt's keys/values cached).  A real tool call also has to GENERATE the
            call, one decode step per token; we report the per-token decode time as well."""
import sys, os, json, time
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts, control, fused
from graft.expert import C4Policy
from graft.llm import SplitLLM
from graft.bridge import ExpertSocket, Writer, Reader, Gate, Graft

torch.set_num_threads(4)
name = "HuggingFaceTB/SmolLM2-360M-Instruct"
llm = SplitLLM(name, frac=0.5625); m = llm.model
D = control.load_positions(ROOT)
HIDDEN = ["block1", "block2", "block3", "attn", "fc1", "out", "policy"]
expert = C4Policy(); expert.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt")))
socket = ExpertSocket(expert, D["X"][:512], write_ports=["fc1"], read_taps=HIDDEN)
writer = Writer(llm.d, socket.shapes, ["fc1"], mode="film", scales=socket.scales)
reader = Reader(llm.d, socket.shapes, HIDDEN); gate = Gate(llm.d)
for mod in (writer, reader, gate):
    mod.eval()
texts = [q for qt in fused.QTYPES for q in prompts.QUESTIONS[qt]["test"]] + [t for mo in prompts.CONTROL for t in prompts.CONTROL[mo]["test"]]
tool_sentence = "\nA game engine was consulted. Engine output: play column 3."
T = {"base": [], "bridge": [], "expert_alone": [], "tool_read": [], "decode_token": []}
ntok_tool = len(llm.tok(tool_sentence, add_special_tokens=False).input_ids)
with torch.no_grad():
    for rep in range(3):
        for i, t in enumerate(texts):
            ids = llm.tok(llm.format(t), return_tensors="pt", add_special_tokens=False).input_ids
            x = D["X"][i:i + 1]
            t0 = time.perf_counter(); out = m(input_ids=ids, output_hidden_states=True, use_cache=True); t1 = time.perf_counter()
            h_last = out.hidden_states[llm.layer][:, -1]
            t2 = time.perf_counter()
            g, _ = gate(h_last, "hard"); mods = writer(h_last); y, caps = socket(x, mods); delta = reader(h_last[:, None], caps)
            t3 = time.perf_counter(); expert(x); t4 = time.perf_counter()
            # extra tokens of a verbalised tool result, processed with the prompt cached
            tool_ids = llm.tok(tool_sentence, return_tensors="pt", add_special_tokens=False).input_ids
            t5 = time.perf_counter(); o2 = m(input_ids=tool_ids, cache=out.cache, use_cache=True); t6 = time.perf_counter()
            nxt = o2.logits[:, -1:].argmax(-1)
            t7 = time.perf_counter(); m(input_ids=nxt, cache=o2.cache, use_cache=True); t8 = time.perf_counter()
            if rep > 0:  # first repetition is warm-up
                T["base"].append(t1 - t0); T["bridge"].append(t3 - t2); T["expert_alone"].append(t4 - t3)
                T["tool_read"].append(t6 - t5); T["decode_token"].append(t8 - t7)
res = {k: {"median_ms": 1000 * float(np.median(v)), "mean_ms": 1000 * float(np.mean(v))} for k, v in T.items()}
res["tool_sentence_tokens"] = ntok_tool; res["n"] = len(T["base"])
res["bridge_params"] = sum(p.numel() for mod in (writer, reader, gate) for p in mod.parameters())
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(ROOT, "results", "latency.json"), "w"), indent=1)

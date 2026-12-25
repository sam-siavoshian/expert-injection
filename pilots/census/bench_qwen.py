import torch, time, json, sys
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
pool = json.load(open("out/pool.json"))
tx = pool["emotion"]["text"][:64]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct"); tok.padding_side = "right"
for dt in [torch.bfloat16, torch.float32]:
    t0 = time.time(); m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=dt).eval()
    m.model.layers = m.model.layers[:20]
    print(dt, "load", time.time() - t0, flush=True)
    with torch.no_grad():
        for bs in [16, 32]:
            t0 = time.time()
            for i in range(0, 64, bs):
                e = tok(tx[i:i+bs], return_tensors="pt", padding=True, truncation=True, max_length=48)
                o = m.model(**e, output_hidden_states=True)
            print(dt, bs, "texts/s", 64 / (time.time() - t0), len(o.hidden_states), flush=True)
    del m

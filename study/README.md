# The GPU study

A trained bridge from a frozen image expert into a frozen language model, with the controls that decide what the
bridge is worth: the same bridge fed the expert's outputs, the outputs as text, another image's hidden state, and
nothing.  The design and the bar of the first test are in `REGISTERED_gate.md`, written before the run.

| file | what it does |
| --- | --- |
| `coco.py` | COCO captions, Karpathy split |
| `vqa.py` | VQAv2 questions on the same image split, and the VQA accuracy |
| `extract.py` | runs the frozen image networks once and stores hidden states, logits and token grids |
| `arms.py` | the arms: what the language model is given in each |
| `model.py` | the conditioner (the only trained part) and the frozen language model that takes soft tokens |
| `train.py` | trains and evaluates one arm on captions or on questions; resumable |
| `cider.py`, `score.py` | CIDEr-D with per-image scores, paired bootstrap, the registered rule; VQA accuracy per arm |
| `aws/` | start and stop the one GPU instance, set it up, run the test on it |

## On a laptop (no GPU needed for the checks)

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate && uv pip install -e . -r study/requirements.txt
python -m pytest tests/test_study.py -q
```

A small end-to-end run with a 0.6B language model (downloads 3,400 images):

```bash
python -m study.extract --images /tmp/coco --feats /tmp/feats --splits train val --limit 3000 400 --fetch --grid nsfw
python -m study.train --arm nsfw_hidden --lm Qwen/Qwen3-0.6B --feats /tmp/feats --out /tmp/runs --bs 16 --eval val:200 --eval_shuffled
python -m study.train --arm none --lm Qwen/Qwen3-0.6B --feats /tmp/feats --out /tmp/runs --bs 16 --eval val:200
python -m study.score --runs /tmp/runs --split val --compare nsfw_hidden none
```

The second task, answering VQAv2 questions, uses the same arms, features and conditioner (`--task vqa`).  The
question files (67 MB of archives, 590 MB unpacked) go to a directory outside the repository:

```bash
python -m study.vqa --root /tmp/vqa
python -m study.train --task vqa --vqa /tmp/vqa --arm nsfw_hidden --lm Qwen/Qwen3-0.6B --feats /tmp/feats --out /tmp/runs --bs 16 --eval val:200 --eval_shuffled
python -m study.train --task vqa --vqa /tmp/vqa --arm none --lm Qwen/Qwen3-0.6B --feats /tmp/feats --out /tmp/runs --bs 16 --eval val:200
python -m study.score --task vqa --runs /tmp/runs --split val --compare nsfw_hidden none
```

A pass still visits every training image once, with one of its questions; evaluation asks two fixed questions per
image.  The runs go to `<arm>_vqa_s<seed>/`, next to the caption runs.

## On AWS

`aws/launch.sh` starts one `g6e.xlarge` that powers itself off after `MAX_HOURS`; `aws/remote.sh start
run_gate.sh` copies the code and starts the registered test under `nohup`; the instance powers itself off when the
script ends.  `aws/remote.sh pull` copies scores, captions and logs back; `aws/stop.sh terminate` deletes the
instance and its disk.  The account needs a quota of at least 4 vCPUs for "Running On-Demand G and VT instances".

```bash
MAX_HOURS=16 study/aws/launch.sh && study/aws/remote.sh start run_gate.sh
study/aws/remote.sh tail
```

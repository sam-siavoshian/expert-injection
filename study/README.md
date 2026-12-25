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
| `analyze.py` | object-mention precision and recall of stored captions against COCO instance labels, caption statistics |
| `aws/` | run the study as SageMaker training jobs (`sm.sh`), or on one rented GPU instance (`launch.sh`) |

The second registration, `REGISTERED_stage3.md`, lists the runs that follow a pass of the first test.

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

**As training jobs (what the study used).**  The account had no EC2 GPU quota, but SageMaker training jobs on
L40S instances were accepted.  A job is billed per second while it runs and the service stops it at its time
limit.  `aws/sm.sh init` creates a private bucket and a role that can reach only that bucket; `submit` packs the
committed `study/` directory and starts one of the `aws/run_*.sh` scripts inside the AWS PyTorch container.
Features and models are stored in the bucket once and read by later jobs.

```bash
study/aws/sm.sh init
GROUP=models TYPE=ml.m5.2xlarge study/aws/sm.sh submit models-1 models SCRATCH=/opt/ml/scratch   # pinned models
GROUP=extract study/aws/sm.sh submit extract-1 extract                                           # features
export FEATS_FROM=extract HF_FROM=models
study/aws/sm.sh submit bench-1 arms BENCH=1 MAX_MINUTES=75 LM=Qwen/Qwen3-4B                       # passes per arm
study/aws/sm.sh submit gate-a arms "ARMS=nsfw_hidden nsfw_shuffled" EPOCHS=2 LM=Qwen/Qwen3-4B
study/aws/sm.sh logs gate-a; study/aws/sm.sh pull gate-a results/study/gate
python -m study.score --runs results/study/gate/runs --split test --gate
```

On an instance with several GPUs `run_arms.sh` runs one arm per GPU.  `TRAIN_FLAGS="--accum 2"` computes each
batch in two halves for arms that do not fit the card (same gradient).

**After the runs.**  Everything the paper states is computed from the pulled run directories:

```bash
study/aws/sm.sh pull <job> results/study/<job>                 # once per job
python -m study.report --root results/study                    # one table over jobs, settings and seeds
python -m study.probe --feats FEATS --instances ANN --out results/study/probe.json       # linear probe per interface
python paper/make_bridge.py --root results/study --instances ANN   # numbers, tables, figures, prediction verdicts
python paper/check_macros.py                                   # numbers the text asks for that no run has given yet
GROUP=paper TYPE=ml.m5.2xlarge MAX_HOURS=1 study/aws/sm.sh submit paper-1 paper SCRATCH=/opt/ml/scratch   # PDF without a local TeX
```

`study/lineage.py` (run by the extraction job with `LINEAGE=1`) measures how far each expert's weights are from
the checkpoint its card names as its parent.  `REGISTERED_probe_predictions.json` holds the probe's predictions
for arms whose bridges had not been scored when it was committed.

**On one rented instance.**  `aws/launch.sh` starts one `g6e.xlarge` that powers itself off after `MAX_HOURS`;
`aws/remote.sh start run_gate.sh` copies the code and starts the registered test under `nohup`; the instance
powers itself off when the script ends.  `aws/remote.sh pull` copies scores, captions and logs back;
`aws/stop.sh terminate` deletes the instance and its disk.  This needs a quota of at least 4 vCPUs for "Running
On-Demand G and VT instances".

```bash
MAX_HOURS=16 study/aws/launch.sh && study/aws/remote.sh start run_gate.sh
study/aws/remote.sh tail
```

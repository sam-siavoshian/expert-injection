#!/usr/bin/env bash
# Runs inside a training job: trains and evaluates the arms named in ARMS one after another on stored features,
# for each seed in SEEDS.  With BENCH=1 it only measures training speed and writes budget.json, the registered
# rule that fixes the number of passes for every arm of a study (two, unless two would exceed MAX_MINUTES).
#
#   ARMS="nsfw_hidden none" LM=Qwen/Qwen3-4B EPOCHS=2 [SEEDS="0 1 2"] [PAIRS="in1k_text:1 none:2"] [TASK=vqa]
#   [EVAL="val:1000 test"] [TRAIN_FLAGS="--lr 3e-4"]
# TASK=domain reads a stored directory of study/domain.py (FEATS_FROM names it) and trains on its question.
set -euo pipefail

: "${WORK:?}" "${RUNS:?}" "${KEEP:?}" "${FEATS:?}" "${SCRATCH:?}" "${LM:?}"
PY="$WORK/.venv/bin/python"
TRAIN_IMAGES=113287
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore STUDY_COMMIT="${STUDY_COMMIT:-}"
export SKIP_COCO="${SKIP_COCO:-1}"            # set to 0 for arms that read pixels

echo "started $(date -u +%FT%TZ), commit ${STUDY_COMMIT:-unknown}"
bash "$WORK/study/aws/setup.sh"
cd "$WORK"
mkdir -p "$RUNS" "$KEEP"
[ -f "$FEATS/.done" ] || { echo "no stored features in $FEATS" >&2; exit 1; }
cd "$FEATS"; cat sha256*.txt | sha256sum -c --quiet; cd "$WORK"   # a mismatch stops the job here
echo "stored features match their checksums"
if [ -n "${HF_HUB_OFFLINE:-}" ]; then
  cd "$HF_HOME"; sha256sum -c --quiet sha256.txt; cd "$WORK"
  echo "stored models match their checksums"
fi
for d in "$KEEP"/*/; do                               # a restarted job: finished arms come back from the bucket
  if [ -d "$d" ] && [ ! -e "$RUNS/$(basename "$d")" ]; then cp -r "$d" "$RUNS/$(basename "$d")"; fi
done
keep() {                                              # copy each finished arm to the saved directory exactly once
  for d in "$RUNS"/*/; do
    n="$(basename "$d")"
    if [ -f "$d/result.json" ] && [ ! -e "$KEEP/$n" ]; then
      mkdir "$KEEP/$n"
      for f in "$d"/*; do                                # not the resume point: the trainer deletes it when it ends
        case "$f" in *ckpt.pt*) ;; *) cp "$f" "$KEEP/$n/" ;; esac
      done
    fi
  done
}

if [ "${BENCH:-0}" = "1" ]; then                      # speed only: nothing is evaluated here
  "$PY" -m study.train --arm nsfw_hidden --lm "$LM" --feats "$FEATS" --out "$SCRATCH/bench" --bench 60 --log_every 20 | tee "$RUNS/bench.log"
  RATE="$(grep -o '[0-9.]* examples/s' "$RUNS/bench.log" | tail -1 | cut -d' ' -f1)"
  "$PY" - "$RATE" "$TRAIN_IMAGES" "${MAX_MINUTES:?}" > "$RUNS/budget.json" <<'PYEOF'
import json, sys
rate, images, limit = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
minutes = 2 * images / rate / 60
print(json.dumps({"examples_per_second": rate, "minutes_for_two_passes": minutes, "epochs": 2 if minutes <= limit else 1}))
PYEOF
  echo "budget: $(cat "$RUNS/budget.json")"
  cp "$RUNS/budget.json" "$RUNS/bench.log" "$KEEP/"
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  exit 0
fi

: "${EPOCHS:?}"
# The runs of this job: every arm in ARMS with every seed in SEEDS, and/or explicit arm:seed pairs in PAIRS,
# PAIRS2, PAIRS3 (three variables because one value may hold 512 characters).
LIST=""
for seed in ${SEEDS:-0}; do for arm in ${ARMS:-}; do LIST="$LIST $arm:$seed"; done; done
LIST="$LIST ${PAIRS:-} ${PAIRS2:-} ${PAIRS3:-}"
[ -n "${LIST// /}" ] || { echo "no runs: set ARMS or PAIRS" >&2; exit 1; }
IMAGES=""; [ "$SKIP_COCO" = "1" ] || IMAGES="--images $SCRATCH/coco"
TASK_FLAGS=""
if [ "${TASK:-caption}" = "vqa" ]; then
  "$PY" -m study.vqa --root "$SCRATCH/vqa"
  TASK_FLAGS="--task vqa --vqa $SCRATCH/vqa"
fi
if [ "${TASK:-caption}" = "domain" ]; then TASK_FLAGS="--task domain"; fi
GPUS="$(nvidia-smi -L | wc -l)"
# One worker per GPU; the runs are dealt out in turn.  A failed run does not stop the others: the job ends with
# an error after every worker has finished, and the finished runs are already saved.
worker() {
  local gpu="$1" i=0 failed=0 pair arm seed
  for pair in $LIST; do
    arm="${pair%%:*}"; seed="${pair##*:}"
    if [ $(( i % GPUS )) = "$gpu" ]; then
      # shellcheck disable=SC2086
      if CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m study.train --arm "$arm" --lm "$LM" --feats "$FEATS" --out "$RUNS" \
          --seed "$seed" --epochs "$EPOCHS" --eval ${EVAL:-val:1000 test} --eval_shuffled $IMAGES $TASK_FLAGS ${TRAIN_FLAGS:-}; then
        flock "$RUNS/.keep.lock" bash -c "$(declare -f keep); keep" || echo "WARNING: saving after $arm seed $seed failed"
        echo "done $arm seed $seed gpu $gpu $(date -u +%FT%TZ)"
      else
        echo "FAILED $arm seed $seed gpu $gpu $(date -u +%FT%TZ)"; failed=1
      fi
    fi
    i=$(( i + 1 ))
  done
  return "$failed"
}
export RUNS KEEP
pids=""
for gpu in $(seq 0 $(( GPUS - 1 ))); do
  if [ "$GPUS" = "1" ]; then worker "$gpu" & else worker "$gpu" > >(sed -u "s/^/[gpu $gpu] /") 2>&1 & fi
  pids="$pids $!"
done
status=0
for pid in $pids; do wait "$pid" || status=1; done
echo "finished $(date -u +%FT%TZ) with status $status"
exit "$status"

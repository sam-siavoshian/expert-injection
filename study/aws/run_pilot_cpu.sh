#!/usr/bin/env bash
# Runs ON a CPU-only instance under nohup: the whole protocol at small scale (a 0.6B language model), scored on
# the VALIDATION split only.  The test split is not extracted and not touched, so the registered test with the
# 4B model (study/REGISTERED_gate.md) keeps its meaning.  Several arms train at the same time, each on its own
# share of the cores.  The instance powers itself off when this script ends; set KEEP_ON=1 to leave it running.
#
#   STUDY_COMMIT=<sha> nohup bash ~/work/study/aws/run_pilot_cpu.sh > ~/run_pilot_cpu.log 2>&1 &
set -euo pipefail

WORK="$HOME/work"
FEATS="$HOME/feats"
RUNS="$HOME/runs/pilot06"
LM="Qwen/Qwen3-0.6B"
PY="$WORK/.venv/bin/python"
TRAIN_IMAGES=113287
MAX_MINUTES_PER_ARM=180                      # two passes unless one vector arm alone would take longer than this
WORKERS="${WORKERS:-11}"                    # every arm at once: training speed grows slowly with threads
# The slow arm (58 soft tokens) first, so it overlaps with everything else.
ARMS="${ARMS:-nsfw_grid nsfw_hidden nsfw_outputs nsfw_text nsfw_shuffled none in21k_hidden untrained_hidden in1k_hidden in1k_outputs in1k_text}"
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore STUDY_COMMIT="${STUDY_COMMIT:-}"

finish() {
  code=$?
  echo "run_pilot_cpu.sh ended with status $code at $(date -u +%FT%TZ)"
  [ "${KEEP_ON:-0}" = "1" ] || sudo shutdown -h now
}
trap finish EXIT

echo "started $(date -u +%FT%TZ), commit ${STUDY_COMMIT:-unknown}"
bash "$WORK/study/aws/setup.sh"
cd "$WORK"
mkdir -p "$RUNS"
CORES="$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)"
THREADS=$(( CORES / WORKERS ))
echo "$CORES physical cores, $WORKERS arms at a time, $THREADS threads each"

if [ ! -f "$FEATS/.done" ]; then
  # One process per network, side by side: a single ViT-B does not use 48 cores well (63 images/s measured).
  NETS="nsfw in1k in21k untrained"
  pids=""
  for net in $NETS; do
    grid=""; [ "$net" = "nsfw" ] && grid="--grid nsfw"
    # shellcheck disable=SC2086
    OMP_NUM_THREADS=$(( CORES / 4 )) "$PY" -m study.extract --images /scratch/coco --feats "$FEATS" --nets "$net" $grid \
      --splits train val --batch 128 --workers 8 > "$HOME/extract_$net.log" 2>&1 &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid"; done               # set -e stops the script here if any of them failed
  touch "$FEATS/.done"
fi

if [ ! -f "$RUNS/budget.json" ]; then                 # speed only: nothing is evaluated here
  for dtype in float32 bfloat16; do
    OMP_NUM_THREADS="$THREADS" "$PY" -m study.train --arm nsfw_hidden --lm "$LM" --feats "$FEATS" --out "$RUNS/bench" \
      --bench 16 --log_every 8 --dtype "$dtype" > "$RUNS/bench_$dtype.log" 2>&1 || echo "bench with $dtype failed"
    echo "$dtype: $(grep -o '[0-9.]* examples/s' "$RUNS/bench_$dtype.log" | tail -1)"
  done
  "$PY" - "$RUNS" "$TRAIN_IMAGES" "$MAX_MINUTES_PER_ARM" > "$RUNS/budget.json.tmp" <<'EOF'
import json, re, sys
runs, images, limit = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
rates = {}
for dtype in ("float32", "bfloat16"):
    found = re.findall(r"([0-9.]+) examples/s", open(f"{runs}/bench_{dtype}.log").read())
    if found:
        rates[dtype] = float(found[-1])
if not rates:
    sys.exit("no benchmark succeeded")
dtype = max(rates, key=rates.get)
minutes = 2 * images / rates[dtype] / 60
print(json.dumps({"rates": rates, "dtype": dtype, "minutes_for_two_passes_alone": minutes, "epochs": 2 if minutes <= limit else 1}))
EOF
  mv "$RUNS/budget.json.tmp" "$RUNS/budget.json"
fi
echo "budget: $(cat "$RUNS/budget.json")"
EPOCHS="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['epochs'])" "$RUNS/budget.json")"
DTYPE="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['dtype'])" "$RUNS/budget.json")"

export OMP_NUM_THREADS="$THREADS" PY LM FEATS RUNS EPOCHS DTYPE
train_one() {
  "$PY" -m study.train --arm "$1" --lm "$LM" --feats "$FEATS" --out "$RUNS" --epochs "$EPOCHS" --dtype "$DTYPE" \
    --eval val --eval_shuffled > "$RUNS/$1.out" 2>&1 && echo "done $1 $(date -u +%T)" || echo "FAILED $1 $(date -u +%T)"
}
export -f train_one
# shellcheck disable=SC2086
printf '%s\n' $ARMS | xargs -P "$WORKERS" -I{} bash -c 'train_one {}'

"$PY" -m study.score --runs "$RUNS" --split val --gate --out "$RUNS/scores_val.json" \
  --compare in21k_hidden nsfw_hidden --compare in1k_hidden in1k_outputs --compare in1k_hidden in1k_text \
  --compare in1k_outputs in1k_text --compare nsfw_grid nsfw_hidden --compare untrained_hidden none \
  --compare nsfw_hidden@shuffled_at_test none --compare nsfw_outputs nsfw_shuffled --compare nsfw_text nsfw_shuffled \
  --compare nsfw_hidden nsfw_shuffled
echo "finished $(date -u +%FT%TZ)"

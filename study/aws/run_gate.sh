#!/usr/bin/env bash
# Runs ON the instance under nohup: the registered go/no-go test (study/REGISTERED_gate.md), then, only if it
# passes, the reference arms and the wide expert.  The instance powers itself off when this script ends,
# whether it succeeded or failed; set KEEP_ON=1 to leave it running.
#
#   STUDY_COMMIT=<sha> nohup bash ~/work/study/aws/run_gate.sh > ~/run_gate.log 2>&1 &
set -euo pipefail

export WORK="${WORK:-$HOME/work}" SCRATCH="${SCRATCH:-/scratch}"
FEATS="${FEATS:-$HOME/feats}"
RUNS="${RUNS:-$HOME/runs/gate}"
LM="Qwen/Qwen3-4B"
PY="$WORK/.venv/bin/python"
TRAIN_IMAGES=113287
MAX_MINUTES_PER_ARM=75                       # registered rule: two passes unless one vector arm would take longer than this
GATE_ARMS="nsfw_hidden nsfw_outputs nsfw_text nsfw_shuffled none"
MORE_ARMS="in21k_hidden untrained_hidden in1k_hidden in1k_outputs in1k_text nsfw_grid"
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore STUDY_COMMIT="${STUDY_COMMIT:-}"

finish() {
  code=$?
  echo "run_gate.sh ended with status $code at $(date -u +%FT%TZ)"
  [ "${KEEP_ON:-0}" = "1" ] || sudo shutdown -h now
}
trap finish EXIT

echo "started $(date -u +%FT%TZ), commit ${STUDY_COMMIT:-unknown}"
bash "$WORK/study/aws/setup.sh"
cd "$WORK"
mkdir -p "$RUNS"

if [ ! -f "$FEATS/.done" ]; then
  "$PY" -m study.extract --images "$SCRATCH/coco" --feats "$FEATS" --grid nsfw --batch 256 --workers 4
  touch "$FEATS/.done"
fi

if [ ! -f "$RUNS/budget.json" ]; then                 # speed only: nothing is evaluated here
  "$PY" -m study.train --arm nsfw_hidden --lm "$LM" --feats "$FEATS" --out "$RUNS/bench" --bench 60 --log_every 20 | tee "$RUNS/bench.log"
  RATE="$(grep -o '[0-9.]* examples/s' "$RUNS/bench.log" | tail -1 | cut -d' ' -f1)"
  "$PY" - "$RATE" "$TRAIN_IMAGES" "$MAX_MINUTES_PER_ARM" > "$RUNS/budget.json" <<'EOF'
import json, sys
rate, images, limit = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
minutes = 2 * images / rate / 60
print(json.dumps({"examples_per_second": rate, "minutes_for_two_passes": minutes, "epochs": 2 if minutes <= limit else 1}))
EOF
fi
EPOCHS="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['epochs'])" "$RUNS/budget.json")"
echo "budget: $(cat "$RUNS/budget.json")"

train() { "$PY" -m study.train --arm "$1" --lm "$LM" --feats "$FEATS" --out "$RUNS" --epochs "$EPOCHS" --eval val:1000 test --eval_shuffled; }

for arm in $GATE_ARMS; do train "$arm"; done
"$PY" -m study.score --runs "$RUNS" --split test --gate --out "$RUNS/gate_scores.json"
VERDICT="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['gate']['verdict'])" "$RUNS/gate_scores.json")"
echo "gate verdict: $VERDICT"

if [ "$VERDICT" = "PASS" ]; then
  for arm in $MORE_ARMS; do train "$arm"; done
  "$PY" -m study.score --runs "$RUNS" --split test --gate --out "$RUNS/all_scores.json" \
    --compare in21k_hidden nsfw_hidden --compare in1k_hidden in1k_outputs --compare in1k_hidden in1k_text \
    --compare in1k_outputs in1k_text --compare nsfw_grid nsfw_hidden --compare untrained_hidden none \
    --compare nsfw_hidden@shuffled_at_test none --compare nsfw_outputs none --compare nsfw_text none
fi
echo "finished $(date -u +%FT%TZ)"

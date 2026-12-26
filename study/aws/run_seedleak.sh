#!/usr/bin/env bash
# Runs inside a training job: trains small LoRA adapters on public text with planted words and scores the words
# from the published matrices alone (study/seedleak.py, study/REGISTERED_seedleak.md).
set -euo pipefail
: "${WORK:?}" "${SAVED:?}"
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore SKIP_COCO=1
bash "$WORK/study/aws/setup.sh"
cd "$WORK"
# The model comes from the stored copy (offline); the three public text sets are fetched, so the hub stays online.
export HF_HUB_OFFLINE=0 TEXT_CACHE=/tmp/text                # the stored models' folder is read-only
mkdir -p /tmp/out
"$WORK/.venv/bin/python" -m study.seedleak --out /tmp/out ${LEAK_FLAGS:-}
mkdir -p "$SAVED/seedleak" && cp /tmp/out/seedleak.json "$SAVED/seedleak/"
echo "finished $(date -u +%FT%TZ)"

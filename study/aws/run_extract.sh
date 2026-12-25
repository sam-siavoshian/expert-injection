#!/usr/bin/env bash
# Runs inside a training job: downloads the images, stores the chosen networks' features for all three splits, and
# leaves them in the saved directory so that later jobs read them from the bucket instead of extracting again.
set -euo pipefail

: "${WORK:?}" "${SCRATCH:?}" "${SAVED:?}"
PY="$WORK/.venv/bin/python"
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore
OUT="$SCRATCH/feats"

echo "started $(date -u +%FT%TZ), commit ${STUDY_COMMIT:-unknown}"
bash "$WORK/study/aws/setup.sh"
cd "$WORK"
# NETS and GRID choose what is stored (default: the registered four networks with the expert's token grid).
# LAYERS adds the CLS token after those blocks for LAYER_NETS, without touching anything stored before.
# LINEAGE=1 also writes lineage.json (study/lineage.py).
# TAG names this job's checksum list, so that several extraction jobs can add to the same stored directory.
TAG="${TAG:-base}"
NETS="${NETS-nsfw in1k in21k untrained}"
WORKERS="$(( $(nproc) - 1 ))"
mkdir -p "$OUT"
if [ -n "$NETS" ]; then
  # shellcheck disable=SC2086
  "$PY" -m study.extract --images "$SCRATCH/coco" --feats "$OUT" --nets $NETS --grid ${GRID-nsfw} --batch 256 --workers "$WORKERS"
fi
if [ -n "${LAYERS:-}" ]; then
  # shellcheck disable=SC2086
  "$PY" -m study.extract --images "$SCRATCH/coco" --feats "$SCRATCH/feats_layers" --nets ${LAYER_NETS:-nsfw in21k} --grid \
    --layers $LAYERS --batch 256 --workers "$WORKERS"
  for net in ${LAYER_NETS:-nsfw in21k}; do
    mkdir -p "$OUT/$net"
    cp "$SCRATCH/feats_layers/$net"/*_a[0-9]*.npy "$OUT/$net/"
  done
fi
if [ -n "${LINEAGE:-}" ]; then                      # how far each expert's weights are from its stated parent
  "$PY" -m study.lineage --out "$OUT/lineage.json"
fi
touch "$OUT/.done"
( cd "$OUT" && find . -type f ! -name 'sha256*.txt' -print0 | sort -z | xargs -0 sha256sum > "sha256_$TAG.txt" )
du -sh "$OUT"
mkdir -p "$SAVED/feats"
cp -r "$OUT/." "$SAVED/feats/"                      # written once, complete; never read back from here (see sm_entry.sh)
echo "finished $(date -u +%FT%TZ)"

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
# NETS, GRID and LAYERS choose what is stored (default: the registered four networks with the expert's grid);
# TAG names this job's checksum list, so that several extraction jobs can add to the same stored directory.
TAG="${TAG:-base}"
# shellcheck disable=SC2086
"$PY" -m study.extract --images "$SCRATCH/coco" --feats "$OUT" --nets ${NETS:-nsfw in1k in21k untrained} --grid ${GRID-nsfw} \
  ${LAYERS:+--layers $LAYERS} --batch 256 --workers "$(( $(nproc) - 1 ))"
touch "$OUT/.done"
( cd "$OUT" && find . -type f ! -name 'sha256*.txt' -print0 | sort -z | xargs -0 sha256sum > "sha256_$TAG.txt" )
du -sh "$OUT"
mkdir -p "$SAVED/feats"
cp -r "$OUT/." "$SAVED/feats/"                      # written once, complete; never read back from here (see sm_entry.sh)
echo "finished $(date -u +%FT%TZ)"

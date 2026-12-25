#!/usr/bin/env bash
# Runs inside a training job: downloads the images, stores every network's features for all three splits, and
# leaves them in the saved directory so that later jobs read them from the bucket instead of extracting again.
set -euo pipefail

: "${WORK:?}" "${SCRATCH:?}" "${SAVED:?}"
PY="$WORK/.venv/bin/python"
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore
OUT="$SCRATCH/feats"

echo "started $(date -u +%FT%TZ), commit ${STUDY_COMMIT:-unknown}"
bash "$WORK/study/aws/setup.sh"
cd "$WORK"
"$PY" -m study.extract --images "$SCRATCH/coco" --feats "$OUT" --grid nsfw --batch 256 --workers "$(( $(nproc) - 1 ))"
touch "$OUT/.done"
( cd "$OUT" && find . -type f ! -name sha256.txt -print0 | sort -z | xargs -0 sha256sum > sha256.txt )
mkdir -p "$SAVED/feats"
cp -r "$OUT/." "$SAVED/feats/"                      # written once, complete: the copy to the bucket sees finished files
du -sh "$SAVED/feats"
echo "finished $(date -u +%FT%TZ)"

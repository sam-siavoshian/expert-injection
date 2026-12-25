#!/usr/bin/env bash
# Runs inside a training job (a CPU instance is enough): fetches every pinned model and the caption split once
# and leaves them in the saved directory, so that later jobs read them from the bucket.  The hub throttles
# anonymous downloads from shared cloud addresses, and a job that cannot fetch its model fails after setup.
set -euo pipefail

: "${WORK:?}" "${SCRATCH:?}" "${SAVED:?}"
export HF_HUB_DISABLE_TELEMETRY=1 SKIP_COCO=1 HF_HOME="$SCRATCH/hf"
bash "$WORK/study/aws/setup.sh"
cd "$WORK"
"$WORK/.venv/bin/python" - <<'PYEOF'
from huggingface_hub import snapshot_download
from study import REVISIONS
keep = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.parquet"]           # no pickled weights, no other frameworks
for repo, rev in REVISIONS.items():
    kind = "dataset" if repo == "yerevann/coco-karpathy" else "model"
    path = snapshot_download(repo, revision=rev, repo_type=kind, allow_patterns=keep, ignore_patterns=["checkpoint-*", "runs/*"])
    print("fetched", repo, rev, path, flush=True)
PYEOF
STORE="$SCRATCH/hf_store"
mkdir -p "$STORE/hub"
for d in "$HF_HOME"/hub/*--*; do                     # the bucket cannot hold links: copy the files they point to
  mkdir -p "$STORE/hub/$(basename "$d")"
  cp -rL "$d/snapshots" "$STORE/hub/$(basename "$d")/"
done
( cd "$STORE" && find . -type f ! -name sha256.txt -print0 | sort -z | xargs -0 sha256sum > sha256.txt )
du -sh "$STORE"
mkdir -p "$SAVED/hf"
cp -r "$STORE/." "$SAVED/hf/"                        # written once, complete; never read back from here (see sm_entry.sh)
echo "finished $(date -u +%FT%TZ)"

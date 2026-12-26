#!/usr/bin/env bash
# Runs inside a training job (a small CPU instance) submitted with FEATS_FROM=<an own-domain extraction>: reads the
# label from the expert's stored logits in each form between the head and the sentence (study.domain.softmax_readout)
# and leaves the report in the saved directory.  No GPU, no language model, no images.
set -euo pipefail

: "${WORK:?}" "${SAVED:?}" "${FEATS:?}" "${DOMAIN:?name of the domain whose features FEATS_FROM points at}"
export PATH="$HOME/.local/bin:$PATH" PYTHONWARNINGS=ignore
echo "started $(date -u +%FT%TZ), commit ${STUDY_COMMIT:-unknown}"
[ -f "$FEATS/.done" ] || { echo "no stored features in $FEATS" >&2; exit 1; }
if ! command -v curl >/dev/null; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates >/dev/null
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 "$WORK/.venv-readout"
uv pip install -q --python "$WORK/.venv-readout/bin/python" numpy==2.5.5 scikit-learn==1.10.0   # numpy as in requirements.txt
cd "$WORK"
mkdir -p "$SAVED/readout"
"$WORK/.venv-readout/bin/python" -m study.domain --domain "$DOMAIN" --feats "$FEATS" --softmax "$SAVED/readout/softmax_$DOMAIN.json"
echo "finished $(date -u +%FT%TZ)"

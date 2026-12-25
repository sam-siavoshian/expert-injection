#!/usr/bin/env bash
# Runs ON the instance, once per boot: Python environment (kept on the disk) and the COCO images (on the
# instance's scratch disk, which is empty after every stop).
#
#   bash ~/work/study/aws/setup.sh
set -euo pipefail

WORK="${WORK:-$HOME/work}"
SCRATCH="${SCRATCH:-/scratch}"
COCO="$SCRATCH/coco"
SUDO="sudo"; [ "$(id -u)" = "0" ] && SUDO=""          # containers run as root and have no sudo
export PATH="$HOME/.local/bin:$PATH"

[ -w "$SCRATCH" ] || { echo "$SCRATCH is missing; the boot script did not run" >&2; exit 1; }
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; else echo "no GPU: $(nproc) CPUs"; fi

if ! command -v curl >/dev/null; then
  $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq curl ca-certificates >/dev/null
fi
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [ ! -d "$WORK/.venv" ]; then
  uv venv --python 3.12 "$WORK/.venv"
fi
uv pip install -q --python "$WORK/.venv/bin/python" -r "$WORK/study/requirements.txt"
# Fail here, before any long download, if the GPU libraries do not load.
"$WORK/.venv/bin/python" - <<'PYEOF'
import torch
if torch.cuda.is_available():
    x = torch.randn(2, 3, 32, 32, device="cuda")
    y = torch.nn.Conv2d(3, 4, 3).cuda()(x)
    z = (torch.randn(64, 64, device="cuda", dtype=torch.bfloat16) @ torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)).float().sum().item()
    print("GPU self-test passed:", torch.cuda.get_device_name(0), tuple(y.shape))
PYEOF
if ! command -v java >/dev/null || ! command -v unzip >/dev/null || ! command -v wget >/dev/null; then
  $SUDO apt-get update -qq
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq default-jre-headless unzip wget >/dev/null
fi

if [ "${SKIP_COCO:-0}" != "1" ]; then                # jobs that read stored features need no images
# The official archives, over HTTPS from the storage endpoint (the bucket's own host name has no valid certificate).
# Sizes are those the endpoint reported on 25 Dec 2026; a different size means a truncated or changed archive.
mkdir -p "$COCO"
for spec in train2014:13510573713 val2014:6645013297; do
  part="${spec%%:*}"; bytes="${spec##*:}"
  if [ ! -f "$COCO/$part.done" ]; then
    wget -q -c -O "$SCRATCH/$part.zip" "https://s3.amazonaws.com/images.cocodataset.org/zips/$part.zip"
    [ "$(stat -c %s "$SCRATCH/$part.zip")" = "$bytes" ] || { echo "$part.zip has an unexpected size" >&2; exit 1; }
    echo "sha256 $(sha256sum "$SCRATCH/$part.zip")"
    unzip -q -o "$SCRATCH/$part.zip" -d "$COCO"
    rm "$SCRATCH/$part.zip"
    touch "$COCO/$part.done"
  fi
done
echo "images: $(ls "$COCO/train2014" | wc -l) train2014, $(ls "$COCO/val2014" | wc -l) val2014"
fi
"$WORK/.venv/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

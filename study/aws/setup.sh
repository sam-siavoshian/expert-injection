#!/usr/bin/env bash
# Runs ON the instance, once per boot: Python environment (kept on the disk) and the COCO images (on the
# instance's scratch disk, which is empty after every stop).
#
#   bash ~/work/study/aws/setup.sh
set -euo pipefail

WORK="$HOME/work"
COCO="/scratch/coco"
export PATH="$HOME/.local/bin:$PATH"

mountpoint -q /scratch || { echo "/scratch is not mounted; the boot script did not find the instance disk" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [ ! -d "$WORK/.venv" ]; then
  uv venv --python 3.12 "$WORK/.venv"
fi
uv pip install -q --python "$WORK/.venv/bin/python" -r "$WORK/study/requirements.txt"
command -v java >/dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq default-jre-headless >/dev/null

mkdir -p "$COCO"
for part in train2014 val2014; do
  if [ ! -f "$COCO/$part.done" ]; then
    wget -q -c -O "/scratch/$part.zip" "http://images.cocodataset.org/zips/$part.zip"
    unzip -q -o "/scratch/$part.zip" -d "$COCO"
    rm "/scratch/$part.zip"
    touch "$COCO/$part.done"
  fi
done
echo "images: $(ls "$COCO/train2014" | wc -l) train2014, $(ls "$COCO/val2014" | wc -l) val2014"
"$WORK/.venv/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

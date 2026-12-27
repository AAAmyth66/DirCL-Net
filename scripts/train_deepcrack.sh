#!/usr/bin/env bash
# Optional training on DeepCrack: U-Net baseline vs the proposed model.
set -euo pipefail
cd "$(dirname "$0")/.."

TRAIN=${TRAIN:-python mmsegmentation/tools/train.py}
export PYTHONUTF8=1

$TRAIN configs/unet_deepcrack.py
$TRAIN configs/daunet_deepcrack.py

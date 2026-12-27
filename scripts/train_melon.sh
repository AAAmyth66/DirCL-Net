#!/usr/bin/env bash
# Train the supplied example configurations on MelonDataset.
set -euo pipefail
cd "$(dirname "$0")/.."

TRAIN=${TRAIN:-python mmsegmentation/tools/train.py}
export PYTHONUTF8=1

echo "== baseline: U-Net"
$TRAIN configs/unet_melon_512.py

echo "== proposed: DirCL-Net (DAConv + clDice)"
$TRAIN configs/daunet_melon_512.py

echo "== portability: DeepLabV3+ and SegFormer-B0 with the module"
$TRAIN configs/deeplabv3plus_r50_da_melon_512.py
$TRAIN configs/segformer_b0_da_melon_512.py

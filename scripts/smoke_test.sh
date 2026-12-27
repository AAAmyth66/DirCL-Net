#!/usr/bin/env bash
# Two-iteration smoke test: checks that dircnet registers and a config builds.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1

python - <<'PY'
import dircnet  # noqa: F401  registers models/datasets with mmseg
from mmseg.registry import MODELS, DATASETS
import mmseg.models, mmseg.datasets  # noqa: F401
need = ["DAUNet", "DAConvBackbone", "NetCLDiceLoss"]
for dataset in ("MelonDataset", "CrackDataset"):
    assert DATASETS.get(dataset) is not None, dataset
missing = [k for k in need if k not in MODELS.module_dict]
print("registered:", [k for k in need if k not in missing])
assert not missing, f"not registered: {missing}"
PY

python mmsegmentation/tools/train.py configs/daunet_melon_512.py \
  --cfg-options train_cfg.max_iters=2 train_cfg.val_interval=2 \
                default_hooks.logger.interval=1 work_dir=work_dirs/_smoke
echo "smoke test passed"

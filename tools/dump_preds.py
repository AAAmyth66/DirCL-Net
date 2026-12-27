# -*- coding: utf-8 -*-
"""Dump 512x512 predictions for a trained mmseg checkpoint on the MelonDataset test split.

Usage: python dump_preds.py CONFIG CHECKPOINT OUTDIR
Also writes the matching ground truth into OUTDIR.parent/gt512 on the first pass.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


from mmengine.config import Config  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402

init_default_scope("mmseg")
from mmseg.apis import init_model  # noqa: E402
from mmseg.registry import DATASETS  # noqa: E402


def main() -> None:
    cfg_path, ckpt, outdir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    cfg = Config.fromfile(str(cfg_path))
    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    model = init_model(cfg, ckpt, device="cuda:0")

    outdir.mkdir(parents=True, exist_ok=True)
    gt_dir = outdir.parent / "gt512"
    gt_dir.mkdir(parents=True, exist_ok=True)

    for i in range(len(dataset)):
        item = dataset[i]
        batch = {"inputs": [item["inputs"]], "data_samples": [item["data_samples"]]}
        with torch.no_grad():
            result = model.test_step(batch)
        pred = result[0].pred_sem_seg.data.squeeze().cpu().numpy().astype(np.uint8)
        name = Path(dataset.get_data_info(i)["img_path"]).stem
        Image.fromarray(pred, mode="L").save(outdir / f"{name}.png")
        gt = result[0].gt_sem_seg.data.squeeze().cpu().numpy().astype(np.uint8)
        Image.fromarray(gt, mode="L").save(gt_dir / f"{name}.png")
        if i % 16 == 0:
            print(f"{i}/{len(dataset)}", flush=True)
    print("done", len(dataset))


if __name__ == "__main__":
    main()

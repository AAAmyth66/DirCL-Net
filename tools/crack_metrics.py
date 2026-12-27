# -*- coding: utf-8 -*-
"""Binary crack metrics for dumped predictions (2 classes).

Usage: python crack_metrics.py PREDS_DIR DEEPCRACK_ROOT
Predictions: 512x512 label maps (0/1). GT: ROOT/test_lab_bin/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import euler_number, label
from skimage.morphology import binary_dilation, disk, skeletonize


def load(p: Path) -> np.ndarray:
    im = Image.open(p)
    if im.size != (512, 512):
        im = im.resize((512, 512), Image.NEAREST)
    a = np.asarray(im)
    return (a > 0).astype(np.uint8)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def cldice(pred, gt):
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0
    sp, sg = skeletonize(pred > 0), skeletonize(gt > 0)
    tp = (sp & (gt > 0)).sum() / max(sp.sum(), 1)
    ts = (sg & (pred > 0)).sum() / max(sg.sum(), 1)
    return float(2 * tp * ts / max(tp + ts, 1e-8))


def breaks(mask):
    sk = skeletonize(mask > 0)
    _, n = label(sk, connectivity=2, return_num=True)
    return int(max(n - 1, 0))


def betti_error(pred, gt):
    def betti(m):
        b = m > 0
        _, b0 = label(b, connectivity=2, return_num=True)
        return b0, b0 - euler_number(b, connectivity=1)
    p0, p1 = betti(pred)
    g0, g1 = betti(gt)
    return float(abs(p0 - g0) + abs(p1 - g1))


def boundary_f1(pred, gt, tol=2):
    pb = ndi.binary_erosion(pred > 0) ^ (pred > 0)
    gb = ndi.binary_erosion(gt > 0) ^ (gt > 0)
    if pb.sum() == 0 or gb.sum() == 0:
        return 0.0
    prec = (pb & binary_dilation(gb, disk(tol))).sum() / max(pb.sum(), 1)
    rec = (gb & binary_dilation(pb, disk(tol))).sum() / max(gb.sum(), 1)
    return float(2 * prec * rec / max(prec + rec, 1e-8))


def evaluate(pred_dir: Path, gt_dir: Path) -> dict:
    acc = []
    for g in sorted(gt_dir.glob("*.png")):
        p = pred_dir / g.name
        if not p.is_file():
            continue
        pred, gt = load(p), load(g)
        acc.append(dict(
            miou=float(np.mean([iou((pred == 0), (gt == 0)), iou((pred == 1), (gt == 1))])),
            crack_iou=iou(pred == 1, gt == 1),
            cldice=cldice(pred, gt),
            breaks=breaks(pred),
            betti=betti_error(pred, gt),
            bf1=boundary_f1(pred, gt)))
    if not acc:
        raise ValueError("No matching predictions and ground-truth masks")
    return dict({k: float(np.mean([a[k] for a in acc])) for k in acc[0]}, n=len(acc))


def main() -> None:
    preds = Path(sys.argv[1])
    gt = Path(sys.argv[2]) / "test_lab_bin"
    out = {}
    for d in sorted(preds.iterdir()):
        if d.is_dir() and d.name != "gt512" and list(d.glob("*.png")) and any((gt / p.name).exists() for p in d.glob("*.png")):
            out[d.name] = evaluate(d, gt)
            print(f"{d.name:20s}", {k: round(v, 4) if isinstance(v, float) else v for k, v in out[d.name].items()})
    (preds / "crack_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

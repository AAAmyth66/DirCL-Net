# -*- coding: utf-8 -*-
"""IoU + topology metrics for dumped 512x512 predictions.

Usage: python topology_metrics.py PREDS_DIR DATA_ROOT
PREDS_DIR must contain one sub-folder per model (all 512x512 label maps).
Ground truth is read from DATA_ROOT/ann_gray_test and resized to 512.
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

NET = 1


def load(p: Path) -> np.ndarray:
    im = Image.open(p)
    if im.size != (512, 512):
        im = im.resize((512, 512), Image.NEAREST)
    return np.asarray(im, dtype=np.uint8)


def iou(a, b, c):
    pa, pb = a == c, b == c
    u = np.logical_or(pa, pb).sum()
    return float(np.logical_and(pa, pb).sum() / u) if u else 1.0


def cldice(pred, gt):
    p, g = pred == NET, gt == NET
    if p.sum() == 0 or g.sum() == 0:
        return 0.0
    sp, sg = skeletonize(p), skeletonize(g)
    tp = (sp & g).sum() / max(sp.sum(), 1)
    ts = (sg & p).sum() / max(sg.sum(), 1)
    return float(2 * tp * ts / max(tp + ts, 1e-8))


def breaks(mask):
    sk = skeletonize(mask == NET)
    _, n = label(sk, connectivity=2, return_num=True)
    return int(max(n - 1, 0))


def betti_error(pred, gt):
    def betti(m):
        b = m == NET
        _, b0 = label(b, connectivity=2, return_num=True)
        return b0, b0 - euler_number(b, connectivity=1)
    p0, p1 = betti(pred)
    g0, g1 = betti(gt)
    return float(abs(p0 - g0) + abs(p1 - g1))


def boundary_f1(pred, gt, tol=2):
    pb = np.zeros_like(pred, bool)
    gb = np.zeros_like(gt, bool)
    for c in (1, 2, 3):
        pb |= ndi.binary_erosion(pred == c) ^ (pred == c)
        gb |= ndi.binary_erosion(gt == c) ^ (gt == c)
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
            miou=float(np.mean([iou(pred, gt, c) for c in range(4)])),
            net_iou=iou(pred, gt, NET),
            cldice=cldice(pred, gt),
            breaks=breaks(pred),
            betti=betti_error(pred, gt),
            bf1=boundary_f1(pred, gt)))
    if not acc:
        raise ValueError("No matching predictions and ground-truth masks")
    return dict({k: float(np.mean([a[k] for a in acc])) for k in acc[0]}, n=len(acc))


def main() -> None:
    preds = Path(sys.argv[1])
    gt = Path(sys.argv[2]) / "ann_gray_test"
    out = {}
    for d in sorted(preds.iterdir()):
        if d.is_dir() and d.name != "gt512" and list(d.glob("*.png")):
            out[d.name] = evaluate(d, gt)
            print(f"{d.name:20s}", json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                               for k, v in out[d.name].items()}))
    (preds / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

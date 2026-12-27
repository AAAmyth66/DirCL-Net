# DirCL-Net

Direction-aware convolution with centreline connectivity supervision for fine
netting segmentation of netted cantaloupe.

![architecture](assets/fig_architecture.png)

## What this repository contains

DirCL-Net is a U-Net variant built from two coupled ingredients:

- **DAConv** — a direction-aware convolution block placed after every encoder
  stage. Four parallel depthwise branches ($1\times5$, $5\times1$ and two
  $3\times3$ square kernels) are concatenated, fused by a pointwise convolution
  and added back residually, so orientation is aggregated before downsampling.
- **clDice** — a differentiable soft-skeleton connectivity loss applied to the
  netting class, which supervises the centreline of thin strands and is combined
  with cross-entropy, Dice and an auxiliary head in a multi-task objective.

Adding clDice improves netting IoU by **2.23 points** with DAConv and
**0.63 points** on a plain U-Net. The difference in gains is 1.60 points.

## Results (MelonDataset, 258 train / 64 test)

| Model | mIoU (%) | Netting IoU (%) |
|---|---|---|
| U-Net | 86.82 | 74.79 |
| U-Net + clDice | 87.11 | 75.42 |
| U-Net + DAConv | 86.85 | 74.64 |
| U-Net + DAConv + clDice | 87.78 | 76.87 |
| **DirCL-Net (3-model logit ensemble)** | **87.94** | **77.26** |

Module portability on the 64 test images, with image-wise IoU and skeleton breaks per image:

| Backbone | Netting IoU base → +module | Skeleton breaks |
|---|---|---|
| DeepLabV3+ (R50) | 70.89 → 72.10 (+1.21) | 33.92 → 24.91 (−27%) |
| SegFormer-B0 | 63.54 → 64.29 (+0.75) | 41.28 → 28.98 (−30%) |

## Repository layout

```
dircnet/                  installable package that registers everything with mmseg
├─ models/
│  ├─ daunet.py           UNet, DirectionAwareConvBlock, DAUNet
│  ├─ da_wrap.py          DAConvBackbone: DAConv plug-in for any backbone
│  └─ cldice.py           soft skeleton + NetCLDiceLoss
└─ datasets/
   ├─ melon.py            MelonDataset (4 classes)
   └─ crack.py            CrackDataset (binary, DeepCrack layout)
configs/                  one config per experiment
tools/                    prediction dumping and metric scripts
scripts/                  training scripts and a two-iteration smoke test
```

## Installation

From the extracted project directory, create an environment with Python 3.10,
PyTorch and a compatible CUDA build of MMCV 2.1.0. Use the MMSegmentation
v1.2.2 training script from a local checkout.

```bash
git clone --branch v1.2.2 --depth 1 https://github.com/open-mmlab/mmsegmentation.git
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Data

**MelonDataset** — 322 annotated cantaloupe surface images with four classes
(background, netting, rind, ruler), released by Ho et al. (2023). Put it at:

```
data/melon/Net/
├─ images_prepped_train/   258 images
├─ images_prepped_test/     64 images
├─ ann_gray_train/         258 label maps (0-3)
└─ ann_gray_test/           64 label maps (0-3)
```

**DeepCrack** — 300 train / 237 test crack images, provided as an optional training configuration. Put the binarised labels at `data/deepcrack/{train,test}_lab_bin/`
(values 0 and 1), with images in `train_img/` and `test_img/`.

All configs read `data_root` relative to the repository root; change the top of
a config if your copy lives elsewhere.

## Training

```bash
bash scripts/smoke_test.sh
python mmsegmentation/tools/train.py configs/daunet_melon_512.py
```

The smoke test checks model and dataset registration and runs two training
iterations on MelonDataset. Use `bash scripts/train_melon.sh` to train the
four supplied configurations, or `bash scripts/train_deepcrack.sh` for the
separate binary task. The configurations describe individual runs. The
ensemble in the table averages the logits from three independently trained
DirCL-Net models before selecting the most likely class. Dataset images and
trained checkpoints are external inputs.

## Evaluation

```bash
# dump 512x512 predictions for one checkpoint
python tools/dump_preds.py configs/daunet_melon_512.py work_dirs/daunet_melon_512/best_mIoU_iter_4000.pth preds/daunet

# IoU + topology metrics (clDice, skeleton breaks, Betti error, boundary F1)
python tools/topology_metrics.py preds data/melon/Net
```

`tools/topology_metrics.py` expects one sub-folder per model and reads ground
truth from `ann_gray_test`. For the crack experiments use
`tools/crack_metrics.py` instead.

The first table reports IoU from pooled pixel counts. The topology script
averages per-image scores, including the IoU values in the portability table.
The implementation name for DirCL-Net is `DAUNet`.

## Acknowledgement

The clDice loss follows Shit et al., *clDice — a Novel Topology-Preserving Loss
Function for Tubular Structure Segmentation* (CVPR 2021). The segmentation
framework is built on [mmsegmentation](https://github.com/open-mmlab/mmsegmentation).
The MelonDataset was released by Ho et al. (2023).

## License

MIT. See [LICENSE](LICENSE).

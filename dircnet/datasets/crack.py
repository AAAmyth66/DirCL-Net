# -*- coding: utf-8 -*-
"""Binary crack segmentation dataset (DeepCrack layout)."""
from mmseg.registry import DATASETS
from mmseg.datasets.basesegdataset import BaseSegDataset


@DATASETS.register_module()
class CrackDataset(BaseSegDataset):
    """Two-class crack dataset.

    Expected layout:
        data_root/
            train_img/*.jpg    train_lab_bin/*.png   (0 background, 1 crack)
            test_img/*.jpg     test_lab_bin/*.png
    """

    METAINFO = dict(
        classes=('background', 'crack'),
        palette=[[0, 0, 0], [255, 255, 255]])

    def __init__(self, img_suffix='.jpg', seg_map_suffix='.png', **kwargs) -> None:
        super().__init__(img_suffix=img_suffix, seg_map_suffix=seg_map_suffix, **kwargs)

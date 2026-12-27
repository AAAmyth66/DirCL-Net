# Copyright (c) OpenMMLab. All rights reserved.
from mmseg.registry import DATASETS
from mmseg.datasets.basesegdataset import BaseSegDataset


@DATASETS.register_module()
class MelonDataset(BaseSegDataset):
    """甜瓜分割数据集（4类）。

    标注说明：
        0 - background（背景）
        1 - net（网纹）
        2 - skin（瓜皮）
        3 - ruler（尺子）

    图像格式：.jpg
    标注格式：单通道灰度 .png（像素值为 0~3）
    """
    METAINFO = dict(
        classes=('background', 'net', 'skin', 'ruler'),
        palette=[
            [0,   0,   0],    # background - 黑色
            [128, 64,  0],    # net - 棕色
            [0,   192, 64],   # skin - 绿色
            [255, 192, 0],    # ruler - 黄色
        ])

    def __init__(self,
                 img_suffix='.jpg',
                 seg_map_suffix='.png',
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            **kwargs)


@DATASETS.register_module()
class MelonNetSkinDataset(BaseSegDataset):
    """Binary net-vs-skin dataset with background/ruler marked as ignore."""

    METAINFO = dict(
        classes=('net', 'skin'),
        palette=[
            [128, 64, 0],
            [0, 192, 64],
        ])

    def __init__(self,
                 img_suffix='.jpg',
                 seg_map_suffix='.png',
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            **kwargs)

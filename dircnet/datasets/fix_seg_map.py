# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import mmcv
from mmcv.transforms import BaseTransform
from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class FixSegMapShape(BaseTransform):
    """Convert RGB label maps to single-channel maps and match image shape."""

    def transform(self, results: dict) -> dict:
        if 'gt_seg_map' not in results:
            return results
        seg = results['gt_seg_map']
        if seg.ndim == 3:
            seg = seg[..., 0]
        target_shape = results.get('img_shape', None)
        if target_shape is not None and seg.shape[:2] != tuple(target_shape[:2]):
            seg = mmcv.imresize(
                seg,
                (target_shape[1], target_shape[0]),
                interpolation='nearest')
            results['ori_shape'] = tuple(target_shape[:2])
        results['gt_seg_map'] = seg.astype(np.uint8)
        return results

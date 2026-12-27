# -*- coding: utf-8 -*-
"""Plug-in wrapper that inserts the DAUNet directional block after every encoder stage.

Any backbone registered in mmseg can be wrapped, which makes the DAConv block a
drop-in module rather than a U-Net-specific design.
"""
import torch.nn as nn
from mmengine.model import BaseModule

from mmseg.registry import MODELS
from .daunet import DirectionAwareConvBlock


@MODELS.register_module()
class DAConvBackbone(BaseModule):
    """Wrap a backbone and refine each output stage with a DirectionAwareConvBlock.

    Args:
        backbone (dict): config of the inner backbone.
        channels (list[int]): channel count of every stage returned by the
            inner backbone, in order.
    """

    def __init__(self, backbone: dict, channels, init_cfg=None, pretrained=None):
        super().__init__(init_cfg)
        inner = dict(backbone)
        if pretrained is not None:
            inner['pretrained'] = pretrained
        self.backbone = MODELS.build(inner)
        self.channels = list(channels)
        self.da_blocks = nn.ModuleList(
            [DirectionAwareConvBlock(int(c)) for c in self.channels])

    def forward(self, x):
        feats = self.backbone(x)
        if isinstance(feats, dict):
            feats = list(feats.values())
        assert len(feats) == len(self.da_blocks), (
            f'expected {len(self.da_blocks)} stages, got {len(feats)}')
        return [blk(f) for blk, f in zip(self.da_blocks, feats)]

    def init_weights(self):
        if hasattr(self.backbone, 'init_weights'):
            self.backbone.init_weights()
        for m in self.da_blocks.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

# Copyright (c) OpenMMLab. All rights reserved.
# clDice Loss: Topology-preserving loss for tubular structure segmentation
# Reference: Shit et al., "clDice - a Novel Topology-Preserving Loss Function
#            for Tubular Structure Segmentation", CVPR 2021
#
# 核心思想：通过软形态学骨架提取，计算预测掩码与GT之间的拓扑精度和拓扑召回率。
# 任何拓扑断裂（如网纹断线）都会导致骨架交集急剧下降，从而产生强梯度惩罚。

from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.registry import MODELS


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """软形态学腐蚀：使用 3×3 最小值池化。"""
    if len(img.shape) == 4:
        # (B, C, H, W) → min_pool2d
        p = -F.max_pool2d(-img, kernel_size=3, stride=1, padding=1)
    elif len(img.shape) == 5:
        p = -F.max_pool3d(-img, kernel_size=3, stride=1, padding=1)
    else:
        raise ValueError(f'Unsupported tensor dim: {len(img.shape)}')
    return p


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """软形态学膨胀：使用 3×3 最大值池化。"""
    if len(img.shape) == 4:
        return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)
    elif len(img.shape) == 5:
        return F.max_pool3d(img, kernel_size=3, stride=1, padding=1)
    else:
        raise ValueError(f'Unsupported tensor dim: {len(img.shape)}')


def soft_open(img: torch.Tensor) -> torch.Tensor:
    """软形态学开运算：先腐蚀再膨胀。"""
    return soft_dilate(soft_erode(img))


def soft_skeleton(img: torch.Tensor, num_iter: int = 10) -> torch.Tensor:
    """软骨架提取（可微分）。

    通过迭代形态学减薄提取骨架：
    skeleton = Σ_i ReLU(erode^i(img) - open(erode^i(img)))

    Args:
        img: 输入掩码 (B, C, H, W)，值域 [0, 1]
        num_iter: 迭代次数，控制骨架细度
    """
    img_eroded = img.clone()
    skeleton = F.relu(img_eroded - soft_open(img_eroded))

    for _ in range(num_iter):
        img_eroded = soft_erode(img_eroded)
        delta = F.relu(img_eroded - soft_open(img_eroded))
        skeleton = skeleton + delta

    return skeleton


def _expand_onehot(pred: torch.Tensor,
                   target: torch.Tensor) -> torch.Tensor:
    """将 target (B, H, W) 扩展为 one-hot (B, C, H, W)。"""
    num_classes = pred.shape[1]
    one_hot = torch.clamp(target, min=0, max=num_classes)
    one_hot = F.one_hot(one_hot, num_classes + 1)
    one_hot = one_hot[..., :num_classes].permute(0, 3, 1, 2)
    return one_hot.float()


def cldice_loss(pred: torch.Tensor,
                target: torch.Tensor,
                num_iter: int = 10,
                smooth: float = 1.0,
                ignore_index: int = 255) -> torch.Tensor:
    """计算 clDice Loss。

    clDice = 2 * Tprec * Tsens / (Tprec + Tsens)
    其中:
      Tprec = |skel(pred) ∩ target| / |skel(pred)|  拓扑精度
      Tsens = |skel(target) ∩ pred| / |skel(target)|  拓扑召回率

    Args:
        pred: 预测 logits (B, C, H, W)
        target: 标签 (B, H, W) 或 one-hot (B, C, H, W)
        num_iter: 骨架提取迭代次数
        smooth: 平滑项
        ignore_index: 忽略的标签值
    """
    # One-hot 编码
    if pred.shape != target.shape:
        target_onehot = _expand_onehot(pred, target)
    else:
        target_onehot = target.float()

    # Softmax 激活
    pred_soft = pred.softmax(dim=1)

    # 忽略 ignore_index 对应的类（如果有）
    num_classes = pred.shape[1]
    if ignore_index is not None and ignore_index < num_classes:
        valid_classes = [i for i in range(num_classes) if i != ignore_index]
        pred_soft = pred_soft[:, valid_classes]
        target_onehot = target_onehot[:, valid_classes]

    # 提取骨架
    skel_pred = soft_skeleton(pred_soft, num_iter)
    skel_target = soft_skeleton(target_onehot, num_iter)

    # 拓扑精度: skel(pred) 中有多少落在 target 内
    tprec_num = (skel_pred * target_onehot).sum(dim=(2, 3))
    tprec_den = skel_pred.sum(dim=(2, 3))
    tprec = (tprec_num + smooth) / (tprec_den + smooth)

    # 拓扑召回率: skel(target) 中有多少落在 pred 内
    tsens_num = (skel_target * pred_soft).sum(dim=(2, 3))
    tsens_den = skel_target.sum(dim=(2, 3))
    tsens = (tsens_num + smooth) / (tsens_den + smooth)

    # clDice（调和平均）
    cl_dice = 2.0 * tprec * tsens / (tprec + tsens + 1e-7)

    # 对所有类别和 batch 取平均
    loss = 1.0 - cl_dice.mean()

    return loss


@MODELS.register_module()
class CLDiceLoss(nn.Module):
    """clDice Loss：拓扑感知 Dice 损失函数。

    通过软形态学骨架提取，强制保持预测掩码的拓扑连通性。
    对管状/线状结构（如血管、裂缝、网纹）的分割效果显著。

    Args:
        num_iter (int): 骨架提取迭代次数。Default: 10
        smooth (float): 分母平滑项。Default: 1.0
        loss_weight (float): 损失权重。Default: 1.0
        ignore_index (int): 忽略标签。Default: 255
        loss_name (str): 损失名称。Default: 'loss_cldice'
    """

    def __init__(self,
                 num_iter: int = 10,
                 smooth: float = 1.0,
                 loss_weight: float = 1.0,
                 ignore_index: int = 255,
                 loss_name: str = 'loss_cldice'):
        super().__init__()
        self.num_iter = num_iter
        self.smooth = smooth
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self._loss_name = loss_name

    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                ignore_index: int = 255,
                **kwargs) -> torch.Tensor:
        """Forward function.

        Args:
            pred (Tensor): 预测 logits (B, C, H, W)
            target (Tensor): 标签 (B, H, W) 或 one-hot (B, C, H, W)
        """
        loss = self.loss_weight * cldice_loss(
            pred,
            target,
            num_iter=self.num_iter,
            smooth=self.smooth,
            ignore_index=self.ignore_index)
        return loss

    @property
    def loss_name(self):
        return self._loss_name


@MODELS.register_module()
class NetCLDiceLoss(nn.Module):
    """clDice focused on the melon net class.

    The net label is a thin, connected structure. This loss only compares the
    predicted probability map of one target class with the binary mask of that
    class, so it strengthens net continuity without letting background dominate
    the skeleton term.
    """

    def __init__(self,
                 target_class: int = 1,
                 num_iter: int = 8,
                 smooth: float = 1.0,
                 loss_weight: float = 1.0,
                 ignore_index: int = 255,
                 loss_name: str = 'loss_net_cldice'):
        super().__init__()
        self.target_class = target_class
        self.num_iter = num_iter
        self.smooth = smooth
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self._loss_name = loss_name

    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                ignore_index: int = 255,
                **kwargs) -> torch.Tensor:
        pred_soft = pred.softmax(dim=1)[:, self.target_class:self.target_class + 1]
        valid = (target != self.ignore_index)
        target_bin = ((target == self.target_class) & valid).float().unsqueeze(1)
        pred_soft = pred_soft * valid.float().unsqueeze(1)

        skel_pred = soft_skeleton(pred_soft, self.num_iter)
        skel_target = soft_skeleton(target_bin, self.num_iter)

        tprec = ((skel_pred * target_bin).sum(dim=(2, 3)) + self.smooth) / (
            skel_pred.sum(dim=(2, 3)) + self.smooth)
        tsens = ((skel_target * pred_soft).sum(dim=(2, 3)) + self.smooth) / (
            skel_target.sum(dim=(2, 3)) + self.smooth)
        cl_dice = 2.0 * tprec * tsens / (tprec + tsens + 1e-7)
        return self.loss_weight * (1.0 - cl_dice.mean())

    @property
    def loss_name(self):
        return self._loss_name

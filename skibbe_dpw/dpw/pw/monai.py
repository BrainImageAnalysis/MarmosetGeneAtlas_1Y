# -*- coding: utf-8 -*-


import time
import numpy as np
import random
import math
import json
import torch
from datetime import datetime
import os
from . import tools as tls
from .patchwork import pw_model,pw
from . import patching as pch
import torch.nn.functional as F
from . import registration_multibatch as reg

from monai.networks.nets import GlobalNet,LocalNet
from monai.networks.layers import gaussian_1d, separable_filtering
from monai.utils import LossReduction
from torch.nn.modules.loss import _Loss
from monai.utils.module import look_up_option


def make_rectangular_kernel(kernel_size: int) -> torch.Tensor:
    return torch.ones(kernel_size)


def make_triangular_kernel(kernel_size: int) -> torch.Tensor:
    fsize = (kernel_size + 1) // 2
    if fsize % 2 == 0:
        fsize -= 1
    f = torch.ones((1, 1, fsize), dtype=torch.float).div(fsize)
    padding = (kernel_size - fsize) // 2 + fsize // 2
    return F.conv1d(f, f, padding=padding).reshape(-1)


def make_gaussian_kernel(kernel_size: int) -> torch.Tensor:
    sigma = torch.tensor(kernel_size / 3.0)
    kernel = gaussian_1d(sigma=sigma, truncated=kernel_size // 2, approx="sampled", normalize=False) * (
        2.5066282 * sigma
    )
    return kernel[:kernel_size]


kernel_dict = {
    "rectangular": make_rectangular_kernel,
    "triangular": make_triangular_kernel,
    "gaussian": make_gaussian_kernel,
}


class LocalNormalizedCrossCorrelationLoss(_Loss):


    def __init__(
        self,
        spatial_dims: int = 3,
        kernel_size: int = 3,
        kernel_type: str = "rectangular",
        reduction: LossReduction | str = LossReduction.MEAN,
        smooth_nr: float = 0.0,
        smooth_dr: float = 1e-5,
        mode: str ='zeros'
    ) -> None:
        """
        Args:
            spatial_dims: number of spatial dimensions, {``1``, ``2``, ``3``}. Defaults to 3.
            kernel_size: kernel spatial size, must be odd.
            kernel_type: {``"rectangular"``, ``"triangular"``, ``"gaussian"``}. Defaults to ``"rectangular"``.
            reduction: {``"none"``, ``"mean"``, ``"sum"``}
                Specifies the reduction to apply to the output. Defaults to ``"mean"``.

                - ``"none"``: no reduction will be applied.
                - ``"mean"``: the sum of the output will be divided by the number of elements in the output.
                - ``"sum"``: the output will be summed.
            smooth_nr: a small constant added to the numerator to avoid nan.
            smooth_dr: a small constant added to the denominator to avoid nan.

        """
        super().__init__(reduction=LossReduction(reduction).value)

        self.mode = mode 
        self.ndim = spatial_dims
        if self.ndim not in {1, 2, 3}:
            raise ValueError(f"Unsupported ndim: {self.ndim}-d, only 1-d, 2-d, and 3-d inputs are supported")

        self.kernel_size = kernel_size
        if self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {self.kernel_size}")

        _kernel = look_up_option(kernel_type, kernel_dict)
        self.kernel = _kernel(self.kernel_size)
        self.kernel.require_grads = False
        self.kernel_vol = self.get_kernel_vol()

        self.smooth_nr = float(smooth_nr)
        self.smooth_dr = float(smooth_dr)


    def get_kernel_vol(self):
        vol = self.kernel
        for _ in range(self.ndim - 1):
            vol = torch.matmul(vol.unsqueeze(-1), self.kernel.unsqueeze(0))
        return torch.sum(vol)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: the shape should be BNH[WD].
            target: the shape should be BNH[WD].
        Raises:
            ValueError: When ``self.reduction`` is not one of ["mean", "sum", "none"].
        """
        if pred.ndim - 2 != self.ndim:
            raise ValueError(f"expecting pred with {self.ndim} spatial dimensions, got pred of shape {pred.shape}")
        if target.shape != pred.shape:
            raise ValueError(f"ground truth has differing shape ({target.shape}) from pred ({pred.shape})")

        t2, p2, tp = target * target, pred * pred, target * pred
        kernel, kernel_vol = self.kernel.to(pred), self.kernel_vol.to(pred)
        kernels = [kernel] * self.ndim
        # sum over kernel
        t_sum = separable_filtering(target, kernels=kernels, mode=self.mode)
        p_sum = separable_filtering(pred, kernels=kernels, mode=self.mode)
        t2_sum = separable_filtering(t2, kernels=kernels, mode=self.mode)
        p2_sum = separable_filtering(p2, kernels=kernels, mode=self.mode)
        tp_sum = separable_filtering(tp, kernels=kernels, mode=self.mode)

        # average over kernel
        t_avg = t_sum / kernel_vol
        p_avg = p_sum / kernel_vol

        # normalized cross correlation between t and p
        # sum[(t - mean[t]) * (p - mean[p])] / std[t] / std[p]
        # denoted by num / denom
        # assume we sum over N values
        # num = sum[t * p - mean[t] * p - t * mean[p] + mean[t] * mean[p]]
        #     = sum[t*p] - sum[t] * sum[p] / N * 2 + sum[t] * sum[p] / N
        #     = sum[t*p] - sum[t] * sum[p] / N
        #     = sum[t*p] - sum[t] * mean[p] = cross
        # the following is actually squared ncc
        cross = tp_sum - p_avg * t_sum
        t_var = torch.max(
            t2_sum - t_avg * t_sum, torch.as_tensor(self.smooth_dr, dtype=t2_sum.dtype, device=t2_sum.device)
        )
        p_var = torch.max(
            p2_sum - p_avg * p_sum, torch.as_tensor(self.smooth_dr, dtype=p2_sum.dtype, device=p2_sum.device)
        )
        ncc: torch.Tensor = (cross * cross + self.smooth_nr) / (t_var * p_var)

        if self.reduction == LossReduction.SUM.value:
            return torch.sum(ncc).neg()  # sum over the batch, channel and spatial ndims
        if self.reduction == LossReduction.NONE.value:
            return ncc.neg()
        if self.reduction == LossReduction.MEAN.value:
            return torch.mean(ncc).neg()  # average over the batch, channel and spatial ndims
        raise ValueError(f'Unsupported reduction: {self.reduction}, available options are ["mean", "sum", "none"].')


class my_MONAI_model(pw_model):
    def __init__(self, 
                  # these parameters will be filled in by patchwork
                  in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  name,
                  # from here we can add our own parameters
                  network_type = "LocalNet",
                  num_channel_initial = 16,
                  depth = 5,
                  ):
            super().__init__(in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size)
            
            self.patch_size_t = tls.tt(patch_size)
            self.patchwork_info = patchwork_info
            self.dim = dim
            
            if network_type == "LocalNet":
                self.model = LocalNet(spatial_dims=dim,
                                            in_channels = in_channels_img,
                                            num_channel_initial = num_channel_initial,
                                            extract_levels = (depth,),
                                            out_channels = out_channels)
                
            elif network_type == "GlobalNet":
                self.model = GlobalNet(
                                            image_size=self.patch_size_t.tolist(),
                                            spatial_dims=dim,
                                            in_channels = in_channels_img,
                                            num_channel_initial = num_channel_initial,
                                            depth = depth)
            
            
            print("MONAI "+network_type)
            self.debug_patches = {}
            self.debug_delta = {}
    
        
    def forward(self, patches_img,
                      patches_features,
                      A_world,
                      A_p2p,
                      voxel_resolution,
                      scale,
                      channel_map,
                      verbosity=0,
                      extra_params=None):
        
        return reg.reg_forward(self, 
                        patches_img, 
                        patches_features, 
                        A_world, 
                        A_p2p, 
                        voxel_resolution, 
                        scale, 
                        channel_map,
                        verbosity,
                        extra_params)
    
    


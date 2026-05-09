"""
评估指标模块
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict


def calculate_psnr(pred: torch.Tensor, target: torch.Tensor, 
                   max_val: float = 1.0) -> float:
    """计算PSNR"""
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_val / np.sqrt(mse))


def calculate_ssim(pred: torch.Tensor, target: torch.Tensor,
                   window_size: int = 11) -> float:
    """计算SSIM"""
    C1 = (0.01 * 1) ** 2
    C2 = (0.03 * 1) ** 2
    
    # 简化版本，实际应用中应使用更完整的实现
    mu1 = F.avg_pool2d(pred, window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool2d(target, window_size, stride=1, padding=window_size//2)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(pred ** 2, window_size, stride=1, padding=window_size//2) - mu1_sq
    sigma2_sq = F.avg_pool2d(target ** 2, window_size, stride=1, padding=window_size//2) - mu2_sq
    sigma12 = F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size//2) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def calculate_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """计算所有指标"""
    return {
        'psnr': calculate_psnr(pred, target),
        'ssim': calculate_ssim(pred, target)
    }
"""
损失函数模块
包含像素级、感知级、频域等多种损失
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Optional


class PixelLoss(nn.Module):
    """像素级损失（L1 + L2）"""
    def __init__(self, l1_weight: float = 1.0, l2_weight: float = 0.0):
        super().__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0
        if self.l1_weight > 0:
            loss += self.l1_weight * F.l1_loss(pred, target)
        if self.l2_weight > 0:
            loss += self.l2_weight * F.mse_loss(pred, target)
        return loss


class PerceptualLoss(nn.Module):
    """
    感知损失
    使用预训练VGG网络提取特征，计算特征空间的距离
    """
    def __init__(self, layer_weights: Optional[Dict[str, float]] = None):
        super().__init__()
        
        # 加载预训练VGG
        weights = models.VGG16_Weights.IMAGENET1K_V1
        vgg = models.vgg16(weights=weights).features
        
        # 默认使用relu1_2, relu2_2, relu3_3, relu4_3
        self.layer_weights = layer_weights or {
            '3': 1.0,   # relu1_2
            '8': 1.0,   # relu2_2
            '15': 1.0,  # relu3_3
            '22': 1.0   # relu4_3
        }
        
        # 提取需要的层
        self.blocks = nn.ModuleList()
        prev = 0
        for k in sorted([int(x) for x in self.layer_weights.keys()]):
            self.blocks.append(vgg[prev:k])
            prev = k
            
        # 冻结VGG参数
        for param in self.parameters():
            param.requires_grad = False
            
        # 注册归一化参数
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算感知损失
        """
        # 归一化到ImageNet分布
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        
        loss = 0
        x = pred
        y = target
        
        layer_idx = 0
        for i, block in enumerate(self.blocks):
            x = block(x)
            y = block(y)
            
            # 获取对应的层索引
            layer_key = str(sorted([int(k) for k in self.layer_weights.keys()])[i])
            weight = self.layer_weights[layer_key]
            
            loss += weight * F.l1_loss(x, y)
            
        return loss


class FrequencyLoss(nn.Module):
    """
    频域损失
    特别关注高频成分（如摩尔纹）
    """
    def __init__(self, high_freq_weight: float = 2.0):
        super().__init__()
        self.high_freq_weight = high_freq_weight
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算频域损失
        """
        # FFT
        pred_fft = torch.fft.fft2(pred)
        target_fft = torch.fft.fft2(target)
        
        # 幅度谱
        pred_mag = torch.abs(torch.fft.fftshift(pred_fft, dim=(-2, -1)))
        target_mag = torch.abs(torch.fft.fftshift(target_fft, dim=(-2, -1)))
        
        # 高频加权
        B, C, H, W = pred.shape
        device = pred.device
        
        # 创建频率权重图
        u = torch.arange(H, device=device).float() - H // 2
        v = torch.arange(W, device=device).float() - W // 2
        grid_u, grid_v = torch.meshgrid(u, v, indexing='ij')
        freq = torch.sqrt(grid_u**2 + grid_v**2)
        freq = freq / freq.max()
        
        # 高频权重
        weight = 1.0 + (self.high_freq_weight - 1.0) * freq
        weight = weight.unsqueeze(0).unsqueeze(0)
        
        # 加权损失
        loss = (weight * torch.abs(pred_mag - target_mag)).mean()
        
        return loss


class SSIMLoss(nn.Module):
    """
    SSIM损失
    基于结构相似性的损失函数
    """
    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size
        
    def _create_window(self, channel: int) -> torch.Tensor:
        """创建高斯窗口"""
        sigma = 1.5
        coords = torch.arange(self.window_size, dtype=torch.float32) - self.window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        
        window = g.unsqueeze(1) * g.unsqueeze(0)
        window = window.unsqueeze(0).unsqueeze(0)
        window = window.expand(channel, 1, -1, -1).contiguous()
        
        return window
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算SSIM损失（1 - SSIM）"""
        channel = pred.shape[1]
        window = self._create_window(channel).to(pred.device)
        
        # 计算均值
        mu1 = F.conv2d(pred, window, padding=self.window_size//2, groups=channel)
        mu2 = F.conv2d(target, window, padding=self.window_size//2, groups=channel)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        # 计算方差和协方差
        sigma1_sq = F.conv2d(pred ** 2, window, padding=self.window_size//2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(target ** 2, window, padding=self.window_size//2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(pred * target, window, padding=self.window_size//2, groups=channel) - mu1_mu2
        
        # SSIM常数
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        # SSIM公式
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return 1 - ssim_map.mean()


class ChannelLoss(nn.Module):
    """
    完整的信道模型损失函数
    组合多种损失
    """
    def __init__(self,
                 pixel_weight: float = 1.0,
                 perceptual_weight: float = 0.0,
                 frequency_weight: float = 0.05,
                 ssim_weight: float = 0.1):
        super().__init__()
        
        self.pixel_loss = PixelLoss()
        self.perceptual_loss = PerceptualLoss() if perceptual_weight > 0 else None
        self.frequency_loss = FrequencyLoss()
        self.ssim_loss = SSIMLoss()
        
        self.pixel_weight = pixel_weight
        self.perceptual_weight = perceptual_weight
        self.frequency_weight = frequency_weight
        self.ssim_weight = ssim_weight
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        计算总损失
        返回各分项损失和总损失
        """
        losses = {}
        
        losses['pixel'] = self.pixel_loss(pred, target)
        if self.perceptual_loss is not None:
            losses['perceptual'] = self.perceptual_loss(pred, target)
        else:
            losses['perceptual'] = pred.new_tensor(0.0)
        losses['frequency'] = self.frequency_loss(pred, target)
        losses['ssim'] = self.ssim_loss(pred, target)
        
        losses['total'] = (
            self.pixel_weight * losses['pixel'] +
            self.perceptual_weight * losses['perceptual'] +
            self.frequency_weight * losses['frequency'] +
            self.ssim_weight * losses['ssim']
        )
        
        return losses

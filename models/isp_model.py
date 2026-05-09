"""
ISP (图像信号处理) 模拟模块
建模白平衡、色彩校正、伽马校正、降噪、锐化等
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class WhiteBalance(nn.Module):
    """白平衡模块"""
    def __init__(self):
        super().__init__()
        # RGB通道增益
        self.gain_r = nn.Parameter(torch.tensor(1.0))
        self.gain_g = nn.Parameter(torch.tensor(1.0))
        self.gain_b = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用白平衡"""
        gains = torch.stack([
            torch.abs(self.gain_r),
            torch.abs(self.gain_g),
            torch.abs(self.gain_b)
        ]).view(1, 3, 1, 1)
        
        return x * gains


class ColorCorrectionMatrix(nn.Module):
    """色彩校正矩阵(CCM)"""
    def __init__(self):
        super().__init__()
        # 可学习的3x3色彩校正矩阵
        self.ccm = nn.Parameter(torch.eye(3))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用CCM"""
        B, C, H, W = x.shape
        
        # 重塑以便矩阵乘法
        x_flat = x.permute(0, 2, 3, 1).reshape(B, -1, 3)  # [B, H*W, 3]
        
        # 应用CCM
        x_corrected = torch.matmul(x_flat, self.ccm.T)
        
        # 重塑回来
        return x_corrected.reshape(B, H, W, 3).permute(0, 3, 1, 2)


class GammaCorrection(nn.Module):
    """伽马校正"""
    def __init__(self, initial_gamma: float = 2.2):
        super().__init__()
        # 可学习的伽马值
        self.log_gamma = nn.Parameter(torch.log(torch.tensor(initial_gamma)))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用伽马校正"""
        gamma = torch.exp(self.log_gamma)
        
        # 确保输入非负
        x_positive = torch.clamp(x, min=1e-8)
        
        # 伽马校正: out = in^(1/gamma)
        return torch.pow(x_positive, 1.0 / gamma)


class DenoiseNetwork(nn.Module):
    """
    轻量级降噪网络
    学习ISP中的降噪操作
    """
    def __init__(self, in_channels: int = 3, features: int = 32):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, in_channels, 3, padding=1)
        )
        
        # 残差权重
        self.residual_weight = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用降噪"""
        residual = torch.tanh(self.network(x)) * 0.1
        weight = torch.sigmoid(self.residual_weight)
        return x + weight * residual


class SharpeningFilter(nn.Module):
    """
    锐化滤波器
    """
    def __init__(self):
        super().__init__()
        # 可学习的锐化强度
        self.sharpen_strength = nn.Parameter(torch.tensor(0.5))
        
        # 3x3拉普拉斯核
        self.register_buffer('laplacian_kernel', 
                            torch.tensor([[[0, -1, 0],
                                           [-1, 4, -1],
                                           [0, -1, 0]]]).float())
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用锐化"""
        B, C, H, W = x.shape
        
        # 扩展核以适用于所有通道
        kernel = self.laplacian_kernel.expand(C, 1, -1, -1)
        
        # 计算拉普拉斯
        laplacian = F.conv2d(x, kernel, padding=1, groups=C)
        
        # 应用锐化
        strength = torch.sigmoid(self.sharpen_strength)
        
        return x + strength * laplacian


class ResidualISPNetwork(nn.Module):
    """
    残差ISP网络
    学习ISP管线中难以用物理公式描述的非线性映射
    """
    def __init__(self, in_channels: int = 3, features: int = 32, 
                 num_layers: int = 3):
        super().__init__()
        
        layers = []
        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(in_channels if i == 0 else features, features, 3, padding=1),
                nn.GroupNorm(num_groups=min(8, features), num_channels=features),
                nn.ReLU(inplace=True)
            ])
        layers.append(nn.Conv2d(features, in_channels, 3, padding=1))
        
        self.network = nn.Sequential(*layers)
        self.residual_weight = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = torch.tanh(self.network(x)) * 0.1
        weight = torch.sigmoid(self.residual_weight)
        return x + weight * residual


class ISPModel(nn.Module):
    """
    完整的ISP模拟模块
    结合物理模型和数据驱动方法
    """
    def __init__(self,
                 use_physical_isp: bool = True,
                 use_learned_residual: bool = True,
                 residual_features: int = 32,
                 residual_layers: int = 3):
        super().__init__()
        
        self.use_physical_isp = use_physical_isp
        self.use_learned_residual = use_learned_residual
        
        if use_physical_isp:
            # 物理ISP模块
            self.white_balance = WhiteBalance()
            self.ccm = ColorCorrectionMatrix()
            self.gamma = GammaCorrection()
            self.sharpening = SharpeningFilter()
            
        if use_learned_residual:
            # 学习的残差网络
            self.residual_net = ResidualISPNetwork(
                features=residual_features,
                num_layers=residual_layers
            )
            
        # 降噪网络（可选）
        self.denoise = DenoiseNetwork()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用完整的ISP处理"""
        out = x
        
        # 物理ISP处理
        if self.use_physical_isp:
            out = self.white_balance(out)
            out = self.ccm(out)
            out = self.gamma(out)
            out = self.sharpening(out)
            
        # 降噪
        out = self.denoise(out)
        
        # 学习的残差
        if self.use_learned_residual:
            out = self.residual_net(out)
            
        # 确保值域有效
        out = torch.clamp(out, 0, 1)
        
        return out

"""
屏幕显示特性建模
支持 LCD (IPS/VA), OLED, Mini-LED 等屏幕类型
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class PixelResponseFunction(nn.Module):
    """
    像素响应函数：建模屏幕的非线性亮度响应
    使用可学习的查找表(LUT)实现
    """
    def __init__(self, lut_size: int = 256):
        super().__init__()
        self.lut_size = lut_size
        # 可学习的LUT，初始化为标准伽马曲线
        self.lut = nn.Parameter(torch.linspace(0, 1, lut_size))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W], 值域 [0, 1]
        """
        # 将输入映射到LUT索引
        indices = x * (self.lut_size - 1)
        indices = torch.clamp(indices, 0, self.lut_size - 1)
        
        # 线性插值
        lower = torch.floor(indices).long()
        upper = torch.ceil(indices).long()
        weight = indices - lower.float()
        
        output = self.lut[lower] * (1 - weight) + self.lut[upper] * weight
        return output


class ColorGamutMapping(nn.Module):
    """
    色域映射：sRGB -> 屏幕原生色域
    """
    def __init__(self):
        super().__init__()
        # 可学习的3x3色彩变换矩阵
        self.color_matrix = nn.Parameter(torch.eye(3))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, H, W]
        """
        B, C, H, W = x.shape
        # 重塑为 [B, H*W, 3]
        x_flat = x.permute(0, 2, 3, 1).reshape(B, -1, 3)
        # 应用色彩矩阵
        x_mapped = torch.matmul(x_flat, self.color_matrix.T)
        # 重塑回来
        return x_mapped.reshape(B, H, W, 3).permute(0, 3, 1, 2)


class ContrastLimiter(nn.Module):
    """
    对比度限制：模拟屏幕的有限对比度（主要是LCD的漏光）
    """
    def __init__(self, initial_contrast: float = 1000.0):
        super().__init__()
        # 可学习的对比度（取对数确保正值）
        self.log_contrast = nn.Parameter(torch.log(torch.tensor(initial_contrast)))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        contrast = torch.exp(self.log_contrast)
        black_level = 1.0 / contrast
        # 线性映射：[black_level, 1] -> [0, 1]
        return x * (1 - black_level) + black_level


class ViewAngleEffect(nn.Module):
    """
    视角效应：模拟LCD随视角增大亮度衰减的现象
    """
    def __init__(self):
        super().__init__()
        # 视角衰减系数（可学习）
        self.decay_factor = nn.Parameter(torch.tensor(2.0))
        # 模拟随机视角（训练时使用）
        self.register_buffer('angle_x', torch.tensor(0.0))
        self.register_buffer('angle_y', torch.tensor(0.0))
        
    def set_angle(self, angle_x: float, angle_y: float):
        """设置视角（度）"""
        self.angle_x.fill_(angle_x)
        self.angle_y.fill_(angle_y)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # 训练时随机采样视角
            angle_x = torch.empty((), device=x.device).uniform_(-30, 30)
            angle_y = torch.empty((), device=x.device).uniform_(-30, 30)
        else:
            angle_x = self.angle_x
            angle_y = self.angle_y
            
        # 计算总视角
        angle = torch.sqrt(angle_x**2 + angle_y**2)
        angle_rad = (angle * 3.14159 / 180.0).reshape(())
        
        # 亮度衰减：L(θ) = L(0) * cos(θ)^n
        decay = torch.pow(torch.cos(angle_rad), self.decay_factor)
        
        # 位置相关的衰减（边缘衰减更多）
        B, C, H, W = x.shape
        y_coords = torch.linspace(-1, 1, H, device=x.device)
        x_coords = torch.linspace(-1, 1, W, device=x.device)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # 简化：假设视角从中心到边缘线性增加
        distance_from_center = torch.sqrt(grid_x**2 + grid_y**2)
        local_decay = torch.pow(
            torch.cos(distance_from_center * angle_rad),
            self.decay_factor
        )
        local_decay = local_decay.unsqueeze(0).unsqueeze(0)
        
        return x * local_decay


class DisplayModel(nn.Module):
    """
    完整的屏幕显示模型
    """
    def __init__(self, 
                 display_type: str = 'lcd_ips',
                 initial_contrast: float = 1000.0,
                 enable_view_angle: bool = True):
        super().__init__()
        
        self.display_type = display_type
        self.enable_view_angle = enable_view_angle
        
        # 像素响应函数
        self.pixel_response = PixelResponseFunction()
        
        # 色域映射
        self.color_mapping = ColorGamutMapping()
        
        # 对比度限制（LCD特有）
        if 'lcd' in display_type.lower():
            self.contrast_limiter = ContrastLimiter(initial_contrast)
        else:
            self.contrast_limiter = None
            
        # 视角效应（LCD特有）
        if 'lcd' in display_type.lower() and enable_view_angle:
            self.view_angle = ViewAngleEffect()
        else:
            self.view_angle = None
            
    def forward(self, x: torch.Tensor, 
                angle_x: Optional[float] = None,
                angle_y: Optional[float] = None) -> torch.Tensor:
        """
        完整的屏幕显示模拟
        
        Args:
            x: 输入图像 [B, C, H, W], 值域 [0, 1]
            angle_x: 水平视角（度），None则随机
            angle_y: 垂直视角（度），None则随机
            
        Returns:
            屏幕显示后的图像
        """
        # 像素响应
        out = self.pixel_response(x)
        
        # 色域映射
        out = self.color_mapping(out)
        
        # 对比度限制
        if self.contrast_limiter is not None:
            out = self.contrast_limiter(out)
            
        # 视角效应
        if self.view_angle is not None:
            if angle_x is not None and angle_y is not None:
                self.view_angle.set_angle(angle_x, angle_y)
            out = self.view_angle(out)
            
        # 确保值域有效
        out = torch.clamp(out, 0, 1)
        
        return out

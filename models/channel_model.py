"""
完整的屏摄物理信道模型
串联所有模块，提供端到端的可微分模拟
"""
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

from .display_model import DisplayModel
from .geometric_transform import GeometricTransform
from .optical_degradation import OpticalDegradation
from .moire_model import MoireModel
from .sensor_noise import SensorNoise
from .isp_model import ISPModel
from .jpeg_model import DifferentiableJPEG


@dataclass
class ChannelOutput:
    """信道模型输出"""
    output: torch.Tensor  # 最终输出图像
    intermediates: Dict[str, torch.Tensor]  # 中间结果


class ScreenCameraChannel(nn.Module):
    """
    完整的屏摄物理信道模型
    
    链路: 数字图像 → 屏幕显示 → 几何变换 → 光学退化 → 摩尔纹 → 传感器噪声 → ISP → 压缩
    """
    def __init__(self,
                 display_type: str = 'lcd_ips',
                 enable_distortion: bool = True,
                 enable_flare: bool = False,
                 use_frequency_moire: bool = True,
                 use_physical_isp: bool = True,
                 use_learned_residual: bool = True,
                 enable_jpeg: bool = True,
                 image_size: Tuple[int, int] = (256, 256)):
        super().__init__()
        
        # Stage 1: 屏幕显示
        self.display = DisplayModel(
            display_type=display_type,
            enable_view_angle=True
        )
        
        # Stage 2: 几何变换
        self.geometric = GeometricTransform(
            enable_distortion=enable_distortion
        )
        
        # Stage 3: 光学退化
        self.optical = OpticalDegradation(
            enable_flare=enable_flare
        )
        
        # Stage 4: 摩尔纹
        self.moire = MoireModel(
            use_frequency_domain=use_frequency_moire
        )
        
        # Stage 5: 传感器噪声
        self.sensor_noise = SensorNoise(
            enable_dark_current=True,
            enable_fpn=True,
            image_size=image_size
        )
        
        # Stage 6: ISP处理
        self.isp = ISPModel(
            use_physical_isp=use_physical_isp,
            use_learned_residual=use_learned_residual
        )
        
        # Stage 7: JPEG压缩
        self.jpeg = DifferentiableJPEG() if enable_jpeg else None
        
    def forward(self, x: torch.Tensor, 
                return_intermediates: bool = False) -> ChannelOutput:
        """
        完整的屏摄信道模拟
        
        Args:
            x: 输入图像 [B, C, H, W], 值域 [0, 1]
            return_intermediates: 是否返回中间结果
            
        Returns:
            ChannelOutput包含输出图像和可选的中间结果
        """
        intermediates = {}
        
        # Stage 1: 屏幕显示
        x = self.display(x)
        if return_intermediates:
            intermediates['after_display'] = x.clone()
        
        # Stage 2: 几何变换
        x = self.geometric(x)
        if return_intermediates:
            intermediates['after_geometric'] = x.clone()
        
        # Stage 3: 光学退化
        x = self.optical(x)
        if return_intermediates:
            intermediates['after_optical'] = x.clone()
        
        # Stage 4: 摩尔纹
        x = self.moire(x)
        if return_intermediates:
            intermediates['after_moire'] = x.clone()
        
        # Stage 5: 传感器噪声
        x = self.sensor_noise(x)
        if return_intermediates:
            intermediates['after_sensor'] = x.clone()
        
        # Stage 6: ISP处理
        x = self.isp(x)
        if return_intermediates:
            intermediates['after_isp'] = x.clone()
        
        # Stage 7: JPEG压缩
        if self.jpeg is not None:
            x = self.jpeg(x)
            if return_intermediates:
                intermediates['after_jpeg'] = x.clone()
        
        return ChannelOutput(output=x, intermediates=intermediates)
    
    def get_trainable_params(self) -> Dict[str, int]:
        """获取各模块的可训练参数数量"""
        param_counts = {}
        for name, module in self.named_children():
            count = sum(p.numel() for p in module.parameters() if p.requires_grad)
            param_counts[name] = count
        return param_counts


class ChannelModelEnsemble(nn.Module):
    """
    信道模型集成
    支持多种屏幕-相机组合的建模
    """
    def __init__(self, num_variants: int = 5):
        super().__init__()
        
        # 创建多个变体，每个模拟不同的屏幕-相机组合
        self.variants = nn.ModuleList([
            ScreenCameraChannel(
                display_type=['lcd_ips', 'lcd_va', 'oled', 'mini_led', 'lcd_tn'][i % 5],
                enable_distortion=True if i % 2 == 0 else False,
                use_frequency_moire=True if i % 3 == 0 else False
            )
            for i in range(num_variants)
        ])
        
        # 选择权重
        self.selection_logits = nn.Parameter(torch.zeros(num_variants))
        
    def forward(self, x: torch.Tensor, 
                variant_idx: Optional[int] = None) -> ChannelOutput:
        """
        Args:
            x: 输入图像
            variant_idx: 指定使用哪个变体，None则随机选择
        """
        if variant_idx is not None:
            return self.variants[variant_idx](x)
        
        if self.training:
            # 训练时随机选择变体
            idx = torch.randint(0, len(self.variants), (1,)).item()
        else:
            # 推理时使用概率最高的变体
            idx = torch.argmax(self.selection_logits).item()
            
        return self.variants[idx](x)
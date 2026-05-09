"""
配置文件：屏摄物理信道模型的所有可调参数
"""
import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class DisplayConfig:
    """屏幕显示配置"""
    # 屏幕类型: 'lcd_ips', 'lcd_va', 'oled', 'mini_led'
    display_type: str = 'lcd_ips'
    # 伽马曲线
    gamma: float = 2.2
    # 对比度（LCD约1000:1，OLED理论上无穷大）
    contrast_ratio: float = 1000.0
    # 最大亮度 (nit)
    max_luminance: float = 350.0
    # 色域映射矩阵 (sRGB -> Display)
    color_matrix: List[List[float]] = field(default_factory=lambda: [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])


@dataclass
class GeometricConfig:
    """几何变换配置"""
    # 透视变换的最大偏移量（像素）
    max_perspective_offset: float = 20.0
    # 径向畸变系数范围
    k1_range: Tuple[float, float] = (-0.3, 0.3)
    k2_range: Tuple[float, float] = (-0.1, 0.1)
    # 是否启用旋转
    enable_rotation: bool = True
    max_rotation_angle: float = 15.0  # 度


@dataclass
class OpticalConfig:
    """光学退化配置"""
    # 散焦模糊核大小范围
    blur_sigma_range: Tuple[float, float] = (0.5, 3.0)
    # 色差偏移范围（像素）
    chromatic_shift_range: Tuple[float, float] = (0.2, 1.5)
    # 镜头眩光强度
    flare_intensity_range: Tuple[float, float] = (0.0, 0.1)


@dataclass
class MoireConfig:
    """摩尔纹配置"""
    # 屏幕像素密度范围 (PPI)
    screen_ppi_range: Tuple[float, float] = (90.0, 450.0)
    # 传感器像素密度范围 (PPI)
    sensor_ppi_range: Tuple[float, float] = (300.0, 1500.0)
    # 拍摄距离范围 (cm)
    distance_range: Tuple[float, float] = (20.0, 200.0)
    # 是否使用频域方法
    use_frequency_domain: bool = True


@dataclass
class SensorNoiseConfig:
    """传感器噪声配置"""
    # 泊松系数（散粒噪声）
    alpha_range: Tuple[float, float] = (0.001, 0.05)
    # 高斯方差（读出噪声）
    beta_range: Tuple[float, float] = (0.0001, 0.005)
    # 暗电流噪声
    dark_current_range: Tuple[float, float] = (0.0, 0.001)
    # 是否在推理时也添加噪声
    noise_at_eval: bool = False


@dataclass
class ISPConfig:
    """ISP处理配置"""
    # 白平衡增益范围
    wb_gain_range: Tuple[float, float] = (0.8, 1.2)
    # 伽马校正范围
    gamma_range: Tuple[float, float] = (1.8, 2.8)
    # 残差网络的通道数
    residual_channels: int = 32
    # 残差网络的层数
    residual_layers: int = 3
    # 残差权重
    residual_weight: float = 0.1


@dataclass
class JPEGConfig:
    """JPEG压缩配置"""
    # 质量因子范围
    quality_range: Tuple[int, int] = (50, 100)
    # 是否启用
    enabled: bool = True


@dataclass
class AmbientLightConfig:
    """环境光配置"""
    # 环境光照度范围
    ambient_intensity_range: Tuple[float, float] = (0.0, 0.15)
    # 屏幕表面反射率
    reflectance_range: Tuple[float, float] = (0.01, 0.08)


@dataclass
class ChannelModelConfig:
    """完整信道模型配置"""
    display: DisplayConfig = field(default_factory=DisplayConfig)
    geometric: GeometricConfig = field(default_factory=GeometricConfig)
    optical: OpticalConfig = field(default_factory=OpticalConfig)
    moire: MoireConfig = field(default_factory=MoireConfig)
    sensor_noise: SensorNoiseConfig = field(default_factory=SensorNoiseConfig)
    isp: ISPConfig = field(default_factory=ISPConfig)
    jpeg: JPEGConfig = field(default_factory=JPEGConfig)
    ambient: AmbientLightConfig = field(default_factory=AmbientLightConfig)
    
    # 输入图像尺寸
    image_size: Tuple[int, int] = (256, 256)
    # 设备
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


@dataclass
class TrainingConfig:
    """训练配置"""
    # 学习率
    learning_rate: float = 1e-4
    # 批次大小
    batch_size: int = 16
    # 训练轮数
    num_epochs: int = 100
    # 学习率调度
    lr_scheduler: str = 'cosine'  # 'cosine', 'step', 'plateau'
    # 权重衰减
    weight_decay: float = 1e-5
    # 损失权重
    loss_weights: dict = field(default_factory=lambda: {
        'pixel': 1.0,
        'perceptual': 0.0,
        'frequency': 0.05,
        'ssim': 0.1
    })
    # 日志目录
    log_dir: str = './logs'
    # 检查点目录
    checkpoint_dir: str = './checkpoints'
    # 保存间隔
    save_interval: int = 10
    # 验证间隔
    val_interval: int = 5

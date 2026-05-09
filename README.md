# Screen-Camera Channel Model

基于 PyTorch 的屏幕拍摄（screen-camera）物理信道模拟器，用可微模块近似从数字图像显示到相机拍摄成像的完整退化流程。项目适合用于屏摄鲁棒水印训练、屏幕-相机系统仿真、图像退化增强与模型验证。

## Pipeline

```text
Digital Image
  -> Display
  -> Geometric Transform
  -> Optical Degradation
  -> Moire Pattern
  -> Sensor Noise
  -> ISP
  -> JPEG Compression
  -> Captured Image
```

当前实现优先考虑训练吞吐和稳定性，同时保留主要物理阶段：

- **Display**：像素响应 LUT、色域映射、LCD 对比度限制、视角亮度衰减。
- **Geometric Transform**：归一化坐标下的可微透视变换、径向镜头畸变。
- **Optical Degradation**：可微 separable Gaussian 离焦模糊、RGB 色差偏移、可选镜头眩光。
- **Moire Pattern**：默认高性能频域摩尔纹近似，也支持空域干涉近似。
- **Sensor Noise**：Poisson-Gaussian 噪声、快速暗电流近似、固定模式噪声 FPN。
- **ISP**：白平衡、颜色校正、Gamma、锐化、降噪、小幅残差 ISP 网络。
- **JPEG**：原生 PyTorch 实现的 8x8 分块 DCT/IDCT、4:2:0 色度下采样和可微量化近似。

## Project Structure

```text
simulator_photo/
├── README.md
├── requirements.txt
├── config.py
├── quick_start.py
├── train.py
├── evaluate.py
├── models/
│   ├── channel_model.py
│   ├── display_model.py
│   ├── geometric_transform.py
│   ├── optical_degradation.py
│   ├── moire_model.py
│   ├── sensor_noise.py
│   ├── isp_model.py
│   └── jpeg_model.py
├── data/
│   ├── dataset.py
│   └── transforms.py
├── losses/
│   └── channel_loss.py
└── utils/
    ├── metrics.py
    └── visualization.py
```

## Installation

建议使用 Python 3.10+。

```bash
conda create -n screen_camera python=3.10
conda activate screen_camera
pip install -r requirements.txt
```

## Quick Start

运行项目自带的快速检查脚本：

```bash
python quick_start.py
```

该脚本会完成：

- 创建完整信道模型。
- 随机生成输入图像。
- 测试前向传播与反向传播。
- 单独测试 Display、Geometric、Optical、Moire、Sensor Noise、ISP 模块。
- 在可用 GPU 上输出推理速度。

## Data Layout

`ScreenCameraDataset` 默认使用 `layout="auto"`，同时兼容两种数据结构。

### 结构 A：split 目录，推荐用于训练

```text
data/
├── train/
│   ├── screen/
│   │   ├── 0001.png
│   │   └── ...
│   └── camera/
│       ├── 0001.png
│       └── ...
├── val/
│   ├── screen/
│   └── camera/
└── test/
    ├── screen/
    └── camera/
```

### 结构 B：flat 目录，适合快速实验

```text
data/
├── screen/
│   ├── 0001.png
│   └── ...
└── camera/
    ├── 0001.png
    └── ...
```

要求 `screen/` 和 `camera/` 中的文件名一一对应。

## Training

默认训练配置偏向高性能：不加载 VGG perceptual loss，主要使用 pixel、frequency、SSIM 损失。

```bash
python train.py \
  --data_root ./data \
  --image_size 256 \
  --batch_size 16 \
  --num_epochs 100 \
  --learning_rate 1e-4
```

常用参数：

```bash
python train.py \
  --data_root ./data \
  --data_layout auto \
  --image_size 256 \
  --batch_size 16 \
  --num_epochs 100 \
  --learning_rate 1e-4 \
  --pixel_weight 1.0 \
  --frequency_weight 0.05 \
  --ssim_weight 0.1 \
  --perceptual_weight 0.0 \
  --display_type lcd_ips \
  --enable_flare \
  --log_dir ./logs \
  --checkpoint_dir ./checkpoints
```

如需启用 VGG 感知损失，将 `--perceptual_weight` 设置为大于 0 的值。首次运行可能需要下载 torchvision 的 VGG16 权重。

### 模块开关

```bash
# 禁用 JPEG
python train.py --data_root ./data --no_jpeg

# 禁用径向畸变
python train.py --data_root ./data --no_distortion

# 使用空域摩尔纹近似
python train.py --data_root ./data --spatial_moire

# 禁用物理 ISP 或残差 ISP
python train.py --data_root ./data --no_physical_isp --no_residual
```

## Evaluation

```bash
python evaluate.py \
  --data_root ./data \
  --checkpoint_path ./checkpoints/best_model.pth \
  --output_dir ./results \
  --image_size 256 \
  --data_layout auto
```

评估脚本会输出：

- 平均 PSNR / SSIM。
- 指标标准差。
- 前若干样本的中间阶段可视化图。
- `metrics.txt` 和 `metrics_distribution.png`。

## Use as a Differentiable Channel

```python
import torch
from models.channel_model import ScreenCameraChannel

channel = ScreenCameraChannel(
    display_type='lcd_ips',
    enable_distortion=True,
    enable_flare=False,
    use_frequency_moire=True,
    use_physical_isp=True,
    use_learned_residual=True,
    enable_jpeg=True,
    image_size=(256, 256),
)

image = torch.rand(4, 3, 256, 256)
output = channel(image, return_intermediates=True)

captured = output.output
intermediates = output.intermediates
```

在水印训练中可以把该模型作为 attack/channel 层插入：

```python
watermarked = encoder(cover_image, message)
attacked = channel(watermarked).output
decoded = decoder(attacked)
```

## Visualization

```python
from utils.visualization import visualize_intermediates

output = channel(image, return_intermediates=True)
visualize_intermediates(output.intermediates, save_path='intermediates.png')
```

中间结果 key 通常包括：

- `after_display`
- `after_geometric`
- `after_optical`
- `after_moire`
- `after_sensor`
- `after_isp`
- `after_jpeg`，仅当启用 JPEG 时存在

## Validation Commands

开发或修改后建议运行：

```bash
python -m compileall .
python quick_start.py
```

可选 JPEG 小测试：

```bash
python -c "import torch; from models.jpeg_model import DifferentiableJPEG; m=DifferentiableJPEG(); x=torch.rand(2,3,130,131,requires_grad=True); y=m(x); print(y.shape); y.mean().backward(); print(x.grad is not None)"
```

## Notes

- 输入和输出张量默认形状为 `[B, 3, H, W]`，数值范围为 `[0, 1]`。
- 训练态会启用随机噪声，评估态会关闭传感器随机噪声以保持结果稳定。
- 默认 `--perceptual_weight 0.0` 不会加载 VGG，适合快速训练和离线环境。
- JPEG 模块为可微近似，不是字节级完全一致的 libjpeg 编码器。
- 旧 checkpoint 可能无法完全兼容当前优化后的模块参数结构。

## License

MIT License

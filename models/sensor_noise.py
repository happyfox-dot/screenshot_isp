"""
Sensor noise module: Poisson-Gaussian, dark current, and fixed pattern noise.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class PoissonGaussianNoise(nn.Module):
    """
    Signal-dependent shot noise plus signal-independent read noise.
    """
    def __init__(
        self,
        alpha_range: Tuple[float, float] = (0.001, 0.05),
        beta_range: Tuple[float, float] = (0.0001, 0.005),
    ):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.log(torch.tensor(0.01)))
        self.log_beta = nn.Parameter(torch.log(torch.tensor(0.001)))
        self.alpha_range = alpha_range
        self.beta_range = beta_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        alpha = torch.clamp(torch.exp(self.log_alpha), self.alpha_range[0], self.alpha_range[1])
        beta = torch.clamp(torch.exp(self.log_beta), self.beta_range[0], self.beta_range[1])

        poisson_std = torch.sqrt(alpha * x.clamp_min(0) + 1e-8)
        gaussian_std = torch.sqrt(beta)
        return x + torch.randn_like(x) * poisson_std + torch.randn_like(x) * gaussian_std


class DarkCurrentNoise(nn.Module):
    """
    Fast Gaussian approximation of thermal dark-current noise.
    """
    def __init__(self):
        super().__init__()
        self.dark_current_rate = nn.Parameter(torch.tensor(0.0005))
        self.exposure_time = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        rate = torch.abs(self.dark_current_rate)
        exposure = torch.abs(self.exposure_time)
        mean = rate * exposure
        std = torch.sqrt(mean + 1e-8)
        return x + (mean + torch.randn_like(x) * std) / 255.0


class FixedPatternNoise(nn.Module):
    """
    Multiplicative pixel-response non-uniformity.
    """
    def __init__(self, image_size: Tuple[int, int] = (256, 256)):
        super().__init__()
        self.image_size = image_size
        self.fpn_pattern = nn.Parameter(torch.randn(1, 1, *image_size) * 0.01)
        self.fpn_strength = nn.Parameter(torch.tensor(-4.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        strength = torch.sigmoid(self.fpn_strength) * 0.05
        if x.shape[-2:] != self.image_size:
            fpn = F.interpolate(
                self.fpn_pattern,
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        else:
            fpn = self.fpn_pattern

        return x * (1 + strength * fpn)


class SensorNoise(nn.Module):
    """
    Full sensor noise module.
    """
    def __init__(
        self,
        alpha_range: Tuple[float, float] = (0.001, 0.05),
        beta_range: Tuple[float, float] = (0.0001, 0.005),
        enable_dark_current: bool = True,
        enable_fpn: bool = True,
        image_size: Tuple[int, int] = (256, 256),
    ):
        super().__init__()
        self.poisson_gaussian = PoissonGaussianNoise(alpha_range, beta_range)
        self.dark_current = DarkCurrentNoise() if enable_dark_current else None
        self.fpn = FixedPatternNoise(image_size) if enable_fpn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.poisson_gaussian(x)
        if self.dark_current is not None:
            out = self.dark_current(out)
        if self.fpn is not None:
            out = self.fpn(out)
        return torch.clamp(out, 0, 1)

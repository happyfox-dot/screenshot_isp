"""
Moire pattern simulation for screen-camera capture.
"""
import math
import torch
import torch.nn as nn


class FrequencyDomainMoire(nn.Module):
    """
    Frequency-domain sensor low-pass / aliasing approximation.
    """
    def __init__(self):
        super().__init__()
        self.freq_ratio = nn.Parameter(torch.tensor(0.85))
        self.antialias_strength = nn.Parameter(torch.tensor(0.5))

    def _create_lowpass_mask(self, H: int, W: int, cutoff_ratio: torch.Tensor) -> torch.Tensor:
        device = self.freq_ratio.device
        u = torch.arange(H, dtype=torch.float32, device=device) - H // 2
        v = torch.arange(W, dtype=torch.float32, device=device) - W // 2
        grid_u, grid_v = torch.meshgrid(u, v, indexing='ij')
        freq = torch.sqrt((grid_u / H).square() + (grid_v / W).square())

        cutoff = cutoff_ratio * 0.5
        transition = torch.clamp(cutoff * 0.12, min=0.01)
        return torch.sigmoid((cutoff - freq) / transition)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        freq_ratio = torch.sigmoid(self.freq_ratio) * 0.35 + 0.55

        spectrum = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
        mask = self._create_lowpass_mask(H, W, freq_ratio).unsqueeze(0).unsqueeze(0)

        antialias = torch.sigmoid(self.antialias_strength)
        mask = mask * antialias + (1 - antialias)
        filtered = spectrum * mask

        out = torch.fft.ifft2(torch.fft.ifftshift(filtered, dim=(-2, -1))).real
        return torch.clamp(out, 0, 1)


class SpatialDomainMoire(nn.Module):
    """
    Tensorized spatial-domain beat-pattern approximation.
    """
    def __init__(self):
        super().__init__()
        self.screen_ppi = nn.Parameter(torch.tensor(150.0))
        self.sensor_ppi = nn.Parameter(torch.tensor(800.0))
        self.distance = nn.Parameter(torch.tensor(50.0))
        self.pattern_angle = nn.Parameter(torch.tensor(0.15))
        self.pattern_strength = nn.Parameter(torch.tensor(-3.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        device = x.device

        screen_ppi = torch.clamp(torch.abs(self.screen_ppi), 50.0, 600.0)
        sensor_ppi = torch.clamp(torch.abs(self.sensor_ppi), 100.0, 1800.0)
        distance = torch.clamp(torch.abs(self.distance), 10.0, 250.0)

        beat = torch.clamp(sensor_ppi / screen_ppi * 0.45 * (50.0 / distance), 1.0, 18.0)
        angle = self.pattern_angle

        y = torch.linspace(-1, 1, H, device=device)
        x_coords = torch.linspace(-1, 1, W, device=device)
        grid_y, grid_x = torch.meshgrid(y, x_coords, indexing='ij')

        dir_x = torch.cos(angle) * grid_x + torch.sin(angle) * grid_y
        dir_y = -torch.sin(angle) * grid_x + torch.cos(angle) * grid_y
        pattern = torch.sin(math.pi * beat * dir_x) * torch.sin(math.pi * beat * 1.07 * dir_y)
        pattern = pattern.unsqueeze(0).unsqueeze(0).expand(B, C, -1, -1)

        strength = torch.sigmoid(self.pattern_strength) * 0.12
        local_contrast = x - x.mean(dim=(-2, -1), keepdim=True)
        return torch.clamp(x + strength * pattern * (0.35 + local_contrast.abs()), 0, 1)


class MoireModel(nn.Module):
    """
    Full moire module. The selected path is honored for training throughput.
    """
    def __init__(self, use_frequency_domain: bool = True):
        super().__init__()
        self.use_frequency_domain = use_frequency_domain
        self.freq_moire = FrequencyDomainMoire()
        self.spatial_moire = SpatialDomainMoire()

        self.post_process = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Sigmoid(),
        )
        self.post_weight = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_frequency_domain:
            base = self.freq_moire(x)
        else:
            base = self.spatial_moire(x)

        post_weight = torch.sigmoid(self.post_weight) * 0.25
        residual = self.post_process(base)
        return torch.clamp(base + post_weight * (residual - base), 0, 1)

"""
Optical degradation module: defocus blur, chromatic aberration, and flare.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DefocusBlur(nn.Module):
    """
    Learnable separable Gaussian defocus blur.

    A fixed maximum kernel avoids Python-side `.item()` synchronization during
    training while keeping sigma differentiable.
    """
    def __init__(self, max_kernel_size: int = 31, max_sigma: float = 3.0):
        super().__init__()
        self.max_kernel_size = max_kernel_size if max_kernel_size % 2 == 1 else max_kernel_size + 1
        self.max_sigma = max_sigma
        self.blur_sigma = nn.Parameter(torch.tensor(1.5))

        radius = self.max_kernel_size // 2
        self.register_buffer(
            'coords',
            torch.arange(-radius, radius + 1, dtype=torch.float32)
        )

    def _create_gaussian_kernel_1d(self, device: torch.device) -> torch.Tensor:
        sigma = torch.clamp(torch.abs(self.blur_sigma) + 0.1, 0.1, self.max_sigma)
        coords = self.coords.to(device)
        kernel = torch.exp(-0.5 * (coords / sigma).square())
        return kernel / (kernel.sum() + 1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, C, _, _ = x.shape
        kernel = self._create_gaussian_kernel_1d(x.device)
        padding = self.max_kernel_size // 2

        kernel_x = kernel.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        kernel_y = kernel.view(1, 1, -1, 1).expand(C, 1, -1, 1)

        out = F.conv2d(x, kernel_x, padding=(0, padding), groups=C)
        out = F.conv2d(out, kernel_y, padding=(padding, 0), groups=C)
        return out


class ChromaticAberration(nn.Module):
    """
    Sub-pixel R/B channel shifts relative to the green channel.
    """
    def __init__(self, max_shift: float = 1.5):
        super().__init__()
        self.max_shift = max_shift
        self.shift_r = nn.Parameter(torch.tensor([0.0, 0.0]))
        self.shift_b = nn.Parameter(torch.tensor([0.0, 0.0]))

    def _shift_channel(self, channel: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        B, _, H, W = channel.shape
        shift = torch.tanh(shift) * self.max_shift

        theta = torch.zeros(B, 2, 3, dtype=channel.dtype, device=channel.device)
        theta[:, 0, 0] = 1
        theta[:, 1, 1] = 1
        theta[:, 0, 2] = shift[0] / max(W - 1, 1) * 2
        theta[:, 1, 2] = shift[1] / max(H - 1, 1) * 2

        grid = F.affine_grid(theta, channel.size(), align_corners=True)
        return F.grid_sample(
            channel, grid, mode='bilinear', padding_mode='border', align_corners=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r_channel = x[:, 0:1]
        g_channel = x[:, 1:2]
        b_channel = x[:, 2:3]

        r_shifted = self._shift_channel(r_channel, self.shift_r)
        b_shifted = self._shift_channel(b_channel, self.shift_b)
        return torch.cat([r_shifted, g_channel, b_shifted], dim=1)


class LensFlare(nn.Module):
    """
    Lightweight radial flare overlay for strong highlight reflections.
    """
    def __init__(self):
        super().__init__()
        self.flare_intensity = nn.Parameter(torch.tensor(-8.0))
        self.register_buffer('flare_position', torch.tensor([0.5, 0.5]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        device = x.device
        intensity = torch.sigmoid(self.flare_intensity) * 0.1

        y = torch.linspace(-1, 1, H, device=device)
        x_coords = torch.linspace(-1, 1, W, device=device)
        grid_y, grid_x = torch.meshgrid(y, x_coords, indexing='ij')

        cx, cy = self.flare_position[0], self.flare_position[1]
        radius = torch.sqrt((grid_x - cx).square() + (grid_y - cy).square())
        flare = torch.exp(-radius * 3) * intensity
        flare = flare.unsqueeze(0).unsqueeze(0).expand(B, C, -1, -1)
        return x + flare


class OpticalDegradation(nn.Module):
    """
    Full optical degradation pipeline.
    """
    def __init__(
        self,
        max_blur_sigma: float = 3.0,
        max_chromatic_shift: float = 1.5,
        enable_flare: bool = False,
    ):
        super().__init__()
        self.defocus = DefocusBlur(max_sigma=max_blur_sigma)
        self.chromatic = ChromaticAberration(max_chromatic_shift)
        self.flare = LensFlare() if enable_flare else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.defocus(x)
        out = self.chromatic(out)
        if self.flare is not None:
            out = self.flare(out)
        return torch.clamp(out, 0, 1)

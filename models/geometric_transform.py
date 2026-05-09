"""
Geometric transform module for perspective warp and lens distortion.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class PerspectiveTransform(nn.Module):
    """
    Differentiable perspective transform driven by learnable corner offsets.

    The homography is solved in normalized grid_sample coordinates so it can be
    applied directly to the sampling grid without extra pixel-space conversion.
    """
    def __init__(self, max_offset: float = 20.0):
        super().__init__()
        self.max_offset = max_offset
        self.corner_offsets = nn.Parameter(torch.zeros(4, 2))

    def get_homography(self, image_size: Tuple[int, int]) -> torch.Tensor:
        H, W = image_size
        device = self.corner_offsets.device

        src_points = torch.tensor([
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
        ], dtype=torch.float32, device=device)

        offsets = torch.tanh(self.corner_offsets) * self.max_offset
        pixel_to_norm = torch.tensor([
            2.0 / max(W - 1, 1),
            2.0 / max(H - 1, 1),
        ], dtype=torch.float32, device=device)
        dst_points = src_points + offsets * pixel_to_norm

        return self._compute_homography_dlt(src_points, dst_points)

    def _compute_homography_dlt(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        rows = []
        for i in range(src.shape[0]):
            x, y = src[i, 0], src[i, 1]
            u, v = dst[i, 0], dst[i, 1]
            one = torch.ones_like(x)
            zero = torch.zeros_like(x)
            rows.append(torch.stack([-x, -y, -one, zero, zero, zero, u * x, u * y, u]))
            rows.append(torch.stack([zero, zero, zero, -x, -y, -one, v * x, v * y, v]))

        A = torch.stack(rows)
        _, _, vh = torch.linalg.svd(A, full_matrices=True)
        H = vh[-1].reshape(3, 3)
        return H / (H[2, 2] + 1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        homography = self.get_homography((H, W))
        grid = self._create_perspective_grid(homography, (H, W), x.device)
        grid = grid.unsqueeze(0).expand(B, -1, -1, -1)
        return F.grid_sample(
            x, grid, mode='bilinear', padding_mode='border', align_corners=True
        )

    def _create_perspective_grid(
        self,
        homography: torch.Tensor,
        size: Tuple[int, int],
        device: torch.device,
    ) -> torch.Tensor:
        H_size, W_size = size
        y_coords = torch.linspace(-1, 1, H_size, device=device)
        x_coords = torch.linspace(-1, 1, W_size, device=device)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')

        ones = torch.ones_like(grid_x)
        grid_homogeneous = torch.stack([grid_x, grid_y, ones], dim=-1)

        # grid_sample requires output coordinates mapped back to input coords.
        inv_h = torch.linalg.inv(homography)
        grid_flat = grid_homogeneous.reshape(-1, 3).T
        transformed = inv_h @ grid_flat
        transformed = transformed / (transformed[2:3, :] + 1e-8)

        return transformed[:2, :].T.reshape(H_size, W_size, 2)


class RadialDistortion(nn.Module):
    """
    Brown-Conrady radial distortion in normalized coordinates.
    """
    def __init__(self):
        super().__init__()
        self.k1 = nn.Parameter(torch.tensor(0.0))
        self.k2 = nn.Parameter(torch.tensor(0.0))
        self.k3 = nn.Parameter(torch.tensor(0.0))
        self.cx = nn.Parameter(torch.tensor(0.0))
        self.cy = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        device = x.device

        y_coords = torch.linspace(-1, 1, H, device=device)
        x_coords = torch.linspace(-1, 1, W, device=device)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')

        dx = grid_x - self.cx
        dy = grid_y - self.cy
        r2 = dx.square() + dy.square()
        distortion = 1 + self.k1 * r2 + self.k2 * r2.square() + self.k3 * r2.pow(3)

        distorted_x = dx * distortion + self.cx
        distorted_y = dy * distortion + self.cy
        grid = torch.stack([distorted_x, distorted_y], dim=-1)
        grid = grid.unsqueeze(0).expand(B, -1, -1, -1)

        return F.grid_sample(
            x, grid, mode='bilinear', padding_mode='border', align_corners=True
        )


class GeometricTransform(nn.Module):
    """
    Full geometric transform: perspective warp followed by optional distortion.
    """
    def __init__(
        self,
        max_perspective_offset: float = 20.0,
        enable_distortion: bool = True,
    ):
        super().__init__()
        self.perspective = PerspectiveTransform(max_perspective_offset)
        self.enable_distortion = enable_distortion
        if enable_distortion:
            self.distortion = RadialDistortion()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.perspective(x)
        if self.enable_distortion:
            out = self.distortion(out)
        return out

"""
Differentiable JPEG approximation with vectorized 8x8 block DCT.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class DifferentiableJPEG(nn.Module):
    """
    JPEG-like compression using RGB->YCbCr, 4:2:0 chroma subsampling,
    8x8 block DCT, quality-scaled quantization, and straight-through rounding.
    """
    def __init__(
        self,
        quality_range: Tuple[int, int] = (50, 100),
        block_size: int = 8,
    ):
        super().__init__()
        if block_size != 8:
            raise ValueError('DifferentiableJPEG currently supports block_size=8 only.')

        self.quality_range = quality_range
        self.block_size = block_size
        self.log_quality = nn.Parameter(torch.log(torch.tensor(80.0)))

        self.register_buffer('std_lum_quant', torch.tensor([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ], dtype=torch.float32))

        self.register_buffer('std_chr_quant', torch.tensor([
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
        ], dtype=torch.float32))

        self.register_buffer('dct_matrix', self._build_dct_matrix(block_size))

    def _build_dct_matrix(self, n: int) -> torch.Tensor:
        k = torch.arange(n, dtype=torch.float32).view(n, 1)
        i = torch.arange(n, dtype=torch.float32).view(1, n)
        matrix = torch.cos(math.pi / n * (i + 0.5) * k)
        matrix[0, :] *= math.sqrt(1.0 / n)
        matrix[1:, :] *= math.sqrt(2.0 / n)
        return matrix

    def _rgb_to_ycbcr(self, x: torch.Tensor) -> torch.Tensor:
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
        return torch.cat([y, cb, cr], dim=1)

    def _ycbcr_to_rgb(self, x: torch.Tensor) -> torch.Tensor:
        y = x[:, 0:1]
        cb = x[:, 1:2] - 0.5
        cr = x[:, 2:3] - 0.5
        r = y + 1.402 * cr
        g = y - 0.344136 * cb - 0.714136 * cr
        b = y + 1.772 * cb
        return torch.cat([r, g, b], dim=1)

    def _pad_to_block(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        _, _, H, W = x.shape
        pad_h = (self.block_size - H % self.block_size) % self.block_size
        pad_w = (self.block_size - W % self.block_size) % self.block_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        return x, pad_h, pad_w

    def _image_to_blocks(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        bs = self.block_size
        return (
            x.reshape(B, C, H // bs, bs, W // bs, bs)
             .permute(0, 1, 2, 4, 3, 5)
             .contiguous()
        )

    def _blocks_to_image(self, blocks: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, C, h_blocks, w_blocks, _, _ = blocks.shape
        bs = self.block_size
        return (
            blocks.permute(0, 1, 2, 4, 3, 5)
                  .contiguous()
                  .reshape(B, C, h_blocks * bs, w_blocks * bs)[:, :, :H, :W]
        )

    def _dct_2d(self, blocks: torch.Tensor) -> torch.Tensor:
        dct = self.dct_matrix.to(blocks.device, blocks.dtype)
        return torch.matmul(torch.matmul(dct, blocks), dct.T)

    def _idct_2d(self, blocks: torch.Tensor) -> torch.Tensor:
        dct = self.dct_matrix.to(blocks.device, blocks.dtype)
        return torch.matmul(torch.matmul(dct.T, blocks), dct)

    def _quant_tables(self) -> Tuple[torch.Tensor, torch.Tensor]:
        quality = torch.clamp(
            torch.exp(self.log_quality),
            self.quality_range[0],
            self.quality_range[1],
        )
        scale = torch.where(quality < 50, 5000.0 / quality, 200.0 - 2.0 * quality)
        lum = torch.clamp((self.std_lum_quant * scale + 50.0) / 100.0, 1.0, 255.0)
        chroma = torch.clamp((self.std_chr_quant * scale + 50.0) / 100.0, 1.0, 255.0)
        return lum, chroma

    def _soft_quantize(self, x: torch.Tensor, quant_table: torch.Tensor) -> torch.Tensor:
        quant_table = quant_table.view(1, 1, 1, 1, self.block_size, self.block_size)
        hard = torch.round(x / quant_table) * quant_table
        if self.training:
            return x + (hard - x).detach()
        return hard

    def _jpeg_channel(self, x: torch.Tensor, quant_table: torch.Tensor) -> torch.Tensor:
        orig_h, orig_w = x.shape[-2:]
        x, _, _ = self._pad_to_block(x)
        _, _, H, W = x.shape

        centered = x * 255.0 - 128.0
        blocks = self._image_to_blocks(centered)
        coeffs = self._dct_2d(blocks)
        coeffs = self._soft_quantize(coeffs, quant_table)
        recon = self._idct_2d(coeffs)
        recon = self._blocks_to_image(recon, H, W)
        recon = (recon + 128.0) / 255.0
        return recon[:, :, :orig_h, :orig_w]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H_orig, W_orig = x.shape
        if C != 3:
            raise ValueError('DifferentiableJPEG expects RGB input with 3 channels.')

        x, pad_h, pad_w = self._pad_to_block(x)
        _, _, H, W = x.shape

        lum_quant, chr_quant = self._quant_tables()
        ycbcr = self._rgb_to_ycbcr(x)
        y = ycbcr[:, 0:1]
        cb = ycbcr[:, 1:2]
        cr = ycbcr[:, 2:3]

        y = self._jpeg_channel(y, lum_quant)
        cb_down = F.avg_pool2d(cb, kernel_size=2, stride=2)
        cr_down = F.avg_pool2d(cr, kernel_size=2, stride=2)
        cb = self._jpeg_channel(cb_down, chr_quant)
        cr = self._jpeg_channel(cr_down, chr_quant)
        cb = F.interpolate(cb, size=(H, W), mode='bilinear', align_corners=False)
        cr = F.interpolate(cr, size=(H, W), mode='bilinear', align_corners=False)

        out = self._ycbcr_to_rgb(torch.cat([y, cb, cr], dim=1))
        if pad_h or pad_w:
            out = out[:, :, :H_orig, :W_orig]
        return torch.clamp(out, 0, 1)

"""
Data augmentation transforms.
"""
import random
from io import BytesIO
from typing import List, Tuple

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
from PIL import Image


class PairTransform:
    """
    Apply the same random transform pipeline to a paired image sample.
    """
    def __init__(self, transforms: List):
        self.transforms = transforms

    def __call__(self, img1, img2):
        seed = random.randint(0, 2**32)

        random.seed(seed)
        torch.manual_seed(seed)
        img1 = self.transforms(img1)

        random.seed(seed)
        torch.manual_seed(seed)
        img2 = self.transforms(img2)

        return img1, img2


class RandomGaussianBlur:
    """Random Gaussian blur."""
    def __init__(self, kernel_size_range=(3, 7), sigma_range=(0.1, 2.0)):
        self.kernel_size_range = kernel_size_range
        self.sigma_range = sigma_range

    def __call__(self, img):
        kernel_size = random.choice(range(self.kernel_size_range[0], self.kernel_size_range[1] + 1, 2))
        sigma = random.uniform(self.sigma_range[0], self.sigma_range[1])
        return F.gaussian_blur(img, kernel_size, sigma)


class RandomJPEGCompression:
    """Random JPEG compression for PIL images or tensors."""
    def __init__(self, quality_range=(50, 95)):
        self.quality_range = quality_range

    def __call__(self, img):
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        was_tensor = isinstance(img, torch.Tensor)
        pil_img = F.to_pil_image(img) if was_tensor else img

        buffer = BytesIO()
        pil_img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        out = Image.open(buffer).convert(pil_img.mode)
        return F.to_tensor(out) if was_tensor else out


class RandomNoise:
    """Random image noise for tensor images."""
    def __init__(self, noise_type='gaussian', sigma_range=(0.01, 0.1)):
        self.noise_type = noise_type
        self.sigma_range = sigma_range

    def __call__(self, img):
        if self.noise_type == 'gaussian':
            sigma = random.uniform(self.sigma_range[0], self.sigma_range[1])
            noise = torch.randn_like(img) * sigma
            return torch.clamp(img + noise, 0, 1)
        if self.noise_type == 'poisson':
            return torch.clamp(torch.poisson(img * 255) / 255, 0, 1)
        return img


def get_train_transforms(image_size: Tuple[int, int] = (256, 256)):
    """Training transforms for generic single-image use."""
    return T.Compose([
        T.Resize(image_size),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
        ),
        T.ToTensor(),
    ])


def get_val_transforms(image_size: Tuple[int, int] = (256, 256)):
    """Validation transforms."""
    return T.Compose([
        T.Resize(image_size),
        T.ToTensor(),
    ])

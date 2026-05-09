"""
可视化工具
"""
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """将tensor转换为numpy数组"""
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    return tensor.cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def visualize_intermediates(intermediates: Dict[str, torch.Tensor],
                            save_path: Path):
    """
    可视化信道模型的中间结果
    """
    n_images = len(intermediates) + 1  # +1 for input
    
    fig, axes = plt.subplots(1, n_images, figsize=(4 * n_images, 4))
    
    if n_images == 1:
        axes = [axes]
    
    # 显示各阶段结果
    for idx, (name, img_tensor) in enumerate(intermediates.items()):
        img = tensor_to_numpy(img_tensor)
        axes[idx].imshow(img)
        axes[idx].set_title(name.replace('_', ' ').title())
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_comparison(original: torch.Tensor,
                         simulated: torch.Tensor,
                         real: torch.Tensor = None,
                         save_path: Path = None):
    """
    可视化对比：原始图像、模拟拍摄图像、真实拍摄图像
    """
    n_cols = 3 if real is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    
    axes[0].imshow(tensor_to_numpy(original))
    axes[0].set_title('Original (Screen)')
    axes[0].axis('off')
    
    axes[1].imshow(tensor_to_numpy(simulated))
    axes[1].set_title('Simulated (Channel Model)')
    axes[1].axis('off')
    
    if real is not None:
        axes[2].imshow(tensor_to_numpy(real))
        axes[2].set_title('Real (Camera)')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
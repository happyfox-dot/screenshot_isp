"""
评估脚本
"""
import argparse
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from models.channel_model import ScreenCameraChannel
from data.dataset import ScreenCameraDataset
from utils.metrics import calculate_metrics
from utils.visualization import visualize_intermediates


def evaluate(args):
    """评估模型"""
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    model = ScreenCameraChannel(
        image_size=(args.image_size, args.image_size)
    ).to(device)
    
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 创建数据集
    dataset = ScreenCameraDataset(
        data_root=args.data_root,
        split='test',
        image_size=(args.image_size, args.image_size),
        augment=False,
        layout=args.data_layout
    )
    
    # 评估
    all_metrics = []
    
    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc='Evaluating'):
            sample = dataset[i]
            screen_img = sample['screen'].unsqueeze(0).to(device)
            camera_img = sample['camera'].unsqueeze(0).to(device)
            
            # 前向传播
            output = model(screen_img, return_intermediates=True)
            pred_img = output.output
            
            # 计算指标
            metrics = calculate_metrics(pred_img, camera_img)
            all_metrics.append(metrics)
            
            # 可视化（保存前几个样本）
            if i < args.num_visualize:
                visualize_intermediates(
                    output.intermediates,
                    save_path=output_dir / f'sample_{i}.png'
                )
    
    # 计算平均指标
    avg_metrics = {
        k: np.mean([m[k] for m in all_metrics])
        for k in all_metrics[0].keys()
    }
    
    std_metrics = {
        k: np.std([m[k] for m in all_metrics])
        for k in all_metrics[0].keys()
    }
    
    # 打印结果
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    for k in avg_metrics:
        print(f"{k}: {avg_metrics[k]:.4f} ± {std_metrics[k]:.4f}")
    print("="*50)
    
    # 保存结果
    if args.output_dir:
        
        # 保存指标
        with open(output_dir / 'metrics.txt', 'w') as f:
            for k in avg_metrics:
                f.write(f"{k}: {avg_metrics[k]:.4f} ± {std_metrics[k]:.4f}\n")
        
        # 绘制指标分布图
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        psnr_values = [m['psnr'] for m in all_metrics]
        ssim_values = [m['ssim'] for m in all_metrics]
        
        axes[0].hist(psnr_values, bins=30, edgecolor='black')
        axes[0].set_xlabel('PSNR (dB)')
        axes[0].set_ylabel('Count')
        axes[0].set_title(f'PSNR Distribution (Mean: {avg_metrics["psnr"]:.2f})')
        
        axes[1].hist(ssim_values, bins=30, edgecolor='black')
        axes[1].set_xlabel('SSIM')
        axes[1].set_ylabel('Count')
        axes[1].set_title(f'SSIM Distribution (Mean: {avg_metrics["ssim"]:.4f})')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'metrics_distribution.png')
        plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Screen-Camera Channel Model')
    
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to test dataset')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Output directory for results')
    parser.add_argument('--image_size', type=int, default=256,
                        help='Input image size')
    parser.add_argument('--num_visualize', type=int, default=10,
                        help='Number of samples to visualize')
    parser.add_argument('--data_layout', type=str, default='auto',
                        choices=['auto', 'flat', 'split'],
                        help='Dataset layout: auto, flat, or split')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    evaluate(args)

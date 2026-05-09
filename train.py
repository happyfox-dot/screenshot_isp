"""
训练脚本
"""
import os
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from config import ChannelModelConfig, TrainingConfig
from models.channel_model import ScreenCameraChannel
from losses.channel_loss import ChannelLoss
from data.dataset import create_dataloaders
from utils.metrics import calculate_metrics


def train(args):
    """主训练函数"""
    
    # 配置
    channel_config = ChannelModelConfig()
    train_config = TrainingConfig()
    
    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建模型
    model = ScreenCameraChannel(
        display_type=args.display_type,
        enable_distortion=not args.no_distortion,
        enable_flare=args.enable_flare,
        use_frequency_moire=not args.spatial_moire,
        use_physical_isp=not args.no_physical_isp,
        use_learned_residual=not args.no_residual,
        enable_jpeg=not args.no_jpeg,
        image_size=(args.image_size, args.image_size)
    ).to(device)
    
    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    print("Parameters per module:")
    for name, count in model.get_trainable_params().items():
        print(f"  {name}: {count:,}")
    
    # 损失函数
    criterion = ChannelLoss(
        pixel_weight=args.pixel_weight,
        perceptual_weight=args.perceptual_weight,
        frequency_weight=args.frequency_weight,
        ssim_weight=args.ssim_weight
    ).to(device)
    
    # 优化器
    optimizer = Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=train_config.weight_decay
    )
    
    # 学习率调度器
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs,
        eta_min=args.learning_rate * 0.01
    )
    
    # 数据加载器
    train_loader, val_loader = create_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
        num_workers=args.num_workers,
        layout=args.data_layout
    )
    
    # TensorBoard
    log_dir = Path(args.log_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter(log_dir)
    
    # 检查点目录
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # 训练循环
    best_val_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        # 训练阶段
        model.train()
        train_losses = []
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.num_epochs}')
        for batch in pbar:
            screen_imgs = batch['screen'].to(device)
            camera_imgs = batch['camera'].to(device)
            
            # 前向传播
            output = model(screen_imgs)
            pred_imgs = output.output
            
            # 计算损失
            losses = criterion(pred_imgs, camera_imgs)
            
            # 反向传播
            optimizer.zero_grad()
            losses['total'].backward()
            
            # 梯度裁剪
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 记录损失
            train_losses.append({k: v.item() for k, v in losses.items()})
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'pixel': f"{losses['pixel'].item():.4f}"
            })
        
        # 计算平均训练损失
        avg_train_loss = {
            k: np.mean([l[k] for l in train_losses])
            for k in train_losses[0].keys()
        }
        
        # 记录到TensorBoard
        for k, v in avg_train_loss.items():
            writer.add_scalar(f'Loss/train/{k}', v, epoch)
        
        # 更新学习率
        scheduler.step()
        writer.add_scalar('LR', scheduler.get_last_lr()[0], epoch)
        
        # 验证阶段
        if (epoch + 1) % args.val_interval == 0:
            model.eval()
            val_losses = []
            val_metrics = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc='Validation'):
                    screen_imgs = batch['screen'].to(device)
                    camera_imgs = batch['camera'].to(device)
                    
                    output = model(screen_imgs)
                    pred_imgs = output.output
                    
                    losses = criterion(pred_imgs, camera_imgs)
                    metrics = calculate_metrics(pred_imgs, camera_imgs)
                    
                    val_losses.append({k: v.item() for k, v in losses.items()})
                    val_metrics.append(metrics)
            
            # 计算平均验证损失和指标
            avg_val_loss = {
                k: np.mean([l[k] for l in val_losses])
                for k in val_losses[0].keys()
            }
            avg_val_metrics = {
                k: np.mean([m[k] for m in val_metrics])
                for k in val_metrics[0].keys()
            }
            
            # 记录到TensorBoard
            for k, v in avg_val_loss.items():
                writer.add_scalar(f'Loss/val/{k}', v, epoch)
            for k, v in avg_val_metrics.items():
                writer.add_scalar(f'Metrics/{k}', v, epoch)
            
            # 保存最佳模型
            if avg_val_loss['total'] < best_val_loss:
                best_val_loss = avg_val_loss['total']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': best_val_loss
                }, checkpoint_dir / 'best_model.pth')
                print(f"Saved best model with loss: {best_val_loss:.4f}")
            
            print(f"\nValidation - Loss: {avg_val_loss['total']:.4f}, "
                  f"PSNR: {avg_val_metrics['psnr']:.2f}, "
                  f"SSIM: {avg_val_metrics['ssim']:.4f}")
        
        # 定期保存检查点
        if (epoch + 1) % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_train_loss['total']
            }, checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pth')
    
    writer.close()
    print("Training completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Screen-Camera Channel Model')
    
    # 数据参数
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to paired dataset')
    parser.add_argument('--image_size', type=int, default=256,
                        help='Input image size')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--data_layout', type=str, default='auto',
                        choices=['auto', 'flat', 'split'],
                        help='Dataset layout: auto, flat, or split')
    
    # 模型参数
    parser.add_argument('--display_type', type=str, default='lcd_ips',
                        choices=['lcd_ips', 'lcd_va', 'oled', 'mini_led', 'lcd_tn'],
                        help='Display type')
    parser.add_argument('--no_distortion', action='store_true',
                        help='Disable radial distortion')
    parser.add_argument('--enable_flare', action='store_true',
                        help='Enable lens flare')
    parser.add_argument('--spatial_moire', action='store_true',
                        help='Use spatial domain moire instead of frequency domain')
    parser.add_argument('--no_physical_isp', action='store_true',
                        help='Disable physical ISP components')
    parser.add_argument('--no_residual', action='store_true',
                        help='Disable learned residual in ISP')
    parser.add_argument('--no_jpeg', action='store_true',
                        help='Disable JPEG compression')
    
    # 训练参数
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--pixel_weight', type=float, default=1.0,
                        help='Pixel loss weight')
    parser.add_argument('--perceptual_weight', type=float, default=0.0,
                        help='Perceptual loss weight (0 disables VGG loading)')
    parser.add_argument('--frequency_weight', type=float, default=0.05,
                        help='Frequency loss weight')
    parser.add_argument('--ssim_weight', type=float, default=0.1,
                        help='SSIM loss weight')
    parser.add_argument('--val_interval', type=int, default=5,
                        help='Validation interval (epochs)')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='Checkpoint save interval (epochs)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    
    # 日志参数
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='TensorBoard log directory')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Checkpoint directory')
    
    args = parser.parse_args()
    train(args)

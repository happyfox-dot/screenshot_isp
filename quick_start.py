"""
快速开始脚本
用于验证代码是否正常工作
"""
import torch
from models.channel_model import ScreenCameraChannel

def main():
    print("="*50)
    print("Screen-Camera Channel Model - Quick Start")
    print("="*50)
    
    # 1. 创建模型
    print("\n1. Creating model...")
    model = ScreenCameraChannel(
        display_type='lcd_ips',
        enable_distortion=True,
        enable_flare=False,
        use_frequency_moire=True,
        use_physical_isp=True,
        use_learned_residual=True,
        enable_jpeg=False,  # 简化，先不启用JPEG
        image_size=(256, 256)
    )
    
    # 打印参数数量
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total trainable parameters: {total_params:,}")
    
    # 2. 创建测试输入
    print("\n2. Creating test input...")
    batch_size = 4
    test_input = torch.rand(batch_size, 3, 256, 256)
    print(f"   Input shape: {test_input.shape}")
    print(f"   Input range: [{test_input.min():.3f}, {test_input.max():.3f}]")
    
    # 3. 前向传播
    print("\n3. Running forward pass...")
    model.eval()
    with torch.no_grad():
        output = model(test_input, return_intermediates=True)
    
    print(f"   Output shape: {output.output.shape}")
    print(f"   Output range: [{output.output.min():.3f}, {output.output.max():.3f}]")
    print(f"   Intermediate results: {list(output.intermediates.keys())}")
    
    # 4. 测试反向传播
    print("\n4. Testing backward pass...")
    model.train()
    output = model(test_input)
    loss = output.output.mean()
    loss.backward()
    print("   Backward pass successful!")
    
    # 5. 测试各模块单独运行
    print("\n5. Testing individual modules...")
    
    # 屏幕显示
    display_out = model.display(test_input)
    print(f"   Display output: {display_out.shape}")
    
    # 几何变换
    geo_out = model.geometric(display_out)
    print(f"   Geometric output: {geo_out.shape}")
    
    # 光学退化
    opt_out = model.optical(display_out)
    print(f"   Optical output: {opt_out.shape}")
    
    # 摩尔纹
    moire_out = model.moire(display_out)
    print(f"   Moire output: {moire_out.shape}")
    
    # 传感器噪声
    noise_out = model.sensor_noise(display_out)
    print(f"   Sensor noise output: {noise_out.shape}")
    
    # ISP
    isp_out = model.isp(display_out)
    print(f"   ISP output: {isp_out.shape}")
    
    print("\n" + "="*50)
    print("All tests passed! The model is working correctly.")
    print("="*50)
    
    # 6. 性能测试
    print("\n6. Performance test...")
    import time
    
    # GPU测试（如果可用）
    if torch.cuda.is_available():
        model = model.cuda()
        test_input = test_input.cuda()
        
        # 预热
        for _ in range(3):
            with torch.no_grad():
                _ = model(test_input)
        
        # 计时
        torch.cuda.synchronize()
        start = time.time()
        num_runs = 100
        for _ in range(num_runs):
            with torch.no_grad():
                _ = model(test_input)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        print(f"   GPU inference time: {elapsed/num_runs*1000:.2f} ms per batch")
        print(f"   GPU throughput: {batch_size*num_runs/elapsed:.1f} images/sec")
    else:
        # CPU测试
        start = time.time()
        num_runs = 10
        for _ in range(num_runs):
            with torch.no_grad():
                _ = model(test_input)
        elapsed = time.time() - start
        
        print(f"   CPU inference time: {elapsed/num_runs*1000:.2f} ms per batch")
        print(f"   CPU throughput: {batch_size*num_runs/elapsed:.1f} images/sec")


if __name__ == '__main__':
    main()
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from model.u_mamba import UMambaBot
from datasets.polyp_dataset import create_dataloaders


def test_single_batch():
    """测试单个批次的前向和反向传播"""
    print("测试训练流程...")
    
    # 创建数据加载器（使用重度增强）
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir='./data',
        dataset_name='CVC-ClinicDB',
        image_size=256,
        batch_size=2,
        heavy_augmentation=True,
        num_workers=2
    )
    
    # 创建模型
    model = UMambaBot(in_channels=3, out_channels=1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # 创建优化器和损失函数
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    print(f"\n设备: {device}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"训练集批次: {len(train_loader)}")
    print(f"验证集批次: {len(val_loader)}")
    
    # 测试单个批次
    print("\n测试第一个批次...")
    for batch in train_loader:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        print(f"图像形状: {images.shape}")
        print(f"掩码形状: {masks.shape}")
        
        # 前向传播
        outputs = model(images)
        print(f"输出形状: {outputs.shape}")
        
        # 计算损失
        loss = criterion(outputs, masks)
        print(f"损失值: {loss.item():.4f}")
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print("✅ 前向和反向传播成功！")
        break
    
    # 测试验证
    print("\n测试验证集...")
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            print(f"验证批次 - 图像形状: {images.shape}, 输出形状: {outputs.shape}, 损失: {loss.item():.4f}")
            break
    
    print("\n✅ 所有测试通过！")


if __name__ == "__main__":
    test_single_batch()
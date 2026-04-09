import torch
import torch.nn as nn
from .mbagcn_encoder_decoder import MbaGCNEncoder, MbaGCNDecoder
from .mbagcn_blocks import MbaGCNBlock


class UMambaGCN(nn.Module):
    """优化版U-Mamba-GCN: 解决GPU内存问题的高效医学影像分割模型"""
    
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=32,
        depths=[1, 2, 2, 2],
        state_size=16,
        use_nspl=True,
        use_s3tl=True,
    ):
        super().__init__()
        
        self.encoder = MbaGCNEncoder(
            in_channels, base_channels, depths, state_size, use_nspl, use_s3tl
        )
        
        ch = self.encoder.final_channels
        self.bottleneck = MbaGCNBlock(ch, state_size, use_nspl=use_nspl, use_s3tl=use_s3tl)
        
        # 重用MbaGCNDecoder而不是自定义解码器块
        # 这样可以确保编码器和解码器之间的兼容性
        skip_channels = [base_channels * (2 ** i) for i in range(len(depths))]
        
        self.upsample = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        
        for i in range(1, len(depths)):
            skip_ch = skip_channels[-(i+1)]
            self.upsample.append(nn.ConvTranspose2d(ch, skip_ch, 2, stride=2))
            
            # 使用ConvBlock进行精细化处理
            blocks = nn.ModuleList()
            in_ch = skip_ch * 2  # 因为会与跳跃连接concatenate，所以输入通道是skip_ch*2
            for _ in range(depths[-i]):
                blocks.append(nn.Sequential(
                    nn.Conv2d(in_ch, skip_ch, 3, padding=1),
                    nn.BatchNorm2d(skip_ch),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(skip_ch, skip_ch, 3, padding=1),
                    nn.BatchNorm2d(skip_ch),
                    nn.SiLU(inplace=True),
                ))
                in_ch = skip_ch
            self.decoder_blocks.append(blocks)
            ch = skip_ch
        
        self.output_conv = nn.Conv2d(ch, out_channels, 1)
        
    def forward(self, x, adj=None, temperature=1.0):
        x, encoder_outputs = self.encoder(x, adj, temperature)
        
        x = self.bottleneck(x, adj, None, temperature)
        
        for i, (upsample, blocks) in enumerate(zip(self.upsample, self.decoder_blocks)):
            x = upsample(x)
            skip = encoder_outputs[-(i+2)]
            
            # 确保尺寸匹配
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
            x = torch.cat([x, skip], dim=1)
            
            for block in blocks:
                x = block(x)
        
        return self.output_conv(x)


def create_default_adj(B, H, W, device):
    """创建默认的4邻域邻接矩阵 (用于图像的图结构表示)"""
    # 注意：为了GPU效率，我们不再强制使用密集邻接矩阵
    # 此函数保留是为了向后兼容
    adj = torch.zeros(B, H * W, H * W, device=device)
    
    for b in range(B):
        for i in range(H * W):
            h, w = i // W, i % W
            neighbors = []
            if h > 0:
                neighbors.append((h - 1) * W + w)
            if h < H - 1:
                neighbors.append((h + 1) * W + w)
            if w > 0:
                neighbors.append(h * W + (w - 1))
            if w < W - 1:
                neighbors.append(h * W + (w + 1))
            
            for j in neighbors:
                adj[b, i, j] = 1.0
    
    return adj


def test_model():
    device = torch.device("mps" if torch.backends.mps.is_available() 
                         else "cuda" if torch.cuda.is_available() 
                         else "cpu")
    
    print(f"Testing on device: {device}")
    
    model = UMambaGCN(in_channels=1, out_channels=1, base_channels=16, depths=[1, 1, 1, 1]).to(device)  # 使用较小的模型进行测试
    
    x = torch.randn(1, 1, 32, 32).to(device)  # 使用较小的输入
    adj = create_default_adj(1, 32, 32, device)
    
    with torch.no_grad():
        out = model(x, adj)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    assert out.shape == (1, 1, 32, 32), f"Output shape mismatch: expected (1, 1, 32, 32), got {out.shape}"
    print("Test passed!")


if __name__ == "__main__":
    test_model()
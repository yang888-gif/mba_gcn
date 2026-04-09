import torch
import torch.nn as nn
from .mbagcn_blocks import MbaGCNBlock, ConvBlock


class MbaGCNEncoder(nn.Module):
    """MbaGCN编码器 - 提取多尺度特征，优化GPU内存使用"""
    
    def __init__(
        self,
        in_channels,
        base_channels,
        depths,
        state_size=16,
        use_nspl=True,
        use_s3tl=True,
    ):
        super().__init__()
        
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.SiLU(inplace=True),
        )
        
        self.encoder_blocks = nn.ModuleList()
        self.downsample = nn.ModuleList()
        
        ch = base_channels
        for i, depth in enumerate(depths):
            blocks = nn.ModuleList()
            for _ in range(depth):
                blocks.append(MbaGCNBlock(
                    ch, state_size, use_nspl=use_nspl, use_s3tl=use_s3tl
                ))
            self.encoder_blocks.append(blocks)
            
            if i < len(depths) - 1:
                self.downsample.append(nn.Conv2d(ch, ch * 2, 2, stride=2))
                ch = ch * 2
        
        self.final_channels = ch
        
    def forward(self, x, adj=None, temperature=1.0):
        x = self.input_conv(x)
        h_0 = x
        
        encoder_outputs = []
        for i, blocks in enumerate(self.encoder_blocks):
            for block in blocks:
                x = block(x, adj, h_0, temperature)
            encoder_outputs.append(x)
            if i < len(self.downsample):
                x = self.downsample[i](x)
        
        return x, encoder_outputs


class MbaGCNDecoder(nn.Module):
    """MbaGCN解码器 - 上采样重建分割掩膜，优化GPU内存使用"""
    
    def __init__(
        self,
        in_channels,
        base_channels,
        depths,
        state_size=16,
        use_nspl=True,
        use_s3tl=True,
    ):
        super().__init__()
        
        skip_channels = [base_channels * (2 ** i) for i in range(len(depths))]
        
        self.decoder_blocks = nn.ModuleList()
        self.upsample = nn.ModuleList()
        
        ch = in_channels
        for i in range(1, len(depths)):
            skip_ch = skip_channels[-(i+1)]
            self.upsample.append(nn.ConvTranspose2d(ch, skip_ch, 2, stride=2))
            
            # 优化解码器块，使用ConvBlocks
            blocks = nn.ModuleList()
            in_ch = skip_ch + skip_ch
            for _ in range(depths[-i]):
                blocks.append(ConvBlock(in_ch if _ == 0 else skip_ch, skip_ch))
                in_ch = skip_ch
            self.decoder_blocks.append(blocks)
            ch = skip_ch
        
    def forward(self, x, encoder_outputs, adj=None, temperature=1.0):
        for i, (upsample, blocks) in enumerate(zip(self.upsample, self.decoder_blocks)):
            x = upsample(x)
            
            # 确保跳跃连接尺寸匹配
            skip = encoder_outputs[-(i+2)]
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
            x = torch.cat([x, skip], dim=1)
            
            for block in blocks:
                x = block(x)
        
        return x
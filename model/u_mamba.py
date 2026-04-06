import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MambaConfig, MambaModel


class MambaLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        config = MambaConfig(
            hidden_size=dim,
            state_size=16,
            conv_kernel=4,
            expand=1,
            use_bias=False,
            num_hidden_layers=1,
        )
        self.mamba = MambaModel(config)
        self.dim = dim
        
    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)
        out = self.mamba(inputs_embeds=x_flat)
        return out.last_hidden_state.transpose(1, 2).reshape(B, C, H, W)
    
    def reset_parameters(self):
        """初始化参数"""
        if hasattr(self.mamba, 'reset_parameters'):
            self.mamba.reset_parameters()


class MambaBlock(nn.Module):
    def __init__(self, dim, num_layers=2, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([MambaLayer(dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
    def forward(self, x):
        residual = x
        x = self.conv(x)
        for layer in self.layers:
            x = layer(x)
            x = self.dropout(x)
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x + residual
    
    def reset_parameters(self):
        """初始化参数"""
        for layer in self.layers:
            layer.reset_parameters()
        self.conv.reset_parameters()


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None):
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        
    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        return x
    
    def reset_parameters(self):
        """初始化参数"""
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.bn1.reset_parameters()
        self.bn2.reset_parameters()


class UMambaBot(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=32,
        depths=[1, 2, 2, 2],
        mamba_layers=2,
        dropout=0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depths = depths
        
        self.input_conv = ConvBlock(in_channels, base_channels)
        
        self.encoder_blocks = nn.ModuleList()
        self.downsample = nn.ModuleList()
        ch = base_channels
        for i, depth in enumerate(depths):
            blocks = nn.ModuleList()
            for _ in range(depth):
                blocks.append(ConvBlock(ch, ch))
            self.encoder_blocks.append(blocks)
            if i < len(depths) - 1:
                self.downsample.append(nn.Conv2d(ch, ch * 2, 2, stride=2))
                ch = ch * 2
        
        self.mamba_blocks = nn.ModuleList()
        for _ in range(depths[-1]):
            self.mamba_blocks.append(MambaBlock(ch, mamba_layers, dropout))
        
        skip_channels = [base_channels * (2 ** i) for i in range(len(depths))]
        
        self.decoder_blocks = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i in range(1, len(depths)):
            skip_ch = skip_channels[-(i+1)]
            self.upsample.append(nn.ConvTranspose2d(ch, skip_ch, 2, stride=2))
            blocks = nn.ModuleList()
            in_ch = skip_ch + skip_ch
            for _ in range(depths[-i]):
                blocks.append(ConvBlock(in_ch, skip_ch))
                in_ch = skip_ch
            self.decoder_blocks.append(blocks)
            ch = skip_ch
        
        self.output_conv = nn.Conv2d(ch, out_channels, 1)
        
    def forward(self, x):
        x = self.input_conv(x)
        
        encoder_outputs = []
        for i, blocks in enumerate(self.encoder_blocks):
            for block in blocks:
                x = block(x)
            encoder_outputs.append(x)
            if i < len(self.downsample):
                x = self.downsample[i](x)
        
        for mamba_block in self.mamba_blocks:
            x = mamba_block(x)
        
        for i, (upsample, blocks) in enumerate(zip(self.upsample, self.decoder_blocks)):
            x = upsample(x)
            skip = encoder_outputs[-(i+2)]
            x = torch.cat([x, skip], dim=1)
            in_ch = x.shape[1]
            for block in blocks:
                x = block(x)
        
        return self.output_conv(x)


class UMambaEnc(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=32,
        depths=[1, 2, 2, 2],
        mamba_layers=2,
        dropout=0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depths = depths
        
        self.input_conv = ConvBlock(in_channels, base_channels)
        
        self.encoder_blocks = nn.ModuleList()
        self.mamba_encoders = nn.ModuleList()
        self.downsample = nn.ModuleList()
        ch = base_channels
        for i, depth in enumerate(depths):
            blocks = nn.ModuleList()
            for _ in range(depth):
                blocks.append(ConvBlock(ch, ch))
            self.encoder_blocks.append(blocks)
            
            mamba_enc = nn.ModuleList()
            for _ in range(depth):
                mamba_enc.append(MambaBlock(ch, mamba_layers, dropout))
            self.mamba_encoders.append(mamba_enc)
            
            if i < len(depths) - 1:
                self.downsample.append(nn.Conv2d(ch, ch * 2, 2, stride=2))
                ch = ch * 2
        
        self.bottleneck_conv = ConvBlock(ch, ch)
        
        skip_channels = [base_channels * (2 ** i) for i in range(len(depths))]
        
        self.decoder_blocks = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i in range(1, len(depths)):
            skip_ch = skip_channels[-(i+1)]
            self.upsample.append(nn.ConvTranspose2d(ch, skip_ch, 2, stride=2))
            blocks = nn.ModuleList()
            in_ch = skip_ch + skip_ch
            for _ in range(depths[-i]):
                blocks.append(ConvBlock(in_ch, skip_ch))
                in_ch = skip_ch
            self.decoder_blocks.append(blocks)
            ch = skip_ch
        
        self.output_conv = nn.Conv2d(ch, out_channels, 1)
        
    def forward(self, x):
        x = self.input_conv(x)
        
        encoder_outputs = []
        for i, (blocks, mamba_enc) in enumerate(zip(self.encoder_blocks, self.mamba_encoders)):
            for block, mamba_block in zip(blocks, mamba_enc):
                x = block(x)
                x = mamba_block(x)
            encoder_outputs.append(x)
            if i < len(self.downsample):
                x = self.downsample[i](x)
        
        x = self.bottleneck_conv(x)
        
        for i, (upsample, blocks) in enumerate(zip(self.upsample, self.decoder_blocks)):
            x = upsample(x)
            skip = encoder_outputs[-(i+2)]
            x = torch.cat([x, skip], dim=1)
            for block in blocks:
                x = block(x)
        
        return self.output_conv(x)


def test_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model_bot = UMambaBot(in_channels=1, out_channels=1).to(device)
    model_enc = UMambaEnc(in_channels=1, out_channels=1).to(device)
    
    x = torch.randn(1, 1, 64, 64).to(device)
    
    out_bot = model_bot(x)
    out_enc = model_enc(x)
    
    print(f"UMambaBot output shape: {out_bot.shape}")
    print(f"UMambaEnc output shape: {out_enc.shape}")
    
    # 计算参数量
    total_params_bot = sum(p.numel() for p in model_bot.parameters())
    total_params_enc = sum(p.numel() for p in model_enc.parameters())
    print(f"UMambaBot total parameters: {total_params_bot:,}")
    print(f"UMambaEnc total parameters: {total_params_enc:,}")
    
    assert out_bot.shape == (1, 1, 64, 64), "UMambaBot output shape mismatch"
    assert out_enc.shape == (1, 1, 64, 64), "UMambaEnc output shape mismatch"
    
    print("All tests passed!")


if __name__ == "__main__":
    test_model()
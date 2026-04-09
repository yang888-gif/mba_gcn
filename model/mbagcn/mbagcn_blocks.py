import torch
import torch.nn as nn
from .mbagcn_core import MessageAggregationLayer, SelectiveStateSpaceLayer, NodeStatePredictionLayer


class MbaGCNBlock(nn.Module):
    """MbaGCN核心块 - 优化版，解决GPU内存问题"""
    
    def __init__(
        self,
        channels,
        state_size=16,
        num_classes=2,
        use_nspl=True,
        use_s3tl=True,
    ):
        super().__init__()
        self.channels = channels
        self.use_nspl = use_nspl
        self.use_s3tl = use_s3tl
        
        self.mal = MessageAggregationLayer(channels, channels)
        
        if use_s3tl:
            self.s3tl = SelectiveStateSpaceLayer(channels, state_size)
        
        if use_nspl:
            self.nspl = NodeStatePredictionLayer(channels, num_classes)
        
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        # 添加残差连接以改善梯度流动
        self.residual_conv = nn.Conv2d(channels, channels, 1) if channels != channels else nn.Identity()
        
    def forward(self, x, adj=None, h_0=None, temperature=1.0):
        residual = self.residual_conv(x)
        
        x = self.mal(x, adj)
        
        if self.use_s3tl:
            x = self.s3tl(x, None)
        
        x = self.norm(x)
        x = self.act(x)
        
        # 添加残差连接
        x = x + residual
        
        return x


class ConvBlock(nn.Module):
    """标准卷积块 - 用于跳跃连接路径"""
    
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
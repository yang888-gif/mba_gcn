import torch
import torch.nn as nn
import torch.nn.functional as F


class MessageAggregationLayer(nn.Module):
    """消息聚合层 (MAL) - 高效的局部邻域聚合"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 使用深度可分离卷积来模拟图卷积效果，同时保持高效性
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),  # 深度卷积
            nn.Conv2d(in_channels, out_channels, 1),  # 逐点卷积
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        
    def forward(self, x, adj=None):
        x = self.spatial_conv(x)
        return x


class SelectiveStateSpaceLayer(nn.Module):
    """选择性状态空间转换层 (S3TL) - 优化版"""
    
    def __init__(self, channels, state_size=16):
        super().__init__()
        self.channels = channels
        self.state_size = state_size
        
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // 2, 1)),  # 确保至少有1个单元
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // 2, 1), channels),
            nn.Sigmoid()
        )
        
    def forward(self, h_l, h_0=None):
        # 使用门控机制进行选择性更新
        batch_size, channels = h_l.size(0), h_l.size(1)
        gate_values = self.gate(h_l).view(batch_size, channels, 1, 1)
        return h_l * gate_values


class NodeStatePredictionLayer(nn.Module):
    """节点状态预测层 (NSPL) - 优化版"""
    
    def __init__(self, channels, num_classes=2):
        super().__init__()
        self.channels = channels
        self.num_classes = num_classes
        
        self.state_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // 2, 1)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // 2, 1), num_classes),
        )
        
    def forward(self, y, adj=None, temperature=1.0, hard=False):
        B, C, H, W = y.shape
        state_logits = self.state_predictor(y)
        
        # 使用Gumbel-Softmax进行可微分的离散采样
        if temperature == 0 or not self.training:
            state_pred = torch.argmax(state_logits, dim=-1).float()
        else:
            state_pred = F.gumbel_softmax(state_logits, tau=temperature, hard=hard, dim=-1)
        
        return state_pred, adj
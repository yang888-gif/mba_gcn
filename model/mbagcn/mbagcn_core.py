import torch
import torch.nn as nn
import torch.nn.functional as F


class MessageAggregationLayer(nn.Module):
    """消息聚合层 (MAL) - 类似于GCN的邻域信息聚合"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        
    def forward(self, x, adj=None):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class SelectiveStateSpaceLayer(nn.Module):
    """选择性状态空间转换层 (S3TL) - 模拟Mamba的选择性机制"""
    
    def __init__(self, channels, state_size=16):
        super().__init__()
        self.channels = channels
        self.state_size = state_size
        
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 1),
            nn.BatchNorm2d(channels * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels * 2, channels, 1),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)
        
    def forward(self, h_l, h_0=None):
        gate = self.gate(h_l)
        return h_l * torch.sigmoid(gate)


class NodeStatePredictionLayer(nn.Module):
    """节点状态预测层 (NSPL) - 动态调整节点间信息流"""
    
    def __init__(self, channels, num_classes=2):
        super().__init__()
        self.channels = channels
        self.num_classes = num_classes
        
        self.state_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // 2),
            nn.LayerNorm(channels // 2, eps=1e-5),
            nn.SiLU(inplace=True),
            nn.Linear(channels // 2, num_classes),
        )
        
    def forward(self, y, adj=None, temperature=1.0, hard=False):
        B, C, H, W = y.shape
        state_logits = self.state_predictor(y)
        
        if temperature == 0 or not self.training:
            state_pred = torch.argmax(state_logits, dim=-1).float()
        else:
            state_pred = F.gumbel_softmax(state_logits, tau=temperature, hard=hard)
        
        return state_pred, adj

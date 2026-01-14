# ==========================================
#  ver 1.1 采用空洞卷积，扩大了感受野
# ==========================================
import torch
import torch.nn as nn
import torch.nn.functional as F

class SELayer(nn.Module):
    """
    Squeeze-and-Excitation Attention Block
    自适应调整每个通道的权重，抑制噪声通道，增强信号通道。
    """
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1) # Squeeze: 全局平均池化
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False), # 降维
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False), # 升维
            nn.Sigmoid() # Excitation: 输出 0~1 的权重
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        # Scale: 将权重乘回原特征
        return x * y.expand_as(x)

class ResidualBlock(nn.Module):
    """
    带有空洞卷积和注意力机制的残差块
    结构: Conv(dilation) -> BN -> ReLU -> Conv(dilation) -> BN -> SE -> +Input
    """
    def __init__(self, channels, kernel_size, dilation):
        super(ResidualBlock, self).__init__()
        
        # 动态计算 Padding，保证输入输出长度一致
        # Padding = (Kernel_Size - 1) * Dilation / 2
        self.padding = (kernel_size - 1) * dilation // 2
        
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, 
                               padding=self.padding, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, 
                               padding=self.padding, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        
        # 引入注意力机制
        self.se = SELayer(channels)

    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # 加入注意力调整
        out = self.se(out)
        
        # 残差连接
        out += residual
        out = self.relu(out) # 最后再激活一次
        return out

class DnCNN_1D(nn.Module):
    """
    最终模型: Dilated Residual DnCNN with Attention
    """
    def __init__(self, in_channels=1, out_channels=1, num_of_layers=17, features=64):
        super(DnCNN_1D, self).__init__()
        
        kernel_size = 3 # 在 ResBlock 中使用 3 以减少参数量，配合 Dilation 视野已经足够大
        layers = []
        
        # --------------------------------------------------------
        # Head: 初始特征提取 (升维)
        # --------------------------------------------------------
        layers.append(nn.Conv1d(in_channels, features, kernel_size=7, padding=3, bias=False))
        layers.append(nn.ReLU(inplace=True))
        
        # --------------------------------------------------------
        # Body: 堆叠残差块 (混合空洞策略)
        # --------------------------------------------------------
        # 策略: 循环使用 [1, 2, 4, 8] 的空洞率
        # 这就像呼吸一样，一缩一放，既看局部又看全局
        dilations = [1, 2, 4, 8] * 4  # 4组循环，共16层
        # 如果你想保持层数和原来差不多，可以截取
        # 这里为了演示效果，我们使用 3 组循环: 1,2,4,8, 1,2,4,8, 1,2,4,8 (共12个Block)
        dilations = [1, 2, 4, 8] * 3 
        
        for d in dilations:
            layers.append(ResidualBlock(features, kernel_size=kernel_size, dilation=d))
            
        self.body = nn.Sequential(*layers)
        
        # --------------------------------------------------------
        # Tail: 图像重构 (降维)
        # --------------------------------------------------------
        self.tail = nn.Conv1d(features, out_channels, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        out = self.body(x) # 此时已经是特征提取后的结果
        out = self.tail(out)
        
        # 直接映射模式 (学习目标是 Clean Signal)
        return out
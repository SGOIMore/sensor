# ==========================================
#  ver 1.0 dncnn模型定义 可更改卷积核
# ==========================================
import torch
import torch.nn as nn

class DnCNN_1D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, num_of_layers=17, features=64):
        super(DnCNN_1D, self).__init__()
        
        #kernel_size = 3
        #padding = 1
        layers = []
        # 改为更大的卷积核 (比如 7)
        # 注意：padding 必须等于 kernel_size // 2，以保证输入输出长度一致
        kernel_size = 7
        padding = 3      # 7//2 = 3
        # --------------------------------------------------------
        # 第一层：卷积 + ReLU (输入 -> 特征)
        # --------------------------------------------------------
        layers.append(nn.Conv1d(in_channels=in_channels, out_channels=features, 
                                kernel_size=kernel_size, padding=padding, bias=False))
        layers.append(nn.ReLU(inplace=True))
        
        # --------------------------------------------------------
        # 中间层：卷积 + BN + ReLU (特征提取)
        # --------------------------------------------------------
        for _ in range(num_of_layers - 2):

            layers.append(nn.Conv1d(in_channels=features, out_channels=features, 
                                    kernel_size=kernel_size, padding=padding, bias=False))
            layers.append(nn.BatchNorm1d(features)) # 注意：这里是 BatchNorm1d
            layers.append(nn.ReLU(inplace=True))
            
        # --------------------------------------------------------
        # 最后一层：卷积 (特征 -> 输出)
        # --------------------------------------------------------
        layers.append(nn.Conv1d(in_channels=features, out_channels=out_channels, 
                                kernel_size=kernel_size, padding=padding, bias=False))
        
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        out = self.dncnn(x)
        # 残差学习核心： 输入信号 - 预测的噪声 = 干净信号
        return x - out 
        
        # ✅ 修改后的代码 (直接学习: 我输出的就是干净信号)
        #return out

# --- 测试代码 ---
if __name__ == '__main__':
    # 模拟一个 Batch=2, 通道=1, 长度=100 的信号
    x = torch.randn(2, 1, 100)
    model = DnCNN_1D()
    y = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print("模型定义成功！")
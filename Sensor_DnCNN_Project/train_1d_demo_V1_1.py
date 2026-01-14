# ==========================================
#  ver 1.1 实现了多分辨率 STFT 损失函数，用于时频联合学习。
# ==========================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import h5py
from pathlib import Path
import torch.nn.functional as F

# 引用新模型
from models.DnCNN_1D_Dilated import DnCNN_1D

# ==========================================
# 1. 多分辨率 STFT 损失函数 (核心升级)
# ==========================================
class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=[512, 1024, 2048], hop_sizes=[60, 120, 240], win_lengths=[240, 600, 1200]):
        super().__init__()
        # 定义多组参数，分别对应“小窗看细节”、“中窗看轮廓”、“大窗看整体”
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def stft(self, x, fft_size, hop_size, win_length):
        # 计算 STFT
        x = x.squeeze(1) # (Batch, Time)
        window = torch.hann_window(win_length).to(x.device)
        return torch.stft(x, n_fft=fft_size, hop_length=hop_size, win_length=win_length, 
                          window=window, return_complex=True)

    def forward(self, x_pred, x_true):
        """
        x_pred: 模型预测的波形
        x_true: 真实的纯净波形
        """
        loss_sc = 0.0 # 谱收敛 Loss (Spectral Convergence)
        loss_mag = 0.0 # 对数幅度 Loss (Log Magnitude)

        for fft_size, hop_size, win_length in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            # 1. 转换到频域
            x_pred_stft = self.stft(x_pred, fft_size, hop_size, win_length)
            x_true_stft = self.stft(x_true, fft_size, hop_size, win_length)
            
            # 2. 取幅度谱 (Magnitude)
            # 加个极小值 1e-7 防止 Log(0)
            x_pred_mag = torch.abs(x_pred_stft) + 1e-7
            x_true_mag = torch.abs(x_true_stft) + 1e-7
            
            # 3. 计算 Spectral Convergence Loss (整体能量分布)
            # Frobenius 范数
            sc_loss = torch.norm(x_true_mag - x_pred_mag, p="fro") / torch.norm(x_true_mag, p="fro")
            loss_sc += sc_loss
            
            # 4. 计算 Log Magnitude Loss (微观细节)
            # L1 Loss on Log Spectrogram
            mag_loss = F.l1_loss(torch.log(x_true_mag), torch.log(x_pred_mag))
            loss_mag += mag_loss

        # 归一化，除以分辨率的数量
        loss_sc /= len(self.fft_sizes)
        loss_mag /= len(self.fft_sizes)

        # 最终组合: 经验权重
        return loss_sc + loss_mag

# ==========================================
# 2. H5 数据集加载器 (保持不变)
# ==========================================
class H5Dataset(Dataset):
    def __init__(self, h5_path):
        h5_path = Path(h5_path)
        if not h5_path.exists():
            raise FileNotFoundError(f"找不到数据集文件: {h5_path}")
        print(f"读取数据: {h5_path} ...")
        with h5py.File(h5_path, 'r') as f:
            self.noisy_data = f['noisy'][:]
            self.clean_data = f['clean'][:]
        print(f"加载完成! Noisy: {self.noisy_data.shape}")

    def __len__(self):
        return len(self.noisy_data)

    def __getitem__(self, idx):
        noisy = torch.from_numpy(self.noisy_data[idx]).float().unsqueeze(0)
        clean = torch.from_numpy(self.clean_data[idx]).float().unsqueeze(0)
        return noisy, clean

# ==========================================
# 3. 主训练流程
# ==========================================
def main():
    # --- 配置 ---
    BATCH_SIZE = 16
    LR = 5e-4 # 因为有 ResBlock，可以稍微小一点的初始学习率
    EPOCHS = 60
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    current_dir = Path(__file__).resolve().parent
    dataset_path = current_dir.parent / "dataset" / "train_dataset.h5" 
    
    # --- 数据 ---
    dataset = H5Dataset(dataset_path)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # --- 模型 (新架构) ---
    print("初始化 Dilated Residual DnCNN 模型...")
    # in_channels=1, out_channels=1, feature=64
    model = DnCNN_1D(in_channels=1, out_channels=1, features=64).to(DEVICE)
    
    # --- 损失函数 ---
    # 1. 时域损失 (L1 Loss 通常比 MSE 产生的波形更清晰，MSE 容易模糊)
    criterion_time = nn.L1Loss().to(DEVICE)
    
    # 2. 频域损失 (超级判官)
    criterion_freq = MultiResolutionSTFTLoss().to(DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    print(f"开始训练 (Time-Frequency Joint Learning)... 设备: {DEVICE}")
    
    for epoch in range(EPOCHS):
        epoch_loss = 0
        epoch_time = 0
        epoch_freq = 0
        
        for i, (noisy_input, clean_target) in enumerate(dataloader):
            noisy_input = noisy_input.to(DEVICE)
            clean_target = clean_target.to(DEVICE)
            
            # 1. 前向传播
            pred_signal = model(noisy_input)
            
            # 2. 计算损失
            # 时域: 保证波形对齐
            loss_t = criterion_time(pred_signal, clean_target)
            
            # 频域: 保证听感和滤波效果 (全频段学习)
            loss_f = criterion_freq(pred_signal, clean_target)
            
            # 组合: 这里的权重需要根据实际情况微调
            # 通常频域 Loss 数值会比较大，所以权重给 1.0 即可
            loss = loss_t + loss_f 
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_time += loss_t.item()
            epoch_freq += loss_f.item()
            
        scheduler.step()
        curr_lr = scheduler.get_last_lr()[0]
        
        avg_loss = epoch_loss / len(dataloader)
        avg_time = epoch_time / len(dataloader)
        avg_freq = epoch_freq / len(dataloader)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] LR:{curr_lr:.6f} | "
              f"Total:{avg_loss:.4f} | Time(L1):{avg_time:.4f} | Freq(STFT):{avg_freq:.4f}")

    # 保存模型
    save_path = "dncnn_1d_dilated_stft.pth"
    torch.save(model.state_dict(), save_path)
    print(f"训练完成！模型已保存至: {save_path}")

if __name__ == "__main__":
    main()
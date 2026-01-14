# ==========================================
#  ver 1.0 仅使用dncnn，改变卷积核的长度，此版本加入对高频段的loss的参数
# ==========================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import h5py
from pathlib import Path
import torch.fft

# 引用模型
from models.network_1d_V1_0 import DnCNN_1D

# ==========================================
# 1. H5 数据集加载器 (保持不变)
# ==========================================
class H5Dataset(Dataset):
    def __init__(self, h5_path):
        h5_path = Path(h5_path)
        if not h5_path.exists():
            raise FileNotFoundError(f"找不到数据集文件: {h5_path}")
            
        print(f"正在读取数据: {h5_path} ...")
        with h5py.File(h5_path, 'r') as f:
            self.noisy_data = f['noisy'][:]
            self.clean_data = f['clean'][:]
        print(f"加载完成! Noisy shape: {self.noisy_data.shape}")

    def __len__(self):
        return len(self.noisy_data)

    def __getitem__(self, idx):
        noisy = torch.from_numpy(self.noisy_data[idx]).float().unsqueeze(0)
        clean = torch.from_numpy(self.clean_data[idx]).float().unsqueeze(0)
        return noisy, clean

# ==========================================
# 2. 频域惩罚损失函数 (针对预测出的信号)
# ==========================================
def high_frequency_loss(signal_pred, fs=8000.0, cutoff=3000.0):
    """
    惩罚 signal_pred 在 3000Hz 以上的能量
    """
    fft_spectrum = torch.fft.rfft(signal_pred, dim=-1)
    magnitude = torch.abs(fft_spectrum)
    
    n = signal_pred.shape[-1]
    freq_per_bin = fs / n
    cutoff_index = int(cutoff / freq_per_bin)
    
    # 取出 3000Hz 以上的高频部分
    high_freq_content = magnitude[:, :, cutoff_index:]
    
    # 我们希望预测出来的信号在高频处能量为 0
    return torch.mean(high_freq_content)

# ==========================================
# 3. 主训练流程 (Direct Mapping 模式)
# ==========================================
def main():
    # --- 配置参数 ---
    BATCH_SIZE = 32
    LR = 1e-3
    EPOCHS = 60
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 数据路径
    current_dir = Path(__file__).resolve().parent
    dataset_path = current_dir.parent / "dataset" / "train_dataset.h5" 
    
    # --- 实例化 ---
    dataset = H5Dataset(dataset_path)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # 修正参数名 in_channels, out_channels
    model = DnCNN_1D(in_channels=1, out_channels=1, num_of_layers=17).to(DEVICE)
    
    criterion_mse = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    print(f"开始训练 (Direct Mapping 模式)... 设备: {DEVICE}")
    
    for epoch in range(EPOCHS):
        epoch_loss = 0
        epoch_mse = 0
        epoch_freq = 0
        
        for i, (noisy_input, clean_target) in enumerate(dataloader):
            noisy_input = noisy_input.to(DEVICE)
            clean_target = clean_target.to(DEVICE)
            
            # ===================================================
            # [模式切换]: Direct Mapping (直接预测信号)
            # ===================================================
            
            # 1. 模型直接输出预测的纯净信号
            pred_signal = model(noisy_input)
            
            # 2. 计算损失
            
            # Part A: 时域 MSE (预测信号 vs 真实纯净信号)
            loss_time = criterion_mse(pred_signal, clean_target)
            
            # Part B: 频域惩罚 (检查 预测信号 是否混入了高频噪声)
            # 这里的逻辑是：如果 pred_signal 里有 >3000Hz 的东西，就罚它
            loss_freq = high_frequency_loss(pred_signal, fs=8000.0, cutoff=3000.0)
            
            # 组合 Loss
            # 建议稍微加大一点频域权重，强迫模型学会“滤波”
            loss = loss_time + 0.1 * loss_freq
            
            # ===================================================
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_mse += loss_time.item()
            epoch_freq += loss_freq.item()
            
        scheduler.step()
        
        avg_loss = epoch_loss / len(dataloader)
        avg_mse = epoch_mse / len(dataloader)
        avg_freq = epoch_freq / len(dataloader)
        current_lr = scheduler.get_last_lr()[0]
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"LR: {current_lr:.6f} | "
              f"Total: {avg_loss:.6f} | "
              f"MSE(Sig): {avg_mse:.6f} | "
              f"Freq(High): {avg_freq:.6f}")

    # 保存模型
    save_path = "dncnn_1d_new_loss_60-9-4.pth"
    torch.save(model.state_dict(), save_path)
    print(f"训练完成！模型已保存至: {save_path}")

if __name__ == "__main__":
    main()
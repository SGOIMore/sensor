import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import h5py  # <--- 新增：需要读取 h5 文件
from scipy import fftpack
from pathlib import Path

# 引用你的模型
from models.network_1d_V1_0 import DnCNN_1D

# ================= 配置区域 =================
# 模型路径 
current_dir = Path(__file__).resolve().parent
dataset_path = current_dir.parent / "dataset" / "test_dataset.h5"
# 数据集路径 (指向你生成的测试集 H5 文件)
TEST_DATASET_PATH = dataset_path 
MODEL_PATH = current_dir / "dncnn_1d_60-7-2.pth" 
FS = 8000.0  # 采样率

def plot_spectrum(signal, fs, ax, label, color, linestyle='-'):
    """画频谱图的辅助函数"""
    n = len(signal)
    k = np.arange(n)
    T = n / fs
    frq = k / T 
    frq = frq[range(n // 2)] # 单边频谱
    
    Y = fftpack.fft(signal) / n
    Y = Y[range(n // 2)]
    
    ax.plot(frq, abs(Y), label=label, color=color, alpha=0.8, linestyle=linestyle, linewidth=1)

def main():
    # 1. 准备设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on: {device}")

    # 2. 检查数据文件是否存在
    if not os.path.exists(TEST_DATASET_PATH):
        print(f"错误：找不到测试数据集 {TEST_DATASET_PATH}")
        return

    # 3. 加载模型
    # 注意：确保 in_channels 和 num_of_layers 和你训练时一致
    model = DnCNN_1D(in_channels=1, out_channels=1, num_of_layers=17).to(device)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"成功加载模型权重: {MODEL_PATH}")
    else:
        print(f"错误：找不到模型文件 {MODEL_PATH}")
        return
        
    model.eval() # 切换到评估模式 (非常重要！否则BN层会出错)
    
    # 4. 从 H5 读取数据
    print(f"正在从 {TEST_DATASET_PATH} 读取数据...")
    with h5py.File(TEST_DATASET_PATH, 'r') as f:
        # 获取总样本数
        total_samples = f['noisy'].shape[0]
        
        # 随机挑一个索引
        idx = np.random.randint(0, total_samples)
        
        # 读取数据 (H5读取出来是 numpy 数组)
        # shape: (8000,)
        noisy_np = f['noisy'][idx]
        clean_np = f['clean'][idx]
        snr_val  = f['snr'][idx]
        
        print(f"随机抽取样本 Index: {idx} | SNR: {snr_val:.2f} dB")

    # 5. 模型推理
    # 数据预处理: (8000,) -> (1, 1, 8000) 以匹配 Conv1d 输入要求 [Batch, Channel, Length]
    input_tensor = torch.from_numpy(noisy_np).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad(): # 测试时不需要计算梯度
        output_tensor = model(input_tensor)
        
    # 转回 numpy 用于画图
    # squeeze() 会把维度为1的轴去掉 -> 变成 (8000,)
    output_np = output_tensor.squeeze().cpu().numpy()
    
    # 计算简单的 MSE 损失作为参考
    mse_loss = np.mean((output_np - clean_np)**2)

    # 6. 画图对比
    plt.figure(figsize=(15, 10))
    
    # --- 子图1：时域波形 (Time Domain) ---
    plt.subplot(2, 1, 1)
    plt.plot(noisy_np, color='gray', label='Noisy Input', alpha=0.5)
    plt.plot(clean_np, color='blue', label='Ground Truth (Clean)', alpha=0.8, linewidth=1.5)
    plt.plot(output_np, color='red', label='Model Output (Denoised)', alpha=0.8, linewidth=1.5, linestyle='--')
    plt.title(f"Time Domain - Index:{idx} (SNR={snr_val:.2f}dB, MSE={mse_loss:.6f})")
    plt.legend(loc='upper right')
    plt.xlabel("Sample Points")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)
    
    # --- 子图2：频域频谱 (Frequency Domain) ---
    ax2 = plt.subplot(2, 1, 2)
    plot_spectrum(noisy_np, FS, ax2, "Noisy Spectrum", "gray")
    plot_spectrum(clean_np, FS, ax2, "Clean Spectrum", "blue", linestyle='--')
    plot_spectrum(output_np, FS, ax2, "Output Spectrum", "red")
    
    # 画出 2k-3k 的边界线 (或者 2-3000Hz)
    plt.axvline(x=2, color='green', linestyle=':', alpha=0.5)
    plt.axvline(x=3000, color='green', linestyle=':', alpha=0.5)
    plt.axvspan(2, 3000, color='green', alpha=0.05, label='Passband (2-3000Hz)')
    
    plt.title("Frequency Domain (FFT)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.legend(loc='upper right')
    plt.xlim(0, 4000) # 只看 0-4000Hz
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()

    # 7. 保存结果图片
    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"result_idx_{idx}.png")
    
    plt.savefig(save_path)
    print(f"测试图表已保存到: {save_path}")
    
    # 尝试显示 (如果支持GUI)
    try:
        plt.show()
    except:
        pass

if __name__ == '__main__':
    main()
import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft, fftfreq
import random

# 设置绘图风格
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def plot_spectrum(signal, fs, label, color, alpha=1.0, linestyle='-'):
    """辅助函数：计算并绘制频谱"""
    N = len(signal)
    yf = fft(signal)
    xf = fftfreq(N, 1/fs)[:N//2]
    magnitude = 2.0/N * np.abs(yf[0:N//2])
    plt.plot(xf, magnitude, label=label, color=color, alpha=alpha, linewidth=1, linestyle=linestyle)
    return xf, magnitude

def check_random_sample():
    # 路径设置 (确保和 make_dataset.py 中的 output_dir 一致)
    dataset_path = 'dataset/test_dataset.h5' 
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            # 获取数据集长度
            total_samples = f['noisy'].shape[0]
            
            # 随机选一个样本
            # idx = random.randint(0, total_samples - 1)
            idx = 0
            # 读取数据
            noisy = f['noisy'][idx]
            clean = f['clean'][idx]
            snr   = f['snr'][idx]
            
            print(f"正在查看样本 #{idx} (Total: {total_samples})")
            print(f"信噪比 (SNR): {snr:.2f} dB")
            
            # 创建画布
            plt.figure(figsize=(14, 8))
            
            # ==========================================
            # 图 1: 时域波形 (Time Domain)
            # ==========================================
            plt.subplot(2, 1, 1)
            plt.plot(noisy, color='gray', alpha=0.6, label='带噪输入 (Noisy)')
            plt.plot(clean, color='#2ca02c', linewidth=1.5, alpha=0.9, label='纯净标签 (Clean)')
            plt.title(f"时域波形 - 样本 #{idx} (SNR={snr:.2f}dB)", fontsize=12)
            plt.ylabel("幅度")
            plt.xlabel("样本点")
            plt.legend(loc='upper right')
            plt.grid(True, alpha=0.3)
            plt.xlim(0, len(noisy))
            
            # ==========================================
            # 图 2: 频谱图 (Frequency Domain)
            # ==========================================
            plt.subplot(2, 1, 2)
            
            fs = 8000
            
            # 1. 绘制纯净信号频谱 (绿色虚线)
            plot_spectrum(clean, fs, "纯净信号频谱", color='#2ca02c', alpha=0.8, linestyle='--')
            
            # 2. 绘制带噪信号频谱 (红色实线)
            # 这样你可以看到噪声是在哪里“冒”出来的
            plot_spectrum(noisy, fs, "带噪信号频谱", color='#d62728', alpha=0.6)
            
            # 3. 标记出你的关注区域 (Highlight Zones)
            # < 2Hz (带外低频)
            plt.axvspan(0, 2, color='red', alpha=0.1, label='带外干扰区 (<2Hz)')
            # 2Hz - 3000Hz (通带)
            plt.axvspan(2, 3000, color='green', alpha=0.05, label='有效信号区 (Passband)')
            # > 3000Hz (带外高频)
            plt.axvspan(3000, 4000, color='red', alpha=0.1, label='带外干扰区 (>3kH)')

            plt.title("频谱图 (FFT) - 观察带外噪声攻击", fontsize=12)
            plt.ylabel("幅度")
            plt.xlabel("频率 (Hz)")
            plt.xlim(0, 4000) # 只显示到奈奎斯特频率
            plt.legend(loc='upper right')
            plt.grid(True, alpha=0.3)
            
            # 自动调整布局
            plt.tight_layout()
            plt.show()
            
    except FileNotFoundError:
        print(f"错误：找不到文件 {dataset_path}。请先运行 make_dataset.py 生成数据。")
    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == "__main__":
    check_random_sample()
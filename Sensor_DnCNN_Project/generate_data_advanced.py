import numpy as np
import os
from scipy import signal
import matplotlib.pyplot as plt

# ================= 配置参数 =================
FS = 8000.0           # 采样率
DURATION = 1.0        # 1秒
SAMPLES = int(FS * DURATION)

# 目标通带: 2Hz - 3000Hz (宽带带通)
# 必须使用 SOS 方法来处理极低的 2Hz
LOW_CUT = 2.0
HIGH_CUT = 3000.0

# 样本量
TRAIN_SIZE = 5000     
VAL_SIZE = 500

# 噪声配置
NOISE_LEVEL = 0.2     
INTERFERENCE_AMP = 0.8 

DATA_DIR = "data_1d_advanced"
# ===========================================

def create_ideal_target(data, fs, low, high):
    """
    生成完美的真值 (Ground Truth)。
    [关键] 使用 SOS 模式，确保 2Hz 低频滤波稳定。
    """
    nyq = 0.5 * fs
    # output='sos' 是解决极低频数值误差的关键
    sos = signal.butter(8, [low/nyq, high/nyq], btype='band', output='sos')
    # 使用 sosfiltfilt 保证零相位延迟
    y = signal.sosfiltfilt(sos, data)
    return y

def add_hard_interference(t):
    """
    [核心逻辑] 注入定向干扰
    """
    interference = np.zeros_like(t)
    
    # 1. 针对低频阻带 (0Hz - 2Hz)
    # 生成 0.1Hz - 1.8Hz 的极低频漂移信号
    freq_low = np.random.uniform(0.1, 1.8)
    phase_low = np.random.uniform(0, 2*np.pi)
    interference += INTERFERENCE_AMP * np.sin(2 * np.pi * freq_low * t + phase_low)
    
    # 2. 针对高频阻带 (> 3000Hz)
    # 生成 3200Hz - 3900Hz 的高频干扰
    freq_high = np.random.uniform(3200, 3900)
    phase_high = np.random.uniform(0, 2*np.pi)
    interference += (INTERFERENCE_AMP * 1.2) * np.sin(2 * np.pi * freq_high * t + phase_high)
    
    return interference

def generate_sample():
    t = np.linspace(0, DURATION, SAMPLES, endpoint=False)
    
    # 1. 基础信号
    raw_signal = signal.chirp(t, f0=0, t1=DURATION, f1=FS/2, method='linear')
    
    # 2. 生成真值 (SOS滤波)
    clean_target = create_ideal_target(raw_signal, FS, LOW_CUT, HIGH_CUT)
    
    # 3. 生成输入
    noise = np.random.normal(0, NOISE_LEVEL, size=raw_signal.shape)
    hard_interference = add_hard_interference(t)
    noisy_input = raw_signal + noise + hard_interference
    
    # 4. [适配你的训练代码] 形状调整
    # 你的 train_1d_demo.py 没有 unsqueeze 操作，
    # 所以数据必须自带通道维度：(1, 8000)
    noisy_input = noisy_input.astype(np.float32).reshape(1, -1)
    clean_target = clean_target.astype(np.float32).reshape(1, -1)
    
    return noisy_input, clean_target

def save_dataset(mode, count):
    input_dir = os.path.join(DATA_DIR, f"{mode}_input")
    target_dir = os.path.join(DATA_DIR, f"{mode}_target")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)
    
    print(f"正在生成 {mode} 集 ({count} 个)...")
    for i in range(count):
        inp, tar = generate_sample()
        np.save(os.path.join(input_dir, f"{i:05d}.npy"), inp)
        np.save(os.path.join(target_dir, f"{i:05d}.npy"), tar)
        if i % 1000 == 0: print(f"  已完成 {i}/{count}")

if __name__ == '__main__':
    print(f"开始生成 '宽带滤波(2Hz-3kHz)' 数据集 -> {DATA_DIR}")
    print("格式: (1, 8000) -> 适配 train_1d_demo.py")
    save_dataset("train", TRAIN_SIZE)
    save_dataset("val", VAL_SIZE)
    print("✅ 数据生成完毕！")
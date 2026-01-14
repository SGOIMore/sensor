import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ================= 配置参数 (已更新路径) =================
# 1. 基础设置 (注意这里改成了 data_1d)
TRAIN_INPUT_DIR = 'data_1d/train_input'
TRAIN_TARGET_DIR = 'data_1d/train_target'
VAL_INPUT_DIR = 'data_1d/val_input'
VAL_TARGET_DIR = 'data_1d/val_target'

# 2. 关键信号参数 (8kHz采样, 1秒长度)
FS = 8000.0          
DURATION = 1.0       # 8000个点
NUM_SAMPLES = 2000   
NUM_VAL_SAMPLES = 200

# 3. 滤波器目标参数 (2k-3k Hz)
LOW_CUT = 2.0     
HIGH_CUT = 3000.0    
FILTER_ORDER = 4     

NOISE_LEVEL = 0.3
# ============================================================

# ... 下面的函数代码保持不变 (butter_bandpass_filter, generate_sample, save_dataset) ...

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    y = signal.filtfilt(b, a, data)
    return y

def generate_sample(fs, duration):
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    # 扫频信号 (0 -> 4000Hz)
    raw_signal = signal.chirp(t, f0=10, t1=duration, f1=4000, method='linear')
    noise = np.random.normal(0, NOISE_LEVEL, size=raw_signal.shape)
    noisy_input = raw_signal + noise
    clean_target = butter_bandpass_filter(raw_signal, LOW_CUT, HIGH_CUT, fs, FILTER_ORDER)
    return noisy_input.astype(np.float32), clean_target.astype(np.float32)

def save_dataset(num_samples, save_input_dir, save_target_dir, prefix="train"):
    os.makedirs(save_input_dir, exist_ok=True)
    os.makedirs(save_target_dir, exist_ok=True)
    print(f"正在生成 {prefix} 数据集 -> {save_input_dir} ...")
    
    for i in range(num_samples):
        input_data, target_data = generate_sample(FS, DURATION)
        input_data = input_data.reshape(1, -1)
        target_data = target_data.reshape(1, -1)
        np.save(os.path.join(save_input_dir, f"{prefix}_{i:05d}.npy"), input_data)
        np.save(os.path.join(save_target_dir, f"{prefix}_{i:05d}.npy"), target_data)

    print(f"--> {prefix} 生成完毕")
    
    if prefix == "train" and num_samples > 0:
        plt.figure(figsize=(10, 4))
        plt.plot(input_data[0], color='gray', alpha=0.7, label='Input')
        plt.plot(target_data[0], color='red', label='Target (2k-3k Hz)')
        plt.title("Preview: Bandpass Filter Data")
        plt.legend()
        plt.savefig("data_1d_preview.png") # 预览图名字也改一下，防止覆盖
        print("预览图已保存为 data_1d_preview.png")

if __name__ == '__main__':
    save_dataset(NUM_SAMPLES, TRAIN_INPUT_DIR, TRAIN_TARGET_DIR, prefix="train")
    save_dataset(NUM_VAL_SAMPLES, VAL_INPUT_DIR, VAL_TARGET_DIR, prefix="val")
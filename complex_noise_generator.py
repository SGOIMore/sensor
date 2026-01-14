import os
import random
import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from pathlib import Path  # 必须导入 Path

# ================= 自动计算相对路径 =================

# 1. 获取当前脚本所在的绝对路径 (例如 .../sensor/multi_channal_denoise)
current_script_dir = Path(__file__).resolve()

# 2. 根据相对关系找到数据集目录
# .parent 代表往上一级走 (即回到 /sensor/)
# / "noise dataset" 代表进入 noise dataset 文件夹
DATASET_ROOT = current_script_dir.parent / "noise_dataset"

# 打印一下确认路径对不对
print(f"脚本位置: {current_script_dir}")
print(f"数据集位置: {DATASET_ROOT}")

# 检查一下是否存在，不存在报错提示
if not DATASET_ROOT.exists():
    print(f"\n[错误] 找不到数据集文件夹！")
    print(f"程序试图寻找的路径是: {DATASET_ROOT}")
    print("请确认 'noise_dataset' 文件夹是否在脚本的同目录中。")
    exit()

class ComplexNoiseGenerator:
    def __init__(self, dataset_root, target_fs=8000):
        self.dataset_root = Path(dataset_root)
        self.target_fs = target_fs
        
        # H5 参数 (根据你的数据)
        self.h5_src_fs = 4096
        self.h5_total_rows = 16384
        
        # 1. 建立分层索引
        self.library = {}
        self._build_library()
        
        # 2. 区分 "基底噪声" 和 "干扰噪声" 的类别列表
        self.base_cats = ["Standard"] # 包含 White, Pink
        # 排除 Standard，剩下的都是干扰类 (BG, Shot, FBM...)
        self.interference_cats = [c for c in self.library.keys() if c != "Standard"]
        
        print(f"基底库: {self.base_cats}")
        print(f"干扰库: {self.interference_cats}")

    def _build_library(self):
        """扫描所有噪声文件"""
        print("正在扫描噪声库...")
        # 扫描 H5 (BG, Shot, etc.)
        h5_categories = ["BG", "FBM", "FGN", "SAS", "FDWN", "Shot"]
        for cat in h5_categories:
            files = list(self.dataset_root.glob(f"{cat}/**/train.h5"))
            if files: self.library[cat] = files
        
        # 扫描 Wav (White/Pink)
        wav_files = []
        wav_dir = self.dataset_root / "Noises" / "NoiseX-92"
        target_wavs = ["white", "pink"]
        if wav_dir.exists():
            for p in wav_dir.glob("*.wav"):
                if any(t in p.name.lower() for t in target_wavs):
                    wav_files.append(p)
        if wav_files: self.library["Standard"] = wav_files

    def _read_noise_data(self, file_path, target_len):
        """底层读取函数：读取并重采样"""
        data = None
        try:
            # --- 读取 H5 ---
            if file_path.suffix == '.h5':
                with h5py.File(file_path, 'r') as f:
                    key = 'data' if 'data' in f.keys() else list(f.keys())[0]
                    ds = f[key]
                    # 随机抽一行
                    idx = random.randint(0, self.h5_total_rows - 1)
                    raw = ds[idx] if ds.shape[0] == self.h5_total_rows else ds[:, idx]
                    raw = raw.flatten()
                    # 重采样 4096 -> 8000
                    if len(raw) > 0:
                        num_target = int(len(raw) * self.target_fs / self.h5_src_fs)
                        data = signal.resample(raw, num_target)
            
            # --- 读取 WAV ---
            else:
                fs, wav_data = wavfile.read(file_path)
                if wav_data.ndim > 1: wav_data = wav_data.mean(axis=1)
                if fs != self.target_fs:
                    num_target = int(len(wav_data) * self.target_fs / fs)
                    data = signal.resample(wav_data, num_target)
                else:
                    data = wav_data

        except Exception as e:
            print(f"读取失败 {file_path.name}: {e}")
            return np.zeros(target_len)

        if data is None or len(data) < 10: return np.zeros(target_len)

        # 归一化 (均值0，标准差1)
        data = data.astype(np.float32)
        data -= np.mean(data)
        std = np.std(data)
        if std > 1e-6: data /= std
        
        # 长度适配
        curr_len = len(data)
        if curr_len < target_len:
            data = np.tile(data, (target_len // curr_len) + 1)[:target_len]
        else:
            start = random.randint(0, curr_len - target_len)
            data = data[start : start + target_len]
            
        return data

    def get_complex_noise_cocktail(self, length_samples):
        """
        【核心方法】生成混合叠加噪声
        逻辑：1个基底(Standard) + 2~3个随机干扰(H5)
        """
        components_desc = [] # 记录用了什么噪声，方便你看
        
        # --- 1. 获取基底噪声 (White 或 Pink) ---
        # 必然存在，因为是从 base_cats 里选
        base_cat = "Standard"
        base_file = random.choice(self.library[base_cat])
        base_noise = self._read_noise_data(base_file, length_samples)
        
        final_noise = base_noise.copy() # 初始底噪
        components_desc.append(f"基底:{base_file.name}")
        
        # --- 2. 获取 2-3 个随机干扰 ---
        # 随机决定叠加几个
        num_interferences = random.randint(2, 3)
        
        # 从干扰类别库中，随机选出 num_interferences 个类别 (允许重复选同一类，也允许不同类)
        # 如果想种类不重复，可以用 random.sample(self.interference_cats, k=...)
        if self.interference_cats:
            for _ in range(num_interferences):
                # 随机选一个类别 (如 BG)
                int_cat = random.choice(self.interference_cats)
                # 随机选一个文件
                int_file = random.choice(self.library[int_cat])
                
                # 读取数据
                int_noise = self._read_noise_data(int_file, length_samples)
                
                # --- 叠加 ---
                # 给干扰噪声一个随机增益 (0.5 ~ 1.5倍)，让某些脉冲比底噪响，某些比底噪弱
                gain = random.uniform(0.5, 1.5)
                final_noise += int_noise * gain
                
                components_desc.append(f"干扰:{int_cat}(x{gain:.1f})")
        
        # --- 3. 最终归一化 ---
        # 混合后的噪声幅度可能很大，重新归一化方便后续 SNR 计算
        final_noise -= np.mean(final_noise)
        std = np.std(final_noise)
        if std > 1e-6:
            final_noise /= std
            
        return final_noise, " + ".join(components_desc)


# ================= 测试代码 (带可视化) =================
if __name__ == "__main__":
    # 确保导入了绘图库
    import matplotlib.pyplot as plt
  
    # 设置你的路径
    #ROOT_PATH = r"D:\Desktop\now\sensor\multi_channel_denoise\noise_dataset"
 
    plt.rcParams['font.sans-serif'] = ['SimHei'] 
    plt.rcParams['axes.unicode_minus'] = False
    print("正在初始化生成器...")
    try:
        gen = ComplexNoiseGenerator(DATASET_ROOT, target_fs=8000)
    except Exception as e:
        print(f"初始化失败: {e}")
        exit()
    
    # 生成参数
    FS = 8000
    DURATION = 2.0  # 生成2秒看看效果
    length_samples = int(FS * DURATION)
    
    print(f"\n--- 生成 {DURATION}秒 混合噪声并绘图 ---")
    
    # 生成一次数据
    complex_noise, desc = gen.get_complex_noise_cocktail(length_samples)
    
    print(f"配方: {desc}")
    print(f"数据统计: Max={complex_noise.max():.2f}, Min={complex_noise.min():.2f}, Std={complex_noise.std():.2f}")
    
    # === 开始绘图 ===
    time_axis = np.arange(length_samples) / FS
    
    plt.figure(figsize=(12, 8))
    
    # 1. 时域波形图 (Time Domain)
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, complex_noise, color='#1f77b4', alpha=0.8, linewidth=1)
    plt.title(f"Time Domain Waveform\nRecipe: {desc}", fontsize=10)
    plt.ylabel("Amplitude")
    plt.xlabel("Time (s)")
    plt.grid(True, alpha=0.3)
    plt.xlim(0, DURATION)
    
    # 2. 语谱图 (Spectrogram) - 查看频率分布
    plt.subplot(2, 1, 2)
    # NFFT决定了频率分辨率，noverlap决定了时间平滑度
    Pxx, freqs, bins, im = plt.specgram(complex_noise, NFFT=256, Fs=FS, noverlap=128, cmap='inferno')
    plt.title("Spectrogram (Frequency Domain)")
    plt.ylabel("Frequency (Hz)")
    plt.xlabel("Time (s)")
    cbar = plt.colorbar(im)
    cbar.set_label('Intensity (dB)')
    
    plt.tight_layout()
    plt.show()
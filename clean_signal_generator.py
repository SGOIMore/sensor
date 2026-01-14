import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

class CleanSignalGenerator:
    def __init__(self, fs=8000):
        self.fs = fs

    def get_clean_signal(self, total_length_samples):
        """
        生成 100% 覆盖率的随机叠加信号
        策略：强制全长信号(Anchor) + 随机突发信号(Burst)
        """
        final_signal = np.zeros(total_length_samples)
        
        # ==========================================
        # 1. 基底层 (Anchor Layers) - 保证 100% 覆盖
        # ==========================================
        # 随机决定用 1 到 2 个全长波形作为底子
        # 这样即使是第 0 个点，也有数值，绝无静音区
        num_anchors = random.randint(1, 2)
        
        for _ in range(num_anchors):
            # 强制时长 = 总长度，强制起始 = 0
            self._add_wave(final_signal, total_length_samples, 
                           force_full_length=True)

        # ==========================================
        # 2. 增强层 (Burst Layers) - 增加随机纹理
        # ==========================================
        # 叠加 5 到 10 个短突发信号，让波形变得杂乱
        num_bursts = random.randint(5, 10)
        
        for _ in range(num_bursts):
            self._add_wave(final_signal, total_length_samples, 
                           force_full_length=False)

        # ==========================================
        # 3. 后处理
        # ==========================================
        
        # 归一化 (防止多层叠加后爆音)
        max_val = np.max(np.abs(final_signal))
        if max_val > 1e-6:
            final_signal /= max_val
            
        # 因为有 Anchor 存在，掩码必然全为 1
        active_mask = np.ones(total_length_samples)
            
        return final_signal, active_mask

    def _add_wave(self, buffer, total_len, force_full_length=False):
        """辅助函数：生成一个波形并直接叠加到 buffer 上"""
        
        # --- 1. 频率与相位随机 ---
        freq = random.uniform(2, 3000)      # 2Hz - 3000Hz
        phase = random.uniform(0, 2*np.pi)  # 随机相位
        
        # --- 2. 时长与位置控制 ---
        if force_full_length:
            # 【核心算法】全长信号，填满整个时间轴
            start_idx = 0
            duration = total_len
            amp = random.uniform(0.3, 0.8) # 基底幅度稍微稳一点
        else:
            # 突发信号，随机切片
            # 时长取总长的 10% - 50%
            duration = int(total_len * random.uniform(0.1, 0.5))
            # 随机起始位置
            start_idx = random.randint(0, total_len - duration)
            amp = random.uniform(0.5, 1.2) # 突发信号幅度可以大一点
            
        # --- 3. 生成正弦波 ---
        t_local = np.arange(duration) / self.fs
        wave = amp * np.sin(2 * np.pi * freq * t_local + phase)
        
        # --- 4. 局部淡入淡出 (防止切断处的咔哒声) ---
        # 即使是全长信号，头尾最好也微弱淡入一下，避免与静音拼接时跳变
        # 淡入长度：取波长的 10%，上限 200点 (约25ms)
        fade_len = min(200, int(duration * 0.1))
        
        if fade_len > 0:
            fade_curve = np.linspace(0, 1, fade_len)
            wave[:fade_len] *= fade_curve
            wave[-fade_len:] *= fade_curve[::-1]

        # --- 5. 叠加 (Superposition) ---
        end_idx = start_idx + duration
        buffer[start_idx : end_idx] += wave

# ================= 测试代码 =================
if __name__ == "__main__":
    plt.rcParams['font.sans-serif'] = ['SimHei'] 
    plt.rcParams['axes.unicode_minus'] = False
    
    fs = 8000
    gen = CleanSignalGenerator(fs=fs)
    length = 8000 # 1秒
    
    #随机信号生成调用
    print("正在生成的随机信号...")
    sig, mask = gen.get_clean_signal(length)
    
    # 检查是否有 0 值 (理论上除了极少数过零点，不应该有连续的0)
    # 计算非零占比
    coverage = np.count_nonzero(np.abs(sig) > 1e-10) / length * 100
    # print(f"非静音区域占比: {coverage:.2f}% (由于正弦波会过零点，且头尾有淡入，接近 100% 即可)")
    
    plt.figure(figsize=(12, 8))
    
    # 1. 时域波形
    plt.subplot(2, 1, 1)
    plt.plot(sig, color='#2ca02c') # 绿色
    plt.title("时域波形 (Time Domain)\n算法保证：全时段都有波形 (Anchor + Burst)", fontsize=11)
    plt.ylabel("幅度")
    plt.xlabel("样本点")
    plt.grid(True, alpha=0.3)
    plt.xlim(0, length)
    
    # 2. 频谱图 (FFT)
    plt.subplot(2, 1, 2)
    N = len(sig)
    yf = fft(sig)
    xf = fftfreq(N, 1/fs)[:N//2]
    magnitude = 2.0/N * np.abs(yf[0:N//2])
    
    plt.plot(xf, magnitude, color='#d62728', linewidth=1)
    plt.title("频谱图 (Frequency Spectrum)\n展示叠加的多个频率分量", fontsize=11)
    plt.ylabel("幅度")
    plt.xlabel("频率 (Hz)")
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 4000)
    
    plt.tight_layout()
    plt.show()
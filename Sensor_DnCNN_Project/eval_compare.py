import torch
import numpy as np
import os
import math
import time
import h5py
from scipy import signal, fftpack
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from pathlib import Path

# 引用你的模型
from models.network_1d_V1_0 import DnCNN_1D

# ================= 配置参数 =================
current_dir = Path(__file__).resolve().parent
TEST_DATASET_PATH = current_dir.parent / "dataset" / "test_dataset.h5"
MODEL_PATH = current_dir / "dncnn_1d_60-7-3.pth"
SAVE_DIR = current_dir / "results_60-7-3"

# 信号参数
FS = 8000.0
LOW_CUT = 2.0      # 低频截止
HIGH_CUT = 3000.0  # 高频截止
FILTER_ORDER = 4
# ===========================================

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    """传统数字滤波器"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    y = signal.filtfilt(b, a, data)
    return y

def calculate_lsd(clean, estimate, fs=8000, n_fft=512, hop_length=256):
    """计算对数谱距离 (LSD)"""
    f, t, Zxx_clean = signal.stft(clean, fs=fs, nperseg=n_fft, noverlap=hop_length)
    _, _, Zxx_est = signal.stft(estimate, fs=fs, nperseg=n_fft, noverlap=hop_length)
    log_spec_clean = np.log10(np.abs(Zxx_clean)**2 + 1e-10)
    log_spec_est = np.log10(np.abs(Zxx_est)**2 + 1e-10)
    diff_squared = (log_spec_clean - log_spec_est)**2
    lsd = np.mean(np.sqrt(np.mean(diff_squared, axis=0)))
    return lsd

def calculate_band_attenuation(input_sig, output_sig, fs, low_f, high_f):
    """
    计算阻带衰减 (dB) = Output能量 / Input能量
    通常为负值，表示把噪声压低了多少dB
    """
    n = len(input_sig)
    input_fft = np.fft.rfft(input_sig)
    output_fft = np.fft.rfft(output_sig)
    freqs = np.fft.rfftfreq(n, 1/fs)
    mask = (freqs >= low_f) & (freqs <= high_f)
    
    in_power = np.sum(np.abs(input_fft[mask])**2)
    out_power = np.sum(np.abs(output_fft[mask])**2)
    
    if in_power < 1e-12: return 0.0
    if out_power < 1e-12: out_power = 1e-12
    
    return 10 * np.log10(out_power / in_power)

def calculate_passband_snr(target, output, fs, low_cut, high_cut):
    """计算通带信噪比 (In-Band SNR)"""
    n = len(target)
    target_fft = np.fft.rfft(target)
    output_fft = np.fft.rfft(output)
    freqs = np.fft.rfftfreq(n, 1/fs)
    mask = (freqs >= low_cut) & (freqs <= high_cut)
    
    noise_fft = output_fft - target_fft
    s_power = np.sum(np.abs(target_fft[mask])**2)
    n_power = np.sum(np.abs(noise_fft[mask])**2)
    
    if n_power < 1e-10: return 100.0
    if s_power < 1e-10: return 0.0
    return 10 * np.log10(s_power / n_power)

def calculate_all_metrics(target, output, input_noisy, fs):
    """计算所有指标 (没有任何删减)"""
    metrics = {}
    
    # --- 1. 基础指标 (MSE, PSNR, SNR) ---
    mse = np.mean((target - output) ** 2)
    metrics['mse'] = mse
    
    signal_range = np.max(target) - np.min(target)
    signal_power = np.sum(target ** 2)
    noise_power = np.sum((target - output) ** 2)
    
    if signal_range < 1e-9:
        metrics['psnr'] = 0.0
        metrics['snr'] = 0.0
    else:
        metrics['psnr'] = 100 if mse == 0 else 20 * math.log10(signal_range / math.sqrt(mse))
        metrics['snr'] = 100 if noise_power == 0 else 10 * math.log10(signal_power / noise_power)
            
    # --- 2. 波形相似度 (PCC) ---
    if signal_range < 1e-9:
        metrics['pcc'] = 0.0
    else:
        try:
            val, _ = pearsonr(target, output)
            metrics['pcc'] = val if not np.isnan(val) else 0.0
        except:
            metrics['pcc'] = 0.0
            
    # --- 3. 频域指标 (LSD, InBand-SNR) ---
    metrics['lsd'] = calculate_lsd(target, output, fs)
    metrics['inband_snr'] = calculate_passband_snr(target, output, fs, LOW_CUT, HIGH_CUT)
    
    # --- 4. 阻带衰减 (Low/High Attenuation) ---
    metrics['low_atten'] = calculate_band_attenuation(input_noisy, output, fs, 0.0, LOW_CUT)
    metrics['high_atten'] = calculate_band_attenuation(input_noisy, output, fs, HIGH_CUT, fs/2)
    
    return metrics

def plot_save_comparison(index, input_sig, target_sig, trad_sig, dl_sig, fs, save_dir):
    """绘图"""
    fig = plt.figure(figsize=(16, 12))
    
    # 时域
    plt.subplot(2, 1, 1)
    plt.plot(input_sig, color='lightgray', label='Input', alpha=0.7)
    plt.plot(target_sig, color='black', label='Clean', linestyle='--', alpha=0.8)
    plt.plot(trad_sig, color='green', label='Trad', alpha=0.8)
    plt.plot(dl_sig, color='red', label='DnCNN', alpha=0.9)
    plt.legend()
    plt.title(f"Sample {index} - Time")
    
    # 频域
    plt.subplot(2, 1, 2)
    def get_fft(sig):
        N = len(sig)
        Y = np.abs(fftpack.fft(sig)) / N
        freqs = np.linspace(0, fs/2, N//2)
        return freqs, 20 * np.log10(Y[:N//2] + 1e-12)

    f, Y_in = get_fft(input_sig)
    _, Y_target = get_fft(target_sig)
    _, Y_trad = get_fft(trad_sig)
    _, Y_dl = get_fft(dl_sig)
    
    plt.plot(f, Y_in, color='lightgray', label='Input')
    plt.plot(f, Y_target, color='black', label='Clean', linestyle='--')
    plt.plot(f, Y_trad, color='green', label='Trad')
    plt.plot(f, Y_dl, color='red', label='DnCNN')
    
    plt.axvline(x=LOW_CUT, color='blue', linestyle=':')
    plt.axvline(x=HIGH_CUT, color='blue', linestyle=':')
    plt.axvspan(0, LOW_CUT, color='red', alpha=0.05, label='Low Stop')
    plt.axvspan(HIGH_CUT, fs/2, color='red', alpha=0.05, label='High Stop')
    
    plt.legend()
    plt.title(f"Sample {index} - FFT")
    plt.xlim(0, 4000)
    plt.tight_layout()
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"eval_{index}.png"))
    plt.close()

def run_speed_benchmark(model, device, signal_length=8000, n_loops=100):
    dummy_data = np.random.randn(signal_length)
    # Traditional
    start = time.time()
    for _ in range(n_loops):
        _ = butter_bandpass_filter(dummy_data, LOW_CUT, HIGH_CUT, FS, FILTER_ORDER)
    t_trad = (time.time() - start) / n_loops * 1000 
    
    # AI
    dummy_tensor = torch.randn(1, 1, signal_length).to(device)
    for _ in range(10): _ = model(dummy_tensor) # Warmup
    if device.type == 'cuda': torch.cuda.synchronize()
        
    start = time.time()
    with torch.no_grad():
        for _ in range(n_loops):
            _ = model(dummy_tensor)
            if device.type == 'cuda': torch.cuda.synchronize()
    t_dl = (time.time() - start) / n_loops * 1000 
    return t_trad, t_dl

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    if not TEST_DATASET_PATH.exists():
        print("Dataset not found.")
        return

    # 保持原有的模型实例化方式 (不包含 kernel_size 修改)
    model = DnCNN_1D(in_channels=1, out_channels=1, num_of_layers=17).to(device)
    
    try:
        if MODEL_PATH.exists():
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            print(f"Loaded: {MODEL_PATH.name}")
        else:
            print("Model not found, using random weights.")
    except Exception as e:
        print(f"Load Error: {e}")
        return
    model.eval()
    
    # 列出所有需要的指标
    keys = ['mse', 'psnr', 'snr', 'pcc', 'lsd', 'inband_snr', 'low_atten', 'high_atten']
    methods = ['Baseline', 'Traditional', 'DnCNN']
    results = {m: {k: 0.0 for k in keys} for m in methods}
    
    print("Evaluating...")
    with h5py.File(TEST_DATASET_PATH, 'r') as f:
        noisy_data = f['noisy'][:]
        clean_data = f['clean'][:]
        count = len(noisy_data)
        
        with torch.no_grad():
            for i in range(count):
                input_np = noisy_data[i]
                target_np = clean_data[i]
                
                out_base = input_np
                out_trad = butter_bandpass_filter(input_np, LOW_CUT, HIGH_CUT, FS, FILTER_ORDER)
                
                input_tensor = torch.from_numpy(input_np).unsqueeze(0).unsqueeze(0).to(device)
                out_dl = model(input_tensor).squeeze().cpu().numpy()
                
                if i < 3:
                    plot_save_comparison(i, input_np, target_np, out_trad, out_dl, FS, SAVE_DIR)
                
                # 计算指标
                m_base = calculate_all_metrics(target_np, out_base, input_np, FS)
                for k in keys: results['Baseline'][k] += m_base[k]
                
                m_trad = calculate_all_metrics(target_np, out_trad, input_np, FS)
                for k in keys: results['Traditional'][k] += m_trad[k]
                
                m_dl = calculate_all_metrics(target_np, out_dl, input_np, FS)
                for k in keys: results['DnCNN'][k] += m_dl[k]

    for m in methods:
        for k in keys: results[m][k] /= count
            
    t_trad, t_dl = run_speed_benchmark(model, device)
    
    # ================= 打印完整表格 =================
    print("\n" + "="*200)
    # 调整列宽，确保所有 9 列数据都能放下
    header = (f"{'Method':<12} | {'MSE':<9} | {'SNR':<8} | {'PSNR':<8} | {'PCC':<8} | {'LSD':<8} | "
              f"{'InBandSNR':<10} | {'LoAtten':<10} | {'HiAtten':<10} | {'Time':<8}")
    print(header)
    print(f"{'':<12} | {'(Low)':<9} | {'(High)':<8} | {'(High)':<8} | {'(High)':<8} | {'(Low)':<8} | "
          f"{'(High)':<10} | {'(dB,<0)':<10} | {'(dB,<0)':<10} | {'(ms)':<8}")
    print("-" * 200)
    
    def print_row(name, data, t_cost):
        t_str = f"{t_cost:.3f}" if isinstance(t_cost, float) else "-"
        print(f"{name:<12} | {data['mse']:<9.6f} | {data['snr']:<8.2f} | {data['psnr']:<8.2f} | {data['pcc']:<8.4f} | {data['lsd']:<8.4f} | "
              f"{data['inband_snr']:<10.2f} | {data['low_atten']:<10.2f} | {data['high_atten']:<10.2f} | {t_str:<8}")

    print_row('Noisy', results['Baseline'], '-')
    print_row('Traditional', results['Traditional'], t_trad)
    print_row('DnCNN', results['DnCNN'], t_dl)
    print("="*200)

if __name__ == '__main__':
    main()
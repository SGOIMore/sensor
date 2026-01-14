import numpy as np
import h5py
import os
import json
import datetime
import random
from pathlib import Path
from tqdm import tqdm

# 引入你的生成器 (确保这两个文件在同一目录下)
from complex_noise_generator import ComplexNoiseGenerator
from clean_signal_generator import CleanSignalGenerator

# ================= 配置区域 =================
CONFIG = {
    'fs': 8000,
    'sample_length': 8000,     # 1秒
    'train_samples': 5000,     # 训练集数量
    'test_samples': 500,       # 测试集数量
    'snr_range': (-5, 10),     # 信噪比范围 (dB)
    'output_dir': 'dataset',   # 输出文件夹
    'oob_prob': 0.8,           # 80% 的样本包含带外噪声
    'pure_noise_prob': 0.1,    # 10% 的样本是纯噪声（无有效信号）
    'clip_prob': 0.3           # 30% 的样本发生削波失真
}

def calculate_power(signal):
    return np.mean(signal ** 2)

def generate_oob_interference(length, fs):
    """
    生成带外干扰 (Out-of-Band Interference)
    范围: < 2Hz 和 > 3000Hz
    """
    t = np.arange(length) / fs
    oob_sig = np.zeros(length)
    low_freqs_log = []
    high_freqs_log = []
    
    # --- 1. 低频漂移区 (< 2Hz) ---
    # 随机叠加 1~3 个极低频波
    num_low = random.randint(1, 3)
    for _ in range(num_low):
        freq = random.uniform(0.1, 1.9) # 避开工频，只做极低频漂移
        phase = random.uniform(0, 2 * np.pi)
        amp = random.uniform(0.2, 0.5)
        oob_sig += amp * np.sin(2 * np.pi * freq * t + phase)
        low_freqs_log.append(f"{freq:.1f}")

    # --- 2. 高频干扰区 (> 3000Hz) ---
    # 随机叠加 3~8 个高频波
    num_high = random.randint(3, 8)
    for _ in range(num_high):
        freq = random.uniform(3050, 3950) # 3000Hz ~ 4000Hz
        phase = random.uniform(0, 2 * np.pi)
        amp = random.uniform(0.1, 0.4)
        oob_sig += amp * np.sin(2 * np.pi * freq * t + phase)
        high_freqs_log.append(f"{int(freq)}")

    # 归一化带外噪声，防止数值爆炸
    max_val = np.max(np.abs(oob_sig))
    if max_val > 1e-6:
        oob_sig /= max_val
        
    # 生成描述
    desc_str = ""
    if low_freqs_log:
        desc_str += f"Low({','.join(low_freqs_log)})"
    if high_freqs_log:
        if desc_str: desc_str += " & "
        desc_str += f"High({','.join(high_freqs_log)})"
        
    return oob_sig, desc_str

def generate_h5_dataset(filename, num_samples, clean_gen, noise_gen, config):
    output_dir = Path(config['output_dir'])
    filepath_h5 = output_dir / filename
    filepath_json = output_dir / f"{filepath_h5.stem}_metadata.json"
    
    print(f"正在生成: {filename} ...")
    metadata_records = []
    
    with h5py.File(filepath_h5, 'w') as f:
        # 创建数据集
        dset_noisy = f.create_dataset('noisy', shape=(num_samples, config['sample_length']), dtype='float32')
        dset_clean = f.create_dataset('clean', shape=(num_samples, config['sample_length']), dtype='float32')
        dset_snr   = f.create_dataset('snr',   shape=(num_samples,), dtype='float32')
        
        for i in tqdm(range(num_samples)):
            
            # Step 1: 准备噪声 (环境 + 带外)
            # ---------------------------------------------------
            noise_env, noise_desc = noise_gen.get_complex_noise_cocktail(config['sample_length'])
            
            if random.random() < config['oob_prob']:
                noise_oob, oob_desc = generate_oob_interference(config['sample_length'], config['fs'])
                # 随机权重混合
                oob_weight = random.uniform(0.5, 1.0)
                total_noise = noise_env + (noise_oob * oob_weight)
                final_noise_desc = f"{noise_desc} + OOB[{oob_desc}]"
            else:
                total_noise = noise_env
                final_noise_desc = noise_desc

            # Step 2: 决定是 "纯噪声样本" 还是 "混合样本"
            # ---------------------------------------------------
            is_pure_noise = random.random() < config['pure_noise_prob']
            
            if is_pure_noise:
                # === 纯噪声分支 ===
                # 标签全是0
                clean = np.zeros(config['sample_length'])
                # 输入就是噪声本身
                noisy_signal = total_noise
                
                snr = -99.0 # 标记值
                alpha = 0.0
                final_noise_desc = "[PureNoise] " + final_noise_desc
                
                # 即使是纯噪声，也要模拟幅度，防止一直是最大音量
                # 随机给一个幅度增益
                noisy_signal *= random.uniform(0.1, 1.2)

            else:
                # === 正常混合分支 ===
                clean, _ = clean_gen.get_clean_signal(config['sample_length'])
                
                # 计算 SNR 混合
                snr = np.random.uniform(config['snr_range'][0], config['snr_range'][1])
                
                p_clean = calculate_power(clean)
                p_noise = calculate_power(total_noise)
                
                if p_noise < 1e-10:
                    noisy_signal = clean
                    alpha = 0.0
                else:
                    p_noise_target = p_clean / (10 ** (snr / 10))
                    alpha = np.sqrt(p_noise_target / p_noise)
                    noisy_signal = clean + alpha * total_noise

            # Step 3: 模拟传感器削波 (Clipping)
            # ---------------------------------------------------
            # 在归一化之前，模拟信号过大超过 ADC 量程的情况
            if random.random() < config['clip_prob']:
                # 1. 先放大信号，使其部分超过 1.0
                overdrive_gain = random.uniform(1.2, 2.5)
                noisy_signal = noisy_signal * overdrive_gain
                
                # 2. 硬截断 (模拟 ADC 饱和)
                noisy_signal = np.clip(noisy_signal, -1.0, 1.0)
                
                final_noise_desc += " + [Clipped]"

            # Step 4: 最终安全归一化
            # ---------------------------------------------------
            # 确保最终写入 H5 的数据都在 [-1, 1] 之间
            max_val = np.max(np.abs(noisy_signal))
            if max_val > 1e-6:
                noisy_signal /= max_val
                # 如果不是纯噪声，Clean 标签也要跟随缩放，保持比例
                if not is_pure_noise:
                    clean /= max_val
            
            # Step 5: 写入文件
            # ---------------------------------------------------
            dset_noisy[i] = noisy_signal.astype(np.float32)
            dset_clean[i] = clean.astype(np.float32)
            dset_snr[i]   = snr
            
            record = {
                "index": i,
                "is_pure_noise": bool(is_pure_noise),
                "snr_db": round(float(snr), 2),
                "noise_recipe": final_noise_desc,
                "noise_alpha": round(float(alpha), 4)
            }
            metadata_records.append(record)

    # 保存 JSON 元数据
    dataset_info = {
        "dataset_name": filename,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config_snapshot": config,
        "samples_metadata": metadata_records
    }
    
    with open(filepath_json, 'w', encoding='utf-8') as jf:
        json.dump(dataset_info, jf, indent=4, ensure_ascii=False)
            
    print(f"H5保存完成: {filepath_h5}")
    print(f"JSON保存完成: {filepath_json}")

def main():
    # 路径设置
    current_dir = Path(__file__).resolve().parent
    dataset_root = current_dir / "noise_dataset" 
    output_dir = current_dir / CONFIG['output_dir']
    
    if not output_dir.exists():
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    print(f"数据集存储路径: {output_dir}")
        
    # 初始化生成器
    try:
        noise_gen = ComplexNoiseGenerator(dataset_root, target_fs=CONFIG['fs'])
        clean_gen = CleanSignalGenerator(fs=CONFIG['fs'])
    except Exception as e:
        print(f"初始化生成器失败: {e}")
        print("请检查 complex_noise_generator.py 和 clean_signal_generator.py 是否存在且无误。")
        return

    # 生成训练集
    generate_h5_dataset('train_dataset.h5', CONFIG['train_samples'], clean_gen, noise_gen, CONFIG)
    
    # 生成测试集
    generate_h5_dataset('test_dataset.h5', CONFIG['test_samples'], clean_gen, noise_gen, CONFIG)

    print("\n=== 所有数据集生成工作已完成 ===")

if __name__ == "__main__":
    main()
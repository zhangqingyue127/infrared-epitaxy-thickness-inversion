import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter
import os

plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------- 核心物理模型 ----------------------
def reflectance(rp, rs):
    return (np.abs(rp) ** 2 + np.abs(rs) ** 2) / 2

def sigma(n, d, AOR, wavelength):
    return 2 * np.pi * n * d * np.cos(AOR) / wavelength

def rs(n1, n2, AOI, AOE):
    numerator = n1 * np.cos(AOI) - n2 * np.cos(AOE)
    denominator = n1 * np.cos(AOI) + n2 * np.cos(AOE)
    return numerator / denominator

def rp(n1, n2, AOI, AOE):
    numerator = n2 * np.cos(AOI) - n1 * np.cos(AOE)
    denominator = n2 * np.cos(AOI) + n1 * np.cos(AOE)
    return numerator / denominator

def snells_law(n1, n2, AOI):
    sin_AOE = n1 * np.sin(AOI) / n2
    sin_AOE = np.clip(sin_AOE, -1, 1)
    return np.arcsin(sin_AOE)

def reflectance_model(wavelength, d, n1, n2, alpha_rad):
    n0 = 1.0
    beta = snells_law(n0, n1, alpha_rad)
    theta = snells_law(n1, n2, beta)
    r01_s = rs(n0, n1, alpha_rad, beta)
    r01_p = rp(n0, n1, alpha_rad, beta)
    r12_s = rs(n1, n2, beta, theta)
    r12_p = rp(n1, n2, beta, theta)
    sigma_val = sigma(n1, d, beta, wavelength)
    rs_total = (r01_s + r12_s * np.exp(-2j * sigma_val)) / (1 + r01_s * r12_s * np.exp(-2j * sigma_val))
    rp_total = (r01_p + r12_p * np.exp(-2j * sigma_val)) / (1 + r01_p * r12_p * np.exp(-2j * sigma_val))
    return reflectance(rp_total, rs_total).real

# ---------------------- 数据读取 ----------------------
def read_data(file_path):
    try:
        data = pd.read_excel(file_path)
        return data
    except Exception as e:
        print(f"读取文件 {file_path} 失败: {str(e)}")
        return None

# ---------------------- 极值分段（光滑+prominence） ----------------------
def segment_by_extrema(wavelength, reflectance, prominence=0.01):
    smooth_ref = savgol_filter(reflectance, window_length=21, polyorder=3)
    peaks, _ = find_peaks(smooth_ref, prominence=prominence)
    troughs, _ = find_peaks(-smooth_ref, prominence=prominence)
    extrema_idx = np.sort(np.concatenate([peaks, troughs]))
    if len(extrema_idx) == 0:
        return [], peaks, troughs
    if extrema_idx[0] != 0:
        extrema_idx = np.insert(extrema_idx, 0, 0)
    if extrema_idx[-1] != len(wavelength)-1:
        extrema_idx = np.append(extrema_idx, len(wavelength)-1)
    segments = []
    for i in range(len(extrema_idx)-1):
        idx_start, idx_end = extrema_idx[i], extrema_idx[i+1]
        seg_wl = wavelength[idx_start:idx_end+1]
        seg_ref = reflectance[idx_start:idx_end+1]
        segments.append((seg_wl, seg_ref, idx_start, idx_end))
    return segments, peaks, troughs

# ---------------------- 拟合单段 ----------------------
def fit_single_segment(wavelength, reflectance, alpha_rad, initial_guess, param_bounds):
    def segment_fit_func(wl, d, n1, n2):
        return reflectance_model(wl, d, n1, n2, alpha_rad)
    try:
        popt, _ = curve_fit(segment_fit_func, wavelength, reflectance,
                            p0=initial_guess, bounds=param_bounds,
                            maxfev=20000, ftol=1e-7, xtol=1e-7)
        d_fit, n1_fit, n2_fit = popt
        fitted_ref = segment_fit_func(wavelength, d_fit, n1_fit, n2_fit)
        rms_error = np.sqrt(np.mean((reflectance - fitted_ref) ** 2))
        mse_error = rms_error ** 2
        ss_res = np.sum((reflectance - fitted_ref) ** 2)
        ss_tot = np.sum((reflectance - np.mean(reflectance)) ** 2)
        r_squared = 1 - ss_res / ss_tot
        return d_fit, n1_fit, n2_fit, rms_error, mse_error, r_squared
    except:
        return None, None, None, None, None, None

# ---------------------- 主流程 ----------------------
if __name__ == "__main__":
    file_paths = ['附件3_processed.xlsx', '附件4_processed.xlsx']
    alpha_rad_list = [np.deg2rad(10), np.deg2rad(15)]
    initial_guess = [4.5, 3.0, 3.5]
    param_bounds = ([3.0, 2.5, 3.1], [10.0, 3.5, 4.0])

    output_dir = "第二问光滑prominence极值结果-改初始值"
    os.makedirs(output_dir, exist_ok=True)

    for i, (file_path, alpha_rad) in enumerate(zip(file_paths, alpha_rad_list)):
        file_index = i + 3
        print(f"\n{'='*50}\n处理附件{file_index}: {file_path}, 入射角={np.rad2deg(alpha_rad):.1f}°\n{'='*50}")

        data = read_data(file_path)
        if data is None:
            continue

        wavenumber = data['WN'].values
        wavelength = 10000 / wavenumber
        reflectance_measured = data['Ref'].values / 100.0
        mask = (wavelength >= 0) & (wavelength <= 20)
        wavelength, reflectance_measured = wavelength[mask], reflectance_measured[mask]

        # --- 极值分段 ---
        segments, peaks_idx, troughs_idx = segment_by_extrema(wavelength, reflectance_measured)
        print(f"共找到 {len(peaks_idx)} 个极大值, {len(troughs_idx)} 个极小值, 分段数={len(segments)}")

        results_list = []
        for seg_wl, seg_ref, idx_start, idx_end in segments:
            if len(seg_wl) < 5:
                continue
            d_fit, n1_fit, n2_fit, rms, mse, r2 = fit_single_segment(seg_wl, seg_ref, alpha_rad, initial_guess, param_bounds)
            if d_fit is not None:
                results_list.append({
                    '起始波长 (μm)': seg_wl[0],
                    '结束波长 (μm)': seg_wl[-1],
                    '厚度 d (μm)': d_fit,
                    'n1': n1_fit,
                    'n2': n2_fit,
                    'R²': r2,
                    'RMS': rms,
                    'MSE': mse
                })

        # --- 汇总指标 ---
        d_list = np.array([res['厚度 d (μm)'] for res in results_list])
        n1_list = np.array([res['n1'] for res in results_list])
        n2_list = np.array([res['n2'] for res in results_list])
        r2_list = np.array([res['R²'] for res in results_list])
        rms_list = np.array([res['RMS'] for res in results_list])
        mse_list = np.array([res['MSE'] for res in results_list])
        segment_weights = np.array([res['结束波长 (μm)'] - res['起始波长 (μm)'] for res in results_list])

        weighted_avg_d = np.sum(d_list * segment_weights) / np.sum(segment_weights)
        weighted_avg_n1 = np.sum(n1_list * segment_weights) / np.sum(segment_weights)
        weighted_avg_n2 = np.sum(n2_list * segment_weights) / np.sum(segment_weights)
        weighted_avg_rms = np.sum(rms_list * segment_weights) / np.sum(segment_weights)
        weighted_avg_mse = np.sum(mse_list * segment_weights) / np.sum(segment_weights)
        valid_mask = r2_list >= 0
        if np.any(valid_mask):
            weighted_avg_r2 = np.sum(r2_list[valid_mask] * segment_weights[valid_mask]) / np.sum(segment_weights[valid_mask])
        else:
            weighted_avg_r2 = np.nan

        print(f"\n最终拟合完成：加权平均厚度 d_avg = {weighted_avg_d:.4f} μm, "
              f"n1_avg = {weighted_avg_n1:.4f}, n2_avg = {weighted_avg_n2:.4f}, "
              f"R²_avg = {weighted_avg_r2:.6f}, RMS_avg = {weighted_avg_rms:.6f}, MSE_avg = {weighted_avg_mse:.6f}")

        # --- 可视化 ---
        plt.figure(figsize=(12,6))
        plt.plot(wavelength, reflectance_measured, c='gray', alpha=0.6, label='实测反射率')
        plt.scatter(wavelength[peaks_idx], reflectance_measured[peaks_idx], color='red', s=10, label='极大值')
        plt.scatter(wavelength[troughs_idx], reflectance_measured[troughs_idx], color='blue', s=10, label='极小值')
        plt.xlabel('波长 (μm)')
        plt.ylabel('反射率')
        plt.legend()
        fig_path = f"{output_dir}/附件{file_index}_极值分段-改初始值.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"可视化图已保存: {fig_path}")

        # --- 保存 Excel ---
        df_results = pd.DataFrame(results_list)
        excel_path = f"{output_dir}/附件{file_index}_分段拟合结果-改初始值.xlsx"
        df_results.to_excel(excel_path, index=False)
        print(f"分段拟合结果已保存: {excel_path}")

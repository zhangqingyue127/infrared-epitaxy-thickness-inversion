import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter
import os

# ===============================
# 基础光学函数
# ===============================
def reflectance(rp, rs):
    return (np.abs(rp)**2 + np.abs(rs)**2)/2

def rs(n1, n2, AOI, AOE):
    return (n1*np.cos(AOI) - n2*np.cos(AOE)) / (n1*np.cos(AOI) + n2*np.cos(AOE))

def rp(n1, n2, AOI, AOE):
    return (n2*np.cos(AOI) - n1*np.cos(AOE)) / (n2*np.cos(AOI) + n1*np.cos(AOE))

def snells_law(n1, n2, AOI):
    sin_AOE = n1 * np.sin(AOI) / n2
    sin_AOE = np.clip(sin_AOE, -1, 1)
    return np.arcsin(sin_AOE)

def sigma(n_lambda, d, theta, wavelength):
    return 2 * np.pi * n_lambda * d * np.cos(theta) / wavelength

# ===============================
# Sellmeier色散公式（固定常数）
# ===============================
def sellmeier_n(lambda_um, n1_base):
    B1, B2, B3 = 10.6684293, 0.0030434748, 1.54133408
    C1, C2, C3 = 0.0909121907, 1.28766018, 1218816.0
    return np.sqrt(n1_base**2 + B1*lambda_um**2/(lambda_um**2 - C1) + B2*lambda_um**2/(lambda_um**2 - C2) + B3*lambda_um**2/(lambda_um**2 - C3))

# ===============================
# TMM单膜反射率（使用固定的Sellmeier常数）
# ===============================
def reflectance_TMM(wavelength, d, n1_base, alpha_rad, n2):
    n0 = 1.0
    n1_lambda = sellmeier_n(wavelength, n1_base)
    beta = snells_law(n0, n1_lambda, alpha_rad)
    theta = snells_law(n1_lambda, n2, beta)

    r01_s = rs(n0, n1_lambda, alpha_rad, beta)
    r01_p = rp(n0, n1_lambda, alpha_rad, beta)
    r12_s = rs(n1_lambda, n2, beta, theta)
    r12_p = rp(n1_lambda, n2, beta, theta)

    sigma_val = sigma(n1_lambda, d, beta, wavelength)

    rs_total = (r01_s + r12_s*np.exp(-2j*sigma_val)) / (1 + r01_s*r12_s*np.exp(-2j*sigma_val))
    rp_total = (r01_p + r12_p*np.exp(-2j*sigma_val)) / (1 + r01_p*r12_p*np.exp(-2j*sigma_val))

    return reflectance(rp_total, rs_total).real

# ===============================
# 数据读取
# ===============================
def read_data(file_path):
    return pd.read_excel(file_path)

# ===============================
# 极值分段（光滑 + prominence）
# ===============================
def segment_by_extrema(wavelength, reflectance, window_length=15, polyorder=3, prominence=0.005):
    smoothed = savgol_filter(reflectance, window_length=window_length, polyorder=polyorder)
    peaks, _ = find_peaks(smoothed, prominence=prominence)
    troughs, _ = find_peaks(-smoothed, prominence=prominence)

    extrema_idx = np.sort(np.concatenate([peaks, troughs]))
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

# ===============================
# 拟合单段（多角度）
# ===============================
def fit_single_segment_multi_angle(segments, alpha_list, initial_guess, bounds):
    results_list = []
    d_list, n1_list, n2_list, rms_list, mse_list, r2_list, weights = [], [], [], [], [], [], []

    for seg_wl, seg_ref, idx_start, idx_end in segments:
        if len(seg_wl) < 5:
            continue

        d_seg, n1_seg, n2_seg, rms_seg, mse_seg, r2_seg = [], [], [], [], [], []

        for alpha in alpha_list:
            try:
                # 拟合三个未知量：d, n1_base, n2
                def model(wl, d, n1_base, n2):
                    return reflectance_TMM(wl, d, n1_base, alpha, n2)

                popt, _ = curve_fit(model,
                                    seg_wl,
                                    seg_ref,
                                    p0=initial_guess,
                                    bounds=bounds,
                                    maxfev=20000,
                                    ftol=1e-7, xtol=1e-7)

                fitted = model(seg_wl, *popt)
                rms = np.sqrt(np.mean((seg_ref - fitted)**2))
                mse = rms**2
                ss_res = np.sum((seg_ref - fitted)**2)
                ss_tot = np.sum((seg_ref - np.mean(seg_ref))**2)
                r2 = max(0, 1 - ss_res/ss_tot)

                d_seg.append(popt[0])
                n1_seg.append(popt[1])
                n2_seg.append(popt[2])
                rms_seg.append(rms)
                mse_seg.append(mse)
                r2_seg.append(r2)

            except:
                continue

        if len(d_seg) == 0:
            continue

        # 加权平均
        weight = seg_wl[-1] - seg_wl[0]
        d_list.append(np.mean(d_seg))
        n1_list.append(np.mean(n1_seg))
        n2_list.append(np.mean(n2_seg))
        rms_list.append(np.mean(rms_seg))
        mse_list.append(np.mean(mse_seg))
        r2_list.append(np.mean(r2_seg))
        weights.append(weight)

        results_list.append({
            '起始波长 (μm)': seg_wl[0],
            '结束波长 (μm)': seg_wl[-1],
            '厚度 d (μm)': np.mean(d_seg),
            'n1': np.mean(n1_seg),
            'n2': np.mean(n2_seg),
            'R²': np.mean(r2_seg),
            'RMS': np.mean(rms_seg),
            'MSE': np.mean(mse_seg)
        })

    # 整体加权平均
    d_avg = np.sum(np.array(d_list)*np.array(weights))/np.sum(weights)
    n1_avg = np.sum(np.array(n1_list)*np.array(weights))/np.sum(weights)
    n2_avg = np.sum(np.array(n2_list)*np.array(weights))/np.sum(weights)
    rms_avg = np.sum(np.array(rms_list)*np.array(weights))/np.sum(weights)
    mse_avg = np.sum(np.array(mse_list)*np.array(weights))/np.sum(weights)
    r2_avg = np.sum(np.array(r2_list)*np.array(weights))/np.sum(weights)

    return results_list, d_avg, n1_avg, n2_avg, r2_avg, rms_avg, mse_avg

# ===============================
# 主流程
# ===============================
def main():
    file_paths = ['附件3_processed.xlsx', '附件4_processed.xlsx']
    angles_deg = [10, 15]
    alpha_list = [np.deg2rad(a) for a in angles_deg]

    # 拟合初值和边界 [d, n1_base, n2]
    initial_guess = [4.5 ,3.0, 3.5]
    bounds = ([3.0, 2.5, 3.1], [10.0, 3.5, 4.0])

    os.makedirs("第三问极值分段拟合结果_TMM", exist_ok=True)

    for i, file_path in enumerate(file_paths):
        file_index = i + 3
        print(f"\n{'='*50}\n处理附件{file_index}: {file_path}\n{'='*50}")

        data = read_data(file_path)
        wavelength = 10000 / data['WN'].values
        reflectance_measured = data['Ref'].values / 100

        mask = (wavelength >= 0) & (wavelength <= 20)
        wavelength, reflectance_measured = wavelength[mask], reflectance_measured[mask]

        segments, peaks_idx, troughs_idx = segment_by_extrema(
            wavelength, reflectance_measured, window_length=15, polyorder=3, prominence=0.005
        )
        print(f"共找到 {len(peaks_idx)} 个极大值, {len(troughs_idx)} 个极小值, 分段数={len(segments)}")

        results_list, d_avg, n1_avg, n2_avg, r2_avg, rms_avg, mse_avg = fit_single_segment_multi_angle(
            segments, alpha_list, initial_guess, bounds
        )

        print(f"\n最终拟合完成：加权平均厚度 d_avg = {d_avg:.4f} μm, "
              f"n1_avg = {n1_avg:.4f}, n2_avg = {n2_avg:.4f}, "
              f"R²_avg = {r2_avg:.6f}, RMS_avg = {rms_avg:.6f}, MSE_avg = {mse_avg:.6f}")

        # 绘图
        plt.figure(figsize=(12,6))
        plt.plot(wavelength, reflectance_measured, c='gray', alpha=0.6, label='实测反射率')
        plt.scatter(wavelength[peaks_idx], reflectance_measured[peaks_idx], color='red', s=5, label='极大值')
        plt.scatter(wavelength[troughs_idx], reflectance_measured[troughs_idx], color='blue', s=5, label='极小值')
        plt.xlabel('波长 (μm)')
        plt.ylabel('反射率')
        plt.title(f'附件{file_index} 极值分段与拟合结果_TMM')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.savefig(f"第三问极值分段拟合结果_TMM/附件{file_index}_极值分段.png", dpi=300, bbox_inches='tight')
        plt.close()

        df_results = pd.DataFrame(results_list)
        excel_path = f"第三问极值分段拟合结果_TMM/附件{file_index}_分段拟合结果.xlsx"
        df_results.to_excel(excel_path, index=False)
        print(f"第三问分段拟合结果已保存: {excel_path}")

if __name__ == "__main__":
    main()

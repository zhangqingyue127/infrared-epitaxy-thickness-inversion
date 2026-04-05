import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter
import os

plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ==================================================
# 公共函数
# ==================================================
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

# ==================================================
# 方法一：多光束干涉 + Sellmeier 色散
# ==================================================
def sellmeier_n(lambda_um, n1_base, A, B, C, D):
    return np.sqrt(n1_base**2 + A*lambda_um**2/(lambda_um**2 - B) +
                   C*lambda_um**2/(lambda_um**2 - D))

def reflectance_TMM(wavelength, d, n1_base, A, B, C, D, alpha_rad, n2):
    n0 = 1.0
    n1_lambda = sellmeier_n(wavelength, n1_base, A, B, C, D)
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

# ==================================================
# 方法二：单次反射模型
# ==================================================
def reflectance_model_simple(wavelength, d, n1, n2, alpha_rad):
    n0 = 1.0
    beta = snells_law(n0, n1, alpha_rad)
    theta = snells_law(n1, n2, beta)
    r01_s = rs(n0, n1, alpha_rad, beta)
    r01_p = rp(n0, n1, alpha_rad, beta)
    r12_s = rs(n1, n2, beta, theta)
    r12_p = rp(n1, n2, beta, theta)
    sigma_val = sigma(n1, d, beta, wavelength)
    rs_total = (r01_s + r12_s*np.exp(-2j*sigma_val)) / (1 + r01_s*r12_s*np.exp(-2j*sigma_val))
    rp_total = (r01_p + r12_p*np.exp(-2j*sigma_val)) / (1 + r01_p*r12_p*np.exp(-2j*sigma_val))
    return reflectance(rp_total, rs_total).real

# ==================================================
# 数据读取与分段
# ==================================================
def read_data(file_path):
    return pd.read_excel(file_path)

def segment_by_extrema(wavelength, reflectance, window_length=15, polyorder=3, prominence=0.005):
    smoothed = savgol_filter(reflectance, window_length=window_length, polyorder=polyorder)
    peaks, _ = find_peaks(smoothed, prominence=prominence)
    troughs, _ = find_peaks(-smoothed, prominence=prominence)
    extrema_idx = np.sort(np.concatenate([peaks, troughs]))
    if len(extrema_idx) == 0:
        return [], 0, 0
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
    return segments, len(peaks), len(troughs)

# ==================================================
# 主流程
# ==================================================
def main():
    file_paths = ['附件3_processed.xlsx', '附件4_processed.xlsx']
    angles_deg = [10, 15]
    alpha_list = [np.deg2rad(a) for a in angles_deg]

    # 初始值 & 边界
    initial_guess_TMM = [4.5, 3.0, 0.5, 0.01, 0.01, 0.01, 3.5]
    bounds_TMM = ([3.0, 2.5, 0.0, 0.001, 0.0, 0.0, 3.1],
                  [10.0, 3.5, 1.0, 0.1, 0.1, 0.1, 4.0])
    initial_guess_simple = [4.5, 3.0, 3.5]
    bounds_simple = ([3.0, 2.5, 2.7], [10.0, 3.5, 4.0])

    os.makedirs("分段对比度拟合结果-改初始值", exist_ok=True)

    for file_path, alpha_rad in zip(file_paths, alpha_list):
        print("="*60)
        print(f"处理附件: {file_path}")

        data = read_data(file_path)
        wavelength = 10000 / data['WN'].values
        reflectance_measured = data['Ref'].values / 100
        mask = (wavelength >= 0) & (wavelength <= 20)
        wavelength, reflectance_measured = wavelength[mask], reflectance_measured[mask]

        # === 分段 ===
        segments, n_peaks, n_troughs = segment_by_extrema(wavelength, reflectance_measured)
        fitted_all = np.zeros_like(reflectance_measured)
        results = []

        # === 分段拟合 ===
        for seg_wl, seg_ref, idx_start, idx_end in segments:
            # 计算该段对比度
            Rmax_seg, Rmin_seg = np.max(seg_ref), np.min(seg_ref)
            contrast_seg = (Rmax_seg - Rmin_seg) / (Rmax_seg + Rmin_seg)
            # 选择模型
            if contrast_seg > 0.7:
                model = lambda wl, d, n1_base, A, B, C, D, n2: reflectance_TMM(wl, d, n1_base, A, B, C, D, alpha_rad, n2)
                init, bounds = initial_guess_TMM, bounds_TMM
                use_TMM = True
            else:
                model = lambda wl, d, n1, n2: reflectance_model_simple(wl, d, n1, n2, alpha_rad)
                init, bounds = initial_guess_simple, bounds_simple
                use_TMM = False

            try:
                popt, _ = curve_fit(model, seg_wl, seg_ref, p0=init, bounds=bounds, maxfev=10000)
            except:
                popt = init
            fitted_seg = model(seg_wl, *popt)
            fitted_all[idx_start:idx_end+1] = fitted_seg

            # 误差指标
            rms = np.sqrt(np.mean((seg_ref - fitted_seg)**2))
            ss_res = np.sum((seg_ref - fitted_seg)**2)
            ss_tot = np.sum((seg_ref - np.mean(seg_ref))**2)
            r2 = max(0, 1 - ss_res/ss_tot)

            # 保存每段结果
            if use_TMM:
                d, n1_base, A, B, C, D, n2 = popt
                results.append({
                    '起始波长 (μm)': seg_wl[0],
                    '结束波长 (μm)': seg_wl[-1],
                    '厚度 d (μm)': d,
                    'n1_base': n1_base,
                    'n2': n2,
                    'R²': r2,
                    'RMS': rms,
                    'Contrast_seg': contrast_seg,
                    '模型': 'TMM'
                })
            else:
                d, n1, n2 = popt
                results.append({
                    '起始波长 (μm)': seg_wl[0],
                    '结束波长 (μm)': seg_wl[-1],
                    '厚度 d (μm)': d,
                    'n1_base': n1,
                    'n2': n2,
                    'R²': r2,
                    'RMS': rms,
                    'Contrast_seg': contrast_seg,
                    '模型': 'Simple'
                })

        # === 保存 Excel & 加权平均 ===
        df_results = pd.DataFrame(results)
        df_results.to_excel(f"分段对比度拟合结果-改初始值/{file_path.split('.')[0]}_拟合结果-改初始值.xlsx", index=False)
        print(f"结果已保存: 分段对比度拟合结果-改初始值/{file_path.split('.')[0]}_拟合结果-改初始值.xlsx")

        # 加权平均
        if results:
            weights = [r['R²'] for r in results]
            sum_w = sum(weights) if sum(weights) > 0 else 1.0
            d_avg = sum(r['厚度 d (μm)']*w for r, w in zip(results, weights))/sum_w
            n1_avg = sum(r['n1_base']*w for r, w in zip(results, weights))/sum_w
            n2_avg = sum(r['n2']*w for r, w in zip(results, weights))/sum_w
            r2_avg = sum(r['R²']*w for r, w in zip(results, weights))/sum_w
            rms_avg = sum(r['RMS']*w for r, w in zip(results, weights))/sum_w
            mse_avg = sum((r['RMS']**2)*w for r, w in zip(results, weights))/sum_w

            print(f"共找到 {n_peaks} 个极大值, {n_troughs} 个极小值, 分段数={len(results)}")
            print(f"最终拟合完成：加权平均厚度 d_avg = {d_avg:.4f} μm, "
                  f"n1_avg = {n1_avg:.4f}, n2_avg = {n2_avg:.2f}, "
                  f"R²_avg = {r2_avg:.6f}, RMS_avg = {rms_avg:.6f}, MSE_avg = {mse_avg:.6f}")
        else:
            print("未能成功完成任何分段拟合.")

        # === 绘图 ===
        plt.figure(figsize=(12,6))
        plt.plot(wavelength, reflectance_measured, c='gray', label='实测反射率')
        plt.plot(wavelength, fitted_all, c='red', label='拟合曲线')
        plt.xlabel("波长 (μm)")
        plt.ylabel("反射率")
        plt.legend()
        plt.title(f"{file_path} - 分段拟合")
        plt.savefig(f"分段对比度拟合结果-改初始值/{file_path.split('.')[0]}_拟合曲线-改初始值.png", dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    main()

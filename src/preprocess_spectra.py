import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["text.usetex"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["mathtext.default"] = "it"

plt.rcParams["figure.titlesize"] = 13
plt.rcParams["axes.titlesize"] = 10
plt.rcParams["axes.labelsize"] = 9
plt.rcParams["xtick.labelsize"] = 8
plt.rcParams["ytick.labelsize"] = 8
plt.rcParams["legend.fontsize"] = 7

def knn_tc(data, k):
    sj_filled = data.copy()
    qs_ref = sj_filled['Ref'].isna()
    if not qs_ref.any():
        return sj_filled

    pt_mask = sj_filled['WN'].notna() & sj_filled['Ref'].notna()
    pt_wn = sj_filled.loc[pt_mask, 'WN'].values
    pt_ref = sj_filled.loc[pt_mask, 'Ref'].values

    for idx in sj_filled[qs_ref].index:
        curr_wn = sj_filled.loc[idx, 'WN']
        if pd.isna(curr_wn):
            sj_filled.loc[idx, 'Ref'] = pt_ref.mean()
            continue

        dist = np.abs(pt_wn - curr_wn)
        sorted_idx = np.argsort(dist)
        selected_ref = pt_ref[sorted_idx[:min(k, len(sorted_idx))]]
        sj_filled.loc[idx, 'Ref'] = selected_ref.mean()

    return sj_filled

wj_paths = ['附件1.xlsx', '附件2.xlsx', '附件3.xlsx', '附件4.xlsx']
wj_descs = ['碳化硅-10°', '碳化硅-15°', '硅-10°', '硅-15°']
n_wjs = len(wj_paths)
raw_datas = []
cl_datas = []  # 存储处理后的有效数据（对应附件1~4）
phys_abpt = []

print("1. 读取原始数据...")
for i in range(n_wjs):
    try:
        data = pd.read_excel(wj_paths[i], names=['WN', 'Ref'])
        raw_datas.append(data)
    except Exception as e:
        print(f"  读取{wj_descs[i]}失败: {str(e)}")
        raw_datas.append(pd.DataFrame(columns=['WN', 'Ref']))

print("\n2. 预处理数据...")
for i in range(n_wjs):
    if raw_datas[i].empty:
        cl_datas.append(pd.DataFrame(columns=['WN', 'Ref']))
        phys_abpt.append(pd.DataFrame(columns=['WN', 'Ref']))
        print(f"  {wj_descs[i]}: 无数据，跳过预处理")
        continue

    data = raw_datas[i].copy()
    wj_desc = wj_descs[i]

    if data['WN'].isna().any():
        data['WN'] = data['WN'].interpolate(method='linear')
        print(f"  {wj_desc}: 波数缺失值已填充")

    if data['Ref'].isna().any():
        data = knn_tc(data, k=5)
        print(f"  {wj_desc}: 反射率缺失值已填充")

    abpt_mask = (data['WN'] <= 0) | (data['Ref'] < 0) | (data['Ref'] > 100)
    abpt_data = data[abpt_mask].copy()
    valid_data = data[~abpt_mask].copy()

    phys_abpt.append(abpt_data)
    cl_datas.append(valid_data)  # 处理后的有效数据存入cl_datas

    print(f"  {wj_desc}：{len(raw_datas[i])}行→{len(valid_data)}行，物理异常值：{len(abpt_data)}个")

print("\n3. 绘制并保存预处理后数据图...")
ys_valid = (0.1, 0.2, 0.4)
ys_abpt = (0.8, 0.1, 0.1)
line_width_valid = 1.2
line_width_abpt = 1.0

fig_proc = plt.figure(figsize=(12, 8), num='预处理后数据', facecolor='white')

for i in range(n_wjs):
    if cl_datas[i].empty:
        continue

    valid_data = cl_datas[i].copy()
    abpt_data = phys_abpt[i].copy()
    wj_desc = wj_descs[i]

    plt.subplot(2, 2, i + 1)

    if not abpt_data.empty:
        abpt_sorted = abpt_data.sort_values(by='WN')
        plt.plot(abpt_sorted['WN'], abpt_sorted['Ref'],
                 color=ys_abpt, linewidth=line_width_abpt,
                 label='物理异常值')

    valid_sorted = valid_data.sort_values(by='WN')
    plt.plot(valid_sorted['WN'], valid_sorted['Ref'],
             color=ys_valid, linewidth=line_width_valid,
             label='有效数据')

    plt.xlabel(r'波数 (cm$^{-1}$)', fontsize=11, fontweight='bold')
    plt.ylabel('反射率 (%)', fontsize=11, fontweight='bold')
    plt.title(f'{wj_desc} - 预处理后', fontsize=12, fontweight='bold')
    plt.ylim(-5, 105)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)

    if not abpt_data.empty:
        plt.legend(loc='best', fontsize=9)

plt.tight_layout()
try:
    plt.savefig('预处理后数据图-2.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("  预处理后数据图已保存为PNG")
except Exception as e:
    print(f"  保存图片失败: {str(e)}")
plt.close(fig_proc)

print("\n4. 计算清洗后数据统计信息...")
stats_summary = []

for i in range(n_wjs):
    if raw_datas[i].empty:
        stats_summary.append(None)
        print(f"  {wj_descs[i]}: 无数据，跳过统计")
        continue

    wj_desc = wj_descs[i]
    raw_data = raw_datas[i].copy()
    cl_data = cl_datas[i].copy()

    y_data = raw_data.copy()
    if y_data['WN'].isna().any():
        y_data['WN'] = y_data['WN'].interpolate(method='linear')
    if y_data['Ref'].isna().any():
        y_data = knn_tc(y_data, k=5)

    y_stats = {
        'wn_min': y_data['WN'].min(),
        'wn_max': y_data['WN'].max(),
        'wn_range': y_data['WN'].max() - y_data['WN'].min(),
        'ref_min': y_data['Ref'].min(),
        'ref_max': y_data['Ref'].max(),
        'ref_mean': y_data['Ref'].mean(),
        'ref_std': y_data['Ref'].std(),
        'density': len(y_data) / (y_data['WN'].max() - y_data['WN'].min()) if y_data['WN'].max() > y_data[
            'WN'].min() else 0
    }

    post_stats = {
        'wn_min': cl_data['WN'].min() if not cl_data.empty else 0,
        'wn_max': cl_data['WN'].max() if not cl_data.empty else 0,
        'wn_range': (cl_data['WN'].max() - cl_data['WN'].min()) if not cl_data.empty else 0,
        'ref_min': cl_data['Ref'].min() if not cl_data.empty else 0,
        'ref_max': cl_data['Ref'].max() if not cl_data.empty else 0,
        'ref_mean': cl_data['Ref'].mean() if not cl_data.empty else 0,
        'ref_std': cl_data['Ref'].std() if not cl_data.empty else 0,
        'density': (len(cl_data) / (
                    cl_data['WN'].max() - cl_data['WN'].min())) if not cl_data.empty and
                                                                                 cl_data['WN'].max() >
                                                                                 cl_data['WN'].min() else 0
    }

    stats_summary.append({
        'wj_desc': wj_desc,
        'y': y_stats,
        'post': post_stats
    })

    print(f"\n【{wj_desc}】统计详情:")
    print(f"预处理前 - 波数: {y_stats['wn_min']:.2f}~{y_stats['wn_max']:.2f} cm⁻¹ | "
          f"反射率: {y_stats['ref_min']:.2f}~{y_stats['ref_max']:.2f}% (均值:{y_stats['ref_mean']:.2f}±{y_stats['ref_std']:.2f}) | "
          f"密度:{y_stats['density']:.4f}点/cm⁻¹")
    print(f"预处理后 - 波数: {post_stats['wn_min']:.2f}~{post_stats['wn_max']:.2f} cm⁻¹ | "
          f"反射率: {post_stats['ref_min']:.2f}~{post_stats['ref_max']:.2f}% (均值:{post_stats['ref_mean']:.2f}±{post_stats['ref_std']:.2f}) | "
          f"密度:{post_stats['density']:.4f}点/cm⁻¹")

print("\n5. 绘制并保存预处理前后统计对比图...")

if any(stats is not None for stats in stats_summary):
    groups = [[0, 1], [2, 3]]
    group_titles = ['碳化硅晶圆', '硅晶圆']
    bar_width = 0.3
    color_y = (0.75, 0.85, 0.95)
    color_post = (0.1, 0.2, 0.4)
    line_color_y = (0.6, 0.7, 0.8)
    line_color_post = (0.05, 0.1, 0.2)

    fig_compare = plt.figure(figsize=(15, 10), num='统计对比', facecolor='white')
    gs = GridSpec(2, 3, wspace=0.6, hspace=0.3)

    for g_idx, (group, group_title) in enumerate(zip(groups, group_titles)):
        hl_sj = [i for i in group if stats_summary[i] is not None]
        if len(hl_sj) < 2:
            continue

        y_wn_range = [stats_summary[i]['y']['wn_range'] for i in hl_sj]
        post_wn_range = [stats_summary[i]['post']['wn_range'] for i in hl_sj]
        y_ref_mean = [stats_summary[i]['y']['ref_mean'] for i in hl_sj]
        post_ref_mean = [stats_summary[i]['post']['ref_mean'] for i in hl_sj]
        y_ref_std = [stats_summary[i]['y']['ref_std'] for i in hl_sj]
        post_ref_std = [stats_summary[i]['post']['ref_std'] for i in hl_sj]
        y_density = [stats_summary[i]['y']['density'] for i in hl_sj]
        post_density = [stats_summary[i]['post']['density'] for i in hl_sj]
        x_labels = [wj_descs[i] for i in hl_sj]
        x_pos = np.arange(len(x_labels))

        ax1 = fig_compare.add_subplot(gs[g_idx, 0])
        ax1.bar(x_pos - bar_width / 2, y_wn_range, bar_width,
                facecolor=color_y, edgecolor=line_color_y, label='预处理前')
        ax1.bar(x_pos + bar_width / 2, post_wn_range, bar_width,
                facecolor=color_post, edgecolor=line_color_post, label='预处理后')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(x_labels, rotation=15, ha='right', fontsize=8)
        ax1.set_ylabel(r'波数范围 (cm$^{-1}$)', fontsize=10)
        ax1.set_title(f'{group_title} - 波数范围', fontsize=11, fontweight='bold')
        ax1.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)

        ax2 = fig_compare.add_subplot(gs[g_idx, 1])
        ax2.errorbar(x_pos - bar_width / 2, y_ref_mean, yerr=y_ref_std,
                     fmt='o-', color=line_color_y, markerfacecolor=color_y,
                     markeredgecolor=line_color_y, markersize=5, linewidth=1.2, label='预处理前')
        ax2.errorbar(x_pos + bar_width / 2, post_ref_mean, yerr=post_ref_std,
                     fmt='s-', color=line_color_post, markerfacecolor=color_post,
                     markeredgecolor=line_color_post, markersize=5, linewidth=1.2, label='预处理后')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(x_labels, rotation=15, ha='right', fontsize=8)
        ax2.set_ylabel('反射率均值 (%)', fontsize=10)
        ax2.set_title(f'{group_title} - 反射率均值±标准差', fontsize=11, fontweight='bold')
        ax2.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)

        ax3 = fig_compare.add_subplot(gs[g_idx, 2])
        ax3.bar(x_pos - bar_width / 2, y_density, bar_width,
                facecolor=color_y, edgecolor=line_color_y, label='预处理前')
        ax3.bar(x_pos + bar_width / 2, post_density, bar_width,
                facecolor=color_post, edgecolor=line_color_post, label='预处理后')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(x_labels, rotation=15, ha='right', fontsize=8)
        ax3.set_ylabel(r'数据密度 (点$\cdot$cm$^{-1}$)', fontsize=10)
        ax3.set_title(f'{group_title} - 数据密度', fontsize=11, fontweight='bold')
        ax3.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)

    try:
        plt.savefig('预处理前后统计对比图-2.png', dpi=300, bbox_inches='tight', facecolor='white')
        print("  预处理前后统计对比图已保存为PNG")
    except Exception as e:
        print(f"  保存对比图失败: {str(e)}")
    plt.close(fig_compare)
else:
    print("  无有效数据，跳过对比图绘制")

print("\n6. 生成统计汇总表...")
summary_data = []
for stats in stats_summary:
    if stats is None:
        continue
    row = {
        '文件描述': stats['wj_desc'],
        '预处理前波数_min(cm⁻¹)': stats['y']['wn_min'],
        '预处理前波数_max(cm⁻¹)': stats['y']['wn_max'],
        '预处理前波数范围(cm⁻¹)': stats['y']['wn_range'],
        '预处理后波数_min(cm⁻¹)': stats['post']['wn_min'],
        '预处理后波数_max(cm⁻¹)': stats['post']['wn_max'],
        '预处理后波数范围(cm⁻¹)': stats['post']['wn_range'],
        '预处理前反射率均值(%)': stats['y']['ref_mean'],
        '预处理前反射率标准差(%)': stats['y']['ref_std'],
        '预处理前反射率_min(%)': stats['y']['ref_min'],
        '预处理前反射率_max(%)': stats['y']['ref_max'],
        '预处理后反射率均值(%)': stats['post']['ref_mean'],
        '预处理后反射率标准差(%)': stats['post']['ref_std'],
        '预处理后反射率_min(%)': stats['post']['ref_min'],
        '预处理后反射率_max(%)': stats['post']['ref_max'],
        '预处理前数据密度(点/cm⁻¹)': stats['y']['density'],
        '预处理后数据密度(点/cm⁻¹)': stats['post']['density']
    }
    summary_data.append(row)

if summary_data:
    summary_table = pd.DataFrame(summary_data)
    print("\n统计汇总表:")
    print(summary_table.round(4))

    # 保存统计汇总表为Excel
    try:
        summary_table.to_excel('数据统计汇总表.xlsx', index=False, engine='openpyxl')
        print("  统计汇总表已保存为 '数据统计汇总表.xlsx'")
    except Exception as e:
        print(f"  保存统计汇总表失败: {str(e)}")
else:
    print("  无有效数据生成汇总表")

# 7. 保存处理后的数据到Excel（所有附件分别保存）
print("\n7. 保存处理后的数据到Excel...")
# 修正映射关系，确保每个附件对应独立文件
save_mapping = [
    (0, '附件1_processed.xlsx'),  # 附件1处理后数据
    (1, '附件2_processed.xlsx'),  # 附件2处理后数据
    (2, '附件3_processed.xlsx'),  # 附件3处理后数据
    (3, '附件4_processed.xlsx')   # 附件4处理后数据
]

for idx, save_name in save_mapping:
    if idx < len(cl_datas) and not cl_datas[idx].empty:
        try:
            cl_datas[idx].to_excel(save_name, index=False, engine='openpyxl')
            print(f"  处理后数据已保存为: {save_name} (共{len(cl_datas[idx])}行)")
        except Exception as e:
            print(f"  保存{save_name}失败: {str(e)}")
    else:
        print(f"  警告：索引{idx}对应的处理后数据为空，无法保存{save_name}")

print("\n数据处理、统计分析及文件保存全部完成！")

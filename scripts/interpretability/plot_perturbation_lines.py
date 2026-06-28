#!/usr/bin/env python
# coding: utf-8
import os, sys
# ---- auto-fixed paths ----
_script_dir = os.path.dirname(os.path.abspath(__file__))
_cur = _script_dir
for _ in range(5):
    if os.path.isdir(os.path.join(_cur, 'gdf_rna')):
        REPO_ROOT = _cur
        break
    _cur = os.path.dirname(_cur)
else:
    REPO_ROOT = os.path.dirname(_script_dir)
sys.path.insert(0, REPO_ROOT)
MODEL_NAME = "zhihan1996/DNABERT-2-117M"
# -------------------------


import os
import pandas as pd
import matplotlib.pyplot as plt

# 为了生成矢量图时不乱码
import matplotlib

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# =========================================================================
# 📂 1. 路径配置
# =========================================================================
# 读取汇总表
CSV_FILE_PATH = os.path.join(REPO_ROOT, "summary_tables", "Perturbation_Analysis",
                             "Perturbation_Robustness_Results.csv")

# 新建专属的图片输出子文件夹
OUTPUT_IMG_DIR = os.path.join(REPO_ROOT, "summary_tables", "Perturbation_Analysis", "Figures")
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

# =========================================================================
# 🎨 2. 绘图样式配置 (SCI 顶刊风格)
# =========================================================================
# A: 单修饰多指标图的样式
METRICS_STYLE = {
    'AUC': {'marker': 'o', 'color': '#d62728', 'linestyle': '-'},  # 红色 实心圆
    'Accuracy': {'marker': 's', 'color': '#1f77b4', 'linestyle': '-'},  # 蓝色 方块
    'MCC': {'marker': '^', 'color': '#2ca02c', 'linestyle': '--'},  # 绿色 上三角
    'F1-Score': {'marker': 'D', 'color': '#ff7f0e', 'linestyle': '-.'},  # 橙色 菱形
    'Sn (TPR)': {'marker': 'v', 'color': '#9467bd', 'linestyle': ':'},  # 紫色 下三角
    'Sp (TNR)': {'marker': 'p', 'color': '#8c564b', 'linestyle': '-'}  # 棕色 五边形
}

# B: 大合集 AUC 专用样式 (12种高对比度搭配)
ALL_MOD_STYLES = [
    {'color': '#1f77b4', 'marker': 'o'},  # 蓝
    {'color': '#ff7f0e', 'marker': 's'},  # 橙
    {'color': '#2ca02c', 'marker': '^'},  # 绿
    {'color': '#d62728', 'marker': 'D'},  # 红
    {'color': '#9467bd', 'marker': 'v'},  # 紫
    {'color': '#8c564b', 'marker': 'p'},  # 棕
    {'color': '#e377c2', 'marker': 'h'},  # 粉
    {'color': '#7f7f7f', 'marker': '*'},  # 灰
    {'color': '#bcbd22', 'marker': 'X'},  # 黄绿
    {'color': '#17becf', 'marker': 'd'},  # 青
    {'color': '#000000', 'marker': 'P'},  # 黑
    {'color': '#ff1493', 'marker': '>'}  # 亮粉
]

# =========================================================================
# 🚀 3. 核心绘图逻辑
# =========================================================================

def plot_individual_robustness(df, modifications):
    """任务一：为每个修饰单独画 6 个指标的折线图"""
    print(f"\n🎨 正在生成 【单个修饰-全指标】 扰动图...")
    for mod in modifications:
        df_mod = df[df['Modification'] == mod].sort_values(by='Perturbation_Probability')
        x_probs = df_mod['Perturbation_Probability'].values

        plt.figure(figsize=(9, 6), dpi=300)

        for metric, style in METRICS_STYLE.items():
            if metric in df_mod.columns:
                plt.plot(x_probs, df_mod[metric].values,
                         label=metric, marker=style['marker'], markersize=8,
                         color=style['color'], linestyle=style['linestyle'],
                         linewidth=2.5, alpha=0.9)

        x_labels = [f"{int(p * 100)}%" for p in x_probs]
        plt.xticks(x_probs, x_labels, fontsize=12, fontweight='bold')
        plt.yticks(fontsize=12)

        # 锁定 Y 轴消除断崖式错觉
        plt.ylim(0.45, 1.05)
        plt.xlim(-0.002, max(x_probs) + 0.002)

        plt.title(f'Robustness Analysis against Perturbation - {mod}', fontsize=16, fontweight='bold', pad=15)
        plt.xlabel('Perturbation Probability', fontsize=14, fontweight='bold')
        plt.ylabel('Performance Metrics', fontsize=14, fontweight='bold')

        plt.grid(True, linestyle='--', alpha=0.6)
        ax = plt.gca()
        for spine in ax.spines.values(): spine.set_linewidth(1.5)
        plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=11, frameon=True, edgecolor='black')

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_IMG_DIR, f"{mod}_Robustness_LineChart.pdf"), format='pdf', bbox_inches='tight')
        plt.savefig(os.path.join(OUTPUT_IMG_DIR, f"{mod}_Robustness_LineChart.png"), dpi=600, bbox_inches='tight')
        plt.close()

def plot_aggregate_auc_robustness(df, modifications):
    """任务二：将所有修饰的 AUC 变化画在一张大图上"""
    print(f"\n🎨 正在生成 【全修饰-AUC大合集】 扰动图...")

    plt.figure(figsize=(10, 6), dpi=300)

    x_probs = None

    # 遍历画出 12 条线
    for idx, mod in enumerate(modifications):
        df_mod = df[df['Modification'] == mod].sort_values(by='Perturbation_Probability')
        x_probs = df_mod['Perturbation_Probability'].values
        y_auc = df_mod['AUC'].values

        # 安全获取样式（万一超出了12种修饰，循环使用样式）
        style = ALL_MOD_STYLES[idx % len(ALL_MOD_STYLES)]

        plt.plot(x_probs, y_auc,
                 label=mod,
                 marker=style['marker'],
                 markersize=7,
                 color=style['color'],
                 linestyle='-',
                 linewidth=2.0,
                 alpha=0.85)  # 透明度设为0.85防止多线相互遮挡

    if x_probs is not None:
        x_labels = [f"{int(p * 100)}%" for p in x_probs]
        plt.xticks(x_probs, x_labels, fontsize=12, fontweight='bold')
    plt.yticks(fontsize=12)

    # 💡 因为 AUC 下降最少，为了能看清多条线的细微差别，Y轴下限提高到 0.60
    plt.ylim(0.60, 1.05)
    plt.xlim(-0.002, max(x_probs) + 0.002) if x_probs is not None else None

    # 精简标题，不冗长
    plt.title('AUC Robustness Comparison', fontsize=18, fontweight='bold', pad=15)
    plt.xlabel('Perturbation Probability', fontsize=14, fontweight='bold')
    plt.ylabel('AUC Score', fontsize=14, fontweight='bold')

    plt.grid(True, linestyle=':', alpha=0.8)
    ax = plt.gca()
    for spine in ax.spines.values(): spine.set_linewidth(1.5)

    # 图例双列排布，防止太长
    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=11,
               frameon=True, edgecolor='black', ncol=1 if len(modifications) <= 8 else 2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_IMG_DIR, "All_Modifications_AUC_Robustness.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(OUTPUT_IMG_DIR, "All_Modifications_AUC_Robustness.png"), dpi=600, bbox_inches='tight')
    plt.close()

# =========================================================================
# 🏁 启动程序
# =========================================================================
if __name__ == "__main__":
    print(f"🔍 正在读取扰动数据: {CSV_FILE_PATH}")
    if not os.path.exists(CSV_FILE_PATH):
        print("❌ 错误：找不到 CSV 数据文件，请确认抗噪测试已成功跑完！")
        exit()

    df = pd.read_csv(CSV_FILE_PATH)

    # 保持我们在代码里习惯的修饰排版顺序
    ordered_mods = ['m6A', 'm5C', 'Am', 'Cm', 'Gm', 'Tm', 'm5U', 'm1A', 'm6Am', 'm7G', 'AtoI', 'hPsi']
    available_mods = df['Modification'].unique()
    # 取交集，保证画图的顺序是固定的
    target_mods = [m for m in ordered_mods if m in available_mods]
    # 如果有未知修饰也加在后面
    for m in available_mods:
        if m not in target_mods: target_mods.append(m)

    if len(target_mods) == 0:
        print("⚠️ CSV 文件中没有数据！")
        exit()

    # 1. 生成单修饰全指标图 (比如 m6A_Robustness_LineChart.pdf)
    plot_individual_robustness(df, target_mods)

    # 2. 生成全修饰 AUC 大合集图 (All_Modifications_AUC_Robustness.pdf)
    plot_aggregate_auc_robustness(df, target_mods)

    print(f"\n🎉 完美！所有图表均已绘制完毕，存入：📂 {OUTPUT_IMG_DIR}")
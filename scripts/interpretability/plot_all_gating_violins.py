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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
PLOT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Gating_Analysis")

MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]

def plot_individual_violin(g_values, mod_type):
    plt.figure(figsize=(6, 8), dpi=300)

    # 🚨 文字净化：改为 Gating Coefficient (g)
    df_plot = pd.DataFrame({'Gating Coefficient ($g$)': g_values})

    ax = sns.violinplot(
        y='Gating Coefficient ($g$)',
        data=df_plot,
        color='#1abc9c',
        inner="quartile",
        linewidth=2,
        cut=0
    )

    plt.axhline(y=0.5, color='#c0392b', linestyle='--', linewidth=2.5, alpha=0.9, label='Neutral Threshold (0.5)')
    mean_g = np.mean(g_values)
    plt.axhline(y=mean_g, color='black', linestyle='-.', linewidth=2, label=f'Mean Coefficient ({mean_g:.3f})')

    # 🚨 标题净化：Adaptive Gating Preference
    plt.title(f'Adaptive Gating Preference - {mod_type}\n(High Confidence Set)', fontsize=15, fontweight='bold', pad=15)
    plt.ylabel('CNN Branch Gating Coefficient ($g$)', fontsize=14, fontweight='bold')

    plt.ylim(0.45, 1.05)
    plt.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=True, shadow=True,
               framealpha=0.85)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(PLOT_DIR, f"{mod_type}_Raw_Gating_Violin.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(PLOT_DIR, f"{mod_type}_Raw_Gating_Violin.png"), dpi=600, bbox_inches='tight')
    plt.close()

def plot_combined_violins(df_all):
    plt.figure(figsize=(18, 6), dpi=300)

    ax = sns.violinplot(
        x='Modification Type',
        y='Gating Coefficient ($g$)',
        data=df_all,
        palette='husl',
        inner="quartile",
        linewidth=1.5,
        cut=0
    )

    plt.axhline(y=0.5, color='#c0392b', linestyle='--', linewidth=2, alpha=0.9, label='Neutral Threshold (0.5)')

    # 🚨 标题净化：Shallow Fusion Preference
    plt.title('Cross-Modification Comparison: Shallow Fusion Preference ($g$)', fontsize=20, fontweight='bold', pad=20)
    plt.xlabel('RNA Modification Type', fontsize=16, fontweight='bold', labelpad=10)
    plt.ylabel('CNN Branch Gating Coefficient ($g$)', fontsize=16, fontweight='bold')

    plt.xticks(fontsize=13, fontweight='bold')
    plt.yticks(fontsize=12)
    plt.ylim(0.45, 1.05)

    plt.legend(fontsize=10, loc='lower right', frameon=True, shadow=True, framealpha=0.85)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

    out_pdf = os.path.join(PLOT_DIR, "All_12_Modifications_Raw_Gating_Comparison.pdf")
    out_png = os.path.join(PLOT_DIR, "All_12_Modifications_Raw_Gating_Comparison.png")
    plt.savefig(out_pdf, format='pdf', bbox_inches='tight')
    plt.savefig(out_png, dpi=600, bbox_inches='tight')
    plt.close()

def generate_all_plots():
    print("=" * 60)
    print("📊 启动 [门控偏好] 学术纯净版出图引擎")
    print("=" * 60)

    all_data_frames = []

    for mod_type in MOD_TYPES:
        csv_path = os.path.join(PLOT_DIR, f"{mod_type}_sequences_with_raw_gating_weights.csv")

        if not os.path.exists(csv_path):
            print(f"  ❌ 错误: 找不到文件 -> {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        g_values = df['gating_weight'].values

        plot_individual_violin(g_values, mod_type)
        print(f"  -> {mod_type} 单张小提琴图生成完毕。")

        temp_df = pd.DataFrame({
            'Modification Type': mod_type,
            'Gating Coefficient ($g$)': g_values
        })
        all_data_frames.append(temp_df)

    if all_data_frames:
        print("\n  -> 正在合成 12 合 1 跨修饰类型巨幅图...")
        df_combined = pd.concat(all_data_frames, ignore_index=True)
        plot_combined_violins(df_combined)

    print("=" * 60)
    print("🎉 所有绘图任务已瞬间完成！文字表述已达到无懈可击状态！")
    print("=" * 60)

if __name__ == "__main__":
    generate_all_plots()
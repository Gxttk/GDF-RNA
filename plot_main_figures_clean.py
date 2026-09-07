#!/usr/bin/env python
# coding: utf-8
"""
重画论文主文稿图（基于clean数据）
- Fig 2: 独立测试集AUC对比（GDF-RNA更新为clean结果）
- Fig 3: 小鼠跨物种对比（GDF-RNA更新为clean结果）
输出到 02_论文修订稿/main_manuscript/figures/
"""
import os
import numpy as np
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt

PROJECT_DIR = r"D:\论文返修_20260824"
FIG_DIR = os.path.join(PROJECT_DIR, "02_论文修订稿", "main_manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 12


def plot_fig2():
    """Fig 2: 独立测试集AUC对比"""
    labels = ['m$^6$A', 'm$^5$C', 'Am', 'Cm', 'Gm', 'Tm',
              'm$^5$U', 'm$^1$A', 'm$^6$Am', 'm$^7$G', 'AtoI', '$\\Psi$']

    # 对比方法（不变，来自MultiRM benchmark）
    cnn_lstm = [0.7272, 0.7732, 0.6088, 0.7872, 0.9304, 0.8004, 0.8592, 0.7548, 0.8324, 0.4968, 0.5116, 0.6452]
    hmm_lstm = [0.7472, 0.8892, 0.6984, 0.8352, 0.8942, 0.8916, 0.9404, 0.8404, 0.9276, 0.5284, 0.5908, 0.7216]
    multirm  = [0.8558, 0.9056, 0.7892, 0.8604, 0.9256, 0.8780, 0.9480, 0.7792, 0.8912, 0.6772, 0.6698, 0.8528]
    mrm_bert = [0.8912, 0.9072, 0.9248, 0.9344, 0.9164, 0.9524, 0.9776, 0.9460, 0.9520, 0.6852, 0.8744, 0.8861]

    # GDF-RNA clean结果（更新）
    gdf_rna  = [0.8864, 0.9640, 0.9580, 0.9728, 0.9616, 0.9800, 0.9940, 0.9612, 0.9636, 0.7880, 0.8680, 0.8484]

    x = np.arange(len(labels))
    width = 0.16

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.bar(x - 2*width, cnn_lstm, width, label='CNN+LSTM+Attention', color='#CCCCCC', edgecolor='black', linewidth=0.8)
    ax.bar(x - width,   hmm_lstm, width, label='HMM+LSTM+Attention', color='#999999', edgecolor='black', linewidth=0.8)
    ax.bar(x,           multirm,  width, label='MultiRM',  color='#4DBBD5', edgecolor='black', linewidth=0.8)
    ax.bar(x + width,   mrm_bert, width, label='MRM-BERT', color='#3C5488', edgecolor='black', linewidth=0.8)
    ax.bar(x + 2*width, gdf_rna,  width, label='GDF-RNA', color='#DC0000', edgecolor='black', linewidth=1.2)

    ax.set_ylabel('Area Under the Curve (AUC)', fontweight='bold', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylim(0.4, 1.05)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.yaxis.grid(True, linestyle='--', alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=5, frameon=False, fontsize=12)
    fig.tight_layout()

    out_pdf = os.path.join(FIG_DIR, "AUC_Full_Comparison.pdf")
    out_png = os.path.join(FIG_DIR, "AUC_Full_Comparison.png")
    plt.savefig(out_pdf, format='pdf', bbox_inches='tight')
    plt.savefig(out_png, format='png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Fig 2 已保存: {out_pdf}")


def plot_fig3():
    """Fig 3: 小鼠跨物种对比"""
    labels = ['m$^6$A', 'm$^5$C', 'm$^1$A', '$\\Psi$']

    multirm_acc = [0.6162, 0.5907, 0.6625, 0.5467]
    mrmbert_acc = [0.7117, 0.6035, 0.7770, 0.5968]
    gdf_acc     = [0.7261, 0.6168, 0.8017, 0.6297]  # clean

    multirm_mcc = [0.2756, 0.1814, 0.3661, 0.0440]
    mrmbert_mcc = [0.4365, 0.2191, 0.5907, 0.2128]
    gdf_mcc     = [0.4632, 0.2583, 0.6388, 0.2539]  # clean

    x = np.arange(len(labels))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    c_mr, c_mb, c_gdf = '#4DBBD5', '#3C5488', '#DC0000'

    ax1.bar(x - width, multirm_acc, width, label='MultiRM', color=c_mr, edgecolor='black', linewidth=0.8)
    ax1.bar(x,         mrmbert_acc, width, label='MRM-BERT', color=c_mb, edgecolor='black', linewidth=0.8)
    ax1.bar(x + width, gdf_acc,     width, label='GDF-RNA (Ours)', color=c_gdf, edgecolor='black', linewidth=1.2)
    ax1.set_ylabel('Accuracy', fontweight='bold', fontsize=14)
    ax1.set_title('A. Accuracy Comparison (Mouse)', fontweight='bold', loc='left', pad=15)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=13)
    ax1.set_ylim(0.5, 0.9)

    ax2.bar(x - width, multirm_mcc, width, label='MultiRM', color=c_mr, edgecolor='black', linewidth=0.8)
    ax2.bar(x,         mrmbert_mcc, width, label='MRM-BERT', color=c_mb, edgecolor='black', linewidth=0.8)
    ax2.bar(x + width, gdf_mcc,     width, label='GDF-RNA (Ours)', color=c_gdf, edgecolor='black', linewidth=1.2)
    ax2.set_ylabel('Matthews Correlation Coefficient (MCC)', fontweight='bold', fontsize=14)
    ax2.set_title('B. MCC Comparison (Mouse)', fontweight='bold', loc='left', pad=15)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=13)
    ax2.set_ylim(0.0, 0.75)

    for ax in [ax1, ax2]:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.yaxis.grid(True, linestyle='--', alpha=0.6, zorder=0)
        ax.set_axisbelow(True)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    fig.legend(handles, leg_labels, loc='upper center', bbox_to_anchor=(0.5, 0.12), ncol=3, frameon=False, fontsize=13)

    out_pdf = os.path.join(FIG_DIR, "Mouse_Cross_Species_Figure3.pdf")
    out_png = os.path.join(FIG_DIR, "Mouse_Cross_Species_Figure3.png")
    plt.savefig(out_pdf, format='pdf', bbox_inches='tight')
    plt.savefig(out_png, format='png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Fig 3 已保存: {out_pdf}")


if __name__ == "__main__":
    print("重画论文主文稿图（clean数据）")
    plot_fig2()
    plot_fig3()
    print("\n完成！")

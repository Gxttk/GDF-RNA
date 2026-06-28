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

"""
虚拟突变效应汇总柱状图 (封闭边框版)
保留完整的横纵坐标、刻度和图例，图表呈封闭矩形，断轴斜线完美贴合边框。
修改：移除图例中的p值说明，添加AtoI注释
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'Arial'
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# =========================================================================
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(REPO_ROOT, "summary_tables", "Interpretability",
                         "Mutation_Experiment", "virtual_mutation_summary.csv")
OUTPUT_PDF = os.path.join(REPO_ROOT, "summary_tables", "Interpretability",
                          "Mutation_Experiment", "mutation_effect_summary_closed.pdf")
os.makedirs(os.path.dirname(OUTPUT_PDF), exist_ok=True)

# =========================================================================
# 读取 & 整理
# =========================================================================
df = pd.read_csv(INPUT_CSV)
df['abs_func'] = df['Functional_ΔScore_Avg'].abs()
df['abs_ctrl'] = df['Control_ΔScore_Avg'].abs()
df = df.sort_values('abs_func', ascending=False).reset_index(drop=True)

func_vals = []
ctrl_vals = []
for i, row in df.iterrows():
    if row['Group_Type'] == 'functional_control' and not pd.isna(row['abs_func']):
        func_vals.append(row['abs_func'])
    else:
        func_vals.append(0)
    ctrl_vals.append(row['abs_ctrl'])

# =========================================================================
# 断轴参数 (自动根据数据分布确定断点)
# =========================================================================
n_mods = len(df)
x = np.arange(n_mods)
width = 0.35

# 取有功能组数据的行, 按效应大小分两组: top2 在上半段, 其余在下半段
valid_func = [(i, v) for i, v in enumerate(func_vals) if v > 0]
sorted_effects = sorted(valid_func, key=lambda t: t[1], reverse=True)
# 上半段: 前2个 (m5C=0.113, Am=0.045), 自然断点远大于其余
top_indices = {t[0] for t in sorted_effects[:2]}
# 断点取 top2 最小值和 top3 最大值的中点
y_break = (sorted_effects[1][1] + sorted_effects[2][1]) / 2.0 if len(sorted_effects) > 2 else 0.015
y_top_max = sorted_effects[0][1] * 1.25
y_bot_max = sorted_effects[2][1] * 1.6 if len(sorted_effects) > 2 else 0.015

# =========================================================================
# 绘图: 上下双面板
# =========================================================================
fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(11, 6.2), dpi=300,
                                         gridspec_kw={'height_ratios': [1.5, 2.5]},
                                         sharex=True)

# 【关键修改】保留外侧边框，使其成为“封闭”的图表
# ax_top: 保留上、左、右边框，仅隐藏底边框（因为断开在这里）
ax_top.spines['bottom'].set_visible(False)
ax_top.spines['top'].set_visible(True)
ax_top.spines['right'].set_visible(True)
ax_top.spines['left'].set_visible(True)

# ax_bottom: 保留底、左、右边框，仅隐藏顶边框（对应上半部分的断开）
ax_bottom.spines['top'].set_visible(False)
ax_bottom.spines['bottom'].set_visible(True)
ax_bottom.spines['right'].set_visible(True)
ax_bottom.spines['left'].set_visible(True)

# --- 两面板均绘制完整数据, 靠 ylim 分区 ---
for ax in [ax_top, ax_bottom]:
    ax.bar(x - width/2, func_vals, width, color='#2166AC', edgecolor='black', linewidth=0.4,
           label='Core functional (flanking conserved)')
    ax.bar(x + width/2, ctrl_vals, width, color='#BDBDBD', edgecolor='black', linewidth=0.4,
           label='Negative control (±40 bp)')

ax_top.set_ylim(y_break * 0.97, y_top_max)
ax_bottom.set_ylim(-0.0002, y_bot_max)

# --- 断轴斜线标记 ---
d = 0.015
for spine_pos, ax_panel in [('bottom', ax_top), ('top', ax_bottom)]:
    kwargs = dict(transform=ax_panel.transAxes, color='k', clip_on=False, linewidth=0.8)
    if spine_pos == 'bottom':
        # 画在上半面板的底部左、右两侧
        ax_panel.plot((-d, +d), (-d, +d), **kwargs)
        ax_panel.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    else:
        # 画在下半面板的顶部左、右两侧
        ax_panel.plot((-d, +d), (1 - d, 1 + d), **kwargs)
        ax_panel.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)

# --- 网格 ---
for ax in [ax_top, ax_bottom]:
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)

# --- X 轴 ---
ax_bottom.set_xticks(x)
ax_bottom.set_xticklabels(df['Modification'], fontsize=11, fontfamily='Arial')
ax_bottom.set_xlim(-0.6, n_mods - 0.4)

# --- 去掉上半面板底部的 X 轴刻度，让断层更干净 ---
ax_top.tick_params(axis='x', bottom=False)

# --- Y 轴标签 ---
fig.supylabel('|ΔScore|  (confidence decrease magnitude)', fontsize=11, fontfamily='Arial', x=0.04)

# --- 显著性星号 ---
for i, row in df.iterrows():
    p = row['P_Value']
    f_val = row['abs_func']
    if row['Group_Type'] != 'functional_control' or pd.isna(p) or pd.isna(f_val) or f_val == 0:
        continue
    if p < 0.001:
        sig = '***'
    elif p < 0.01:
        sig = '**'
    elif p < 0.05:
        sig = '*'
    else:
        sig = 'ns'
    if i in top_indices:
        ax = ax_top
        y_pos = f_val + y_top_max * 0.03
    else:
        ax = ax_bottom
        y_pos = f_val + y_bot_max * 0.07
    ax.text(i - width/2, y_pos, sig, ha='center', va='bottom', fontsize=8,
            fontweight='bold', fontfamily='Arial', color='#2166AC')

# --- AtoI 注释（新增）---
atoi_idx = df[df['Modification'] == 'AtoI'].index
if len(atoi_idx) > 0:
    atoi_x = atoi_idx[0]
    ax_bottom.text(atoi_x, -y_bot_max * 0.12, 'No significant flanking motif',
                   ha='center', va='top', fontsize=8.5, fontfamily='Arial',
                   color='dimgray', style='italic')

# --- 图例（移除p值说明，仅保留分组）---
legend_elements = [
    Patch(facecolor='#2166AC', edgecolor='black', linewidth=0.4, label='Core functional (flanking conserved)'),
    Patch(facecolor='#BDBDBD', edgecolor='black', linewidth=0.4, label='Negative control (±40 bp)'),
]

ax_top.legend(handles=legend_elements, fontsize=8, loc='upper right', framealpha=0.9,
              edgecolor='gray', fancybox=False, handlelength=1.2, handletextpad=0.6,
              labelspacing=0.25, borderpad=0.6)

fig.tight_layout(rect=[0.06, 0, 1, 1.0])
fig.savefig(OUTPUT_PDF, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
png_path = OUTPUT_PDF.replace('.pdf', '.png')
fig.savefig(png_path, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close(fig)

print(f"Saved closed-box clean version: {OUTPUT_PDF}")
print(f"Saved PNG: {png_path}")
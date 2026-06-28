import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. 数据准备 (Data Preparation)
# ==========================================
labels = ['m$^6$A', 'm$^5$C', 'm$^1$A', '$\\Psi$']

multirm_acc = [0.6162, 0.5907, 0.6625, 0.5467]
mrmbert_acc = [0.7117, 0.6035, 0.7770, 0.5968]
gdf_acc     = [0.7256, 0.6214, 0.8065, 0.6279]

multirm_mcc = [0.2756, 0.1814, 0.3661, 0.0440]
mrmbert_mcc = [0.4365, 0.2191, 0.5907, 0.2128]
gdf_mcc     = [0.4619, 0.2672, 0.6471, 0.2506]

# ==========================================
# 2. 图形基础设置 (Figure Setup)
# ==========================================
x = np.arange(len(labels))
width = 0.25

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 12

# 稍微增加高度 (6)，为底部的图例留出更宽裕的空间
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

color_multirm = '#4DBBD5'
color_mrmbert = '#3C5488'
color_gdf     = '#DC0000'

# ==========================================
# 3. 绘制 Panel A: Accuracy
# ==========================================
ax1.bar(x - width, multirm_acc, width, label='MultiRM', color=color_multirm, edgecolor='black', linewidth=0.8)
ax1.bar(x,         mrmbert_acc, width, label='MRM-BERT', color=color_mrmbert, edgecolor='black', linewidth=0.8)
ax1.bar(x + width, gdf_acc,     width, label='GDF-RNA (Ours)', color=color_gdf, edgecolor='black', linewidth=1.2)

ax1.set_ylabel('Accuracy', fontweight='bold', fontsize=14)
ax1.set_title('A. Accuracy Comparison (Mouse)', fontweight='bold', loc='left', pad=15)
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=13)
ax1.set_ylim(0.5, 0.9) 

# ==========================================
# 4. 绘制 Panel B: MCC
# ==========================================
ax2.bar(x - width, multirm_mcc, width, label='MultiRM', color=color_multirm, edgecolor='black', linewidth=0.8)
ax2.bar(x,         mrmbert_mcc, width, label='MRM-BERT', color=color_mrmbert, edgecolor='black', linewidth=0.8)
ax2.bar(x + width, gdf_mcc,     width, label='GDF-RNA (Ours)', color=color_gdf, edgecolor='black', linewidth=1.2)

ax2.set_ylabel('Matthews Correlation Coefficient (MCC)', fontweight='bold', fontsize=14)
ax2.set_title('B. MCC Comparison (Mouse)', fontweight='bold', loc='left', pad=15)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=13)
ax2.set_ylim(0.0, 0.75) 

# ==========================================
# 5. 图表细节统一修饰
# ==========================================
for ax in [ax1, ax2]:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.yaxis.grid(True, linestyle='--', alpha=0.6, zorder=0)
    ax.set_axisbelow(True)

handles, labels_legend = ax1.get_legend_handles_labels()

# 核心修改区：解决图例被裁减的问题
# 1. 先进行紧凑布局计算子图尺寸
fig.tight_layout()
# 2. 强行把底部边缘向上推 20%，腾出绝对安全的空白区域
fig.subplots_adjust(bottom=0.2)
# 3. 将图例放置在这个专属的空白区域内（相对于整个 Figure 的 12% 高度处）
fig.legend(handles, labels_legend, loc='upper center', bbox_to_anchor=(0.5, 0.12), ncol=3, frameon=False, fontsize=13)

# ==========================================
# 6. 保存与展示
# ==========================================
plt.savefig('Mouse_Cross_Species_Figure3.pdf', format='pdf', bbox_inches='tight')
plt.savefig('Mouse_Cross_Species_Figure3.png', format='png', dpi=300, bbox_inches='tight')

plt.show()
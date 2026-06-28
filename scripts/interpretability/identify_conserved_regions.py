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
RNA修饰保守区域自适应界定脚本 (v2)
基于信息含量 (Information Content, IC = 2 − H) 定量识别每种修饰的核心保守区范围，
为后续突变实验提供位点依据。
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'Arial'
import matplotlib.pyplot as plt
from collections import OrderedDict

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# =========================================================================
# ====================== 全局路径与参数配置 ================================
# =========================================================================
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
FASTA_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "WebLogo_FASTA")
OUTPUT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Conserved_Regions")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "conserved_regions_summary.csv")
IC_CURVE_PLOT = os.path.join(OUTPUT_DIR, "IC_conserved_regions_all_modifications.pdf")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 修饰列表: key → 显示名称
MOD_ORDER = [
    ('hm6A',  'm6A'),
    ('hm5C',  'm5C'),
    ('hAm',   'Am'),
    ('hCm',   'Cm'),
    ('hGm',   'Gm'),
    ('hTm',   'Tm'),
    ('hm5U',  'm5U'),
    ('hm1A',  'm1A'),
    ('hm6Am', 'm6Am'),
    ('hm7G',  'm7G'),
    ('AtoI',  'AtoI'),
    ('hPsi',  'Psi'),
]

SEQ_LEN = 101
CENTER = 50
REL_POS = np.arange(-CENTER, SEQ_LEN - CENTER)  # [-50, ..., +50]

# 核心计算参数
SMOOTH_WINDOW = 3          # 滑动窗口大小 (bp)
BG_START = 45              # 背景区起点 (|±45| bp)
BG_END = 50                # 背景区终点 (|±50| bp)
THRESHOLD_MULTIPLIER = 2.5 # 阈值 = 背景基线 × 倍数

CONTROL_POS = 40           # 阴性对照位点 (|±40| bp)
TOP_N_CONSERVED = 3        # 保守区内 Top N 位点

BASES = ['A', 'T', 'C', 'G']
DNA_MAX_ENTROPY = 2.0      # log2(4)

# =========================================================================
# ====================== 核心计算函数 ======================================
# =========================================================================

def read_fasta(path):
    """读取 FASTA 文件, 返回等长序列列表 (str list)。"""
    seqs = []
    with open(path, 'r', encoding='utf-8') as f:
        current = []
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current:
                    seqs.append(''.join(current))
                current = []
            else:
                current.append(line.upper())
        if current:
            seqs.append(''.join(current))
    # 验证序列长度一致
    if seqs:
        lengths = set(len(s) for s in seqs)
        if len(lengths) > 1:
            print(f"    ⚠ 序列长度不一致: {lengths}")
    return seqs

def position_entropy(sequences):
    """
    逐位置 Shannon 熵 H (bits)。
    H = −Σ p_i·log2(p_i), p_i 为 A/T/C/G 在该位置的频率。
    最大熵 = log2(4) = 2.0 bits (完全随机)。
    """
    seq_len = len(sequences[0])
    entropy = np.zeros(seq_len)

    for pos in range(seq_len):
        counts = np.zeros(4)
        for seq in sequences:
            base = seq[pos]
            if base in BASES:
                counts[BASES.index(base)] += 1
        total = counts.sum()
        if total == 0:
            entropy[pos] = 0.0
            continue
        probs = counts / total
        h = 0.0
        for p in probs:
            if p > 0:
                h -= p * np.log2(p)
        entropy[pos] = h

    return entropy

def entropy_to_ic(entropy):
    """
    将 Shannon 熵转换为信息含量 (Information Content, IC)。
    IC = log2(4) − H = 2.0 − H
    IC ∈ [0, 2]: 0 = 随机序列, 2 = 完全保守的单碱基。

    这是 WebLogo 使用的标准度量 (Y 轴 'bits')。
    """
    return DNA_MAX_ENTROPY - entropy

def sliding_smooth(values, window=3):
    """
    滑动窗口均值平滑 (3bp)。
    边缘位置不对称截断, 不做外推。
    """
    if window % 2 == 0:
        window += 1
    half = window // 2
    smoothed = np.copy(values)
    for i in range(len(values)):
        start = max(0, i - half)
        end = min(len(values), i + half + 1)
        smoothed[i] = np.mean(values[start:end])
    return smoothed

def compute_background_threshold(ic_smooth, rel_pos):
    """
    计算背景基线与阈值 (基于信息含量 IC):
      - 取 ±(BG_START~BG_END) bp 区域的 IC 值作为背景噪声集合
        这些位置距离修饰位点最远, 通常保守性最低
      - 基线 = 背景区域 IC 的均值 (排除 NaN)
      - 阈值 = 基线 × THRESHOLD_MULTIPLIER

    返回 (baseline, threshold)
    """
    bg_mask = (
        (np.abs(rel_pos) >= BG_START) & (np.abs(rel_pos) <= BG_END)
    )
    bg_values = ic_smooth[bg_mask]
    # 排除可能的 NaN
    bg_values = bg_values[np.isfinite(bg_values)]
    baseline = np.mean(bg_values) if len(bg_values) > 0 else 0.1
    # 确保阈值不低于 0.15 bits (最小生物学意义阈值)
    threshold = max(baseline * THRESHOLD_MULTIPLIER, 0.15)
    return baseline, threshold

def find_conserved_region(ic_smooth, threshold, rel_pos):
    """
    以位置 0 (修饰位点) 为中心, 向左右两侧扩展,
    找到 IC 连续高于阈值的最大连续区间 → 核心保守区。

    算法:
      1. above[i] = True  if ic_smooth[i] > threshold
      2. 分割所有连续 True 段
      3. 选取覆盖位置 0 的段 (若存在), 否则选离中心最近的段
      4. 若无任何高于阈值的位点, 回退到以位置 0 为中心的 ±2 bp

    返回 (start_rel_pos, end_rel_pos, length_bp)
    """
    above = ic_smooth > threshold
    center_idx = np.where(rel_pos == 0)[0][0]

    # 分割所有连续 True 段
    regions = []
    in_region = False
    start = -1
    for i, val in enumerate(above):
        if val and not in_region:
            start = i
            in_region = True
        elif not val and in_region:
            regions.append((start, i - 1))
            in_region = False
    if in_region:
        regions.append((start, len(above) - 1))

    if not regions:
        # 无任何位点高于阈值, 回退: 以位置 0 为中心 ±2 bp (5 bp)
        return (rel_pos[center_idx - 2], rel_pos[center_idx + 2], 5)

    # 优先选择包含位置 0 的段
    best_region = None
    for s, e in regions:
        if s <= center_idx <= e:
            best_region = (s, e)
            break

    if best_region is None:
        # 位置 0 不在任何区域内 → 找离中心最近的候选区
        best_dist = float('inf')
        for s, e in regions:
            mid = (s + e) / 2.0
            dist = abs(mid - center_idx)
            if dist < best_dist:
                best_dist = dist
                best_region = (s, e)

    s, e = best_region
    return (rel_pos[s], rel_pos[e], e - s + 1)

def find_top_positions(ic_smooth, rel_pos, region_start, region_end, top_n=3):
    """
    在核心保守区内, 按 IC 从高到低筛选 Top N 位点。
    选取的位点之间至少间隔 2 bp (避免选取同一 peak 的相邻位点)。

    返回 [(relative_position, ic_value), ...]
    """
    start_idx = np.where(rel_pos == region_start)[0][0]
    end_idx = np.where(rel_pos == region_end)[0][0]

    region_ic = ic_smooth[start_idx : end_idx + 1]
    region_rel_pos = rel_pos[start_idx : end_idx + 1]

    # 按 IC 降序排列
    sorted_idx = np.argsort(region_ic)[::-1]

    selected = []
    used_positions = set()
    for idx in sorted_idx:
        pos = int(region_rel_pos[idx])
        ic_val = float(region_ic[idx])
        # 排除非有限值
        if not np.isfinite(ic_val):
            continue
        # 确保与已选位点至少间隔 2 bp
        if any(abs(pos - used) <= 1 for used in used_positions):
            continue
        selected.append((pos, ic_val))
        used_positions.add(pos)
        if len(selected) >= top_n:
            break

    return selected

# =========================================================================
# ====================== 可视化函数 (仅移除大图标题，子图保留) =============
# =========================================================================

def plot_all_ic_curves(results_dict, output_path):
    """
    12 种修饰分面展示信息含量 (IC) 曲线
    修改：仅移除整张图的总标题，子图标题保留；图例移至右上角并稍放大
    """
    n_mods = len(results_dict)
    n_cols = 4
    n_rows = 3

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, 12), dpi=300)
    axes = axes.flatten()

    for idx, (mod_key, res) in enumerate(results_dict.items()):
        if idx >= len(axes):
            break
        ax = axes[idx]
        mod_name = res['mod_name']

        x = REL_POS
        ic_smooth = res['ic_smooth']
        baseline = res['baseline']
        threshold = res['threshold']
        region_start = res['region_start']
        region_end = res['region_end']
        top_positions = res['top_positions']
        control_neg = res['control_neg']

        # ---- IC 曲线 ----
        ax.plot(x, ic_smooth, color='#2166AC', linewidth=1.5,
                label='IC (3bp smoothed)', zorder=3)
        # 填充曲线下方区域
        ax.fill_between(x, 0, ic_smooth, alpha=0.08, color='#2166AC')

        # ---- 保守区高亮 ----
        ax.axvspan(region_start - 0.5, region_end + 0.5, alpha=0.18, color='#FDB462',
                   label=f'Core conserved [{region_start:+d}, {region_end:+d}] ({region_end - region_start + 1}bp)',
                   zorder=1)

        # ---- 背景基线 + 阈值线 ----
        ax.axhline(baseline, color='gray', linestyle='--', linewidth=0.8, alpha=0.7,
                   label=f'Background IC ({baseline:.3f})')
        ax.axhline(threshold, color='#D73027', linestyle='--', linewidth=1.0, alpha=0.7,
                   label=f'Threshold ({threshold:.3f})')

        # ---- Top3 保守位点 (红色星标) ----
        for pos, ic_val in top_positions:
            ax.scatter(pos, ic_val, marker='*', color='#D73027', s=120, zorder=5,
                       edgecolors='darkred', linewidths=0.5)
            # 标注位置编号
            ax.annotate(f'{pos:+d}', (pos, ic_val),
                        textcoords="offset points", xytext=(0, 8),
                        fontsize=6, ha='center', color='darkred', fontweight='bold')

        # ---- 阴性对照位点 (灰色圆点) ----
        for ctrl_pos in control_neg:
            ctrl_idx = np.where(REL_POS == ctrl_pos)[0]
            if len(ctrl_idx) > 0:
                ctrl_idx = ctrl_idx[0]
                ax.scatter(ctrl_pos, ic_smooth[ctrl_idx], marker='o', color='gray',
                           s=60, zorder=4, edgecolors='dimgray', linewidths=0.5)
                ax.annotate(f'{ctrl_pos:+d}', (ctrl_pos, ic_smooth[ctrl_idx]),
                            textcoords="offset points", xytext=(0, -12),
                            fontsize=6, ha='center', color='gray')

        # ---- 修饰位点标记 (position 0) ----
        ax.axvline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5, zorder=2)

        # ---- 子图标题 (保留) ----
        ax.set_title(mod_name, fontsize=10, fontweight='bold', loc='left')

        # ---- 坐标轴标注 ----
        ax.set_xlabel('Position relative to modification site (bp)', fontsize=8)
        ax.set_ylabel('Information Content (bits)', fontsize=8)
        ax.set_xlim(-50, 50)
        # Y 轴: 从 0 到 max(IC值, 1.5) 留余量
        y_max = max(2.05, np.nanmax(ic_smooth) * 1.15)
        ax.set_ylim(-0.05 * y_max, y_max)
        ax.tick_params(labelsize=7)

        # 图例：移至右上角，字号稍放大
        ax.legend(loc='upper right', fontsize=7, framealpha=0.7, ncol=1)

    # 隐藏多余子图
    for idx in range(n_mods, len(axes)):
        axes[idx].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"\nIC curve plot saved: {output_path}")

# =========================================================================
# ====================== 主流程 ============================================
# =========================================================================

def main():
    print("=" * 70)
    print("RNA 修饰保守区域自适应界定 v2 (基于信息含量 IC)")
    print("=" * 70)
    print(f"序列来源: top20pct FASTA (101nt, 修饰位点 @ center)")
    print(f"参数: {SMOOTH_WINDOW}bp 平滑 | 背景区 ±[{BG_START},{BG_END}]bp "
          f"| 阈值 = {THRESHOLD_MULTIPLIER}× baseline")
    print(f"保守区: 以 pos=0 为中心, IC 连续高于阈值的最大区间")
    print()

    results = OrderedDict()

    for mod_key, mod_name in MOD_ORDER:
        fasta_path = os.path.join(FASTA_DIR, f"{mod_key}_top20pct.fasta")
        if not os.path.exists(fasta_path):
            print(f"[SKIP] {mod_name}: FASTA not found")
            continue

        print(f"[{mod_name}]", end=" ", flush=True)

        # ---- Step 1: 读取序列 ----
        sequences = read_fasta(fasta_path)
        n_seq = len(sequences)
        if n_seq == 0:
            print("→ 0 sequences, skip")
            continue

        # ---- Step 2: 逐位置 Shannon 熵 → 信息含量 IC ----
        entropy_raw = position_entropy(sequences)
        ic_raw = entropy_to_ic(entropy_raw)

        # ---- Step 3: 3bp 滑动窗口平滑 IC ----
        ic_smooth = sliding_smooth(ic_raw, window=SMOOTH_WINDOW)

        # ---- Step 4: 背景基线与阈值 ----
        baseline, threshold = compute_background_threshold(ic_smooth, REL_POS)

        # ---- Step 5: 保守区界定 (以 position=0 为中心) ----
        region_start, region_end, region_len = find_conserved_region(ic_smooth, threshold, REL_POS)

        # 峰值信息含量 (保守区内最高 IC 位点)
        peak_ic = np.nanmax(ic_smooth)
        peak_pos = REL_POS[np.nanargmax(ic_smooth)]

        # ---- Step 6: 功能位点筛选 ----
        # Top3 保守位点 (保守区内 IC 最高 + 间隔 ≥ 2bp)
        top_positions = find_top_positions(ic_smooth, REL_POS,
                                           region_start, region_end,
                                           top_n=TOP_N_CONSERVED)

        # 阴性对照位点 (±CONTROL_POS)
        control_neg = [-CONTROL_POS, +CONTROL_POS]

        # ---- 汇总存储 ----
        results[mod_key] = {
            'mod_name': mod_name,
            'n_sequences': n_seq,
            'ic_raw': ic_raw,
            'ic_smooth': ic_smooth,
            'baseline': baseline,
            'threshold': threshold,
            'region_start': region_start,
            'region_end': region_end,
            'region_length': region_len,
            'peak_ic': peak_ic,
            'peak_pos': peak_pos,
            'top_positions': top_positions,
            'control_neg': control_neg,
        }

        top_str = ", ".join(f"{p:+d}(IC={ic:.2f})" for p, ic in top_positions)
        print(f"n={n_seq:4d} | bg_IC={baseline:.4f}  th={threshold:.4f} | "
              f"conserved=[{region_start:+d}, {region_end:+d}] len={region_len:2d}bp | "
              f"peak_IC={peak_ic:.3f}@{peak_pos:+d} | top3: [{top_str}]")

    # =====================================================================
    # 输出汇总 CSV
    # =====================================================================
    print(f"\n{'='*70}")
    print("导出汇总 CSV")

    csv_rows = []
    for mod_key, res in results.items():
        top_str = "; ".join(f"{p:+d}" for p, ic in res['top_positions'])
        top_ic_str = "; ".join(f"{ic:.4f}" for p, ic in res['top_positions'])
        control_str = "; ".join(f"{p:+d}" for p in res['control_neg'])
        csv_rows.append({
            'Modification': res['mod_name'],
            'N_Sequences': res['n_sequences'],
            'Background_IC_Baseline': round(res['baseline'], 4),
            'Threshold_IC': round(res['threshold'], 4),
            'Region_Start_bp': res['region_start'],
            'Region_End_bp': res['region_end'],
            'Region_Length_bp': res['region_length'],
            'Peak_IC': round(res['peak_ic'], 4),
            'Peak_Position_bp': res['peak_pos'],
            'Top3_Conserved_Positions': top_str,
            'Top3_IC_Values': top_ic_str,
            'Control_Negative_Positions': control_str,
        })

    csv_df = pd.DataFrame(csv_rows)
    csv_df.to_csv(SUMMARY_CSV, index=False, encoding='utf-8-sig')
    print(f"Saved: {SUMMARY_CSV}")

    # =====================================================================
    # 输出 IC 曲线图 (12 修饰分面)
    # =====================================================================
    plot_all_ic_curves(results, IC_CURVE_PLOT)

    # =====================================================================
    # 终屏总结
    # =====================================================================
    print(f"\n{'='*70}")
    print("分析完成!")
    print(f"  汇总表:  {SUMMARY_CSV}")
    print(f"  曲线图:  {IC_CURVE_PLOT}")
    print()
    print("保守区概要:")
    print("-" * 70)
    for mod_key, res in results.items():
        print(f"  {res['mod_name']:6s}  conserved=[{res['region_start']:+3d}, {res['region_end']:+3d}]  "
              f"len={res['region_length']:2d}bp  peak_IC={res['peak_ic']:.3f}@{res['peak_pos']:+d}")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
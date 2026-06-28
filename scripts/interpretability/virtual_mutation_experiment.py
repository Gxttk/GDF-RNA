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
RNA修饰定点虚拟突变实验 (In silico saturation mutagenesis)
基于保守区分析结果，对核心侧翼保守位点进行单碱基全替换突变，
通过完整 GDF-RNA 模型 (DNABERT-2 + CNN + GatedFusionNet) 预测突变效应。

突变规则:
  1. 从 conserved_regions_summary.csv 读取 Top3 保守位点，排除 position 0
  2. 若侧翼位点 ≥2: 取前2个作为"核心功能实验组", ±40bp 作为"阴性对照组"
  3. 若侧翼位点 <2: 标记为"无显著侧翼保守基序", 仅保留阴性对照组
  4. 所有修饰统一保留阴性对照组

突变计算:
  - 对每个目标位点, 将原始碱基分别替换为另外3种碱基
  - ΔScore = 突变后置信度 − 原始置信度 (负值=功能丧失, 正值=功能获得)
  - 统计每位点的 ΔScore 均值 ± 标准差
  - 功能组 vs 对照组的独立样本 t 检验
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import gc
from scipy import stats
from transformers import AutoTokenizer
from collections import OrderedDict

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'Arial'
import matplotlib.pyplot as plt

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# =========================================================================
# ====================== 全局路径与参数配置 ================================
# =========================================================================
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# 输入
CONSERVED_CSV = os.path.join(REPO_ROOT, "summary_tables", "Interpretability",
                             "Conserved_Regions", "conserved_regions_summary.csv")
FASTA_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "WebLogo_FASTA")
MODEL_BASE = os.path.join(REPO_ROOT, "results", "ultimate_search")

# 输出
OUTPUT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Mutation_Experiment")
SUMMARY_OUT = os.path.join(OUTPUT_DIR, "virtual_mutation_summary.csv")
BAR_m6A = os.path.join(OUTPUT_DIR, "mutation_bar_m6A.pdf")
BAR_m5C = os.path.join(OUTPUT_DIR, "mutation_bar_m5C.pdf")
BAR_m7G = os.path.join(OUTPUT_DIR, "mutation_bar_m7G.pdf")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MOD_ORDER = [
    ('hm6A',  'm6A'),  ('hm5C',  'm5C'),  ('hAm',   'Am'),
    ('hCm',   'Cm'),   ('hGm',   'Gm'),   ('hTm',   'Tm'),
    ('hm5U',  'm5U'),  ('hm1A',  'm1A'),  ('hm6Am', 'm6Am'),
    ('hm7G',  'm7G'),  ('AtoI',  'AtoI'), ('hPsi',  'Psi'),
]

CENTER = 50       # 序列中修饰位点的索引 (0-indexed)
SEQ_LEN = 101
BATCH_SIZE = 64
BASES = ['A', 'T', 'C', 'G']

# =========================================================================
# ====================== 模型加载 (延迟导入避免循环) ======================
# =========================================================================
from gdf_rna.data_utils import get_feature
from gdf_rna.models import CustomModel, DNABERT2Classifier, GatedFusionNet

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# =========================================================================
# ====================== 核心计算函数 ======================================
# =========================================================================

def read_fasta_sequences(path):
    """读取 FASTA 返回 list of str (全大写, 等长 101nt)。"""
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
    return seqs

def mutate_sequence(seq, rel_pos, new_base):
    """
    将序列中相对位置 rel_pos 的碱基替换为 new_base。
    rel_pos ∈ [-50, +50], 对应序列索引 = CENTER + rel_pos。
    返回突变后的完整序列。
    """
    idx = CENTER + rel_pos
    if idx < 0 or idx >= len(seq):
        return seq  # 越界保护
    return seq[:idx] + new_base + seq[idx + 1:]

from peft import PeftModel

def load_full_model(mod_key, device):
    """
    加载完整的 GDF-RNA 四件套: PeftBERT + CNN + Fusion + tokenizer。
    一次性加载避免重复 I/O。
    返回 (peft_model, cnn_model, fusion_model, tokenizer, best_params, model_dir)
    """
    model_dir = os.path.join(MODEL_BASE, mod_key, "CHAMPION_MODEL")
    bert_dir = os.path.join(model_dir, "bert")

    with open(os.path.join(model_dir, "best_params.json"), "r") as f:
        best_params = json.load(f)

    # Tokenizer + PEFT BERT (含 LoRA adapter)
    tokenizer = AutoTokenizer.from_pretrained(bert_dir, trust_remote_code=True, local_files_only=True)
    base_bert = DNABERT2Classifier(MODEL_NAME)
    peft_model = PeftModel.from_pretrained(base_bert, bert_dir)
    peft_model.to(device)
    peft_model.eval()

    # CNN
    cnn_model = CustomModel(
        cnn_out_dim=best_params["cnn_out_dim"],
        dropout_rate=best_params["cnn_dropout"]
    ).to(device)
    cnn_model.load_state_dict(torch.load(os.path.join(model_dir, "cnn.pt"), map_location=device))
    cnn_model.eval()

    # Fusion
    fusion_model = GatedFusionNet(
        cnn_dim=best_params["cnn_out_dim"],
        bert_dim=768,
        hidden_dim=best_params["fusion_hidden_dim"]
    ).to(device)
    fusion_model.load_state_dict(torch.load(os.path.join(model_dir, "fusion.pt"), map_location=device))
    fusion_model.eval()

    return peft_model, cnn_model, fusion_model, tokenizer, best_params, model_dir

def extract_bert_features_cached(peft_model, tokenizer, sequences, batch_size, device):
    """
    从已加载的 PeftModel 直接提取 BERT CLS 特征 (无需重复加载 adapter)。
    返回 numpy array of shape (n_sequences, 768)
    """
    n = len(sequences)
    if n == 0:
        return np.array([]).reshape(0, 768)
    features = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch_seqs = sequences[i:i + batch_size]
            inputs = tokenizer(batch_seqs, padding="max_length", truncation=True,
                              max_length=SEQ_LEN, return_tensors="pt").to(device)
            outputs = peft_model.base_model.bert(**inputs)
            cls_features = outputs[0][:, 0, :]
            features.append(cls_features.cpu().numpy())
    return np.concatenate(features, axis=0) if features else np.array([]).reshape(0, 768)

def compute_full_predictions(sequences, peft_model, cnn_model, fusion_model,
                             tokenizer, best_params, device):
    """
    对一组序列计算完整 GDF-RNA 预测分数 (0~1)。

    步骤:
      BERT特征(从已加载的PeftModel提取) → CNN特征(4通道理化特征)
      → GatedFusionNet(带门控融合) → sigmoid output [0,1]

    返回 numpy array of shape (n_sequences,)
    """
    n = len(sequences)
    if n == 0:
        return np.array([])

    # ---- BERT 特征 (复用已加载的 PeftModel) ----
    bert_feats_np = extract_bert_features_cached(peft_model, tokenizer, sequences, BATCH_SIZE, device)
    bert_feats = torch.tensor(bert_feats_np, dtype=torch.float32).to(device)

    # ---- CNN 特征 (4 通道理化编码) ----
    df_tmp = pd.DataFrame({'sequence': sequences, 'label': [0] * n})
    one_hot, chem, eiip, enac = get_feature(df_tmp)
    cnn_feats_list = []
    with torch.no_grad():
        for i in range(0, n, BATCH_SIZE):
            end = min(i + BATCH_SIZE, n)
            w = torch.tensor(one_hot[i:end], dtype=torch.float32).permute(0, 2, 1).to(device)
            x = torch.tensor(chem[i:end], dtype=torch.float32).permute(0, 2, 1).to(device)
            y = torch.tensor(eiip[i:end], dtype=torch.float32).permute(0, 2, 1).to(device)
            z = torch.tensor(enac[i:end], dtype=torch.float32).permute(0, 2, 1).to(device)
            feat = cnn_model(w, x, y, z, extract_feature=True)
            cnn_feats_list.append(feat.cpu())
    cnn_feats = torch.cat(cnn_feats_list, dim=0).to(device)

    # ---- Fusion 预测 ----
    with torch.no_grad():
        preds = fusion_model(cnn_feats, bert_feats).cpu().numpy().squeeze()
    if preds.ndim == 0:
        preds = np.array([preds])
    return preds

def parse_positions_from_csv(pos_string):
    """
    从 CSV 的位点字符串 (如 "+1; -1; -3" 或 "+1; +3") 解析相对位置列表。
    """
    if pd.isna(pos_string) or not str(pos_string).strip():
        return []
    positions = []
    for token in str(pos_string).split(';'):
        token = token.strip()
        if token:
            try:
                positions.append(int(token))
            except ValueError:
                continue
    return positions

def assemble_mutation_groups(row):
    """
    根据 CSV 行数据, 按规则分组突变位点。

    返回:
      group_label: 'functional_control' | 'control_only'
      functional_sites: [pos1, pos2, ...]  (可为空)
      control_sites:   [pos1, pos2, ...]  (总是 ±40)
      top_positions_all: list of all top positions (for reporting)
    """
    top_positions = parse_positions_from_csv(row['Top3_Conserved_Positions'])
    control_positions = parse_positions_from_csv(row['Control_Negative_Positions'])

    # 步骤 1: 排除 position 0
    flanking = [p for p in top_positions if p != 0]

    # 步骤 2: 判定
    if len(flanking) >= 2:
        functional_sites = flanking[:2]  # 取前 2 个最强保守侧翼位点
        group_label = 'functional_control'
    else:
        functional_sites = []
        group_label = 'control_only'

    return group_label, functional_sites, control_positions, top_positions

# =========================================================================
# ====================== 可视化函数 (纯p值无星号版) ========================
# =========================================================================

def make_bar_chart(mod_key, mod_name, site_results, output_path):
    """
    单个修饰突变效应柱状图 (SCI规范，仅标注具体p值)
    - 无图内标题
    - 配色与汇总图统一
    - 右上角仅显示具体p值（科学计数法），无显著性星号
    """
    positions = []
    means = []
    stds = []
    colors = []
    labels = []
    has_func = False

    for site_info in site_results:
        pos = site_info['position']
        group = site_info['group']  # 'functional' | 'control'
        positions.append(pos)
        means.append(site_info['delta_mean'])
        stds.append(site_info['delta_std'])
        # 配色与汇总图统一：功能组深蓝色，对照组浅灰色
        colors.append('#2166AC' if group == 'functional' else '#BDBDBD')
        labels.append(f'{pos:+d}')
        if group == 'functional':
            has_func = True

    if not positions:
        print(f"  [SKIP bar] {mod_name}: no sites to plot")
        return

    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    x_idx = np.arange(len(positions))
    
    # 绘制柱子与误差棒
    bars = ax.bar(x_idx, means, color=colors, edgecolor='black', linewidth=0.5, width=0.6)
    ax.errorbar(x_idx, means, yerr=stds, fmt='none', ecolor='black', capsize=4, linewidth=0.8)

    # 零基准线
    ax.axhline(0, color='black', linewidth=0.8, linestyle='-')

    # 组间显著性标注：仅显示具体p值（科学计数法），无星号
    if has_func and len(site_results) >= 2:
        func_deltas = []
        ctrl_deltas = []
        for s in site_results:
            if s['group'] == 'functional':
                func_deltas.extend(s['all_deltas'])
            else:
                ctrl_deltas.extend(s['all_deltas'])

        if len(func_deltas) > 0 and len(ctrl_deltas) > 0:
            t_stat, p_val = stats.ttest_ind(func_deltas, ctrl_deltas, equal_var=False)
            
            # 仅输出p值，科学计数法，LaTeX渲染
            p_text = f'$p = {p_val:.1e}$'
            
            # 标注在图内右上角，右对齐，不遮挡数据
            ax.text(0.97, 0.95, p_text,
                    transform=ax.transAxes, ha='right', va='top',
                    fontsize=9, fontfamily='Arial', fontweight='bold')

    # 坐标轴设置
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, fontsize=10, fontfamily='Arial')
    ax.set_xlabel('Mutation position (bp relative to modification site)', 
                  fontsize=10, fontfamily='Arial')
    ax.set_ylabel('ΔScore (mutant − wildtype)', 
                  fontsize=10, fontfamily='Arial')
    ax.tick_params(labelsize=9)
    
    # 淡网格，与汇总图风格统一
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2166AC', edgecolor='black', linewidth=0.5,
              label='Core functional (flanking conserved)'),
        Patch(facecolor='#BDBDBD', edgecolor='black', linewidth=0.5,
              label='Negative control (±40 bp)'),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc='lower right',
              framealpha=0.9, edgecolor='gray', fancybox=False,
              handlelength=1.2, handletextpad=0.5, borderpad=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    png_path = output_path.replace('.pdf', '.png')
    fig.savefig(png_path, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  Bar chart saved: {output_path} + {os.path.basename(png_path)}")

# =========================================================================
# ====================== 主流程 ============================================
# =========================================================================

def main():
    print("=" * 70)
    print("RNA 修饰定点虚拟突变实验 (In silico saturation mutagenesis)")
    print("=" * 70)
    print(f"模型: GDF-RNA (DNABERT-2 + CNN + GatedFusionNet) on {device}")
    print(f"突变策略: 单碱基全替换 (原始→3种替代碱基), 取均值")
    print()

    # ---- 读取保守区汇总表 ----
    conserved_df = pd.read_csv(CONSERVED_CSV)
    print(f"读取保守区汇总: {len(conserved_df)} 个修饰")
    print(f"列: {list(conserved_df.columns)}")
    print()

    all_results = []
    bar_data = {}  # 存储 representative mods 的绘图数据

    for mod_key, mod_name in MOD_ORDER:
        print(f"\n{'='*70}")
        print(f"[{mod_name}] 开始虚拟突变实验...")
        print(f"{'='*70}")

        # ---- 查找保守区数据行 ----
        csv_row = conserved_df[conserved_df['Modification'] == mod_name]
        if len(csv_row) == 0:
            print(f"  [SKIP] 未在保守区汇总中找到 {mod_name}")
            continue
        csv_row = csv_row.iloc[0]

        # ---- 组装突变分组 ----
        group_label, functional_sites, control_sites, top_all = assemble_mutation_groups(csv_row)
        all_sites = functional_sites + control_sites

        print(f"  保守类型: {group_label}")
        print(f"  核心功能组位点: {[f'{p:+d}' for p in functional_sites] if functional_sites else '(无)'}")
        print(f"  阴性对照位点:   {[f'{p:+d}' for p in control_sites]}")
        print(f"  全部突变位点:   {[f'{p:+d}' for p in all_sites]}")

        if not all_sites:
            print(f"  [SKIP] 无有效突变位点")
            continue

        # ---- 读取序列 ----
        fasta_path = os.path.join(FASTA_DIR, f"{mod_key}_top20pct.fasta")
        if not os.path.exists(fasta_path):
            print(f"  [SKIP] FASTA 不存在: {fasta_path}")
            continue
        sequences = read_fasta_sequences(fasta_path)
        n_seq = len(sequences)
        print(f"  序列数: {n_seq}")

        # ---- 加载模型 (一次性加载 PeftBERT+CNN+Fusion) ----
        print(f"  加载模型...", end=" ", flush=True)
        t0 = time.time()
        peft_model, cnn_model, fusion_model, tokenizer, best_params, model_dir = load_full_model(mod_key, device)
        print(f"({time.time()-t0:.1f}s)")

        # ---- Step 1: 原始序列预测 ----
        print(f"  预测原始序列...", end=" ", flush=True)
        t0 = time.time()
        orig_preds = compute_full_predictions(
            sequences, peft_model, cnn_model, fusion_model, tokenizer, best_params, device)
        print(f"({time.time()-t0:.1f}s)  mean={orig_preds.mean():.4f}")

        # ---- Step 2: 逐位点突变 + 预测 ----
        site_results = []

        for site_pos in all_sites:
            site_group = 'functional' if site_pos in functional_sites else 'control'
            site_deltas = []

            print(f"    位点 {site_pos:+d} [{site_group}] ...", end=" ", flush=True)
            t0 = time.time()

            # 批量处理所有突变序列以提高 GPU 利用率
            all_mutant_seqs = []
            all_orig_scores = []
            for seq_idx, seq in enumerate(sequences):
                orig_base = seq[CENTER + site_pos]
                if orig_base not in BASES:
                    continue
                alt_bases = [b for b in BASES if b != orig_base]
                for alt in alt_bases:
                    all_mutant_seqs.append(mutate_sequence(seq, site_pos, alt))
                    all_orig_scores.append(orig_preds[seq_idx])

            if not all_mutant_seqs:
                print("| 无有效突变序列")
                continue

            # 批量预测所有突变序列
            mut_preds = compute_full_predictions(
                all_mutant_seqs, peft_model, cnn_model, fusion_model, tokenizer, best_params, device)

            # 按序列分组计算 delta (每3个突变对应1条原始序列)
            for i in range(0, len(mut_preds), 3):
                trio = mut_preds[i:i+3]
                orig_score = all_orig_scores[i]
                delta = (trio - orig_score).mean()
                site_deltas.append(delta)

            deltas_arr = np.array(site_deltas)
            delta_mean = deltas_arr.mean()
            delta_std = deltas_arr.std()

            site_results.append({
                'position': site_pos,
                'group': site_group,
                'delta_mean': delta_mean,
                'delta_std': delta_std,
                'n_valid': len(site_deltas),
                'all_deltas': deltas_arr,
            })

            print(f"| Δ={delta_mean:+.4f} ± {delta_std:.4f}  (n={len(site_deltas)} valid, {time.time()-t0:.1f}s)")

        # ---- Step 3: 统计检验 ----
        func_deltas_all = np.concatenate([s['all_deltas'] for s in site_results if s['group'] == 'functional']) \
            if any(s['group'] == 'functional' for s in site_results) else np.array([])
        ctrl_deltas_all = np.concatenate([s['all_deltas'] for s in site_results if s['group'] == 'control'])

        p_value = None
        t_stat = None
        if len(func_deltas_all) > 0 and len(ctrl_deltas_all) > 0:
            t_stat, p_value = stats.ttest_ind(func_deltas_all, ctrl_deltas_all, equal_var=False)
            print(f"  统计检验: t={t_stat:.4f}, p={p_value:.4e}")

        # ---- 汇总行 ----
        func_pos_str = ";".join(f"{p:+d}" for p in functional_sites) if functional_sites else ""
        ctrl_pos_str = ";".join(f"{p:+d}" for p in control_sites)
        func_mean_str = ";".join(
            f"{s['delta_mean']:+.4f}" for s in site_results if s['group'] == 'functional'
        ) if functional_sites else ""
        ctrl_mean_str = ";".join(
            f"{s['delta_mean']:+.4f}" for s in site_results if s['group'] == 'control'
        )

        row = {
            'Modification': mod_name,
            'Group_Type': group_label,
            'N_Sequences': n_seq,
            'Functional_Sites': func_pos_str,
            'Control_Sites': ctrl_pos_str,
            'Functional_ΔScore_Mean': func_mean_str,
            'Control_ΔScore_Mean': ctrl_mean_str,
            'Functional_ΔScore_Avg': func_deltas_all.mean() if len(func_deltas_all) > 0 else np.nan,
            'Control_ΔScore_Avg': ctrl_deltas_all.mean(),
            'T_Statistic': t_stat,
            'P_Value': p_value,
            'Significant': 'Yes' if (p_value is not None and p_value < 0.05) else ('No' if p_value is not None else 'N/A'),
            'Has_Flanking_Motif': 'Yes' if group_label == 'functional_control' else 'No',
        }
        all_results.append(row)

        # ---- 存储代表性修饰数据 ----
        if mod_key in ['hm6A', 'hm5C', 'hm7G']:
            bar_data[mod_key] = {
                'mod_name': mod_name,
                'site_results': site_results,
                'group_label': group_label,
            }

        # ---- 清理 GPU 内存 ----
        del peft_model, cnn_model, fusion_model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    # =====================================================================
    # 输出汇总 CSV
    # =====================================================================
    print(f"\n{'='*70}")
    print("导出汇总 CSV")
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(SUMMARY_OUT, index=False, encoding='utf-8-sig')
    print(f"Saved: {SUMMARY_OUT}")
    print(f"\n结果预览:")
    print(results_df[['Modification', 'Group_Type', 'Functional_ΔScore_Avg',
                       'Control_ΔScore_Avg', 'P_Value', 'Significant', 'Has_Flanking_Motif']].to_string(index=False))

    # =====================================================================
    # 代表性修饰柱状图: m6A, m5C
    # =====================================================================
    print(f"\n{'='*70}")
    print("生成代表性修饰柱状图...")

    bar_paths = {'hm6A': BAR_m6A, 'hm5C': BAR_m5C, 'hm7G': BAR_m7G}
    for mod_key in ['hm6A', 'hm5C', 'hm7G']:
        if mod_key in bar_data:
            data = bar_data[mod_key]
            out_path = bar_paths[mod_key]
            make_bar_chart(mod_key, data['mod_name'], data['site_results'], out_path)
        else:
            print(f"  [SKIP] {mod_key}: no bar data")

    # =====================================================================
    # 总结
    # =====================================================================
    print(f"\n{'='*70}")
    print("虚拟突变实验完成!")
    print(f"  汇总表:      {SUMMARY_OUT}")
    print(f"  m6A 柱状图:  {BAR_m6A}")
    print(f"  m5C 柱状图:  {BAR_m5C}")
    print(f"  m7G 柱状图:  {BAR_m7G}")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
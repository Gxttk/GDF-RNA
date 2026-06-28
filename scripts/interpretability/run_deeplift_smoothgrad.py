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
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from captum.attr import DeepLift, NoiseTunnel

import matplotlib

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import CustomModel, DNABERT2Classifier, GatedFusionNet
from gdf_rna.train_eval import extract_bert_features

# =========================================================================
# ⚙️ 1. 全局配置
# =========================================================================# 🚨 批量处理：在此添加需要分析的修饰类型
MOD_TYPES = ['hm6A', 'hm7G']
GLOBAL_BATCH_SIZE = 32

N_BASELINES = 30
NOISE_SAMPLES = 25
NOISE_STD = 0.05

# 批量生成单条热图的数量，方便挑选最满意的代表作
NUM_SINGLE_HEATMAPS = 30

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

DATA_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Data")
PLOT_BASE_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "DeepLIFT_Ultimate")

BASE_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'U': 3}

# =========================================================================
# 🧬 2. 顶级策略核心：Tensor 级同步打乱生成基线 (完美维度对齐)
# =========================================================================
def generate_shuffled_baselines(inputs):
    """
    输入: Tuple of 4 tensors, 真实形状 [Batch, 4, 101]
    输出: Tuple of 4 tensors, 完美继承原始维度, 并沿着序列长度随机打乱
    """
    batch_size = inputs[0].shape[0]
    seq_len = inputs[0].shape[2]

    baselines = [torch.empty_like(inp) for inp in inputs]

    for b in range(batch_size):
        perm = torch.randperm(seq_len, device=inputs[0].device)
        for i in range(len(inputs)):
            baselines[i][b] = inputs[i][b, :, perm].detach()

    return tuple(baselines)

# =========================================================================
# 🧠 3. 模型包装器
# =========================================================================
class CNNFusionWrapper(torch.nn.Module):
    def __init__(self, cnn_model, fusion_model):
        super().__init__()
        self.cnn = cnn_model
        self.fusion = fusion_model

    def forward(self, x1, x2, x3, x4, bert_feats):
        c_feat = self.cnn(x1, x2, x3, x4, extract_feature=True)
        return self.fusion(c_feat, bert_feats)

# =========================================================================
# 🎨 4. 可视化绘图函数
# =========================================================================
def plot_average_contribution(avg_scores, mod_type, plot_dir):
    positions = np.arange(1, 102)
    plt.figure(figsize=(10, 4), dpi=300)

    plt.plot(positions, avg_scores, color='#d62728', linewidth=2, label='Attribution Score')
    plt.fill_between(positions, 0, avg_scores, where=(avg_scores > 0), color='#d62728', alpha=0.3)
    plt.fill_between(positions, 0, avg_scores, where=(avg_scores < 0), color='#1f77b4', alpha=0.3)

    plt.axvline(x=51, color='black', linestyle='--', alpha=0.7, label='Center (Pos 51)')
    plt.axhline(y=0, color='black', linewidth=1)

    # 平均谱图（无标题，便于文档统一排版）
    plt.xlabel('Nucleotide Position', fontsize=14, fontweight='bold')
    plt.ylabel('Contribution Score', fontsize=14, fontweight='bold')

    plt.xlim(1, 101)
    plt.xticks(np.arange(1, 102, 10))
    plt.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{mod_type}_Ultimate_Average_Contribution.pdf"), format='pdf')
    plt.savefig(os.path.join(plot_dir, f"{mod_type}_Ultimate_Average_Contribution.png"), dpi=600)
    plt.close()

def plot_single_sequence_heatmap(single_scores, mod_type, save_idx, seq_str, plot_dir):
    """
    修改点：
    1. X轴只保留纯碱基字母。
    2. 生物学修复：强制将 DNABERT-2 使用的 'T' 在视觉展现上替换回真实的 RNA 碱基 'U'！
    3. 保持第51位的黑色中心虚线。
    """
    plt.figure(figsize=(24, 2.5), dpi=300)
    heatmap_data = single_scores.reshape(1, -1)

    # 将视觉展现的标签中的 T 替换为 U，严谨匹配 RNA 修饰场景
    base_labels = [base.replace('T', 'U') for base in seq_str]

    ax = sns.heatmap(
        heatmap_data,
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        linecolor='white',
        cbar_kws={'label': 'Contribution Score', 'shrink': 0.8},
        xticklabels=base_labels,
        yticklabels=False
    )

    ax.set_xticks(np.arange(101) + 0.5)
    ax.set_xticklabels(base_labels, rotation=0, fontsize=6, fontweight='bold')

    # 中心虚线
    plt.axvline(x=50.5, color='black', linewidth=2.5, linestyle='--', alpha=0.9)

    # 单条热图（无标题，便于文档统一排版）
    plt.xlabel('Nucleotide Sequence', fontsize=13, fontweight='bold', labelpad=10)

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{mod_type}_Ultimate_Single_Heatmap_{save_idx}.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(plot_dir, f"{mod_type}_Ultimate_Single_Heatmap_{save_idx}.png"), dpi=600, bbox_inches='tight')
    plt.close()

def plot_population_heatmap(all_scores, mod_type, plot_dir):
    display_scores = all_scores[:100]
    plt.figure(figsize=(10, 8), dpi=300)
    sns.heatmap(display_scores, cmap="RdBu_r", center=0,
                cbar_kws={'label': 'Contribution Score'})
    # 群体热图（无标题，便于文档统一排版）
    plt.xlabel('Nucleotide Position', fontsize=14, fontweight='bold')
    plt.ylabel('Samples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{mod_type}_Ultimate_Population_Heatmap.pdf"), format='pdf')
    plt.savefig(os.path.join(plot_dir, f"{mod_type}_Ultimate_Population_Heatmap.png"), dpi=600)
    plt.close()

# =========================================================================
# 🚀 5. 核心计算与执行
# =========================================================================
def run_deeplift_for_mod(mod_type):
    """对单个修饰类型运行 DeepLIFT + SmoothGrad 分析"""
    print("\n" + "🔥" * 40)
    print(f"启动 [终极策略] 解释性引擎: DeepLIFT + GC 匹配基线集成 + SmoothGrad")
    print(f"  当前修饰类型: {mod_type}")
    print("🔥" * 40)

    best_model_dir = os.path.join(REPO_ROOT, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL")
    params_path = os.path.join(best_model_dir, "best_params.json")
    bert_save_path = os.path.join(best_model_dir, "bert")
    cnn_save_path = os.path.join(best_model_dir, "cnn.pt")
    fusion_save_path = os.path.join(best_model_dir, "fusion.pt")

    high_conf_csv = os.path.join(DATA_DIR, f"{mod_type}_high_conf_val_set.csv")
    plot_dir = os.path.join(PLOT_BASE_DIR, mod_type)
    os.makedirs(plot_dir, exist_ok=True)

    if not os.path.exists(high_conf_csv):
        print(f"  ⚠️ 跳过 {mod_type}: 找不到 {high_conf_csv}")
        return

    df = pd.read_csv(high_conf_csv)

    max_analyze = min(2000, len(df))
    df = df.head(max_analyze).copy()
    print(f"  -> 载入最头部高置信度样本: {len(df)} 条。")

    with open(params_path, "r") as f:
        best_params = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(bert_save_path, trust_remote_code=True, local_files_only=True)
    temp_bert = DNABERT2Classifier(MODEL_NAME)

    print("  -> 提取 BERT 语义特征...")
    bert_feats = extract_bert_features(temp_bert, bert_save_path, tokenizer, df, batch_size=GLOBAL_BATCH_SIZE,
                                       device=device)
    target_bert_feats = torch.tensor(bert_feats, dtype=torch.float32).to(device)

    cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(device)
    cnn_model.load_state_dict(torch.load(cnn_save_path, map_location=device))
    cnn_model.eval()

    fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                  hidden_dim=best_params["fusion_hidden_dim"]).to(device)
    fusion_model.load_state_dict(torch.load(fusion_save_path, map_location=device))
    fusion_model.eval()

    wrapper = CNNFusionWrapper(cnn_model, fusion_model).to(device)
    wrapper.eval()

    dl = DeepLift(wrapper)
    noise_tunnel = NoiseTunnel(dl)

    raw_sequences = df['sequence'].tolist()

    loader = DataLoader(CNNDataset(df), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)

    all_final_scores = []
    start_idx = 0

    print(f"  -> 开始进行归因计算 (每个批次将循环计算 {N_BASELINES} 次随机基线以求平均)...")

    for i, (data, _) in enumerate(loader):
        inputs = tuple([d.permute(0, 2, 1).to(device) for d in data])
        for inp in inputs: inp.requires_grad_()

        batch_len = inputs[0].shape[0]
        one_hot = inputs[0].detach().cpu().numpy()

        current_bert = target_bert_feats[start_idx: start_idx + batch_len]
        start_idx += batch_len

        accumulated_attr = np.zeros_like(one_hot)

        for baseline_idx in range(N_BASELINES):
            baselines = generate_shuffled_baselines(inputs)

            attributions = noise_tunnel.attribute(
                inputs,
                nt_type='smoothgrad',
                nt_samples=NOISE_SAMPLES,
                stdevs=NOISE_STD,
                baselines=baselines,
                target=0,
                additional_forward_args=(current_bert,)
            )

            attr_sum = torch.zeros_like(inputs[0]).to(device)
            for attr in attributions:
                attr_sum += attr

            attr_np = attr_sum.detach().cpu().numpy()
            accumulated_attr += attr_np

        avg_attr = accumulated_attr / N_BASELINES
        actual_scores = avg_attr * one_hot
        positional_scores = np.sum(actual_scores, axis=1)
        all_final_scores.append(positional_scores)

        if (i + 1) % 5 == 0:
            print(f"     已处理 {i + 1} 批次...")

    final_scores_matrix = np.concatenate(all_final_scores, axis=0)

    print("\n[绘图阶段] 正在生成学术图表...")

    mean_contributions = np.mean(final_scores_matrix, axis=0)
    plot_average_contribution(mean_contributions, mod_type, plot_dir)

    for sample_i in range(min(NUM_SINGLE_HEATMAPS, len(final_scores_matrix))):
        current_seq = raw_sequences[sample_i]
        plot_single_sequence_heatmap(
            final_scores_matrix[sample_i],
            mod_type,
            save_idx=sample_i + 1,
            seq_str=current_seq,
            plot_dir=plot_dir
        )

    plot_population_heatmap(final_scores_matrix, mod_type, plot_dir)

    print(f"🎉 [{mod_type}] 完成！图表已保存至: {plot_dir}")

    # 清理
    del cnn_model, fusion_model, temp_bert, tokenizer, target_bert_feats
    import gc; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

if __name__ == "__main__":
    for mod in MOD_TYPES:
        run_deeplift_for_mod(mod)
    print("\n" + "=" * 60)
    print("🏁 全部修饰类型 DeepLIFT 分析圆满完成！")
    print("=" * 60)
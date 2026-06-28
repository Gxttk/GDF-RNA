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
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# 矢量图设置
import matplotlib

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import DNABERT2Classifier, CustomModel, GatedFusionNet
from gdf_rna.train_eval import extract_bert_features

# =========================================================================
# ⚙️ 1. 全局配置
# =========================================================================# 批量分析的修饰列表
MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]

NUM_SAMPLES = 50  # 取 Top 50 的自信样本求均值
GLOBAL_BATCH_SIZE = 32
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

INTERPRET_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability")
os.makedirs(INTERPRET_DIR, exist_ok=True)

COMPLEMENT = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'U': 'A'}

def smooth_data(data, window_size=3):
    """均值滤波平滑，去除突变带来的锯齿噪音，让图表更学术美观"""
    return pd.Series(data).rolling(window=window_size, min_periods=1, center=True).mean().values

# =========================================================================
# 🚀 2. 交叉模态突变 (Cross-Modality Perturbation) 核心函数
# =========================================================================
def analyze_positional_modality(TARGET_MOD):
    print("\n" + "=" * 60)
    print(f"🔥 启动 [{TARGET_MOD}] 逐位点交叉模态特征融合分析 🔥")
    print("=" * 60)

    cv_dir = os.path.join(REPO_ROOT, f"results/5fold_cv/{TARGET_MOD}")
    params_path = os.path.join(REPO_ROOT, f"results/ultimate_search/{TARGET_MOD}/CHAMPION_MODEL/best_params.json")
    test_path = os.path.join(REPO_ROOT, f"dataset/independentdata/{TARGET_MOD}_101nt_test_set.csv")

    if not os.path.exists(params_path) or not os.path.exists(cv_dir) or not os.path.exists(test_path):
        print(f"  ⚠️ 跳过 [{TARGET_MOD}]：缺少最佳参数文件或测试集文件。")
        return

    with open(params_path, "r") as f:
        best_params = json.load(f)

    df = pd.read_csv(test_path)
    df['label'] = 1 - df['label'].values.astype(int)
    pos_df = df[df['label'] == 1].copy()

    seq_cols = pos_df.columns[:-1]
    raw_seqs = ["".join([str(x) for x in row]) for row in pos_df[seq_cols].values]
    pos_df['sequence'] = [s.upper().replace('U', 'T') for s in raw_seqs]

    fold_dir = os.path.join(cv_dir, "fold_1")
    if not os.path.exists(fold_dir):
        print(f"  ⚠️ 跳过 [{TARGET_MOD}]：找不到 Fold 1 训练权重。")
        return

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(fold_dir, "bert"), trust_remote_code=True,
                                              local_files_only=True)

    print("  -> 提取初始模态特征...")
    temp_bert = DNABERT2Classifier(MODEL_NAME)
    orig_bert_feats = extract_bert_features(temp_bert, os.path.join(fold_dir, "bert"), tokenizer, pos_df,
                                            batch_size=GLOBAL_BATCH_SIZE, device=device)

    cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(device)
    cnn_model.load_state_dict(torch.load(os.path.join(fold_dir, "cnn.pt"), map_location=device))
    cnn_model.eval()

    loader = DataLoader(CNNDataset(pos_df), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)
    orig_cnn_feats = []
    with torch.no_grad():
        for data, _ in loader:
            b_x1, b_x2, b_x3, b_x4 = [d.permute(0, 2, 1).to(device) for d in data]
            orig_cnn_feats.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True).cpu().numpy())
    orig_cnn_feats = np.concatenate(orig_cnn_feats)

    fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                  hidden_dim=best_params["fusion_hidden_dim"]).to(device)
    fusion_model.load_state_dict(torch.load(os.path.join(fold_dir, "fusion.pt"), map_location=device))
    fusion_model.eval()

    with torch.no_grad():
        orig_probs = fusion_model(torch.tensor(orig_cnn_feats, dtype=torch.float32).to(device),
                                  torch.tensor(orig_bert_feats, dtype=torch.float32).to(device)).cpu().numpy().flatten()

    actual_samples = min(NUM_SAMPLES, len(orig_probs))
    top_indices = np.argsort(orig_probs)[-actual_samples:]
    target_seqs = pos_df.iloc[top_indices]['sequence'].tolist()
    target_orig_probs = orig_probs[top_indices]

    target_orig_cnn = orig_cnn_feats[top_indices]
    target_orig_bert = orig_bert_feats[top_indices]

    cnn_drops = np.zeros((actual_samples, 101))
    bert_drops = np.zeros((actual_samples, 101))

    print(f"  -> 开始逐位点隔离突变分析 ({actual_samples} 条样本)...")

    for i, seq in enumerate(target_seqs):
        mutated_seqs = []
        for pos in range(101):
            mut_char = COMPLEMENT.get(seq[pos], 'A')
            mutated_seqs.append(seq[:pos] + mut_char + seq[pos + 1:])

        df_mut = pd.DataFrame({'sequence': mutated_seqs, 'label': [1] * 101})

        mut_bert_feats = extract_bert_features(temp_bert, os.path.join(fold_dir, "bert"), tokenizer, df_mut,
                                               batch_size=GLOBAL_BATCH_SIZE, device=device)

        mut_loader = DataLoader(CNNDataset(df_mut), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)
        mut_cnn_feats = []
        with torch.no_grad():
            for data, _ in mut_loader:
                b_x1, b_x2, b_x3, b_x4 = [d.permute(0, 2, 1).to(device) for d in data]
                mut_cnn_feats.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True).cpu().numpy())
        mut_cnn_feats = np.concatenate(mut_cnn_feats)

        orig_cnn_tensor = torch.tensor(target_orig_cnn[i:i + 1], dtype=torch.float32).repeat(101, 1).to(device)
        orig_bert_tensor = torch.tensor(target_orig_bert[i:i + 1], dtype=torch.float32).repeat(101, 1).to(device)
        mut_cnn_tensor = torch.tensor(mut_cnn_feats, dtype=torch.float32).to(device)
        mut_bert_tensor = torch.tensor(mut_bert_feats, dtype=torch.float32).to(device)

        with torch.no_grad():
            prob_cnn_mut = fusion_model(mut_cnn_tensor, orig_bert_tensor).cpu().numpy().flatten()
            prob_bert_mut = fusion_model(orig_cnn_tensor, mut_bert_tensor).cpu().numpy().flatten()

        cnn_drops[i, :] = np.maximum(0, target_orig_probs[i] - prob_cnn_mut)
        bert_drops[i, :] = np.maximum(0, target_orig_probs[i] - prob_bert_mut)

        if (i + 1) % 10 == 0:
            print(f"     已处理 {i + 1}/{actual_samples} 条...")

    avg_cnn_drop = np.mean(cnn_drops, axis=0)
    avg_bert_drop = np.mean(bert_drops, axis=0)

    total_drop = avg_cnn_drop + avg_bert_drop + 1e-8
    cnn_ratio = (avg_cnn_drop / total_drop) * 100
    bert_ratio = (avg_bert_drop / total_drop) * 100

    cnn_ratio_smooth = smooth_data(cnn_ratio, window_size=5)
    bert_ratio_smooth = 100 - cnn_ratio_smooth

    print("  -> 开始绘制 100% 堆叠面积图...")
    plot_positional_area_chart(TARGET_MOD, cnn_ratio_smooth, bert_ratio_smooth)

    del temp_bert, cnn_model, fusion_model, tokenizer
    del orig_cnn_feats, orig_bert_feats, mut_cnn_feats, mut_bert_feats
    del orig_cnn_tensor, orig_bert_tensor, mut_cnn_tensor, mut_bert_tensor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# =========================================================================
# 🎨 3. 绘制发刊级 100% 堆叠面积图 (已优化精简文本)
# =========================================================================
def plot_positional_area_chart(mod_name, cnn_ratios, bert_ratios):
    plt.figure(figsize=(10, 5), dpi=300)  # 稍微收窄一点，让比例更紧凑
    positions = np.arange(1, 102)

    color_cnn = '#d62728'  # 红色
    color_bert = '#1f77b4'  # 蓝色

    # 🚨 修改点 1: 图例名称去除了绝对的推导词汇，变得极其客观精简
    plt.fill_between(positions, 0, cnn_ratios, color=color_cnn, alpha=0.85, label='1D-CNN Contribution')
    plt.fill_between(positions, cnn_ratios, 100, color=color_bert, alpha=0.85, label='DNABERT-2 Contribution')

    plt.plot(positions, cnn_ratios, color='black', linewidth=1.5, alpha=0.8)

    # 精简中心线标注
    plt.axvline(x=51, color='white', linestyle='--', linewidth=2, alpha=0.9, label='Center (Pos 51)')

    clean_mod_name = mod_name.replace("h", "") if mod_name.startswith("h") and mod_name != "hPsi" else mod_name

    # 🚨 修改点 2: 标题更加简短适中
    plt.title(f'Positional Modality Contribution - {clean_mod_name}', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Nucleotide Position (1 to 101)', fontsize=14, fontweight='bold')

    # 🚨 修改点 3: Y轴标签精简
    plt.ylabel('Relative Contribution (%)', fontsize=14, fontweight='bold')

    plt.xlim(1, 101)
    plt.ylim(0, 100)
    plt.xticks(np.arange(1, 102, 10), fontsize=12)
    plt.yticks(np.arange(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)], fontsize=12)

    ax = plt.gca()
    for spine in ax.spines.values(): spine.set_linewidth(1.5)

    # 🚨 修改点 4: 优化图例位置，防止被裁剪
    plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=12, frameon=True, edgecolor='black')

    # 使用 tight_layout 并给予底部额外的预留空间，确保图例文字 100% 显示完全
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    pdf_path = os.path.join(INTERPRET_DIR, f"{mod_name}_Positional_Modality_Fusion.pdf")
    png_path = os.path.join(INTERPRET_DIR, f"{mod_name}_Positional_Modality_Fusion.png")

    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.savefig(png_path, dpi=600, bbox_inches='tight')
    plt.close()

    print(f"🎉 绘图完成！图表已保存至: {pdf_path}")

# =========================================================================
# 🏁 启动入口：批量循环
# =========================================================================
if __name__ == "__main__":
    print(f"🟢 即将为您批量分析 {len(MOD_TYPES)} 种修饰的动态融合机制...")
    for mod in MOD_TYPES:
        try:
            analyze_positional_modality(mod)
        except Exception as e:
            print(f"\n❌ [执行拦截] 在处理 {mod} 时发生错误！")
            import traceback

            traceback.print_exc()

    print(f"\n🏁 恭喜！全部修饰分析完毕，高清大图均已存放至 {INTERPRET_DIR}。")
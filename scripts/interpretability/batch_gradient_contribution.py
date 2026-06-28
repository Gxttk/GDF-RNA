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
import gc
import matplotlib.pyplot as plt
import matplotlib
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# 保证 PDF 字体可编辑
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import CustomModel, DNABERT2Classifier, GatedFusionNet
from gdf_rna.train_eval import extract_bert_features

# =========================================================================
# ⚙️ 1. 全局配置
# =========================================================================device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

DATA_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Data")
PLOT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Gradient_Analysis")
os.makedirs(PLOT_DIR, exist_ok=True)

# 🚨 同步准确的修饰类型
MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]

# =========================================================================
# 🎨 2. 绘图函数：跨修饰梯度贡献对比柱状图 (🚨 防遮挡美化版)
# =========================================================================
def plot_gradient_contributions(results_df):
    plt.figure(figsize=(16, 6), dpi=300)

    x = np.arange(len(results_df))
    width = 0.35

    # CNN 用学术红，DNABERT-2 用语言模型常见的深紫
    bars_cnn = plt.bar(x - width / 2, results_df['CNN_Contribution'], width, label='1D-CNN (Local Motif)',
                       color='#d62728', edgecolor='black', linewidth=1)
    bars_bert = plt.bar(x + width / 2, results_df['BERT_Contribution'], width, label='DNABERT-2 (Global Semantic)',
                        color='#9467bd', edgecolor='black', linewidth=1)

    plt.axhline(y=50, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

    plt.ylabel('Final Gradient Contribution (%)', fontsize=14, fontweight='bold')
    # plt.title 已移除，便于文档中统一标题字号
    plt.xticks(x, results_df['Mod_Type'], fontsize=12, fontweight='bold')
    plt.yticks(np.arange(0, 101, 20), fontsize=12)

    # 🚨 核心修改点 1：将 Y 轴天花板拉高到 125，制造顶部绝对安全空白区
    plt.ylim(0, 125)

    # 🚨 核心修改点 2：图例居中置顶，改为双列水平排布 (ncol=2)
    plt.legend(fontsize=12, loc='upper center', ncol=2, frameon=True, shadow=True)

    plt.grid(axis='y', linestyle=':', alpha=0.6)

    # 标注具体数值
    for bar in bars_cnn + bars_bert:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 1.5, f"{yval:.1f}", ha='center', va='bottom', fontsize=9,
                 fontweight='bold')

    plt.tight_layout()

    out_pdf = os.path.join(PLOT_DIR, "All_12_Modifications_Gradient_Contribution.pdf")
    out_png = os.path.join(PLOT_DIR, "All_12_Modifications_Gradient_Contribution.png")
    plt.savefig(out_pdf, format='pdf', bbox_inches='tight')
    plt.savefig(out_png, dpi=600, bbox_inches='tight')
    plt.close()

    print(f"   => 12 合 1 梯度贡献对比图已保存: {out_pdf}")

# =========================================================================
# 🚀 3. 核心计算引擎 (截获反向传播梯度)
# =========================================================================
def batch_calculate_gradients():
    print("=" * 60)
    print("📊 启动 [最终决策] 特征梯度反向拦截引擎")
    print("=" * 60)

    results = []

    for mod_type in MOD_TYPES:
        print(f"\n---> 正在计算修饰类型: {mod_type}")

        high_conf_csv = os.path.join(DATA_DIR, f"{mod_type}_high_conf_val_set.csv")
        best_model_dir = os.path.join(REPO_ROOT, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL")

        if not os.path.exists(high_conf_csv) or not os.path.exists(best_model_dir):
            print(f"  ⚠️ 跳过 {mod_type}: 找不到弹药库或模型。")
            continue

        # 取前 1000 条极品样本算梯度完全足够了
        df = pd.read_csv(high_conf_csv).head(1000).copy()

        with open(os.path.join(best_model_dir, "best_params.json"), "r") as f:
            best_params = json.load(f)

        tokenizer = AutoTokenizer.from_pretrained(os.path.join(best_model_dir, "bert"), trust_remote_code=True,
                                                  local_files_only=True)
        temp_bert = DNABERT2Classifier(MODEL_NAME)
        bert_feats = extract_bert_features(temp_bert, os.path.join(best_model_dir, "bert"), tokenizer, df,
                                           batch_size=32, device=device)
        target_bert_feats = torch.tensor(bert_feats, dtype=torch.float32).to(device)

        cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(
            device)
        cnn_model.load_state_dict(torch.load(os.path.join(best_model_dir, "cnn.pt"), map_location=device))
        cnn_model.eval()

        fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                      hidden_dim=best_params["fusion_hidden_dim"]).to(device)
        fusion_model.load_state_dict(torch.load(os.path.join(best_model_dir, "fusion.pt"), map_location=device))
        fusion_model.eval()

        loader = DataLoader(CNNDataset(df), batch_size=32, shuffle=False)

        total_cnn_grad = 0.0
        total_bert_grad = 0.0
        start_idx = 0

        print("  -> 开始反向传播拦截梯度...")
        for data, _ in loader:
            inputs = tuple([d.permute(0, 2, 1).to(device) for d in data])
            batch_len = inputs[0].shape[0]
            current_bert = target_bert_feats[start_idx: start_idx + batch_len]
            start_idx += batch_len

            # 1. 正常前向提取特征，并切断之前的计算图，从这里开始追踪梯度
            c_feat = cnn_model(inputs[0], inputs[1], inputs[2], inputs[3], extract_feature=True)
            c_feat = c_feat.detach().requires_grad_(True)
            b_feat = current_bert.detach().requires_grad_(True)

            # 2. 通过融合网络
            fusion_logits = fusion_model(c_feat, b_feat)

            # 3. 计算最终概率，并将批次内所有预测概率求和作为标量损失
            probs = torch.sigmoid(fusion_logits)
            loss = probs.sum()

            # 4. 反向传播！
            fusion_model.zero_grad()
            loss.backward()

            # 5. 提取绝对梯度均值，代表该特征对最终概率变化的影响力
            total_cnn_grad += c_feat.grad.abs().mean().item() * batch_len
            total_bert_grad += b_feat.grad.abs().mean().item() * batch_len

        # 计算占比
        total_samples = start_idx
        avg_cnn_grad = total_cnn_grad / total_samples
        avg_bert_grad = total_bert_grad / total_samples

        cnn_ratio = avg_cnn_grad / (avg_cnn_grad + avg_bert_grad) * 100
        bert_ratio = avg_bert_grad / (avg_cnn_grad + avg_bert_grad) * 100

        print(f"  ✅ 梯度拦截成功！CNN 贡献: {cnn_ratio:.1f}% | BERT 贡献: {bert_ratio:.1f}%")

        results.append({
            'Mod_Type': mod_type,
            'CNN_Contribution': cnn_ratio,
            'BERT_Contribution': bert_ratio
        })

        # 清理显存
        del cnn_model, fusion_model, temp_bert, tokenizer, target_bert_feats, c_feat, b_feat
        gc.collect()
        torch.cuda.empty_cache()

    # 汇总并绘图
    if results:
        results_df = pd.DataFrame(results)
        csv_path = os.path.join(PLOT_DIR, "All_Modifications_Gradient_Summary.csv")
        results_df.to_csv(csv_path, index=False)

        print("\n  -> 正在绘制 12合1 梯度贡献分组柱状图...")
        plot_gradient_contributions(results_df)

    print("=" * 60)
    print("🎉 梯度拦截实验圆满完成！逻辑闭环已打通！")
    print("=" * 60)

if __name__ == "__main__":
    batch_calculate_gradients()
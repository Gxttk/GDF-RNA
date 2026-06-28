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

import matplotlib

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import CustomModel, DNABERT2Classifier, GatedFusionNet
from gdf_rna.train_eval import extract_bert_features

# =========================================================================
# ⚙️ 1. 全局配置
# =========================================================================MOD_TYPE = 'hm5C'
GLOBAL_BATCH_SIZE = 32

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

BEST_MODEL_DIR = os.path.join(REPO_ROOT, f"results/ultimate_search/{MOD_TYPE}/CHAMPION_MODEL")
params_path = os.path.join(BEST_MODEL_DIR, "best_params.json")
bert_save_path = os.path.join(BEST_MODEL_DIR, "bert")
cnn_save_path = os.path.join(BEST_MODEL_DIR, "cnn.pt")
fusion_save_path = os.path.join(BEST_MODEL_DIR, "fusion.pt")

DATA_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Data")
HIGH_CONF_CSV = os.path.join(DATA_DIR, f"{MOD_TYPE}_high_conf_val_set.csv")

# 新建专属保存目录
PLOT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Gating_Analysis")
os.makedirs(PLOT_DIR, exist_ok=True)

# =========================================================================
# 🎨 2. 可视化绘图函数 (🚨 高级学术小提琴图 Violin Plot)
# =========================================================================
def plot_gating_violin(w_values, mod_type):
    plt.figure(figsize=(6, 8), dpi=300)  # 竖向长条画布

    # 将数据转换为 DataFrame 以使用 seaborn 的高级功能
    df_plot = pd.DataFrame({'Effective Contribution ($w_{cnn}$)': w_values})

    # 绘制小提琴图 (也就是你说的竖放葫芦状)
    ax = sns.violinplot(
        y='Effective Contribution ($w_{cnn}$)',
        data=df_plot,
        color='#1abc9c',  # 孔雀绿
        inner="quartile",  # 内部显示四分位数虚线
        linewidth=2,
        cut=0  # 将两端截断在实际数据的 min 和 max 处
    )

    # 画出 0.5 的中立红线
    plt.axhline(y=0.5, color='#c0392b', linestyle='--', linewidth=2.5, alpha=0.9, label='Neutral Threshold (0.5)')

    # 标注均值
    mean_w = np.mean(w_values)
    plt.axhline(y=mean_w, color='black', linestyle='-.', linewidth=2, label=f'Mean Weight ({mean_w:.3f})')

    plt.title(f'Effective Gating Distribution - {mod_type}\n(High Confidence Set)', fontsize=15, fontweight='bold',
              pad=15)
    plt.ylabel('CNN Branch Effective Weight ($w_{cnn}$)', fontsize=14, fontweight='bold')

    plt.ylim(-0.05, 1.05)
    plt.legend(fontsize=11, loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=True, shadow=True)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(PLOT_DIR, f"{mod_type}_Effective_Gating_Violin.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(PLOT_DIR, f"{mod_type}_Effective_Gating_Violin.png"), dpi=600, bbox_inches='tight')
    plt.close()

# =========================================================================
# 🚀 3. 核心执行流程 (捕获 Gating Weight + 计算真实有效权重)
# =========================================================================
def run_gating_analysis():
    print("=" * 60)
    print(f"⚖️ 启动 [动态门控机制] 真实特征贡献权重解密 (小提琴图版)")
    print("=" * 60)

    if not os.path.exists(HIGH_CONF_CSV):
        raise FileNotFoundError(f"❌ 找不到数据源: {HIGH_CONF_CSV}")

    df = pd.read_csv(HIGH_CONF_CSV)
    max_analyze = min(2000, len(df))
    df = df.head(max_analyze).copy()
    print(f"  -> 载入高置信度样本: {len(df)} 条。")

    with open(params_path, "r") as f:
        best_params = json.load(f)

    print("  -> 加载特征提取器与模型架构...")
    tokenizer = AutoTokenizer.from_pretrained(bert_save_path, trust_remote_code=True, local_files_only=True)
    temp_bert = DNABERT2Classifier(MODEL_NAME)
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

    loader = DataLoader(CNNDataset(df), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)

    captured_g_values = []

    def hook_fn(module, input, output):
        if isinstance(output, torch.Tensor) and output.dim() == 2:
            if (output >= 0.0).all() and (output <= 1.0).all():
                if output.shape[1] > 1:
                    mean_g = output.mean(dim=1, keepdim=True)
                    captured_g_values.append(mean_g.detach().cpu().numpy())
                else:
                    captured_g_values.append(output.detach().cpu().numpy())

    hooks = []
    for name, module in fusion_model.named_modules():
        if isinstance(module, torch.nn.Sigmoid):
            hooks.append(module.register_forward_hook(hook_fn))

    if not hooks:
        print("⚠️ 警告：未检测到 nn.Sigmoid 层。")
    else:
        print(f"  -> 成功在融合网络中安插 {len(hooks)} 个门控拦截器！")

    start_idx = 0
    all_effective_w_scores = []

    print("  -> 开始计算幅度平衡后的真实贡献权重 (Effective Contribution Weight)...")
    with torch.no_grad():
        for i, (data, _) in enumerate(loader):
            inputs = tuple([d.permute(0, 2, 1).to(device) for d in data])
            batch_len = inputs[0].shape[0]
            current_bert = target_bert_feats[start_idx: start_idx + batch_len]
            start_idx += batch_len

            captured_g_values.clear()

            # 提取 CNN 特征和 BERT 特征
            c_feat = cnn_model(inputs[0], inputs[1], inputs[2], inputs[3], extract_feature=True)
            _ = fusion_model(c_feat, current_bert)

            if len(captured_g_values) == 0:
                raise RuntimeError("❌ 拦截失败！")

            # 1. 获取原始的门控系数 g
            batch_g = captured_g_values[-1].flatten()

            # 2. 计算 CNN 特征和 BERT 特征在各个样本上的特征绝对幅度均值 (|F|)
            c_mag = torch.mean(torch.abs(c_feat), dim=1).cpu().numpy()
            b_mag = torch.mean(torch.abs(current_bert), dim=1).cpu().numpy()

            # 3. 核心纠偏公式：计算考虑了特征尺度的真实 CNN 贡献权重 w_cnn
            denominator = (batch_g * c_mag) + ((1.0 - batch_g) * b_mag) + 1e-8
            w_cnn = (batch_g * c_mag) / denominator

            all_effective_w_scores.extend(w_cnn.tolist())

    for h in hooks: h.remove()

    # 🚨 绘制小提琴图
    all_effective_w_scores = np.array(all_effective_w_scores)
    plot_gating_violin(all_effective_w_scores, MOD_TYPE)

    # 保存真实权重，用于下一步的突变实验
    df['effective_weight'] = all_effective_w_scores
    export_csv_path = os.path.join(PLOT_DIR, f"{MOD_TYPE}_sequences_with_effective_weights.csv")
    df.to_csv(export_csv_path, index=False)

    print("=" * 60)
    print(f"🎉 动态门控特征幅度校准完成！")
    print(f"   竖向小提琴图已保存，真实平均有效权重为: {np.mean(all_effective_w_scores):.4f}")
    print(f"   序列及其对应的真实权重 w 已保存至: {export_csv_path}")
    print("=" * 60)

if __name__ == "__main__":
    run_gating_analysis()
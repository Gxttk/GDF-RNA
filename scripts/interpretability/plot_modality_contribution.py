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

import sys

print("=" * 60)
print("🚀 [可解释性分析] 正在启动模态贡献度 (Modality Contribution) 提取...")
try:
    import os
    import json
    import torch
    import gc
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    import matplotlib

    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['ps.fonttype'] = 42

    from gdf_rna.utils import read_fasta
    from gdf_rna.data_utils import CNNDataset
    from gdf_rna.models import DNABERT2Classifier, CustomModel, GatedFusionNet
    from gdf_rna.train_eval import extract_bert_features

    print("✅ 依赖库加载完成！")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

# =========================================================================
# ⚙️ 1. 全局配置
# =========================================================================MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]

CLEAN_MOD_NAMES = {
    'hm6A': 'm6A', 'hm5C': 'm5C', 'hAm': 'Am', 'hCm': 'Cm',
    'hGm': 'Gm', 'hTm': 'Tm', 'hm5U': 'm5U', 'hm1A': 'm1A',
    'hm6Am': 'm6Am', 'hm7G': 'm7G', 'AtoI': 'AtoI', 'hPsi': 'hPsi'
}

GLOBAL_BATCH_SIZE = 16
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

INTERPRET_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability")
os.makedirs(INTERPRET_DIR, exist_ok=True)

# =========================================================================
# 🛠️ 2. 数据处理辅助函数
# =========================================================================
def prepare_test_data(data_path):
    df = pd.read_csv(data_path)
    labels = 1 - df['label'].values.astype(int)
    seq_cols = df.columns[:-1]
    raw_sequences = ["".join([str(x) for x in row]) for row in df[seq_cols].values]
    clean_sequences = [s.upper().replace('U', 'T') for s in raw_sequences]
    return pd.DataFrame({'sequence': clean_sequences, 'label': labels})

# =========================================================================
# 🚀 3. 核心梯度归因执行逻辑
# =========================================================================
def analyze_modality_contribution(mod_type):
    print("\n" + "🔥" * 50)
    print(f" 开启 [{mod_type}] 动态模态贡献度提取 (Gradient Attribution)")
    print("🔥" * 50)

    cv_dir = os.path.join(REPO_ROOT, f"results/5fold_cv/{mod_type}")
    params_path = os.path.join(REPO_ROOT, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL/best_params.json")
    test_path = os.path.join(REPO_ROOT, f"dataset/independentdata/{mod_type}_101nt_test_set.csv")

    if not os.path.exists(params_path) or not os.path.exists(cv_dir) or not os.path.exists(test_path):
        print(f"  ⚠️ 跳过 [{mod_type}]：缺少必要文件。")
        return None

    with open(params_path, "r") as f:
        best_params = json.load(f)

    test_df = prepare_test_data(test_path)

    fold_cnn_ratios = []
    fold_bert_ratios = []

    for fold in range(1, 6):
        fold_dir = os.path.join(cv_dir, f"fold_{fold}")
        if not os.path.exists(fold_dir): continue

        print(f"  -> 分析 Fold {fold} ...")
        bert_path = os.path.join(fold_dir, "bert")
        cnn_path = os.path.join(fold_dir, "cnn.pt")
        fusion_path = os.path.join(fold_dir, "fusion.pt")

        tokenizer = AutoTokenizer.from_pretrained(bert_path, trust_remote_code=True, local_files_only=True)

        # --- 提取 CNN 特征 ---
        cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(
            device)
        cnn_model.load_state_dict(torch.load(cnn_path, map_location=device))
        cnn_model.eval()

        loader = DataLoader(CNNDataset(test_df), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)
        preds_cnn = []
        with torch.no_grad():
            for data, _ in loader:
                b_x1, b_x2, b_x3, b_x4 = [d.permute(0, 2, 1).to(device) for d in data]
                preds_cnn.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True).cpu().numpy())
        cnn_feats = np.concatenate(preds_cnn)
        del cnn_model

        # --- 提取 BERT 特征 ---
        temp_bert = DNABERT2Classifier(MODEL_NAME)
        bert_feats = extract_bert_features(temp_bert, bert_path, tokenizer, test_df, batch_size=GLOBAL_BATCH_SIZE,
                                           device=device)
        del temp_bert
        torch.cuda.empty_cache()

        # -------------------------------------------------------------
        # 🚨 核心解释逻辑：Input x Gradient (防爆修复版)
        # -------------------------------------------------------------
        fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                      hidden_dim=best_params["fusion_hidden_dim"]).to(device)
        fusion_model.load_state_dict(torch.load(fusion_path, map_location=device))

        # 必须显式置于 train 模式（或确保不被 Dropout 干扰），否则某些环境下的 backward 会失效
        fusion_model.eval()
        fusion_model.zero_grad()

        # 初始化需要求导的张量，并清理之前的残留梯度
        cx_t = torch.tensor(cnn_feats, dtype=torch.float32, device=device).requires_grad_(True)
        bx_t = torch.tensor(bert_feats, dtype=torch.float32, device=device).requires_grad_(True)

        if cx_t.grad is not None: cx_t.grad.zero_()
        if bx_t.grad is not None: bx_t.grad.zero_()

        # 前向传播
        probs = fusion_model(cx_t, bx_t).squeeze()

        # 假设计算对总概率的梯度响应
        target_score = probs.sum()
        target_score.backward()

        # 安全计算贡献度
        cnn_grad_abs = cx_t.grad.abs() if cx_t.grad is not None else torch.zeros_like(cx_t)
        bert_grad_abs = bx_t.grad.abs() if bx_t.grad is not None else torch.zeros_like(bx_t)

        cnn_importance = (cnn_grad_abs * cx_t.abs()).sum(dim=1).mean().item()
        bert_importance = (bert_grad_abs * bx_t.abs()).sum(dim=1).mean().item()

        total_importance = cnn_importance + bert_importance

        # 防止分母为 0
        if total_importance > 0:
            fold_cnn_ratios.append((cnn_importance / total_importance) * 100)
            fold_bert_ratios.append((bert_importance / total_importance) * 100)
        else:
            fold_cnn_ratios.append(50.0)
            fold_bert_ratios.append(50.0)

        del fusion_model, cx_t, bx_t
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    if not fold_cnn_ratios:
        return None

    avg_cnn_ratio = np.mean(fold_cnn_ratios)
    avg_bert_ratio = np.mean(fold_bert_ratios)

    clean_mod_name = CLEAN_MOD_NAMES.get(mod_type, mod_type)
    print(f"  ✅ [{clean_mod_name}] 贡献度析出: 1D-CNN={avg_cnn_ratio:.2f}% | DNABERT-2={avg_bert_ratio:.2f}%")

    return {
        'Modification': clean_mod_name,
        '1D-CNN Contribution (%)': avg_cnn_ratio,
        'DNABERT-2 Contribution (%)': avg_bert_ratio
    }

# =========================================================================
# 🎨 4. 绘制发刊级 100% 堆叠柱状图
# =========================================================================
def plot_stacked_bar_chart(df):
    print("\n🎨 正在绘制模态贡献度堆叠柱状图...")

    df = df.sort_values(by='DNABERT-2 Contribution (%)', ascending=False)

    mods = df['Modification'].values
    cnn_vals = df['1D-CNN Contribution (%)'].values
    bert_vals = df['DNABERT-2 Contribution (%)'].values

    plt.figure(figsize=(10, 6), dpi=300)

    color_bert = '#1f77b4'
    color_cnn = '#d62728'

    bars_bert = plt.bar(mods, bert_vals, label='DNABERT-2 (Global Semantics)', color=color_bert, edgecolor='black',
                        linewidth=1.2)
    bars_cnn = plt.bar(mods, cnn_vals, bottom=bert_vals, label='1D-CNN (Local Motifs)', color=color_cnn,
                       edgecolor='black', linewidth=1.2)

    for i in range(len(mods)):
        plt.text(i, bert_vals[i] / 2, f"{bert_vals[i]:.1f}%", ha='center', va='center', color='white',
                 fontweight='bold', fontsize=10)
        plt.text(i, bert_vals[i] + cnn_vals[i] / 2, f"{cnn_vals[i]:.1f}%", ha='center', va='center', color='white',
                 fontweight='bold', fontsize=10)

    plt.title('Modality Contribution Analysis via Gradient Attribution', fontsize=16, fontweight='bold', pad=15)
    plt.ylabel('Relative Contribution (%)', fontsize=14, fontweight='bold')
    plt.xticks(fontsize=12, fontweight='bold', rotation=45)
    plt.yticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)], fontsize=12)

    plt.ylim(0, 100)
    plt.xlim(-0.6, len(mods) - 0.4)

    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=12, frameon=True, edgecolor='black')

    plt.tight_layout()

    pdf_path = os.path.join(INTERPRET_DIR, "Modality_Contribution_StackedBar.pdf")
    png_path = os.path.join(INTERPRET_DIR, "Modality_Contribution_StackedBar.png")

    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.savefig(png_path, dpi=600, bbox_inches='tight')
    plt.close()

    print(f"🎉 绘图完成！高清图已保存至: {INTERPRET_DIR}")

# =========================================================================
# 🏁 启动程序
# =========================================================================
if __name__ == "__main__":
    try:
        records = []
        for mod in MOD_TYPES:
            res = analyze_modality_contribution(mod)
            if res:
                records.append(res)

        if records:
            df_results = pd.DataFrame(records)
            csv_path = os.path.join(INTERPRET_DIR, "Modality_Contribution_Data.csv")
            df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"\n💾 贡献度原始数据已保存至: {csv_path}")

            plot_stacked_bar_chart(df_results)
        else:
            print("\n❌ 没有收集到任何数据，请检查数据集或权重文件是否存在。")
    except Exception as e:
        print(f"\n❌ 发生严重错误，已被捕获！")
        print(f"错误信息: {e}")
        import traceback

        traceback.print_exc()
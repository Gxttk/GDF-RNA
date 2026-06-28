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
import random
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, recall_score
from transformers import AutoTokenizer

from gdf_rna.utils import read_fasta
from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import DNABERT2Classifier, CustomModel, GatedFusionNet
from gdf_rna.train_eval import extract_bert_features

# =========================================================================
# ⚙️ 1. 全局配置
# =========================================================================# 🚨 测试修饰列表 (建议先用少量修饰测试，确认没问题再放开全部)
MOD_TYPES = ['hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi']

# 设置扰动概率梯度 (0% 到 5%)
PERTURBATION_PROBS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]

GLOBAL_BATCH_SIZE = 16
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 创建专属输出目录
PERTURB_DIR = os.path.join(REPO_ROOT, "summary_tables", "Perturbation_Analysis")
os.makedirs(PERTURB_DIR, exist_ok=True)

random.seed(RANDOM_SEED)

# =========================================================================
# 🧬 2. 序列随机突变与指标计算引擎
# =========================================================================
def apply_perturbation(sequences, p):
    if p == 0.0:
        return sequences

    bases = ['A', 'C', 'G', 'T']
    perturbed_seqs = []

    for seq in sequences:
        new_seq = []
        for char in seq:
            if char in bases and random.random() < p:
                other_bases = [b for b in bases if b != char]
                new_seq.append(random.choice(other_bases))
            else:
                new_seq.append(char)
        perturbed_seqs.append("".join(new_seq))

    return perturbed_seqs

def prepare_test_data(data_path):
    df = pd.read_csv(data_path)
    labels = 1 - df['label'].values.astype(int)
    seq_cols = df.columns[:-1]
    raw_sequences = ["".join([str(x) for x in row]) for row in df[seq_cols].values]
    clean_sequences = [s.upper().replace('U', 'T') for s in raw_sequences]
    return clean_sequences, labels

def calc_all_metrics(y_true, y_prob):
    # 强制展平，防止维度报错
    y_true = np.array(y_true, dtype=np.float32).flatten()
    y_prob = np.array(y_prob, dtype=np.float32).flatten()
    y_pred = (y_prob > 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    auc_val = roc_auc_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    sn = recall_score(y_true, y_pred)
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    except ValueError:
        sp = 0.0
    return acc, auc_val, mcc, f1, sn, sp

# =========================================================================
# 🚀 3. 核心扰动测试逻辑
# =========================================================================
def run_perturbation_for_mod(mod_type):
    print("\n" + "🔥" * 60)
    print(f" 开启 [{mod_type}] 序列抗噪扰动实验 (全面指标监控版)")
    print("🔥" * 60)

    cv_dir = os.path.join(REPO_ROOT, f"results/5fold_cv/{mod_type}")
    params_path = os.path.join(REPO_ROOT, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL/best_params.json")
    test_path = os.path.join(REPO_ROOT, f"dataset/independentdata/{mod_type}_101nt_test_set.csv")

    if not os.path.exists(params_path) or not os.path.exists(cv_dir) or not os.path.exists(test_path):
        print(f"  ⚠️ 跳过 [{mod_type}]：缺少必要文件。")
        return []

    with open(params_path, "r") as f:
        best_params = json.load(f)

    clean_seqs, test_y = prepare_test_data(test_path)
    mod_records = []

    # ================= 遍历每一个扰动概率 p =================
    for p in PERTURBATION_PROBS:
        print(f"\n  🌀 测试扰动概率 p = {p:.2f} ({(p * 100):.0f}%) ...")

        # 1. 注入突变噪声
        perturbed_seqs = apply_perturbation(clean_seqs, p)
        df_perturbed = pd.DataFrame({'sequence': perturbed_seqs, 'label': test_y})

        all_fold_probs = []

        # 2. 调用 5 Fold 模型进行集成推理
        for fold in range(1, 6):
            fold_dir = os.path.join(cv_dir, f"fold_{fold}")
            if not os.path.exists(fold_dir): continue

            bert_path = os.path.join(fold_dir, "bert")
            cnn_path = os.path.join(fold_dir, "cnn.pt")
            fusion_path = os.path.join(fold_dir, "fusion.pt")

            tokenizer = AutoTokenizer.from_pretrained(bert_path, trust_remote_code=True, local_files_only=True)
            cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(
                device)
            cnn_model.load_state_dict(torch.load(cnn_path, map_location=device))
            cnn_model.eval()

            fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                          hidden_dim=best_params["fusion_hidden_dim"]).to(device)
            fusion_model.load_state_dict(torch.load(fusion_path, map_location=device))
            fusion_model.eval()

            # 提取受扰动后的 BERT 特征
            temp_bert = DNABERT2Classifier(MODEL_NAME)
            bert_feats = extract_bert_features(temp_bert, bert_path, tokenizer, df_perturbed,
                                               batch_size=GLOBAL_BATCH_SIZE, device=device)
            del temp_bert
            torch.cuda.empty_cache()

            # 提取受扰动后的 CNN 特征
            loader = DataLoader(CNNDataset(df_perturbed), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)
            preds_cnn = []
            with torch.no_grad():
                for data, _ in loader:
                    b_x1, b_x2, b_x3, b_x4 = [d.permute(0, 2, 1).to(device) for d in data]
                    # 适配之前的特征提取输出
                    preds_cnn.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True).cpu().numpy())
            cnn_feats = np.concatenate(preds_cnn)

            # 门控融合推理
            with torch.no_grad():
                cx_t = torch.tensor(cnn_feats, dtype=torch.float32).to(device)
                bx_t = torch.tensor(bert_feats, dtype=torch.float32).to(device)
                fold_prob = fusion_model(cx_t, bx_t).cpu().numpy().flatten()
                all_fold_probs.append(fold_prob)

            del cnn_model, fusion_model, tokenizer, bert_feats, cnn_feats, cx_t, bx_t
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        # 3. 计算集成指标
        ensemble_probs = np.mean(all_fold_probs, axis=0)
        acc, auc_val, mcc, f1, sn, sp = calc_all_metrics(test_y, ensemble_probs)

        # 🚨 全指标精美打印展示
        print(
            f"    --> 结果汇报 [p={p:.2f}]: ACC={acc:.4f} | AUC={auc_val:.4f} | MCC={mcc:.4f} | F1={f1:.4f} | Sn={sn:.4f} | Sp={sp:.4f}")

        # 写入字典，准备导出CSV
        clean_mod_name = mod_type.replace('h', '') if mod_type.startswith('h') and mod_type != 'hPsi' else mod_type
        mod_records.append({
            'Modification': clean_mod_name,
            'Perturbation_Probability': p,
            'Accuracy': acc,
            'AUC': auc_val,
            'MCC': mcc,
            'F1-Score': f1,
            'Sn (TPR)': sn,
            'Sp (TNR)': sp
        })

    return mod_records

# =========================================================================
# 🏁 启动程序
# =========================================================================
if __name__ == "__main__":
    all_records = []

    for mod in MOD_TYPES:
        records = run_perturbation_for_mod(mod)
        all_records.extend(records)

    if all_records:
        df_results = pd.DataFrame(all_records)
        output_csv = os.path.join(PERTURB_DIR, "Perturbation_Robustness_Results.csv")

        # 使用 utf-8-sig，防止 Excel 打开时出现任何乱码
        df_results.to_csv(output_csv, index=False, encoding='utf-8-sig')

        print("\n" + "=" * 60)
        print(f"🎉 全部抗噪测试完成！包含六大指标的最终结果已保存至:\n📂 {output_csv}")
        print("=" * 60)
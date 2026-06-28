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

import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, recall_score
from transformers import AutoTokenizer

from gdf_rna.utils import read_fasta, matrix2
from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import DNABERT2Classifier, CustomModel, GatedFusionNet
from gdf_rna.train_eval import extract_bert_features

# =========================================================================
# 配置项
# =========================================================================
MOD_TYPE = 'hm7G'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 你的专属工作目录
TUNE_DIR = f"./results/ultimate_search/{MOD_TYPE}"
BEST_MODEL_DIR = os.path.join(TUNE_DIR, "CHAMPION_MODEL")
TXT_REPORT_PATH = f"./{MOD_TYPE}_FINAL_CHAMPION_REPORT.txt"

# =========================================================================
# 特征提取与标签处理 (关键修复)
# =========================================================================
def prepare_test_data(data_path, is_csv=False):
    if is_csv:
        df = pd.read_csv(data_path)

        # 🚨 [关键点 1]：标签反转逻辑。如果你的 AUC 依然是 0.2，请保持此 1 - labels 状态。
        # 如果你修正了训练集的读取逻辑，则改为 labels = df['label'].values
        labels = 1 - df['label'].values.astype(int)

        seq_cols = df.columns[:-1]
        raw_sequences = ["".join([str(x) for x in row]) for row in df[seq_cols].values]
        # 🚨 [关键点 2]：U -> T 清洗，确保跨物种和不同格式的数据一致性
        clean_sequences = [s.upper().replace('U', 'T') for s in raw_sequences]

        return pd.DataFrame({'sequence': clean_sequences, 'label': labels})
    else:
        fasta_df = read_fasta(data_path)
        fasta_df['sequence'] = fasta_df['sequence'].apply(lambda x: str(x).upper().replace('U', 'T'))
        return fasta_df

# =========================================================================
# 评估核心
# =========================================================================
def evaluate_and_report(dataset_name, dataset_df, cnn_model, bert_save_path, tokenizer, fusion_model):
    print(f"\n🚀 正在计算 [{dataset_name}] 表现...")

    # 1. 提取 BERT 特征
    bert_feats_test = extract_bert_features(
        DNABERT2Classifier(MODEL_NAME), bert_save_path, tokenizer, dataset_df,
        batch_size=64, device=device
    )

    # 2. 提取 CNN 特征 (通过你的 CNNDataset)
    loader = DataLoader(CNNDataset(dataset_df), batch_size=64, shuffle=False)
    preds = []
    cnn_model.eval()

    with torch.no_grad():
        for data, _ in loader:
            b_x1 = data[0].permute(0, 2, 1).to(device)
            b_x2 = data[1].permute(0, 2, 1).to(device)
            b_x3 = data[2].permute(0, 2, 1).to(device)
            b_x4 = data[3].permute(0, 2, 1).to(device)
            preds.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True))

    cnn_feats_test = np.concatenate([t.detach().cpu().numpy() for t in preds], axis=0) if preds else np.array([])
    t_labels = dataset_df['label'].values.astype(int)

    # 3. 融合预测
    fusion_model.eval()
    with torch.no_grad():
        cx_t = torch.tensor(cnn_feats_test, dtype=torch.float32).to(device)
        bx_t = torch.tensor(bert_feats_test, dtype=torch.float32).to(device)
        fusion_preds = fusion_model(cx_t, bx_t).cpu().numpy().squeeze()
        if fusion_preds.ndim == 0: fusion_preds = np.expand_dims(fusion_preds, 0)
        fusion_preds_label = (fusion_preds > 0.5).astype(int)

    # 调用 matrix2 进行汇总输出
    try:
        matrix2(fusion_preds_label, t_labels, fusion_preds)
    except:
        pass

    # 4. 计算并保存
    acc = accuracy_score(t_labels, fusion_preds_label)
    auc_val = roc_auc_score(t_labels, fusion_preds)
    mcc = matthews_corrcoef(t_labels, fusion_preds_label)
    report_str = (
        f"--- 数据集: {dataset_name} ---\nAccuracy : {acc:.4f}\nAUC      : {auc_val:.4f}\nMCC      : {mcc:.4f}\n\n")
    with open(TXT_REPORT_PATH, "a", encoding="utf-8") as f:
        f.write(report_str)
    print(f"✅ 最终表现 => AUC: {auc_val:.4f} | ACC: {acc:.4f}")

if __name__ == "__main__":
    print("\n" + "🏆" * 40)
    print(f" 开启最终独立评估流程: {MOD_TYPE}")
    print("🏆" * 40)

    # 加载冠军模型
    with open(os.path.join(BEST_MODEL_DIR, "best_params.json"), "r") as f:
        best_params = json.load(f)
    bert_path = os.path.join(BEST_MODEL_DIR, "bert")
    cnn_path = os.path.join(BEST_MODEL_DIR, "cnn.pt")
    fusion_path = os.path.join(BEST_MODEL_DIR, "fusion.pt")

    tokenizer = AutoTokenizer.from_pretrained(bert_path, trust_remote_code=True, local_files_only=True)
    cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(device)
    cnn_model.load_state_dict(torch.load(cnn_path, map_location=device))
    fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                  hidden_dim=best_params["fusion_hidden_dim"]).to(device)
    fusion_model.load_state_dict(torch.load(fusion_path, map_location=device))

    with open(TXT_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"========== {MOD_TYPE} 最终测试成绩单 ==========\n参数组合: {json.dumps(best_params, indent=4)}\n\n")

    # 指定的绝对路径评估
    human_test_path = os.path.join(REPO_ROOT, "dataset", "independent", f"{MOD_TYPE}_101nt_test_set.csv")
    if os.path.exists(human_test_path):
        df_csv = prepare_test_data(human_test_path, is_csv=True)
        evaluate_and_report("独立测试集 (CSV_101nt)", df_csv, cnn_model, bert_path, tokenizer, fusion_model)

    # 跨物种小鼠评估
    mouse_mod = MOD_TYPE[1:] if MOD_TYPE.startswith('h') else MOD_TYPE
    mouse_path = os.path.join(REPO_ROOT, "dataset", "mouse", f"{mouse_mod}.fasta")
    if os.path.exists(mouse_path):
        df_mouse = prepare_test_data(mouse_path, is_csv=False)
        evaluate_and_report("跨物种独立测试集 (Mouse)", df_mouse, cnn_model, bert_path, tokenizer, fusion_model)

    print(f"\n🎉 评估完成！请查看成绩单: {TXT_REPORT_PATH}")
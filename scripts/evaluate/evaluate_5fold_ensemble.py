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
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, recall_score
from transformers import AutoTokenizer

from gdf_rna.utils import read_fasta, matrix2
from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import DNABERT2Classifier, CustomModel, GatedFusionNet
from gdf_rna.train_eval import extract_bert_features

# =========================================================================
# ⚙️ 1. 全局配置
# =========================================================================MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]
GLOBAL_BATCH_SIZE = 16
RANDOM_SEED = 42

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ENSEMBLE_REPORT_DIR = os.path.join(REPO_ROOT, "summary_tables", "5Fold_Ensemble_Reports")
os.makedirs(ENSEMBLE_REPORT_DIR, exist_ok=True)

def prepare_test_data(data_path, is_csv=False):
    if is_csv:
        df = pd.read_csv(data_path)
        labels = 1 - df['label'].values.astype(int)
        seq_cols = df.columns[:-1]
        raw_sequences = ["".join([str(x) for x in row]) for row in df[seq_cols].values]
        clean_sequences = [s.upper().replace('U', 'T') for s in raw_sequences]
        return pd.DataFrame({'sequence': clean_sequences, 'label': labels})
    else:
        fasta_df = read_fasta(data_path)
        fasta_df['sequence'] = fasta_df['sequence'].apply(lambda x: str(x).upper().replace('U', 'T'))
        return fasta_df

# =========================================================================
# 🚀 模块A：五折验证集分折计算 (均值 ± 标准差)
# =========================================================================
def evaluate_5fold_cv_mean_sd(dataset_name, all_data_df, best_params, cv_dir, txt_report_path):
    print(f"\n🚀 正在计算 [{dataset_name}] (5-Fold Mean ± SD)...")

    X = all_data_df['sequence'].values
    y = all_data_df['label'].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # 存放5折各种指标的列表
    metrics_dict = {'acc': [], 'auc': [], 'mcc': [], 'f1': [], 'sn': [], 'sp': []}

    for fold, (_, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"  -> 计算 Fold {fold} 内部指标...")
        val_data = all_data_df.iloc[val_idx].reset_index(drop=True)
        fold_dir = os.path.join(cv_dir, f"fold_{fold}")

        if not os.path.exists(fold_dir): return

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

        temp_bert = DNABERT2Classifier(MODEL_NAME)
        bert_feats_val = extract_bert_features(temp_bert, bert_path, tokenizer, val_data, batch_size=GLOBAL_BATCH_SIZE,
                                               device=device)
        del temp_bert

        loader = DataLoader(CNNDataset(val_data), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)
        preds = []
        with torch.no_grad():
            for data, _ in loader:
                b_x1 = data[0].permute(0, 2, 1).to(device)
                b_x2 = data[1].permute(0, 2, 1).to(device)
                b_x3 = data[2].permute(0, 2, 1).to(device)
                b_x4 = data[3].permute(0, 2, 1).to(device)
                preds.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True))

        cnn_feats_val = np.concatenate([t.detach().cpu().numpy() for t in preds], axis=0) if preds else np.array([])
        true_labels = val_data['label'].values.astype(int)

        with torch.no_grad():
            cx_t = torch.tensor(cnn_feats_val, dtype=torch.float32).to(device)
            bx_t = torch.tensor(bert_feats_val, dtype=torch.float32).to(device)
            fold_prob = fusion_model(cx_t, bx_t).cpu().numpy().squeeze()
            if fold_prob.ndim == 0: fold_prob = np.expand_dims(fold_prob, 0)

        # 🚨 计算当折的具体指标
        fold_pred_labels = (fold_prob > 0.5).astype(int)

        metrics_dict['acc'].append(accuracy_score(true_labels, fold_pred_labels))
        metrics_dict['auc'].append(roc_auc_score(true_labels, fold_prob))
        metrics_dict['mcc'].append(matthews_corrcoef(true_labels, fold_pred_labels))
        metrics_dict['f1'].append(f1_score(true_labels, fold_pred_labels))
        metrics_dict['sn'].append(recall_score(true_labels, fold_pred_labels))
        try:
            tn, fp, fn, tp = confusion_matrix(true_labels, fold_pred_labels).ravel()
        except ValueError:
            tn, fp, fn, tp = 0, 0, 0, 0
        metrics_dict['sp'].append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

        del cnn_model, fusion_model, tokenizer, bert_feats_val, cnn_feats_val
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 🚨 计算各项指标的 Mean ± SD
    report_str = f"--- 数据集: {dataset_name} ---\n"
    report_str += f"Accuracy : {np.mean(metrics_dict['acc']):.4f} ± {np.std(metrics_dict['acc']):.4f}\n"
    report_str += f"AUC      : {np.mean(metrics_dict['auc']):.4f} ± {np.std(metrics_dict['auc']):.4f}\n"
    report_str += f"MCC      : {np.mean(metrics_dict['mcc']):.4f} ± {np.std(metrics_dict['mcc']):.4f}\n"
    report_str += f"F1-Score : {np.mean(metrics_dict['f1']):.4f} ± {np.std(metrics_dict['f1']):.4f}\n"
    report_str += f"Sn (TPR) : {np.mean(metrics_dict['sn']):.4f} ± {np.std(metrics_dict['sn']):.4f}\n"
    report_str += f"Sp (TNR) : {np.mean(metrics_dict['sp']):.4f} ± {np.std(metrics_dict['sp']):.4f}\n\n"

    print(report_str)
    with open(txt_report_path, "a", encoding="utf-8") as f:
        f.write(report_str)

# =========================================================================
# 🚀 模块B：独立测试集集成软投票 (单确定值)
# =========================================================================
def evaluate_ensemble(dataset_name, dataset_df, best_params, cv_dir, txt_report_path):
    print(f"\n🚀 正在计算 [{dataset_name}] (5-Fold 集成投票)...")
    true_labels = dataset_df['label'].values.astype(int)
    all_fold_preds = []

    for fold in range(1, 6):
        fold_dir = os.path.join(cv_dir, f"fold_{fold}")
        if not os.path.exists(fold_dir): return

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

        temp_bert = DNABERT2Classifier(MODEL_NAME)
        bert_feats_test = extract_bert_features(temp_bert, bert_path, tokenizer, dataset_df,
                                                batch_size=GLOBAL_BATCH_SIZE, device=device)
        del temp_bert

        loader = DataLoader(CNNDataset(dataset_df), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)
        preds = []
        with torch.no_grad():
            for data, _ in loader:
                b_x1 = data[0].permute(0, 2, 1).to(device)
                b_x2 = data[1].permute(0, 2, 1).to(device)
                b_x3 = data[2].permute(0, 2, 1).to(device)
                b_x4 = data[3].permute(0, 2, 1).to(device)
                preds.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True))
        cnn_feats_test = np.concatenate([t.detach().cpu().numpy() for t in preds], axis=0) if preds else np.array([])

        with torch.no_grad():
            cx_t = torch.tensor(cnn_feats_test, dtype=torch.float32).to(device)
            bx_t = torch.tensor(bert_feats_test, dtype=torch.float32).to(device)
            fold_prob = fusion_model(cx_t, bx_t).cpu().numpy().squeeze()
            if fold_prob.ndim == 0: fold_prob = np.expand_dims(fold_prob, 0)
            all_fold_preds.append(fold_prob)

        del cnn_model, fusion_model, tokenizer, bert_feats_test, cnn_feats_test
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 软投票
    final_ensemble_preds = np.mean(all_fold_preds, axis=0)
    final_ensemble_labels = (final_ensemble_preds > 0.5).astype(int)

    try:
        matrix2(final_ensemble_labels, true_labels, final_ensemble_preds)
    except:
        pass

    acc = accuracy_score(true_labels, final_ensemble_labels)
    auc_val = roc_auc_score(true_labels, final_ensemble_preds)
    mcc = matthews_corrcoef(true_labels, final_ensemble_labels)
    f1 = f1_score(true_labels, final_ensemble_labels)
    sn = recall_score(true_labels, final_ensemble_labels)
    try:
        tn, fp, fn, tp = confusion_matrix(true_labels, final_ensemble_labels).ravel()
    except ValueError:
        tn, fp, fn, tp = 0, 0, 0, 0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # 独立测试集不需要 ±
    report_str = (
        f"--- 数据集: {dataset_name} ---\n"
        f"Accuracy : {acc:.4f}\n"
        f"AUC      : {auc_val:.4f}\n"
        f"MCC      : {mcc:.4f}\n"
        f"F1-Score : {f1:.4f}\n"
        f"Sn (TPR) : {sn:.4f}\n"
        f"Sp (TNR) : {sp:.4f}\n\n"
    )
    print(report_str)
    with open(txt_report_path, "a", encoding="utf-8") as f:
        f.write(report_str)

def process_mod_ensemble(mod_type):
    print("\n" + "🏆" * 30)
    print(f" 开启 [{mod_type}] 交叉验证及五折独立评估流程")
    print("🏆" * 30)

    cv_dir = os.path.join(REPO_ROOT, f"results/5fold_cv/{mod_type}")
    params_path = os.path.join(REPO_ROOT, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL/best_params.json")
    txt_report_path = os.path.join(ENSEMBLE_REPORT_DIR, f"{mod_type}_5Fold_Ensemble_Report.txt")

    if not os.path.exists(params_path) or not os.path.exists(cv_dir): return
    with open(params_path, "r") as f:
        best_params = json.load(f)
    with open(txt_report_path, "w", encoding="utf-8") as f:
        f.write(f"========== {mod_type} 交叉验证及集成 成绩单 ==========\n\n")

    # 🎯 0. 内部五折 (Mean ± SD)
    original_fasta_path = os.path.join(REPO_ROOT,
                                       f"dataset/training/{mod_type}.fasta")
    if os.path.exists(original_fasta_path):
        all_data_df = prepare_test_data(original_fasta_path, is_csv=False)
        evaluate_5fold_cv_mean_sd("内部验证集 (5-Fold CV Mean ± SD)", all_data_df, best_params, cv_dir, txt_report_path)

    # 🎯 1. 独立测试集 (集成单值)
    human_test_path = os.path.join(REPO_ROOT, f"dataset/independentdata/{mod_type}_101nt_test_set.csv")
    if os.path.exists(human_test_path):
        df_csv = prepare_test_data(human_test_path, is_csv=True)
        evaluate_ensemble("独立测试集 (Human_CSV_101nt) - 5Fold 集成", df_csv, best_params, cv_dir, txt_report_path)

    # 🎯 2. 小鼠跨物种测试集 (集成单值)
    mouse_path = os.path.join(REPO_ROOT,
                              f"dataset/mouse/{mod_type[1:] if mod_type.startswith('h') else mod_type}.fasta")
    if os.path.exists(mouse_path):
        df_mouse = prepare_test_data(mouse_path, is_csv=False)
        evaluate_ensemble("跨物种测试集 (Mouse_FASTA) - 5Fold 集成", df_mouse, best_params, cv_dir, txt_report_path)

if __name__ == "__main__":
    for mod in MOD_TYPES: process_mod_ensemble(mod)
    print(f"\n🏁 全部完成！结果存入 {ENSEMBLE_REPORT_DIR} ！")
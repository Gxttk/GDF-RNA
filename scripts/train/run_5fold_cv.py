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
import sys
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset

from gdf_rna.utils import read_fasta
from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import DNABERT2Classifier, CustomModel, GatedFusionNet
from gdf_rna.train_eval import train_lora_bert, extract_bert_features, train_and_extract_cnn, train_and_eval_fusion

# =========================================================================
# ⚙️ 1. 全局配置 (批量处理)
# =========================================================================# 🚨 将你想跑的修饰类型全部写在这里，程序会自动依次执行
MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]

RANDOM_SEED = 42
GLOBAL_BATCH_SIZE = 16  # 强力防 OOM 护甲

BERT_EPOCHS = 15
CNN_EPOCHS = 100
FUSION_EPOCHS = 100
PATIENCE = 10

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# =========================================================================
# 🚀 2. 核心 5-Fold 训练逻辑
# =========================================================================
def run_5fold_for_mod(mod_type):
    print("\n" + "🔥" * 60)
    print(f"🚀 开始执行 5-Fold 交叉验证: [{mod_type}]")
    print("🔥" * 60 + "\n")

    # 路径配置
    PARAMS_PATH = os.path.join(REPO_ROOT, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL/best_params.json")
    FASTA_PATH = os.path.join(REPO_ROOT, f"dataset/training/{mod_type}.fasta")
    CV_OUT_DIR = os.path.join(REPO_ROOT, f"results/5fold_cv/{mod_type}")
    os.makedirs(CV_OUT_DIR, exist_ok=True)

    if not os.path.exists(PARAMS_PATH):
        print(f"⚠️ 跳过 [{mod_type}]: 未找到最佳参数文件 (请确认是否已跑过超参搜索)。")
        return
    if not os.path.exists(FASTA_PATH):
        print(f"⚠️ 跳过 [{mod_type}]: 未找到原始 FASTA 数据集。")
        return

    with open(PARAMS_PATH, "r") as f:
        best_params = json.load(f)

    print(f"[{mod_type}] 读取数据并清洗 U->T ...")
    all_data = read_fasta(FASTA_PATH)
    all_data['sequence'] = all_data['sequence'].apply(lambda x: str(x).upper().replace('U', 'T'))

    X = all_data['sequence'].values
    y = all_data['label'].values.astype(int)

    # 实例化分层五折交叉验证
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    fold_aucs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n" + "=" * 50)
        print(f"🌟 开始训练 [{mod_type}] Fold {fold + 1} / 5 ...")
        print("=" * 50)

        # 当前 Fold 的输出目录
        fold_dir = os.path.join(CV_OUT_DIR, f"fold_{fold + 1}")
        os.makedirs(fold_dir, exist_ok=True)

        bert_save_path = os.path.join(fold_dir, "bert")
        cnn_save_path = os.path.join(fold_dir, "cnn.pt")
        fusion_save_path = os.path.join(fold_dir, "fusion.pt")
        dummy_report = os.path.join(fold_dir, "dummy_report.txt")

        # 切分数据
        train_data = all_data.iloc[train_idx].reset_index(drop=True)
        val_data = all_data.iloc[val_idx].reset_index(drop=True)

        # 1. 准备大模型
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=True)

        def tok_func(ex):
            return tokenizer(ex["sequence"], padding="max_length", truncation=True, max_length=101,
                             return_attention_mask=True)

        hf_train = HFDataset.from_pandas(train_data).map(tok_func, batched=True).rename_column("label", "labels")
        hf_val = HFDataset.from_pandas(val_data).map(tok_func, batched=True).rename_column("label", "labels")
        cols = ["input_ids", "attention_mask", "labels"]
        hf_train = hf_train.remove_columns([c for c in hf_train.column_names if c not in cols]);
        hf_train.set_format("torch")
        hf_val = hf_val.remove_columns([c for c in hf_val.column_names if c not in cols]);
        hf_val.set_format("torch")

        bert_model = DNABERT2Classifier(MODEL_NAME).to(device)
        cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(
            device)
        fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                      hidden_dim=best_params["fusion_hidden_dim"]).to(device)

        # 2. 训练 BERT
        print(f"--> [Fold {fold + 1}] 微调 DNABERT-2 ...")
        train_lora_bert(bert_model, hf_train, hf_val, tokenizer, bert_save_path, epochs=BERT_EPOCHS,
                        lr=best_params["lora_lr"], lora_r=best_params["lora_r"], device=device)

        del bert_model
        torch.cuda.empty_cache()

        # 3. 提取特征
        print(f"--> [Fold {fold + 1}] 提取特征 ...")
        temp_bert = DNABERT2Classifier(MODEL_NAME)
        bert_feats = {
            "train": extract_bert_features(temp_bert, bert_save_path, tokenizer, train_data,
                                           batch_size=GLOBAL_BATCH_SIZE, device=device),
            "val": extract_bert_features(temp_bert, bert_save_path, tokenizer, val_data, batch_size=GLOBAL_BATCH_SIZE,
                                         device=device),
            "test": {}
        }
        del temp_bert
        torch.cuda.empty_cache()

        # 4. 训练 CNN
        print(f"--> [Fold {fold + 1}] 训练 1D-CNN ...")
        cnn_feats = train_and_extract_cnn(cnn_model, train_data, val_data, {}, cnn_save_path, epochs=CNN_EPOCHS,
                                          lr=best_params["cnn_lr"], patience=PATIENCE, batch_size=GLOBAL_BATCH_SIZE,
                                          device=device)
        torch.cuda.empty_cache()

        # 5. 训练 Fusion
        print(f"--> [Fold {fold + 1}] 训练 Gated Fusion ...")
        train_and_eval_fusion(fusion_model, cnn_feats, bert_feats, train_data, val_data, {}, fusion_save_path,
                              dummy_report, epochs=FUSION_EPOCHS, lr=best_params["fusion_lr"], patience=PATIENCE,
                              device=device)

        # 6. 计算本折 AUC
        fusion_model.load_state_dict(torch.load(fusion_save_path, map_location=device))
        fusion_model.eval()
        with torch.no_grad():
            cx_val = torch.tensor(cnn_feats['val'], dtype=torch.float32).to(device)
            bx_val = torch.tensor(bert_feats['val'], dtype=torch.float32).to(device)
            val_preds = fusion_model(cx_val, bx_val).cpu().numpy().squeeze()
            if val_preds.ndim == 0: val_preds = np.expand_dims(val_preds, 0)
            val_auc = roc_auc_score(val_data['label'].values, val_preds)
            fold_aucs.append(val_auc)

        print(f"✅ [{mod_type}] Fold {fold + 1} 训练完成！验证集 AUC: {val_auc:.4f}")

        # 彻底清空内存，准备下一折
        del cnn_model, fusion_model, hf_train, hf_val, bert_feats, cnn_feats, train_data, val_data
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print("\n" + "🏆" * 30)
    print(f"[{mod_type}] 5折交叉验证圆满结束！")
    print(f"各折 AUC: {[round(a, 4) for a in fold_aucs]}")
    print(f"最终平均 5-Fold CV AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
    print("🏆" * 30 + "\n")

# =========================================================================
# 启动入口
# =========================================================================
if __name__ == "__main__":
    print(f"\n🌀 即将批量对以下修饰执行 5-Fold 交叉验证训练: {MOD_TYPES}")
    for mod in MOD_TYPES:
        run_5fold_for_mod(mod)
    print("\n🎉 全部 5-Fold 模型训练已完成，请执行评估脚本！")
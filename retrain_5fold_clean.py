#!/usr/bin/env python
# coding: utf-8
"""
Step 2: 在干净数据上重训5fold CV（使用已有champion超参，不重新搜索）
运行: python retrain_5fold_clean.py
输出: results/5fold_cv_clean/{mod}/fold_{1-5}/
"""
import os, json, gc
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset

from utils import read_fasta
from data_utils import CNNDataset
from models import DNABERT2Classifier, CustomModel, GatedFusionNet
from train_eval import train_lora_bert, extract_bert_features, train_and_extract_cnn, train_and_eval_fusion

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
RANDOM_SEED = 42
BATCH_SIZE = 32  # 服务器上可改64
BERT_EPOCHS = 15
CNN_EPOCHS = 100
FUSION_EPOCHS = 100
PATIENCE = 10

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")


def run_5fold_for_mod(mod_type):
    print("\n" + "=" * 60)
    print(f"重训 5-Fold: [{mod_type}]")
    print("=" * 60, flush=True)

    params_path = os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL/best_params.json")
    fasta_path = os.path.join(PROJECT_DIR, f"dataset/CD-fasta/CD-HIT-EST_clean/{mod_type}.fasta")
    cv_out_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod_type}")
    os.makedirs(cv_out_dir, exist_ok=True)

    if not os.path.exists(params_path):
        print(f"  跳过: 未找到超参文件"); return
    if not os.path.exists(fasta_path):
        print(f"  跳过: 未找到干净FASTA（请先运行prepare_clean_data.py）"); return

    with open(params_path) as f:
        best_params = json.load(f)
    print(f"  超参: lora_r={best_params['lora_r']}, lora_lr={best_params['lora_lr']:.2e}, "
          f"cnn_out={best_params['cnn_out_dim']}, fusion_hidden={best_params['fusion_hidden_dim']}", flush=True)

    all_data = read_fasta(fasta_path)
    all_data['sequence'] = all_data['sequence'].apply(lambda x: str(x).upper().replace('U', 'T'))
    X = all_data['sequence'].values
    y = all_data['label'].values.astype(int)
    print(f"  样本数: {len(all_data)} (正:{sum(y)}, 负:{len(y)-sum(y)})", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    fold_aucs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n  --- Fold {fold+1}/5 ---", flush=True)
        fold_dir = os.path.join(cv_out_dir, f"fold_{fold+1}")
        os.makedirs(fold_dir, exist_ok=True)

        bert_save = os.path.join(fold_dir, "bert")
        cnn_save = os.path.join(fold_dir, "cnn.pt")
        fusion_save = os.path.join(fold_dir, "fusion.pt")
        dummy_report = os.path.join(fold_dir, "dummy_report.txt")

        train_data = all_data.iloc[train_idx].reset_index(drop=True)
        val_data = all_data.iloc[val_idx].reset_index(drop=True)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=True)
        def tok_func(ex):
            return tokenizer(ex["sequence"], padding="max_length", truncation=True, max_length=101, return_attention_mask=True)

        hf_train = HFDataset.from_pandas(train_data).map(tok_func, batched=True).rename_column("label", "labels")
        hf_val = HFDataset.from_pandas(val_data).map(tok_func, batched=True).rename_column("label", "labels")
        cols = ["input_ids", "attention_mask", "labels"]
        hf_train = hf_train.remove_columns([c for c in hf_train.column_names if c not in cols]); hf_train.set_format("torch")
        hf_val = hf_val.remove_columns([c for c in hf_val.column_names if c not in cols]); hf_val.set_format("torch")

        bert_model = DNABERT2Classifier(MODEL_NAME).to(device)
        cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(device)
        fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                       hidden_dim=best_params["fusion_hidden_dim"]).to(device)

        # Stage 1: BERT LoRA
        print(f"    训练 BERT-LoRA...", flush=True)
        train_lora_bert(bert_model, hf_train, hf_val, tokenizer, bert_save,
                        epochs=BERT_EPOCHS, lr=best_params["lora_lr"],
                        lora_r=best_params["lora_r"], device=device)
        del bert_model; torch.cuda.empty_cache()

        # Stage 2: 提取BERT特征 + 训练CNN
        print(f"    提取BERT特征...", flush=True)
        temp_bert = DNABERT2Classifier(MODEL_NAME)
        bert_feats = {
            "train": extract_bert_features(temp_bert, bert_save, tokenizer, train_data, batch_size=BATCH_SIZE, device=device),
            "val": extract_bert_features(temp_bert, bert_save, tokenizer, val_data, batch_size=BATCH_SIZE, device=device),
            "test": {}
        }
        del temp_bert; torch.cuda.empty_cache()

        print(f"    训练 CNN...", flush=True)
        cnn_feats = train_and_extract_cnn(cnn_model, train_data, val_data, {}, cnn_save,
                                           epochs=CNN_EPOCHS, lr=best_params["cnn_lr"],
                                           patience=PATIENCE, batch_size=BATCH_SIZE, device=device)
        torch.cuda.empty_cache()

        # Stage 3: 训练Fusion
        print(f"    训练 Fusion...", flush=True)
        train_and_eval_fusion(fusion_model, cnn_feats, bert_feats, train_data, val_data, {},
                              fusion_save, dummy_report, epochs=FUSION_EPOCHS,
                              lr=best_params["fusion_lr"], patience=PATIENCE, device=device)

        # 验证集AUC
        fusion_model.load_state_dict(torch.load(fusion_save, map_location=device))
        fusion_model.eval()
        with torch.no_grad():
            cx = torch.tensor(cnn_feats['val'], dtype=torch.float32).to(device)
            bx = torch.tensor(bert_feats['val'], dtype=torch.float32).to(device)
            val_preds = fusion_model(cx, bx).cpu().numpy().squeeze()
            if val_preds.ndim == 0: val_preds = np.expand_dims(val_preds, 0)
            val_auc = roc_auc_score(val_data['label'].values, val_preds)
        fold_aucs.append(val_auc)
        print(f"    ✓ Fold {fold+1} 验证集 AUC: {val_auc:.4f}", flush=True)

        del cnn_model, fusion_model, hf_train, hf_val, bert_feats, cnn_feats, train_data, val_data
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print(f"\n  [{mod_type}] 完成! 各折AUC: {[round(a,4) for a in fold_aucs]}")
    print(f"  平均: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}", flush=True)


if __name__ == "__main__":
    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"干净数据目录: dataset/CD-fasta/CD-HIT-EST_clean/")
    print(f"输出目录: results/5fold_cv_clean/")
    for mod in MOD_TYPES:
        run_5fold_for_mod(mod)
    print("\n🎉 全部重训完成！")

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
import sys
import torch
import warnings
import optuna
import numpy as np
import json
import shutil
from optuna.trial import TrialState
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, recall_score

from gdf_rna.utils import read_fasta, matrix2
from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import DNABERT2Classifier, CustomModel, GatedFusionNet
from gdf_rna.train_eval import train_lora_bert, extract_bert_features, train_and_extract_cnn, train_and_eval_fusion

warnings.filterwarnings("ignore")

# =========================================================================
# 🌟🌟🌟 批量任务与全局配置 🌟🌟🌟
# =========================================================================

# 🚨 在这里填入你想一次性跑完的所有修饰类型！
MOD_TYPES =  [ 'hm5U', 'hm6Am', 'hm7G', 'hPsi']

N_TRIALS = 30
RANDOM_SEED = 42

# 满血训练参数
BERT_EPOCHS = 15
CNN_EPOCHS = 100
FUSION_EPOCHS = 100
PATIENCE = 10

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# =========================================================================
# 🛠️ 日志拦截器
# =========================================================================
class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()

# =========================================================================
# 🚀 核心流水线：针对单个修饰类型跑全流程
# =========================================================================
def run_pipeline_for_mod(mod_type):
    print("\n" + "🔥" * 60)
    print(f"🚀 开始执行批量任务: 当前修饰类型 [{mod_type}]")
    print("🔥" * 60 + "\n")

    # 为当前修饰生成专属的目录和路径
    TUNE_DIR = f"./results/ultimate_search/{mod_type}"
    BEST_MODEL_DIR = os.path.join(TUNE_DIR, "CHAMPION_MODEL")
    TXT_REPORT_PATH = f"./{mod_type}_FINAL_CHAMPION_REPORT.txt"
    os.makedirs(TUNE_DIR, exist_ok=True)

    # 隔离最佳 AUC 记录，防止多个修饰类型串台
    current_best_auc = 0.0

    # 1. 准备专属数据 (8:2 划分 + 强制 U->T 清洗)
    print(f"[{mod_type}] 正在加载并清洗全局数据集...")
    fasta_path = f"./dataset/training/{mod_type}.fasta"

    if not os.path.exists(fasta_path):
        print(f"❌ 警告: 找不到 {mod_type} 的数据集文件: {fasta_path}，已跳过此修饰！")
        return

    all_data = read_fasta(fasta_path)
    all_data['sequence'] = all_data['sequence'].apply(lambda x: str(x).upper().replace('U', 'T'))
    train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=RANDOM_SEED,
                                            stratify=all_data['label'])

    # 2. 定义 Optuna 目标函数 (嵌套在内以获取上下文路径)
    def objective(trial):
        nonlocal current_best_auc  # 使用 nonlocal 修改外部的隔离变量

        trial_dir = os.path.join(TUNE_DIR, f"temp_trial_{trial.number}")
        os.makedirs(trial_dir, exist_ok=True)

        logger = Logger(os.path.join(trial_dir, "training_record.txt"))
        sys.stdout = logger

        val_auc = None

        try:
            print(f"\n" + "=" * 60)
            print(f"🚀 [{mod_type}] 开始 Trial #{trial.number} 满血测试...")

            lora_r = trial.suggest_categorical("lora_r", [4, 8, 16, 32])
            lora_lr = trial.suggest_float("lora_lr", 1e-4, 5e-4, log=True)
            cnn_dropout = trial.suggest_categorical("cnn_dropout", [0.3, 0.4, 0.5])
            cnn_out_dim = trial.suggest_categorical("cnn_out_dim", [16, 32, 64])
            cnn_lr = trial.suggest_float("cnn_lr", 1e-5, 2e-4, log=True)
            fusion_hidden_dim = trial.suggest_categorical("fusion_hidden_dim", [64, 128, 256])
            fusion_lr = trial.suggest_float("fusion_lr", 5e-5, 5e-4, log=True)

            print(
                f"🔧 本次超参组合: \n  - LoRA: R={lora_r}, LR={lora_lr:.2e}\n  - CNN: Dropout={cnn_dropout}, OutDim={cnn_out_dim}, LR={cnn_lr:.2e}\n  - Fusion: HiddenDim={fusion_hidden_dim}, LR={fusion_lr:.2e}")
            print("=" * 60)

            bert_save_path = os.path.join(trial_dir, "bert")
            cnn_save_path = os.path.join(trial_dir, "cnn.pt")
            fusion_save_path = os.path.join(trial_dir, "fusion.pt")
            dummy_report = os.path.join(trial_dir, "dummy_report.txt")

            bert_model = DNABERT2Classifier(MODEL_NAME)
            cnn_model = CustomModel(cnn_out_dim=cnn_out_dim, dropout_rate=cnn_dropout)
            fusion_model = GatedFusionNet(cnn_dim=cnn_out_dim, bert_dim=768, hidden_dim=fusion_hidden_dim)

            arch_file = os.path.join(trial_dir, "model_architecture.txt")
            with open(arch_file, "w", encoding="utf-8") as f:
                f.write(f"============ {mod_type} Trial #{trial.number} Architecture ============\n\n")
                f.write("【1. DNABERT-2】\n" + str(bert_model) + "\n\n" + "-" * 50 + "\n\n")
                f.write(f"【2. 1D-CNN】\n" + str(cnn_model) + "\n\n" + "-" * 50 + "\n\n")
                f.write(f"【3. Fusion Net】\n" + str(fusion_model))

            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=True)

            def tok_func(examples):
                return tokenizer(examples["sequence"], padding="max_length", truncation=True, max_length=101,
                                 return_attention_mask=True)

            hf_train = HFDataset.from_pandas(train_data).map(tok_func, batched=True).rename_column("label", "labels")
            hf_val = HFDataset.from_pandas(val_data).map(tok_func, batched=True).rename_column("label", "labels")
            cols = ["input_ids", "attention_mask", "labels"]
            hf_train = hf_train.remove_columns([c for c in hf_train.column_names if c not in cols])
            hf_val = hf_val.remove_columns([c for c in hf_val.column_names if c not in cols])
            hf_train.set_format("torch")
            hf_val.set_format("torch")

            bert_model.to(device)
            train_lora_bert(bert_model, hf_train, hf_val, tokenizer, bert_save_path, epochs=BERT_EPOCHS, lr=lora_lr,
                            lora_r=lora_r, device=device)

            bert_feats = {
                "train": extract_bert_features(DNABERT2Classifier(MODEL_NAME), bert_save_path, tokenizer, train_data,
                                               batch_size=64, device=device),
                "val": extract_bert_features(DNABERT2Classifier(MODEL_NAME), bert_save_path, tokenizer, val_data,
                                             batch_size=64, device=device),
                "test": {}
            }

            cnn_model.to(device)
            cnn_feats = train_and_extract_cnn(cnn_model, train_data, val_data, {}, cnn_save_path, epochs=CNN_EPOCHS,
                                              lr=cnn_lr, patience=PATIENCE, batch_size=64, device=device)

            fusion_model.to(device)
            train_and_eval_fusion(fusion_model, cnn_feats, bert_feats, train_data, val_data, {}, fusion_save_path,
                                  dummy_report, epochs=FUSION_EPOCHS, lr=fusion_lr, patience=PATIENCE, device=device)

            fusion_model.load_state_dict(torch.load(fusion_save_path, map_location=device))
            fusion_model.eval()

            with torch.no_grad():
                cx_val = torch.tensor(cnn_feats['val'], dtype=torch.float32).to(device)
                bx_val = torch.tensor(bert_feats['val'], dtype=torch.float32).to(device)
                val_labels = val_data.label.values
                val_preds = fusion_model(cx_val, bx_val).cpu().numpy().squeeze()
                if val_preds.ndim == 0: val_preds = np.expand_dims(val_preds, 0)
                val_auc = roc_auc_score(val_labels, val_preds)

            print(f"🎯 [{mod_type}] Trial #{trial.number} 最终验证集 AUC: {val_auc:.4f}")

        except Exception as e:
            print(f"\n❌ [{mod_type}] Trial #{trial.number} 出现异常: {e}")

        finally:
            sys.stdout = logger.terminal
            logger.close()

        # 冠军处理逻辑
        if val_auc is not None:
            if np.isnan(val_auc):
                shutil.rmtree(trial_dir, ignore_errors=True)
                raise optuna.TrialPruned()

            if val_auc > current_best_auc:
                print(
                    f"🌟 [{mod_type}] 新纪录诞生！AUC 从 {current_best_auc:.4f} 提升至 {val_auc:.4f}。正在保存【冠军套装】...")
                current_best_auc = val_auc
                if os.path.exists(BEST_MODEL_DIR):
                    shutil.rmtree(BEST_MODEL_DIR, ignore_errors=True)
                shutil.copytree(trial_dir, BEST_MODEL_DIR)

                best_params_file = os.path.join(BEST_MODEL_DIR, "best_params.json")
                with open(best_params_file, "w", encoding="utf-8") as f:
                    json.dump(trial.params, f, indent=4)

            shutil.rmtree(trial_dir, ignore_errors=True)
            return val_auc
        else:
            shutil.rmtree(trial_dir, ignore_errors=True)
            raise optuna.TrialPruned()

    # 3. 启动搜索与详细评估报告打印
    db_path = os.path.join(TUNE_DIR, "optuna_study.db")
    study_name = f"{mod_type}_ultimate_optimization"

    study = optuna.create_study(study_name=study_name, storage=f"sqlite:///{db_path}", load_if_exists=True,
                                direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)

    print("\n" + "🏆" * 40)
    print(f" [{mod_type}] 满血调参任务圆满结束！正在调取冠军模型计算详细成绩单...")
    print("🏆" * 40)

    best_trial = study.best_trial
    best_params = best_trial.params

    bert_save_path = os.path.join(BEST_MODEL_DIR, "bert")
    cnn_save_path = os.path.join(BEST_MODEL_DIR, "cnn.pt")
    fusion_save_path = os.path.join(BEST_MODEL_DIR, "fusion.pt")

    tokenizer = AutoTokenizer.from_pretrained(bert_save_path, trust_remote_code=True, local_files_only=True)

    cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(device)
    cnn_model.load_state_dict(torch.load(cnn_save_path, map_location=device))
    cnn_model.eval()

    fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                  hidden_dim=best_params["fusion_hidden_dim"]).to(device)
    fusion_model.load_state_dict(torch.load(fusion_save_path, map_location=device))
    fusion_model.eval()

    with open(TXT_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"========== {mod_type} 冠军模型内部验证集测试成绩单 ==========\n")
        f.write(f"天命参数组合: {json.dumps(best_params, indent=4)}\n\n")

    # 🚀 定义内部详尽评估器
    def evaluate_and_report(dataset_name, dataset_df):
        print(f"\n  -> 正在计算 [{dataset_name}] 完整指标...")

        bert_feats_test = extract_bert_features(DNABERT2Classifier(MODEL_NAME), bert_save_path, tokenizer, dataset_df,
                                                batch_size=64, device=device)

        loader = DataLoader(CNNDataset(dataset_df), batch_size=64, shuffle=False)
        preds = []
        with torch.no_grad():
            for data, _ in loader:
                b_x1 = data[0].permute(0, 2, 1).to(device)
                b_x2 = data[1].permute(0, 2, 1).to(device)
                b_x3 = data[2].permute(0, 2, 1).to(device)
                b_x4 = data[3].permute(0, 2, 1).to(device)
                preds.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True))

        cnn_feats_test = np.concatenate([t.detach().cpu().numpy() for t in preds], axis=0) if preds else np.array([])
        t_labels = dataset_df['label'].values.astype(int)

        with torch.no_grad():
            cx_t = torch.tensor(cnn_feats_test, dtype=torch.float32).to(device)
            bx_t = torch.tensor(bert_feats_test, dtype=torch.float32).to(device)
            fusion_preds = fusion_model(cx_t, bx_t).cpu().numpy().squeeze()
            if fusion_preds.ndim == 0: fusion_preds = np.expand_dims(fusion_preds, 0)
            fusion_preds_label = (fusion_preds > 0.5).astype(int)

        try:
            matrix2(fusion_preds_label, t_labels, fusion_preds)
        except Exception:
            pass

        acc = accuracy_score(t_labels, fusion_preds_label)
        auc_val = roc_auc_score(t_labels, fusion_preds)
        mcc = matthews_corrcoef(t_labels, fusion_preds_label)
        f1 = f1_score(t_labels, fusion_preds_label)
        sn = recall_score(t_labels, fusion_preds_label)
        tn, fp, fn, tp = confusion_matrix(t_labels, fusion_preds_label).ravel()
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0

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
        with open(TXT_REPORT_PATH, "a", encoding="utf-8") as f:
            f.write(report_str)

    # 🚀 计算并打印【验证集】的详细成绩单
    evaluate_and_report("验证集 (Validation Set)", val_data)

    print(f"\n🎉 [{mod_type}] 流程全部完成！")
    print(f"📁 详细成绩单已保存至: {TXT_REPORT_PATH}")

# =========================================================================
# 启动全局批量任务
# =========================================================================
if __name__ == "__main__":
    print(f"\n🌀 即将依次对以下修饰类型进行满血超参搜索: {MOD_TYPES}")

    for mod in MOD_TYPES:
        run_pipeline_for_mod(mod)

    print("\n" + "🏁" * 30)
    print(" 所有的修饰类型都已搜索完毕，模型全保存！")
    print(" 请运行 evaluate_independent.py 进行独立数据集的最终评估。")
    print("🏁" * 30 + "\n")
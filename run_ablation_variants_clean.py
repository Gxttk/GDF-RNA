#!/usr/bin/env python
# coding: utf-8
"""
消融变体（BERT_Only / CNN_Only / Concat_Only）在 clean 数据上重跑
- 复用 results/5fold_cv_clean/ 下已训练的 BERT 和 CNN 模型
- 提取特征后训练轻量分类头（BERT_Only / Concat_Only），CNN_Only 直接用CNN预测
- 5fold CV + 独立测试集
- 断点续跑：每个修饰完成后写标记文件

运行: python run_ablation_variants_clean.py
输出: summary_tables/Ablation_Reports_Clean/ + ablation_variants_clean_summary.csv
"""
import os, json, gc, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, recall_score
from transformers import AutoTokenizer

from utils import read_fasta
from data_utils import CNNDataset
from models import DNABERT2Classifier, CustomModel
from train_eval import extract_bert_features

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
BATCH_SIZE = 32
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
REPORT_DIR = os.path.join(PROJECT_DIR, "summary_tables", "Ablation_Reports_Clean")
os.makedirs(REPORT_DIR, exist_ok=True)


# ===== 轻量分类头 =====
class SingleBranchNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)

class ConcatFusionNet(nn.Module):
    def __init__(self, cnn_dim, bert_dim, hidden_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cnn_dim + bert_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1), nn.Sigmoid()
        )
    def forward(self, cnn_x, bert_x):
        return self.net(torch.cat([cnn_x, bert_x], dim=-1))


def calc_metrics(y_true, y_prob):
    y_true = np.array(y_true, dtype=np.float32).flatten()
    y_prob = np.array(y_prob, dtype=np.float32).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    sn = recall_score(y_true, y_pred)
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    except ValueError:
        sp = 0.0
    return acc, auc, mcc, f1, sn, sp


def run_mod(mod):
    complete_file = os.path.join(REPORT_DIR, f"{mod}_complete.json")
    if os.path.exists(complete_file):
        with open(complete_file) as f:
            info = json.load(f)
        if info.get("status") == "completed":
            print(f"  跳过（已完成）", flush=True)
            return info

    cv_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod}")
    params_path = os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")
    fasta_path = os.path.join(PROJECT_DIR, f"dataset/CD-fasta/CD-HIT-EST_clean/{mod}.fasta")
    test_path = os.path.join(PROJECT_DIR, f"dataset/independentdata/{mod}_101nt_test_set.csv")

    if not all(os.path.exists(p) for p in [cv_dir, params_path, fasta_path, test_path]):
        print(f"  跳过：文件缺失", flush=True)
        return None

    with open(params_path) as f:
        bp = json.load(f)

    # 加载clean FASTA
    all_df = read_fasta(fasta_path)
    all_df['sequence'] = all_df['sequence'].apply(lambda x: str(x).upper().replace('U','T'))
    test_df = pd.read_csv(test_path)
    test_labels = 1 - test_df['label'].values.astype(int)
    seq_cols = test_df.columns[:-1]
    test_seqs = ["".join([str(x) for x in row]).upper().replace('U','T') for row in test_df[seq_cols].values]
    test_df = pd.DataFrame({'sequence': test_seqs, 'label': test_labels})

    X = all_df['sequence'].values
    y = all_df['label'].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    cv_metrics = {v: {m: [] for m in ['acc','auc','mcc','f1','sn','sp']} for v in ['BERT_Only','CNN_Only','Concat_Only']}
    test_probs = {v: [] for v in ['BERT_Only','CNN_Only','Concat_Only']}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"  Fold {fold}/5", flush=True)
        train_data = all_df.iloc[train_idx].reset_index(drop=True)
        val_data = all_df.iloc[val_idx].reset_index(drop=True)
        fold_dir = os.path.join(cv_dir, f"fold_{fold}")

        bert_path = os.path.join(fold_dir, "bert")
        cnn_path = os.path.join(fold_dir, "cnn.pt")
        tokenizer = AutoTokenizer.from_pretrained(bert_path, trust_remote_code=True, local_files_only=True)

        # CNN特征+概率
        cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
        cnn.load_state_dict(torch.load(cnn_path, map_location=device)); cnn.eval()

        def cnn_forward(ds):
            loader = DataLoader(CNNDataset(ds), batch_size=BATCH_SIZE, shuffle=False)
            probs, feats = [], []
            with torch.no_grad():
                for data, _ in loader:
                    inp = [x.permute(0,2,1).to(device) for x in data]
                    feats.append(cnn(*inp, extract_feature=True).cpu().numpy())
                    pred = cnn(*inp, extract_feature=False)
                    if pred.dim()==2 and pred.shape[1]==2:
                        pred = torch.softmax(pred, dim=1)[:,1]
                    probs.append(pred.cpu().numpy())
            return np.concatenate(probs).flatten(), np.concatenate(feats)

        val_cnn_p, val_cnn_f = cnn_forward(val_data)
        test_cnn_p, test_cnn_f = cnn_forward(test_df)
        _, train_cnn_f = cnn_forward(train_data)
        del cnn; torch.cuda.empty_cache()

        # BERT特征
        tmp = DNABERT2Classifier(MODEL_NAME)
        train_bf = extract_bert_features(tmp, bert_path, tokenizer, train_data, BATCH_SIZE, device)
        val_bf = extract_bert_features(tmp, bert_path, tokenizer, val_data, BATCH_SIZE, device)
        test_bf = extract_bert_features(tmp, bert_path, tokenizer, test_df, BATCH_SIZE, device)
        del tmp; torch.cuda.empty_cache()

        # 训练BERT_Only和Concat_Only头
        bert_head = SingleBranchNet(768, bp["fusion_hidden_dim"]).to(device)
        concat_net = ConcatFusionNet(bp["cnn_out_dim"], 768, bp["fusion_hidden_dim"]).to(device)
        opt_b = torch.optim.Adam(bert_head.parameters(), lr=bp["fusion_lr"])
        opt_c = torch.optim.Adam(concat_net.parameters(), lr=bp["fusion_lr"])
        crit = nn.BCELoss()

        tr_cf = torch.tensor(train_cnn_f, dtype=torch.float32).to(device)
        tr_bf = torch.tensor(train_bf, dtype=torch.float32).to(device)
        tr_y = torch.tensor(train_data['label'].values, dtype=torch.float32).flatten().to(device)

        bert_head.train(); concat_net.train()
        for _ in range(50):
            opt_b.zero_grad()
            loss_b = crit(bert_head(tr_bf).flatten(), tr_y); loss_b.backward(); opt_b.step()
            opt_c.zero_grad()
            loss_c = crit(concat_net(tr_cf, tr_bf).flatten(), tr_y); loss_c.backward(); opt_c.step()

        bert_head.eval(); concat_net.eval()
        with torch.no_grad():
            val_bp = bert_head(torch.tensor(val_bf,dtype=torch.float32).to(device)).cpu().numpy().flatten()
            test_bp = bert_head(torch.tensor(test_bf,dtype=torch.float32).to(device)).cpu().numpy().flatten()
            val_cp = concat_net(torch.tensor(val_cnn_f,dtype=torch.float32).to(device),
                                torch.tensor(val_bf,dtype=torch.float32).to(device)).cpu().numpy().flatten()
            test_cp = concat_net(torch.tensor(test_cnn_f,dtype=torch.float32).to(device),
                                 torch.tensor(test_bf,dtype=torch.float32).to(device)).cpu().numpy().flatten()

        val_y = val_data['label'].values.astype(int)
        for name, p in zip(['BERT_Only','CNN_Only','Concat_Only'], [val_bp, val_cnn_p, val_cp]):
            acc, auc, mcc, f1, sn, sp = calc_metrics(val_y, p)
            cv_metrics[name]['acc'].append(acc); cv_metrics[name]['auc'].append(auc)
            cv_metrics[name]['mcc'].append(mcc); cv_metrics[name]['f1'].append(f1)
            cv_metrics[name]['sn'].append(sn); cv_metrics[name]['sp'].append(sp)
        test_probs['BERT_Only'].append(test_bp)
        test_probs['CNN_Only'].append(test_cnn_p)
        test_probs['Concat_Only'].append(test_cp)

        del bert_head, concat_net, tr_cf, tr_bf, tr_y
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 独立测试集ensemble
    test_y = test_df['label'].values.astype(int)
    test_results = {}
    for name in ['BERT_Only','CNN_Only','Concat_Only']:
        ep = np.mean(test_probs[name], axis=0)
        test_results[name] = calc_metrics(test_y, ep)

    # 写报告
    report_path = os.path.join(REPORT_DIR, f"{mod}_Ablation_Report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"=== {mod} Ablation (Clean Data) ===\n\n")
        f.write("[5-Fold CV Mean ± SD]\n\n")
        for name in ['BERT_Only','CNN_Only','Concat_Only']:
            f.write(f"  [{name}]\n")
            for m, n in [('acc','Accuracy'),('auc','AUC'),('mcc','MCC'),('f1','F1'),('sn','Sn'),('sp','Sp')]:
                f.write(f"    {n}: {np.mean(cv_metrics[name][m]):.4f} ± {np.std(cv_metrics[name][m]):.4f}\n")
            f.write("\n")
        f.write("[Independent Test Set]\n\n")
        for name in ['BERT_Only','CNN_Only','Concat_Only']:
            acc, auc, mcc, f1, sn, sp = test_results[name]
            f.write(f"  [{name}]\n    Acc: {acc:.4f}  AUC: {auc:.4f}  MCC: {mcc:.4f}  F1: {f1:.4f}  Sn: {sn:.4f}  Sp: {sp:.4f}\n\n")

    # 写完成标记
    result = {
        "status": "completed", "mod": mod,
        "cv": {n: {m: float(np.mean(cv_metrics[n][m])) for m in ['acc','auc','mcc','f1','sn','sp']} for n in cv_metrics},
        "test": {n: {"acc":float(test_results[n][0]),"auc":float(test_results[n][1]),"mcc":float(test_results[n][2]),
                      "f1":float(test_results[n][3]),"sn":float(test_results[n][4]),"sp":float(test_results[n][5])} for n in test_results}
    }
    with open(complete_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  完成: {report_path}", flush=True)
    return result


def collect_summary():
    rows = []
    for mod in MOD_TYPES:
        cf = os.path.join(REPORT_DIR, f"{mod}_complete.json")
        if os.path.exists(cf):
            with open(cf) as f:
                info = json.load(f)
            if info.get("status") == "completed":
                for variant in ['BERT_Only','CNN_Only','Concat_Only']:
                    rows.append({"mod": mod, "variant": variant, **info["cv"][variant],
                                 "test_auc": info["test"][variant]["auc"]})
    if rows:
        df = pd.DataFrame(rows)
        out = os.path.join(PROJECT_DIR, "ablation_variants_clean_summary.csv")
        df.to_csv(out, index=False)
        print(f"\n汇总: {out}")
        print(df.pivot(index="mod", columns="variant", values="auc").to_string())


if __name__ == "__main__":
    print(f"Device: {device}")
    start = time.time()
    for mod in MOD_TYPES:
        print(f"\n{'='*50}\n{mod}\n{'='*50}", flush=True)
        run_mod(mod)
        collect_summary()
    print(f"\n全部完成，耗时 {time.time()-start:.0f}s")

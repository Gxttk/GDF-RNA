#!/usr/bin/env python
# coding: utf-8
"""
重新推理：基于 clean 5fold 模型
1. 独立测试集 5fold ensemble 预测 + Bootstrap 95% CI (Table S6)
2. Gated Fusion vs Fixed 0.5/0.5 Fusion 对比 (Table S7)
3. 小鼠集 ensemble 预测（可选）

运行: python reevaluate_clean_models.py
输出: reevaluate_clean/ 目录下的CSV和JSON
"""
import os, json, gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, recall_score
from transformers import AutoTokenizer

from utils import read_fasta
from data_utils import CNNDataset, GatedRemixDataset
from models import DNABERT2Classifier, CustomModel, GatedFusionNet
from train_eval import extract_bert_features

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
BATCH_SIZE = 32
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
OUT_DIR = os.path.join(PROJECT_DIR, "reevaluate_clean")
os.makedirs(OUT_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)


# ===== Fixed 0.5/0.5 Fusion 网络 =====
class FixedFusionNet(nn.Module):
    """固定权重 0.5/0.5 融合，结构与GatedFusionNet对齐但无门控"""
    def __init__(self, cnn_dim, bert_dim, hidden_dim, dropout=0.3):
        super().__init__()
        self.proj_cnn = nn.Linear(cnn_dim, hidden_dim)
        self.proj_bert = nn.Linear(bert_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1), nn.Sigmoid()
        )
    def forward(self, cnn_feat, bert_feat):
        h_cnn = torch.relu(self.proj_cnn(cnn_feat))
        h_bert = torch.relu(self.proj_bert(bert_feat))
        fused = 0.5 * h_cnn + 0.5 * h_bert  # 固定0.5权重
        return self.classifier(fused)


def bootstrap_auc(y_true, y_prob, n_bootstrap=N_BOOTSTRAP):
    """Bootstrap 95% CI for AUC"""
    aucs = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        try:
            aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
        except ValueError:
            continue
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5), np.mean(aucs)


def calc_metrics(y_true, y_prob):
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


def load_test_data(mod):
    """加载独立测试集"""
    path = os.path.join(PROJECT_DIR, f"dataset/independentdata/{mod}_101nt_test_set.csv")
    df = pd.read_csv(path)
    labels = 1 - df['label'].values.astype(int)
    seq_cols = df.columns[:-1]
    seqs = ["".join([str(x) for x in row]).upper().replace('U','T') for row in df[seq_cols].values]
    return pd.DataFrame({'sequence': seqs, 'label': labels})


def extract_features_fold(mod, fold, test_df, bp):
    """加载单个fold的模型，提取测试集的BERT和CNN特征及门控预测"""
    fold_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod}/fold_{fold}")
    bert_path = os.path.join(fold_dir, "bert")
    cnn_path = os.path.join(fold_dir, "cnn.pt")
    fusion_path = os.path.join(fold_dir, "fusion.pt")

    tokenizer = AutoTokenizer.from_pretrained(bert_path, trust_remote_code=True, local_files_only=True)

    # BERT特征
    tmp = DNABERT2Classifier(MODEL_NAME)
    bert_feats = extract_bert_features(tmp, bert_path, tokenizer, test_df, BATCH_SIZE, device)
    del tmp; torch.cuda.empty_cache()

    # CNN特征+预测
    cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
    cnn.load_state_dict(torch.load(cnn_path, map_location=device)); cnn.eval()
    loader = DataLoader(CNNDataset(test_df), batch_size=BATCH_SIZE, shuffle=False)
    cnn_feats_list = []
    with torch.no_grad():
        for data, _ in loader:
            inp = [x.permute(0,2,1).to(device) for x in data]
            cnn_feats_list.append(cnn(*inp, extract_feature=True).cpu().numpy())
    cnn_feats = np.concatenate(cnn_feats_list)
    del cnn; torch.cuda.empty_cache()

    # 门控fusion预测
    fus = GatedFusionNet(cnn_dim=bp["cnn_out_dim"], bert_dim=768, hidden_dim=bp["fusion_hidden_dim"]).to(device)
    fus.load_state_dict(torch.load(fusion_path, map_location=device)); fus.eval()
    with torch.no_grad():
        gated_pred = fus(torch.tensor(cnn_feats,dtype=torch.float32).to(device),
                         torch.tensor(bert_feats,dtype=torch.float32).to(device)).cpu().numpy().squeeze()
    del fus; torch.cuda.empty_cache()

    return bert_feats, cnn_feats, gated_pred


def train_fixed_fusion(bert_feats_train, cnn_feats_train, y_train, bert_feats_test, cnn_feats_test, bp):
    """训练固定0.5权重fusion，返回测试集预测"""
    model = FixedFusionNet(bp["cnn_out_dim"], 768, bp["fusion_hidden_dim"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=bp["fusion_lr"], weight_decay=1e-3)
    crit = nn.BCELoss()

    tr_c = torch.tensor(cnn_feats_train, dtype=torch.float32).to(device)
    tr_b = torch.tensor(bert_feats_train, dtype=torch.float32).to(device)
    tr_y = torch.tensor(y_train, dtype=torch.float32).flatten().to(device)

    model.train()
    for _ in range(100):
        opt.zero_grad()
        loss = crit(model(tr_c, tr_b).flatten(), tr_y)
        loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(cnn_feats_test,dtype=torch.float32).to(device),
                     torch.tensor(bert_feats_test,dtype=torch.float32).to(device)).cpu().numpy().squeeze()
    del model, tr_c, tr_b, tr_y; torch.cuda.empty_cache()
    return pred


def run_mod(mod):
    print(f"\n{'='*50}\n{mod}\n{'='*50}", flush=True)
    params_path = os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")
    if not os.path.exists(params_path):
        print("  跳过：无超参"); return None
    bp = json.load(open(params_path))

    test_df = load_test_data(mod)
    test_y = test_df['label'].values.astype(int)
    print(f"  测试集: {len(test_df)} 样本", flush=True)

    # 加载clean FASTA用于训练fixed fusion的训练集特征
    fasta_path = os.path.join(PROJECT_DIR, f"dataset/CD-fasta/CD-HIT-EST_clean/{mod}.fasta")
    all_df = read_fasta(fasta_path)
    all_df['sequence'] = all_df['sequence'].apply(lambda x: str(x).upper().replace('U','T'))

    gated_all = []
    fixed_all = []
    # 每个fold：提取测试集特征 + 门控预测，同时收集训练集特征用于fixed fusion
    for fold in range(1, 6):
        print(f"  Fold {fold}/5", flush=True)
        fold_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod}/fold_{fold}")
        if not os.path.exists(fold_dir):
            print(f"    跳过：模型不存在"); continue

        bert_feats_test, cnn_feats_test, gated_pred = extract_features_fold(mod, fold, test_df, bp)
        gated_all.append(gated_pred)

        # 训练fixed fusion：用该fold的训练集数据（从clean FASTA取80%）
        # 简化：用全部clean数据作为训练集（fixed fusion只训分类头，不会泄露测试集，因为测试集已从FASTA移除）
        tokenizer = AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"), trust_remote_code=True, local_files_only=True)
        tmp = DNABERT2Classifier(MODEL_NAME)
        bert_train = extract_bert_features(tmp, os.path.join(fold_dir,"bert"), tokenizer, all_df, BATCH_SIZE, device)
        del tmp; torch.cuda.empty_cache()

        cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
        cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"), map_location=device)); cnn.eval()
        loader = DataLoader(CNNDataset(all_df), batch_size=BATCH_SIZE, shuffle=False)
        cnn_train_list = []
        with torch.no_grad():
            for data, _ in loader:
                inp = [x.permute(0,2,1).to(device) for x in data]
                cnn_train_list.append(cnn(*inp, extract_feature=True).cpu().numpy())
        cnn_train = np.concatenate(cnn_train_list)
        del cnn; torch.cuda.empty_cache()

        y_train = all_df['label'].values.astype(int)
        fixed_pred = train_fixed_fusion(bert_train, cnn_train, y_train, bert_feats_test, cnn_feats_test, bp)
        fixed_all.append(fixed_pred)

        del bert_train, cnn_train, bert_feats_test, cnn_feats_test
        gc.collect()

    if not gated_all:
        print("  无有效fold"); return None

    # Ensemble
    gated_ens = np.mean(gated_all, axis=0)
    fixed_ens = np.mean(fixed_all, axis=0)

    # Gated metrics + bootstrap CI
    g_acc, g_auc, g_mcc, g_f1, g_sn, g_sp = calc_metrics(test_y, gated_ens)
    g_lo, g_hi, g_mean = bootstrap_auc(test_y, gated_ens)

    # Fixed metrics + bootstrap CI
    f_acc, f_auc, f_mcc, f_f1, f_sn, f_sp = calc_metrics(test_y, fixed_ens)
    f_lo, f_hi, f_mean = bootstrap_auc(test_y, fixed_ens)

    result = {
        "mod": mod,
        "gated": {"acc":g_acc,"auc":g_auc,"mcc":g_mcc,"f1":g_f1,"sn":g_sn,"sp":g_sp,
                   "auc_ci_lo":g_lo,"auc_ci_hi":g_hi,"auc_boot_mean":g_mean},
        "fixed05": {"acc":f_acc,"auc":f_auc,"mcc":f_mcc,"f1":f_f1,"sn":f_sn,"sp":f_sp,
                     "auc_ci_lo":f_lo,"auc_ci_hi":f_hi,"auc_boot_mean":f_mean},
    }

    # 保存
    with open(os.path.join(OUT_DIR, f"{mod}_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    # 保存预测概率（用于画图）
    np.savez(os.path.join(OUT_DIR, f"{mod}_preds.npz"),
             y_true=test_y, gated=gated_ens, fixed05=fixed_ens)

    print(f"  Gated AUC: {g_auc:.4f} (95% CI: {g_lo:.4f}-{g_hi:.4f})", flush=True)
    print(f"  Fixed AUC: {f_auc:.4f} (95% CI: {f_lo:.4f}-{f_hi:.4f})", flush=True)
    return result


def collect_summary():
    """汇总为Table S6和Table S7格式的CSV"""
    rows_s6 = []  # bootstrap CI
    rows_s7 = []  # gated vs fixed05
    for mod in MOD_TYPES:
        rp = os.path.join(OUT_DIR, f"{mod}_result.json")
        if not os.path.exists(rp): continue
        with open(rp) as f:
            r = json.load(f)
        g, f = r["gated"], r["fixed05"]
        rows_s6.append({"Modification": mod, "AUC": f"{g['auc']:.4f}",
                         "95% CI": f"[{g['auc_ci_lo']:.4f}, {g['auc_ci_hi']:.4f}]",
                         "Accuracy": f"{g['acc']:.4f}", "MCC": f"{g['mcc']:.4f}",
                         "F1": f"{g['f1']:.4f}", "Sn": f"{g['sn']:.4f}", "Sp": f"{g['sp']:.4f}"})
        rows_s7.append({"Modification": mod,
                         "Gated_AUC": f"{g['auc']:.4f}", "Gated_CI": f"[{g['auc_ci_lo']:.4f},{g['auc_ci_hi']:.4f}]",
                         "Fixed05_AUC": f"{f['auc']:.4f}", "Fixed05_CI": f"[{f['auc_ci_lo']:.4f},{f['auc_ci_hi']:.4f}]",
                         "Delta": f"{g['auc']-f['auc']:+.4f}"})

    if rows_s6:
        pd.DataFrame(rows_s6).to_csv(os.path.join(OUT_DIR, "Table_S6_Bootstrap_CI.csv"), index=False)
        print(f"\nTable S6: {OUT_DIR}/Table_S6_Bootstrap_CI.csv")
    if rows_s7:
        pd.DataFrame(rows_s7).to_csv(os.path.join(OUT_DIR, "Table_S7_Gated_vs_Fixed05.csv"), index=False)
        print(f"Table S7: {OUT_DIR}/Table_S7_Gated_vs_Fixed05.csv")


if __name__ == "__main__":
    print(f"Device: {device}")
    print(f"Bootstrap iterations: {N_BOOTSTRAP}")
    for mod in MOD_TYPES:
        run_mod(mod)
        collect_summary()
    print("\n全部完成！")
    collect_summary()

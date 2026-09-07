#!/usr/bin/env python
# coding: utf-8
"""
Fig S1: 12修饰 5fold ROC 曲线网格
加载5fold_cv_clean的每个fold模型，对验证集预测，画ROC
"""
import os, sys, json, gc
import numpy as np
import torch
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
os.chdir(PROJECT_DIR)

from utils import read_fasta
from data_utils import CNNDataset
from models import CustomModel, DNABERT2Classifier, GatedFusionNet
from train_eval import extract_bert_features

MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
MOD_NAMES = {'hm6A':'m6A','hm5C':'m5C','hAm':'Am','hCm':'Cm','hGm':'Gm','hTm':'Tm',
             'hm5U':'m5U','hm1A':'m1A','hm6Am':'m6Am','hm7G':'m7G','AtoI':'AtoI','hPsi':'Psi'}
BATCH_SIZE = 64
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
OUT_DIR = os.path.join(PROJECT_DIR, "interpretability_output")
os.makedirs(OUT_DIR, exist_ok=True)


def predict_val(mod, fold, val_df, bp):
    fold_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod}/fold_{fold}")
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"), trust_remote_code=True, local_files_only=True)
    tmp = DNABERT2Classifier(MODEL_NAME)
    bf = extract_bert_features(tmp, os.path.join(fold_dir,"bert"), tokenizer, val_df, BATCH_SIZE, device)
    del tmp; torch.cuda.empty_cache()
    cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
    cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"), map_location=device)); cnn.eval()
    fus = GatedFusionNet(cnn_dim=bp["cnn_out_dim"], bert_dim=768, hidden_dim=bp["fusion_hidden_dim"]).to(device)
    fus.load_state_dict(torch.load(os.path.join(fold_dir,"fusion.pt"), map_location=device)); fus.eval()
    loader = DataLoader(CNNDataset(val_df), batch_size=BATCH_SIZE, shuffle=False)
    probs = []
    bf_t = torch.tensor(bf, dtype=torch.float32).to(device)
    n = 0
    with torch.no_grad():
        for data, _ in loader:
            inp = [x.permute(0,2,1).to(device) for x in data]
            cf = cnn(*inp, extract_feature=True)
            b = bf_t[n:n+len(inp[0])]; n += len(inp[0])
            p = fus(cf, b)
            probs.append(p.cpu().numpy().flatten())
    del cnn, fus, bf, bf_t; gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(probs)


def run():
    fig, axes = plt.subplots(3, 4, figsize=(20, 15), dpi=300)
    axes = axes.flatten()
    for idx, mod in enumerate(MOD_TYPES):
        ax = axes[idx]
        print(f"{mod}...", flush=True)
        bp_path = os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")
        fasta_path = os.path.join(PROJECT_DIR, f"dataset/CD-fasta/CD-HIT-EST_clean/{mod}.fasta")
        if not os.path.exists(bp_path) or not os.path.exists(fasta_path):
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)
            continue
        bp = json.load(open(bp_path))
        all_df = read_fasta(fasta_path)
        all_df['sequence'] = all_df['sequence'].apply(lambda x: str(x).upper().replace('U','T'))
        X, y = all_df['sequence'].values, all_df['label'].values.astype(int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        aucs = []
        for fold, (_, val_idx) in enumerate(skf.split(X, y), 1):
            val_df = all_df.iloc[val_idx].reset_index(drop=True)
            prob = predict_val(mod, fold, val_df, bp)
            fpr, tpr, _ = roc_curve(val_df['label'].values, prob)
            a = auc(fpr, tpr); aucs.append(a)
            ax.plot(fpr, tpr, linewidth=1.5, alpha=0.8, label=f'Fold {fold} ({a:.3f})')
        ax.plot([0,1],[0,1],'k--',linewidth=0.8,alpha=0.5)
        ax.set_title(f"{MOD_NAMES[mod]} (mean AUC={np.mean(aucs):.3f})", fontsize=12, fontweight='bold')
        ax.set_xlabel('False Positive Rate', fontsize=9)
        ax.set_ylabel('True Positive Rate', fontsize=9)
        ax.legend(fontsize=7, loc='lower right')
        ax.set_xlim(0,1); ax.set_ylim(0,1.02)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "FigS1_5Fold_ROC_Grid.pdf"), format='pdf')
    plt.savefig(os.path.join(OUT_DIR, "FigS1_5Fold_ROC_Grid.png"), dpi=600)
    plt.close()
    print(f"\n✅ FigS1 已保存到 {OUT_DIR}")


if __name__ == "__main__":
    print(f"Device: {device}")
    run()

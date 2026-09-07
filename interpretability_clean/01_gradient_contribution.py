#!/usr/bin/env python
# coding: utf-8
"""
Fig 4: 12修饰梯度贡献对比图
使用5fold_cv_clean的fold_1模型，计算CNN vs BERT梯度贡献比例
"""
import os, sys, json, gc
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

# 项目根目录（脚本在 interpretability_clean/ 下，项目根在上一级）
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
BATCH_SIZE = 32
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
OUT_DIR = os.path.join(PROJECT_DIR, "interpretability_output")
os.makedirs(OUT_DIR, exist_ok=True)


def run():
    results = []
    for mod in MOD_TYPES:
        print(f"\n{mod}", flush=True)
        fold_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod}/fold_1")
        params_path = os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")
        fasta_path = os.path.join(PROJECT_DIR, f"dataset/CD-fasta/CD-HIT-EST_clean/{mod}.fasta")
        if not all(os.path.exists(p) for p in [fold_dir, params_path, fasta_path]):
            print(f"  跳过：文件缺失"); continue

        bp = json.load(open(params_path))
        all_df = read_fasta(fasta_path)
        all_df['sequence'] = all_df['sequence'].apply(lambda x: str(x).upper().replace('U','T'))
        X, y = all_df['sequence'].values, all_df['label'].values.astype(int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        _, val_idx = next(iter(skf.split(X, y)))
        val_df = all_df.iloc[val_idx].reset_index(drop=True).head(500)  # 取500条算梯度

        tokenizer = AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"), trust_remote_code=True, local_files_only=True)
        tmp = DNABERT2Classifier(MODEL_NAME)
        bert_feats = extract_bert_features(tmp, os.path.join(fold_dir,"bert"), tokenizer, val_df, BATCH_SIZE, device)
        del tmp; torch.cuda.empty_cache()
        bert_t = torch.tensor(bert_feats, dtype=torch.float32).to(device)

        cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
        cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"), map_location=device)); cnn.eval()
        fus = GatedFusionNet(cnn_dim=bp["cnn_out_dim"], bert_dim=768, hidden_dim=bp["fusion_hidden_dim"]).to(device)
        fus.load_state_dict(torch.load(os.path.join(fold_dir,"fusion.pt"), map_location=device)); fus.eval()

        loader = DataLoader(CNNDataset(val_df), batch_size=BATCH_SIZE, shuffle=False)
        total_cnn_g, total_bert_g, n = 0.0, 0.0, 0
        for data, _ in loader:
            inp = [x.permute(0,2,1).to(device) for x in data]
            b = bert_t[n:n+len(inp[0])]; n += len(inp[0])
            cf = cnn(*inp, extract_feature=True).detach().requires_grad_(True)
            bf = b.detach().requires_grad_(True)
            prob = fus(cf, bf)
            loss = prob.sum()
            fus.zero_grad(); loss.backward()
            total_cnn_g += cf.grad.abs().mean().item() * len(inp[0])
            total_bert_g += bf.grad.abs().mean().item() * len(inp[0])
        cnn_ratio = total_cnn_g / (total_cnn_g + total_bert_g) * 100
        bert_ratio = 100 - cnn_ratio
        results.append({"Mod": MOD_NAMES[mod], "CNN": cnn_ratio, "BERT": bert_ratio})
        print(f"  CNN: {cnn_ratio:.1f}%  BERT: {bert_ratio:.1f}%", flush=True)
        del cnn, fus, bert_t, bert_feats; gc.collect(); torch.cuda.empty_cache()

    if not results: return
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "gradient_contribution.csv"), index=False)

    # 画图
    fig, ax = plt.subplots(figsize=(16, 6), dpi=300)
    x = np.arange(len(df)); w = 0.35
    ax.bar(x - w/2, df['CNN'], w, label='1D-CNN (Local Motif)', color='#d62728', edgecolor='black', linewidth=0.8)
    ax.bar(x + w/2, df['BERT'], w, label='DNABERT-2 (Global Semantic)', color='#9467bd', edgecolor='black', linewidth=0.8)
    ax.axhline(y=50, color='gray', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.set_ylabel('Gradient Contribution (%)', fontsize=13, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(df['Mod'], fontsize=11, fontweight='bold')
    ax.set_ylim(0, 120); ax.set_yticks(np.arange(0, 101, 20))
    ax.legend(fontsize=11, loc='upper center', ncol=2, frameon=True)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    for i, row in df.iterrows():
        ax.text(i - w/2, row['CNN'] + 1.5, f"{row['CNN']:.1f}", ha='center', fontsize=8, fontweight='bold')
        ax.text(i + w/2, row['BERT'] + 1.5, f"{row['BERT']:.1f}", ha='center', fontsize=8, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Fig4_Gradient_Contribution.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, "Fig4_Gradient_Contribution.png"), dpi=600, bbox_inches='tight')
    plt.close()
    print(f"\n✅ Fig4 已保存到 {OUT_DIR}")


if __name__ == "__main__":
    print(f"Device: {device}")
    run()

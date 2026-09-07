#!/usr/bin/env python
# coding: utf-8
"""
Fig 5: In Silico Mutagenesis (ISM) 突变分析
m6A 和 m7G：逐位点突变，计算预测概率变化，核心区vs侧翼区对比
修复：使用CNNDataset生成正确的理化特征输入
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

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
os.chdir(PROJECT_DIR)

from utils import read_fasta
from data_utils import CNNDataset
from models import CustomModel, DNABERT2Classifier, GatedFusionNet
from train_eval import extract_bert_features

MODS = ['hm6A', 'hm7G']
BATCH_SIZE = 64
N_SAMPLES = 200
RANDOM_SEED = 42
BASES = ['A', 'C', 'G', 'T']
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
OUT_DIR = os.path.join(PROJECT_DIR, "interpretability_output")
os.makedirs(OUT_DIR, exist_ok=True)


def predict_df(cnn, fus, bert_feats_np, df, device):
    """用CNNDataset处理DataFrame，批量预测"""
    cnn.eval(); fus.eval()
    loader = DataLoader(CNNDataset(df), batch_size=BATCH_SIZE, shuffle=False)
    bf_t = torch.tensor(bert_feats_np, dtype=torch.float32).to(device)
    probs = []; n = 0
    with torch.no_grad():
        for data, _ in loader:
            inp = [x.permute(0, 2, 1).to(device) for x in data]
            cf = cnn(*inp, extract_feature=True)
            b = bf_t[n:n+len(inp[0])]; n += len(inp[0])
            p = fus(cf, b)
            probs.append(p.cpu().numpy().flatten())
    return np.concatenate(probs)


def mutate_seq(seq, pos, new_base):
    """将seq的pos位突变为new_base"""
    return seq[:pos] + new_base + seq[pos+1:]


def run_mod(mod):
    print(f"\n{'='*50}\n{mod} ISM\n{'='*50}", flush=True)
    fold_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod}/fold_1")
    bp = json.load(open(os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")))
    all_df = read_fasta(os.path.join(PROJECT_DIR, f"dataset/CD-fasta/CD-HIT-EST_clean/{mod}.fasta"))
    all_df['sequence'] = all_df['sequence'].apply(lambda x: str(x).upper().replace('U','T'))
    X, y = all_df['sequence'].values, all_df['label'].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    _, val_idx = next(iter(skf.split(X, y)))
    df = all_df.iloc[val_idx].reset_index(drop=True)
    df = df[df['label']==1].head(N_SAMPLES).reset_index(drop=True)
    seqs = df['sequence'].tolist()
    print(f"  样本数: {len(seqs)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"), trust_remote_code=True, local_files_only=True)
    tmp = DNABERT2Classifier(MODEL_NAME)
    bf = extract_bert_features(tmp, os.path.join(fold_dir,"bert"), tokenizer, df, BATCH_SIZE, device)
    del tmp; torch.cuda.empty_cache()

    cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
    cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"), map_location=device)); cnn.eval()
    fus = GatedFusionNet(cnn_dim=bp["cnn_out_dim"], bert_dim=768, hidden_dim=bp["fusion_hidden_dim"]).to(device)
    fus.load_state_dict(torch.load(os.path.join(fold_dir,"fusion.pt"), map_location=device)); fus.eval()

    # 原始预测
    orig_prob = predict_df(cnn, fus, bf, df, device)

    # 逐位点突变：每个位点突变为其他3种碱基，取最大影响
    positional_impact = np.zeros((len(seqs), 101))
    for pos in range(101):
        max_delta = np.zeros(len(seqs))
        for nb in BASES:
            mut_seqs = [mutate_seq(s, pos, nb) if s[pos] != nb else s for s in seqs]
            mut_df = pd.DataFrame({'sequence': mut_seqs, 'label': df['label'].values})
            mut_prob = predict_df(cnn, fus, bf, mut_df, device)
            delta = np.abs(orig_prob - mut_prob)
            max_delta = np.maximum(max_delta, delta)
        positional_impact[:, pos] = max_delta
        if (pos+1) % 20 == 0:
            print(f"  位点 {pos+1}/101", flush=True)

    np.save(os.path.join(OUT_DIR, f"{mod}_ism_impact.npy"), positional_impact)
    mean_impact = np.mean(positional_impact, axis=0)

    # 画图
    fig, ax = plt.subplots(figsize=(12, 4), dpi=300)
    pos_arr = np.arange(1, 102)
    ax.plot(pos_arr, mean_impact, color='#2ca02c', linewidth=2)
    ax.fill_between(pos_arr, 0, mean_impact, alpha=0.2, color='#2ca02c')
    ax.axvspan(41, 61, alpha=0.15, color='red', label='Core region (pos 41-61)')
    ax.axvline(x=51, color='black', linestyle='--', alpha=0.7)
    ax.set_xlabel('Nucleotide Position', fontsize=13, fontweight='bold')
    ax.set_ylabel('Mean |ΔPrediction|', fontsize=13, fontweight='bold')
    ax.set_xlim(1, 101); ax.set_xticks(np.arange(1, 102, 10))
    ax.legend(fontsize=10)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"{mod}_ISM_Impact.pdf"), format='pdf')
    plt.savefig(os.path.join(OUT_DIR, f"{mod}_ISM_Impact.png"), dpi=600)
    plt.close()

    core = np.mean(positional_impact[:, 40:61])
    flank = np.mean(np.concatenate([positional_impact[:, :40], positional_impact[:, 61:]], axis=1))
    print(f"  核心区: {core:.4f}  侧翼区: {flank:.4f}  比值: {core/flank:.2f}x", flush=True)
    del cnn, fus, bf; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    print(f"Device: {device}")
    for m in MODS: run_mod(m)
    print("\n✅ ISM 全部完成")

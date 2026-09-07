#!/usr/bin/env python
# coding: utf-8
"""
Fig 5/S2/S3: DeepLIFT + SmoothGrad 归因分析
m6A 和 m7G 的平均贡献图 + 单序列热图
"""
import os, sys, json, gc
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer
from captum.attr import DeepLift, NoiseTunnel

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
os.chdir(PROJECT_DIR)

from utils import read_fasta
from data_utils import CNNDataset
from models import CustomModel, DNABERT2Classifier, GatedFusionNet
from train_eval import extract_bert_features

MODS = ['hm6A', 'hm7G']  # 只做m6A和m7G（论文Fig 5展示这两个）
BATCH_SIZE = 32
N_BASELINES = 30
NOISE_SAMPLES = 25
NOISE_STD = 0.05
N_SAMPLES = 500  # 分析的样本数
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
OUT_DIR = os.path.join(PROJECT_DIR, "interpretability_output")
os.makedirs(OUT_DIR, exist_ok=True)


class CNNFusionWrapper(torch.nn.Module):
    def __init__(self, cnn, fusion):
        super().__init__()
        self.cnn = cnn; self.fusion = fusion
    def forward(self, x1, x2, x3, x4, bert_feats):
        return self.fusion(self.cnn(x1,x2,x3,x4,extract_feature=True), bert_feats)


def gen_baselines(inputs):
    bs, sl = inputs[0].shape[0], inputs[0].shape[2]
    out = [torch.empty_like(i) for i in inputs]
    for b in range(bs):
        perm = torch.randperm(sl, device=inputs[0].device)
        for i in range(len(inputs)):
            out[i][b] = inputs[i][b,:,perm].detach()
    return tuple(out)


def plot_avg(scores, mod, out_dir):
    pos = np.arange(1, 102)
    plt.figure(figsize=(10, 4), dpi=300)
    plt.plot(pos, scores, color='#d62728', linewidth=2)
    plt.fill_between(pos, 0, scores, where=scores>0, color='#d62728', alpha=0.3)
    plt.fill_between(pos, 0, scores, where=scores<0, color='#1f77b4', alpha=0.3)
    plt.axvline(x=51, color='black', linestyle='--', alpha=0.7, label='Center')
    plt.axhline(y=0, color='black', linewidth=0.8)
    plt.xlabel('Nucleotide Position', fontsize=13, fontweight='bold')
    plt.ylabel('Contribution Score', fontsize=13, fontweight='bold')
    plt.xlim(1, 101); plt.xticks(np.arange(1, 102, 10))
    plt.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{mod}_Average_Contribution.pdf"), format='pdf')
    plt.savefig(os.path.join(out_dir, f"{mod}_Average_Contribution.png"), dpi=600)
    plt.close()


def plot_heatmap(scores, mod, seq, idx, out_dir):
    plt.figure(figsize=(24, 2.5), dpi=300)
    labels = [b.replace('T','U') for b in seq]
    sns.heatmap(scores.reshape(1,-1), cmap="RdBu_r", center=0, linewidths=0.5,
                linecolor='white', cbar_kws={'label':'Contribution','shrink':0.8},
                xticklabels=labels, yticklabels=False)
    plt.axvline(x=50.5, color='black', linewidth=2.5, linestyle='--', alpha=0.9)
    plt.xlabel('Nucleotide Sequence', fontsize=12, fontweight='bold', labelpad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{mod}_Heatmap_{idx}.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(out_dir, f"{mod}_Heatmap_{idx}.png"), dpi=600, bbox_inches='tight')
    plt.close()


def run_mod(mod):
    print(f"\n{'='*50}\n{mod}\n{'='*50}", flush=True)
    fold_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod}/fold_1")
    bp = json.load(open(os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")))
    all_df = read_fasta(os.path.join(PROJECT_DIR, f"dataset/CD-fasta/CD-HIT-EST_clean/{mod}.fasta"))
    all_df['sequence'] = all_df['sequence'].apply(lambda x: str(x).upper().replace('U','T'))
    X, y = all_df['sequence'].values, all_df['label'].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    _, val_idx = next(iter(skf.split(X, y)))
    df = all_df.iloc[val_idx].reset_index(drop=True)
    df = df[df['label']==1].head(N_SAMPLES).reset_index(drop=True)  # 只取正样本
    print(f"  样本数: {len(df)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"), trust_remote_code=True, local_files_only=True)
    tmp = DNABERT2Classifier(MODEL_NAME)
    bf = extract_bert_features(tmp, os.path.join(fold_dir,"bert"), tokenizer, df, BATCH_SIZE, device)
    del tmp; torch.cuda.empty_cache()
    bert_t = torch.tensor(bf, dtype=torch.float32).to(device)

    cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
    cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"), map_location=device)); cnn.eval()
    fus = GatedFusionNet(cnn_dim=bp["cnn_out_dim"], bert_dim=768, hidden_dim=bp["fusion_hidden_dim"]).to(device)
    fus.load_state_dict(torch.load(os.path.join(fold_dir,"fusion.pt"), map_location=device)); fus.eval()
    wrapper = CNNFusionWrapper(cnn, fus).to(device); wrapper.eval()

    dl = DeepLift(wrapper); nt = NoiseTunnel(dl)
    loader = DataLoader(CNNDataset(df), batch_size=BATCH_SIZE, shuffle=False)
    all_scores = []; n = 0
    for data, _ in loader:
        inp = tuple([x.permute(0,2,1).to(device) for x in data])
        for i in inp: i.requires_grad_()
        bl = inp[0].detach().cpu().numpy()
        b = bert_t[n:n+len(inp[0])]; n += len(inp[0])
        acc = np.zeros_like(bl)
        for _ in range(N_BASELINES):
            bases = gen_baselines(inp)
            attrs = nt.attribute(inp, nt_type='smoothgrad', nt_samples=NOISE_SAMPLES,
                                 stdevs=NOISE_STD, baselines=bases, target=0, additional_forward_args=(b,))
            s = torch.zeros_like(inp[0]).to(device)
            for a in attrs: s += a
            acc += s.detach().cpu().numpy()
        avg = acc / N_BASELINES * bl
        all_scores.append(np.sum(avg, axis=1))
        print(f"  批次 {len(all_scores)}", flush=True)

    scores = np.concatenate(all_scores, axis=0)
    np.save(os.path.join(OUT_DIR, f"{mod}_deeplift_scores.npy"), scores)
    plot_avg(np.mean(scores, axis=0), mod, OUT_DIR)
    for i in range(min(5, len(scores))):
        plot_heatmap(scores[i], mod, df['sequence'].iloc[i], i+1, OUT_DIR)
    print(f"  ✅ {mod} 完成", flush=True)
    del cnn, fus, wrapper, bert_t, bf; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    print(f"Device: {device}")
    for m in MODS: run_mod(m)
    print("\n✅ DeepLIFT 全部完成")

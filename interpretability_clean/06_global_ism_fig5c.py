#!/usr/bin/env python
# coding: utf-8
"""
Fig 5C: 12修饰全局ISM对比
对每个修饰的核心功能位点(top2保守位点) vs 远端对照位点(±40bp)做突变，计算|ΔScore|
快速版：只突变特定位点，不逐位点扫描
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

MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
MOD_NAMES = {'hm6A':'m6A','hm5C':'m5C','hAm':'Am','hCm':'Cm','hGm':'Gm','hTm':'Tm',
             'hm5U':'m5U','hm1A':'m1A','hm6Am':'m6Am','hm7G':'m7G','AtoI':'AtoI','hPsi':'Psi'}
BATCH_SIZE = 64
N_SAMPLES = 200
RANDOM_SEED = 42
BASES = ['A', 'C', 'G', 'T']
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
OUT_DIR = os.path.join(PROJECT_DIR, "interpretability_output")
os.makedirs(OUT_DIR, exist_ok=True)

# Table S5中的top3保守位点（0-indexed，位置50=中心）
# 格式: mod -> [top1_pos, top2_pos] (相对于中心的偏移，中心=0)
CORE_SITES = {
    'hm6A': [0, 2],      # +0, +2
    'hm5C': [1, -1],     # +1, -1
    'hAm': [1, 3],       # +1, +3
    'hCm': [1, 3],       # +1, +3
    'hGm': [1, 3],       # +1, +3
    'hTm': [-1, 1],      # -1, +1
    'hm5U': [1, -1],     # +1, -1
    'hm1A': [-1, 1],     # -1, +1
    'hm6Am': [-1, 1],    # -1, +1
    'hm7G': [9, 0],      # +9, +0
    'AtoI': [0, 0],      # 只有一个，用+0
    'hPsi': [-1, 1],     # -1, +1
}
CTRL_SITES = [-40, 40]  # 对照位点：±40bp


def predict_df(cnn, fus, bf, df, device):
    cnn.eval(); fus.eval()
    loader = DataLoader(CNNDataset(df), batch_size=BATCH_SIZE, shuffle=False)
    bf_t = torch.tensor(bf, dtype=torch.float32).to(device)
    probs = []; n = 0
    with torch.no_grad():
        for data, _ in loader:
            inp = [x.permute(0,2,1).to(device) for x in data]
            cf = cnn(*inp, extract_feature=True)
            b = bf_t[n:n+len(inp[0])]; n += len(inp[0])
            probs.append(fus(cf, b).cpu().numpy().flatten())
    return np.concatenate(probs)


def mutate_at(seqs, pos_offset, new_base):
    """在中心+pos_offset位置突变"""
    center = 50  # 0-indexed中心
    pos = center + pos_offset
    return [s[:pos] + new_base + s[pos+1:] for s in seqs]


def run_mod(mod):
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

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"), trust_remote_code=True, local_files_only=True)
    tmp = DNABERT2Classifier(MODEL_NAME)
    bf = extract_bert_features(tmp, os.path.join(fold_dir,"bert"), tokenizer, df, BATCH_SIZE, device)
    del tmp; torch.cuda.empty_cache()
    cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
    cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"), map_location=device)); cnn.eval()
    fus = GatedFusionNet(cnn_dim=bp["cnn_out_dim"], bert_dim=768, hidden_dim=bp["fusion_hidden_dim"]).to(device)
    fus.load_state_dict(torch.load(os.path.join(fold_dir,"fusion.pt"), map_location=device)); fus.eval()

    orig_prob = predict_df(cnn, fus, bf, df, device)

    def avg_delta_at(sites):
        deltas = []
        for site in sites:
            for nb in BASES:
                mut_seqs = mutate_at(seqs, site, nb)
                mut_df = pd.DataFrame({'sequence': mut_seqs, 'label': df['label'].values})
                mut_prob = predict_df(cnn, fus, bf, mut_df, device)
                deltas.append(np.abs(orig_prob - mut_prob))
        return np.mean(deltas)

    core_delta = avg_delta_at(CORE_SITES[mod])
    ctrl_delta = avg_delta_at(CTRL_SITES)

    del cnn, fus, bf; gc.collect(); torch.cuda.empty_cache()
    return core_delta, ctrl_delta


def run():
    results = []
    for mod in MOD_TYPES:
        print(f"{mod}...", flush=True)
        try:
            core, ctrl = run_mod(mod)
            results.append({"Mod": MOD_NAMES[mod], "Core": core, "Control": ctrl})
            print(f"  Core: {core:.6f}  Ctrl: {ctrl:.6f}  Ratio: {core/ctrl:.2f}x", flush=True)
        except Exception as e:
            print(f"  错误: {e}", flush=True)
            results.append({"Mod": MOD_NAMES[mod], "Core": 0, "Control": 0})

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "fig5c_global_ism.csv"), index=False)

    # 画图
    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)
    x = np.arange(len(df)); w = 0.35
    ax.bar(x - w/2, df['Core'], w, label='Core functional sites', color='#3C5488', edgecolor='black', linewidth=0.8)
    ax.bar(x + w/2, df['Control'], w, label='Distal control (±40 bp)', color='#CCCCCC', edgecolor='black', linewidth=0.8)
    ax.set_ylabel('|ΔPrediction Score|', fontsize=13, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(df['Mod'], fontsize=11, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Fig5C_Global_ISM.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, "Fig5C_Global_ISM.png"), dpi=600, bbox_inches='tight')
    plt.close()
    print(f"\n✅ Fig5C 已保存到 {OUT_DIR}")


if __name__ == "__main__":
    print(f"Device: {device}")
    run()

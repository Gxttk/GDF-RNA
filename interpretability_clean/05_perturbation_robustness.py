#!/usr/bin/env python
# coding: utf-8
"""
Fig S6: 扰动鲁棒性分析
对独立测试集随机替换不同比例的核苷酸，观察AUC下降
12修饰，每个修饰一条折线
"""
import os, sys, json, gc
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
os.chdir(PROJECT_DIR)

from data_utils import CNNDataset
from models import CustomModel, DNABERT2Classifier, GatedFusionNet
from train_eval import extract_bert_features

MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
MOD_NAMES = {'hm6A':'m6A','hm5C':'m5C','hAm':'Am','hCm':'Cm','hGm':'Gm','hTm':'Tm',
             'hm5U':'m5U','hm1A':'m1A','hm6Am':'m6Am','hm7G':'m7G','AtoI':'AtoI','hPsi':'Psi'}
BATCH_SIZE = 64
PERTURB_RATIOS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
N_REPEATS = 3  # 每个比例重复3次取平均
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
OUT_DIR = os.path.join(PROJECT_DIR, "interpretability_output")
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)


def perturb_seq(seq, ratio):
    """随机替换ratio比例的核苷酸"""
    bases = ['A','C','G','T']
    seq_list = list(seq)
    n_mut = int(len(seq_list) * ratio)
    positions = np.random.choice(len(seq_list), n_mut, replace=False)
    for p in positions:
        orig = seq_list[p]
        choices = [b for b in bases if b != orig]
        seq_list[p] = np.random.choice(choices)
    return ''.join(seq_list)


def predict_ensemble(mod, df, bp):
    """5fold ensemble预测"""
    all_probs = []
    for fold in range(1, 6):
        fold_dir = os.path.join(PROJECT_DIR, f"results/5fold_cv_clean/{mod}/fold_{fold}")
        if not os.path.exists(fold_dir): continue
        tokenizer = AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"), trust_remote_code=True, local_files_only=True)
        tmp = DNABERT2Classifier(MODEL_NAME)
        bf = extract_bert_features(tmp, os.path.join(fold_dir,"bert"), tokenizer, df, BATCH_SIZE, device)
        del tmp; torch.cuda.empty_cache()
        cnn = CustomModel(cnn_out_dim=bp["cnn_out_dim"], dropout_rate=bp["cnn_dropout"]).to(device)
        cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"), map_location=device)); cnn.eval()
        fus = GatedFusionNet(cnn_dim=bp["cnn_out_dim"], bert_dim=768, hidden_dim=bp["fusion_hidden_dim"]).to(device)
        fus.load_state_dict(torch.load(os.path.join(fold_dir,"fusion.pt"), map_location=device)); fus.eval()
        loader = DataLoader(CNNDataset(df), batch_size=BATCH_SIZE, shuffle=False)
        probs = []; bf_t = torch.tensor(bf, dtype=torch.float32).to(device); n = 0
        with torch.no_grad():
            for data, _ in loader:
                inp = [x.permute(0,2,1).to(device) for x in data]
                cf = cnn(*inp, extract_feature=True)
                b = bf_t[n:n+len(inp[0])]; n += len(inp[0])
                probs.append(fus(cf, b).cpu().numpy().flatten())
        all_probs.append(np.concatenate(probs))
        del cnn, fus, bf, bf_t; gc.collect(); torch.cuda.empty_cache()
    return np.mean(all_probs, axis=0) if all_probs else None


def run():
    results = {}
    for mod in MOD_TYPES:
        print(f"\n{mod}", flush=True)
        bp_path = os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")
        test_path = os.path.join(PROJECT_DIR, f"dataset/independentdata/{mod}_101nt_test_set.csv")
        if not os.path.exists(bp_path) or not os.path.exists(test_path):
            print("  跳过"); continue
        bp = json.load(open(bp_path))
        test_df = pd.read_csv(test_path)
        test_labels = 1 - test_df['label'].values.astype(int)
        seq_cols = test_df.columns[:-1]
        seqs = ["".join([str(x) for x in row]).upper().replace('U','T') for row in test_df[seq_cols].values]

        aucs_by_ratio = []
        for ratio in PERTURB_RATIOS:
            rep_aucs = []
            for rep in range(N_REPEATS):
                if ratio == 0:
                    pert_seqs = seqs
                else:
                    pert_seqs = [perturb_seq(s, ratio) for s in seqs]
                df = pd.DataFrame({'sequence': pert_seqs, 'label': test_labels})
                prob = predict_ensemble(mod, df, bp)
                if prob is not None:
                    rep_aucs.append(roc_auc_score(test_labels, prob))
            aucs_by_ratio.append(np.mean(rep_aucs) if rep_aucs else 0)
            print(f"  ratio={ratio:.2f}: AUC={aucs_by_ratio[-1]:.4f}", flush=True)
        results[mod] = aucs_by_ratio

    # 保存
    df_out = pd.DataFrame(results, index=[f"{r:.0%}" for r in PERTURB_RATIOS])
    df_out.to_csv(os.path.join(OUT_DIR, "perturbation_robustness.csv"))

    # 画图
    fig, ax = plt.subplots(figsize=(12, 7), dpi=300)
    colors = plt.cm.tab20(np.linspace(0, 1, len(results)))
    for i, (mod, aucs) in enumerate(results.items()):
        ax.plot([r*100 for r in PERTURB_RATIOS], aucs, 'o-',
                label=MOD_NAMES[mod], color=colors[i], linewidth=1.8, markersize=5)
    ax.set_xlabel('Nucleotide Perturbation Ratio (%)', fontsize=13, fontweight='bold')
    ax.set_ylabel('AUC', fontsize=13, fontweight='bold')
    ax.set_xticks([r*100 for r in PERTURB_RATIOS])
    ax.legend(fontsize=9, ncol=2, loc='lower left')
    ax.grid(alpha=0.3)
    ax.set_ylim(0.4, 1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "FigS6_Perturbation_Robustness.pdf"), format='pdf')
    plt.savefig(os.path.join(OUT_DIR, "FigS6_Perturbation_Robustness.png"), dpi=600)
    plt.close()
    print(f"\n✅ FigS6 已保存到 {OUT_DIR}")


if __name__ == "__main__":
    print(f"Device: {device}")
    run()

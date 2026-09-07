#!/usr/bin/env python
# coding: utf-8
"""
Step 3: 评估重训后的5fold模型（独立测试集+小鼠集+5fold CV）
运行: python evaluate_5fold_ensemble_clean.py
输出: summary_tables/5Fold_Ensemble_Reports_Clean/
"""
import os, json, gc
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, recall_score
from transformers import AutoTokenizer
from utils import read_fasta, matrix2
from data_utils import CNNDataset
from models import DNABERT2Classifier, CustomModel, GatedFusionNet
from train_eval import extract_bert_features

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
BATCH_SIZE = 32
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")
REPORT_DIR = os.path.join(PROJECT_DIR, "summary_tables", "5Fold_Ensemble_Reports_Clean")
os.makedirs(REPORT_DIR, exist_ok=True)


def prepare_test_data(data_path, is_csv=False):
    if is_csv:
        df = pd.read_csv(data_path)
        labels = 1 - df['label'].values.astype(int)
        seq_cols = df.columns[:-1]
        seqs = ["".join([str(x) for x in row]).upper().replace('U','T') for row in df[seq_cols].values]
        return pd.DataFrame({'sequence': seqs, 'label': labels})
    else:
        df = read_fasta(data_path)
        df['sequence'] = df['sequence'].apply(lambda x: str(x).upper().replace('U','T'))
        return df


def eval_cv_mean_sd(name, all_df, best_params, cv_dir, report_path):
    print(f"  5fold CV: {name}", flush=True)
    X, y = all_df['sequence'].values, all_df['label'].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    md = {'acc':[],'auc':[],'mcc':[],'f1':[],'sn':[],'sp':[]}
    for fold, (_, val_idx) in enumerate(skf.split(X, y), 1):
        val_data = all_df.iloc[val_idx].reset_index(drop=True)
        fold_dir = os.path.join(cv_dir, f"fold_{fold}")
        if not os.path.exists(fold_dir): return
        tok = AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"), trust_remote_code=True, local_files_only=True)
        cnn = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(device)
        cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"), map_location=device)); cnn.eval()
        fus = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768, hidden_dim=best_params["fusion_hidden_dim"]).to(device)
        fus.load_state_dict(torch.load(os.path.join(fold_dir,"fusion.pt"), map_location=device)); fus.eval()
        tmp = DNABERT2Classifier(MODEL_NAME)
        bf = extract_bert_features(tmp, os.path.join(fold_dir,"bert"), tok, val_data, batch_size=BATCH_SIZE, device=device)
        del tmp
        ld = DataLoader(CNNDataset(val_data), batch_size=BATCH_SIZE, shuffle=False)
        cf=[]
        with torch.no_grad():
            for d,_ in ld:
                inp=tuple([x.permute(0,2,1).to(device) for x in d])
                cf.append(cnn(*inp,extract_feature=True))
        cf=np.concatenate([t.cpu().numpy() for t in cf]) if cf else np.array([])
        tl=val_data['label'].values.astype(int)
        with torch.no_grad():
            p=fus(torch.tensor(cf,dtype=torch.float32).to(device), torch.tensor(bf,dtype=torch.float32).to(device)).cpu().numpy().squeeze()
            if p.ndim==0: p=np.expand_dims(p,0)
        pl=(p>0.5).astype(int)
        md['acc'].append(accuracy_score(tl,pl)); md['auc'].append(roc_auc_score(tl,p))
        md['mcc'].append(matthews_corrcoef(tl,pl)); md['f1'].append(f1_score(tl,pl))
        md['sn'].append(recall_score(tl,pl))
        try: tn,fp,fn,tp=confusion_matrix(tl,pl).ravel()
        except: tn,fp,fn,tp=0,0,0,0
        md['sp'].append(tn/(tn+fp) if tn+fp else 0)
        del cnn,fus,tok,bf,cf; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    r=f"--- {name} ---\n"
    for k,n in [('acc','Accuracy'),('auc','AUC'),('mcc','MCC'),('f1','F1-Score'),('sn','Sn (TPR)'),('sp','Sp (TNR)')]:
        r+=f"{n:<9}: {np.mean(md[k]):.4f} ± {np.std(md[k]):.4f}\n"
    print(r, flush=True)
    with open(report_path,"a",encoding="utf-8") as f: f.write(r+"\n")


def eval_ensemble(name, df, best_params, cv_dir, report_path):
    print(f"  Ensemble: {name}", flush=True)
    tl=df['label'].values.astype(int); allp=[]
    for fold in range(1,6):
        fold_dir=os.path.join(cv_dir,f"fold_{fold}")
        if not os.path.exists(fold_dir): return
        tok=AutoTokenizer.from_pretrained(os.path.join(fold_dir,"bert"),trust_remote_code=True,local_files_only=True)
        cnn=CustomModel(cnn_out_dim=best_params["cnn_out_dim"],dropout_rate=best_params["cnn_dropout"]).to(device)
        cnn.load_state_dict(torch.load(os.path.join(fold_dir,"cnn.pt"),map_location=device)); cnn.eval()
        fus=GatedFusionNet(cnn_dim=best_params["cnn_out_dim"],bert_dim=768,hidden_dim=best_params["fusion_hidden_dim"]).to(device)
        fus.load_state_dict(torch.load(os.path.join(fold_dir,"fusion.pt"),map_location=device)); fus.eval()
        tmp=DNABERT2Classifier(MODEL_NAME)
        bf=extract_bert_features(tmp,os.path.join(fold_dir,"bert"),tok,df,batch_size=BATCH_SIZE,device=device); del tmp
        ld=DataLoader(CNNDataset(df),batch_size=BATCH_SIZE,shuffle=False); cf=[]
        with torch.no_grad():
            for d,_ in ld:
                inp=tuple([x.permute(0,2,1).to(device) for x in d])
                cf.append(cnn(*inp,extract_feature=True))
        cf=np.concatenate([t.cpu().numpy() for t in cf]) if cf else np.array([])
        with torch.no_grad():
            p=fus(torch.tensor(cf,dtype=torch.float32).to(device),torch.tensor(bf,dtype=torch.float32).to(device)).cpu().numpy().squeeze()
            if p.ndim==0: p=np.expand_dims(p,0)
            allp.append(p)
        del cnn,fus,tok,bf,cf; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    ep=np.mean(allp,axis=0); el=(ep>0.5).astype(int)
    try: matrix2(el,tl,ep)
    except: pass
    acc=accuracy_score(tl,el); auc=roc_auc_score(tl,ep); mcc=matthews_corrcoef(tl,el)
    f1=f1_score(tl,el); sn=recall_score(tl,el)
    try: tn,fp,fn,tp=confusion_matrix(tl,el).ravel()
    except: tn,fp,fn,tp=0,0,0,0
    sp=tn/(tn+fp) if tn+fp else 0
    r=f"--- {name} ---\nAccuracy : {acc:.4f}\nAUC      : {auc:.4f}\nMCC      : {mcc:.4f}\nF1-Score : {f1:.4f}\nSn (TPR) : {sn:.4f}\nSp (TNR) : {sp:.4f}\n\n"
    print(r, flush=True)
    with open(report_path,"a",encoding="utf-8") as f: f.write(r)


def process_mod(mod):
    print(f"\n{'='*50}\n{mod}\n{'='*50}", flush=True)
    cv_dir=os.path.join(PROJECT_DIR,f"results/5fold_cv_clean/{mod}")
    params_path=os.path.join(PROJECT_DIR,f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")
    report_path=os.path.join(REPORT_DIR,f"{mod}_5Fold_Ensemble_Report.txt")
    if not os.path.exists(params_path) or not os.path.exists(cv_dir):
        print("  跳过: 模型或参数不存在"); return
    bp=json.load(open(params_path))
    with open(report_path,"w",encoding="utf-8") as f: f.write(f"=== {mod} CLEAN 5Fold Ensemble ===\n\n")
    # 5fold CV (用干净FASTA)
    fasta=os.path.join(PROJECT_DIR,f"dataset/CD-fasta/CD-HIT-EST_clean/{mod}.fasta")
    if os.path.exists(fasta):
        eval_cv_mean_sd("5-Fold CV (clean data)", prepare_test_data(fasta), bp, cv_dir, report_path)
    # 独立测试集
    csv=os.path.join(PROJECT_DIR,f"dataset/independentdata/{mod}_101nt_test_set.csv")
    if os.path.exists(csv):
        eval_ensemble("Independent Test (5Fold Ensemble)", prepare_test_data(csv,is_csv=True), bp, cv_dir, report_path)
    # 小鼠
    bm=mod[1:] if mod.startswith('h') else mod
    mouse=os.path.join(PROJECT_DIR,f"dataset/CD-fasta/CD-HIT-EST-2D_fasta_of_mouse_test_sets/{bm}.fasta")
    if os.path.exists(mouse):
        eval_ensemble("Mouse Cross-species (5Fold Ensemble)", prepare_test_data(mouse), bp, cv_dir, report_path)


if __name__=="__main__":
    print(f"Device={device} BS={BATCH_SIZE}", flush=True)
    for m in MOD_TYPES: process_mod(m)
    print(f"\nDone: {REPORT_DIR}", flush=True)

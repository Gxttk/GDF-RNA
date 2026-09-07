#!/usr/bin/env python
# coding: utf-8
"""
Step 4: 汇总重训后的评估报告为3张CSV表
运行: python collect_5fold_reports_clean.py
输出: summary_tables/5Fold_Summary_Tables_Clean/
"""
import os, re
import pandas as pd
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "summary_tables", "5Fold_Ensemble_Reports_Clean")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "summary_tables", "5Fold_Summary_Tables_Clean")
os.makedirs(OUTPUT_DIR, exist_ok=True)

METRICS = ['Accuracy', 'MCC', 'Sn (TPR)', 'Sp (TNR)', 'F1-Score', 'AUC']
MOD_ORDER = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
CLEAN = {'hm6A':'m6A','hm5C':'m5C','hAm':'Am','hCm':'Cm','hGm':'Gm','hTm':'Tm',
         'hm5U':'m5U','hm1A':'m1A','hm6Am':'m6Am','hm7G':'m7G','AtoI':'AtoI','hPsi':'hPsi'}
pat = re.compile(r"([A-Za-z1-9\-\s\(\)]+)\s*:\s*(.*)")

def parse(fp):
    with open(fp, encoding='utf-8') as f: content = f.read()
    blocks = re.split(r"---\s*(.*?)\s*---", content)
    out = {}
    for i in range(1, len(blocks), 2):
        name = blocks[i].strip()
        md = {}
        for line in blocks[i+1].strip().split('\n'):
            m = pat.search(line)
            if m: md[m.group(1).strip()] = m.group(2).strip()
        out[name] = md
    return out

print(f"从 {RESULTS_DIR} 收集报告...")
val, indep, mouse = [], [], []
if not os.path.exists(RESULTS_DIR):
    print("错误: 报告目录不存在，请先运行evaluate_5fold_ensemble_clean.py"); exit()

for fn in sorted(os.listdir(RESULTS_DIR)):
    if not fn.endswith("_5Fold_Ensemble_Report.txt"): continue
    mod = fn.replace("_5Fold_Ensemble_Report.txt","")
    print(f"  {mod}")
    for name, metrics in parse(os.path.join(RESULTS_DIR, fn)).items():
        row = {'Mod_Type': mod}
        for m in METRICS: row[m] = metrics.get(m, np.nan)
        if "CV" in name or "验证" in name: val.append(row)
        elif "Mouse" in name or "跨物种" in name: mouse.append(row)
        elif "Independent" in name or "独立" in name: indep.append(row)

def save(records, fn):
    if not records: return
    df = pd.DataFrame(records)
    for mod in MOD_ORDER:
        if mod not in df['Mod_Type'].values:
            df = pd.concat([df, pd.DataFrame([{'Mod_Type':mod, **{m:np.nan for m in METRICS}}])], ignore_index=True)
    df = df[['Mod_Type']+METRICS].set_index('Mod_Type').T
    df = df[[c for c in MOD_ORDER if c in df.columns]]
    df.rename(columns=CLEAN, inplace=True)
    df.reset_index(inplace=True); df.rename(columns={'index':'Metrics'}, inplace=True)
    df.to_csv(os.path.join(OUTPUT_DIR, fn), index=False, encoding='utf-8-sig')
    print(f"  ✓ {fn}")

save(val, "Summary_5Fold_OOF_Validation_Set.csv")
save(indep, "Summary_5Fold_Ensemble_Independent_Set.csv")
save(mouse, "Summary_5Fold_Ensemble_Mouse_Set.csv")
print(f"\n完成: {OUTPUT_DIR}")

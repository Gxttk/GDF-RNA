#!/usr/bin/env python
# coding: utf-8
import os, sys
# ---- auto-fixed paths ----
_script_dir = os.path.dirname(os.path.abspath(__file__))
_cur = _script_dir
for _ in range(5):
    if os.path.isdir(os.path.join(_cur, 'gdf_rna')):
        REPO_ROOT = _cur
        break
    _cur = os.path.dirname(_cur)
else:
    REPO_ROOT = os.path.dirname(_script_dir)
sys.path.insert(0, REPO_ROOT)
MODEL_NAME = "zhihan1996/DNABERT-2-117M"
# -------------------------

"""
从 STREME v2 结果提取 Top1 基序 PWM，用 logomaker + matplotlib 生成统一风格 Logo。
与 ISM 图的字体/配色/格式完全一致，矢量 PDF 输出。
"""
import os, sys, time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'Arial'
import matplotlib.pyplot as plt
import logomaker

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
STREME_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability",
                          "STREME_Analysis", "streme_v2")
OUT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability",
                       "STREME_Analysis", "motif_logos")
os.makedirs(OUT_DIR, exist_ok=True)

MOD_ORDER = [
    ('hm6A','m6A'),('hm5C','m5C'),('hAm','Am'),('hCm','Cm'),
    ('hGm','Gm'),('hTm','Tm'),('hm5U','m5U'),('hm1A','m1A'),
    ('hm6Am','m6Am'),('hm7G','m7G'),('AtoI','AtoI'),('hPsi','Psi'),
]

# WebLogo Classic (NA) 配色: A=绿 C=蓝 G=橙 T=红
COLORS = {'A': '#109648', 'C': '#255C99', 'G': '#FFB300', 'T': '#D62828'}

def extract_top_motif(xml_path):
    tree = ET.parse(xml_path)
    motif = tree.getroot().find('.//motif')
    if motif is None:
        return None, None, None
    mid = motif.get('id', '')
    width = int(motif.get('width', 0))
    evalue = float(motif.get('test_evalue', 1.0))
    pwm = []
    for pos in motif.findall('pos'):
        pwm.append([float(pos.get(b, 0)) for b in 'ACGT'])
    return mid, evalue, np.array(pwm)

def draw_logo(pwm, mod_name, motif_id, evalue, out_path):
    """用 logomaker 绘制单个 motif logo，矢量 PDF。"""
    n_cols = pwm.shape[0]
    df = pd.DataFrame(pwm, columns=['A', 'C', 'G', 'T'])
    df.index = np.arange(1, n_cols + 1)

    # 信息含量 = log2(4) + Σ p*log2(p)
    ic = np.array([2.0 + np.sum(p * np.log2(p + 1e-10)) for p in pwm])
    df_weighted = df * ic[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(max(3, n_cols * 0.5), 1.8), dpi=300)
    logo = logomaker.Logo(df_weighted, ax=ax, color_scheme=COLORS)

    # 样式 — 与 WebLogo 官网输出保持一致
    ax.set_ylim(0, max(2.05, ic.max() * 1.12))
    ax.set_ylabel('bits', fontsize=10, fontfamily='Arial')
    ax.set_xlabel('', fontsize=1)  # 去掉 x 轴标签 (WebLogo 风格)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(range(0, n_cols), fontsize=9)
    # Y 轴: 与 WebLogo 官网一致 — 大刻度 0/1/2 标数字, 中间小竖线不标
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_yticklabels(['0.0', '', '1.0', '', '2.0'], fontsize=8)
    ax.tick_params(axis='y', which='major', length=4, labelsize=8)
    # 把 0.5/1.5 设为 minor ticks (短竖线)
    from matplotlib.ticker import FixedLocator
    ax.yaxis.set_minor_locator(FixedLocator([0.5, 1.5]))
    ax.tick_params(axis='y', which='minor', length=2)

    # 标题 (修饰名 + motif)
    motif_cons = motif_id.split("-", 1)[1] if "-" in motif_id else motif_id
    ax.set_title(f'{mod_name}  {motif_cons}', fontsize=11, fontweight='bold',
                 fontfamily='Arial', loc='left', pad=8)

    # E-value 框
    ax.text(0.99, -0.38, f'E = {evalue:.1e}', transform=ax.transAxes,
            fontsize=8, fontfamily='Arial', ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.8),
            clip_on=False)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)

def main():
    print("从 STREME PWM 生成统一风格 Logo (logomaker)...")
    for mod_key, mod_name in MOD_ORDER:
        xml_path = os.path.join(STREME_DIR, f"{mod_key}_31bp", "streme.xml")
        if not os.path.exists(xml_path):
            print(f"  [SKIP] {mod_name}: XML not found")
            continue

        mid, evalue, pwm = extract_top_motif(xml_path)
        if pwm is None:
            print(f"  [SKIP] {mod_name}: no motif")
            continue

        out_path = os.path.join(OUT_DIR, f"{mod_name}_STREME_Top1_motif.pdf")
        draw_logo(pwm, mod_name, mid, evalue, out_path)
        print(f"  [{mod_name}] {mid.split('-',1)[1]}  w={pwm.shape[0]}  E={evalue:.1e}  →  {os.path.basename(out_path)}")

    print(f"\nDone! 输出: {OUT_DIR}")

if __name__ == "__main__":
    main()

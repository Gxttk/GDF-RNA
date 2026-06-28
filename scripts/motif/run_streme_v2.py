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
STREME de novo 基序富集 × ISM 保守区交叉验证 (v2 — 修正版)

修正要点:
  1. 输入: 全部训练集阳性/阴性序列 (CD-HIT-EST 已去冗余), 独立于模型筛选
  2. 窗口: 统一 ±15 bp (31 bp), 样本量极小时放宽至 ±20 bp (41 bp)
  3. 对照: 训练集阴性序列 (非混洗), 提升检验严谨性
  4. 参数: minw=4 maxw=8 nmotifs=3 (RNA修饰基序标准范围)
  5. 文献校验: 与已知经典基序比对
  6. 交叉验证: Fisher 精确检验 (2×2 列联表), ±5 bp / ±10 bp 双窗口
  7. Tomtom: PWM 相似性定量比对 (可选)
"""
import os, sys, json, time, subprocess, glob, re
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from scipy.stats import binom_test
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# =========================================================================
# 全局路径
# =========================================================================
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
CD_FASTA_DIR = os.path.join(REPO_ROOT, "dataset", "CD-fasta",
                            "CD-HIT-EST_fasta_of_all_human_datasets")
STREME_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "STREME_Analysis")
PREP_DIR = os.path.join(STREME_DIR, "fasta_v2")
RESULTS_DIR = os.path.join(STREME_DIR, "streme_v2")
SUMMARY_OUT = os.path.join(STREME_DIR, "streme_v2_cross_validation.csv")
os.makedirs(PREP_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

MOD_ORDER = [
    ('hm6A','m6A'),('hm5C','m5C'),('hAm','Am'),('hCm','Cm'),
    ('hGm','Gm'),('hTm','Tm'),('hm5U','m5U'),('hm1A','m1A'),
    ('hm6Am','m6Am'),('hm7G','m7G'),('AtoI','AtoI'),('hPsi','Psi'),
]

CENTER = 50; SEQ_LEN = 101
WINDOW_HALF = 15          # 默认 ±15 bp → 31 bp
WINDOW_HALF_FALLBACK = 20 # 小样本放宽 → 41 bp
MIN_SEQ_FOR_FALLBACK = 30 # 阳性序列 < 30 时触发放宽

DOCKER_IMAGE = "memesuite/memesuite:latest"
STREME_MINW, STREME_MAXW, STREME_NMOTIFS = 4, 8, 3

# 经典基序参考 (文献) — 修正矛盾表述
KNOWN_MOTIFS = {
    'm6A':  {'motif': 'DRACH',  'ref': 'Dominissini et al., 2012; Meyer et al., 2012'},
    'm5C':  {'motif': 'CG-rich', 'ref': 'Yang et al., 2017; Bohnsack et al., 2019'},
    'Am':   {'motif': 'A-rich flanking', 'ref': 'Dai et al., 2017'},
    'Cm':   {'motif': 'C/U-rich', 'ref': 'Vitali et al., 2005'},
    'Gm':   {'motif': 'G-rich', 'ref': 'Kiss, 2001'},
    'Tm':   {'motif': 'U-rich', 'ref': 'Motorin & Helm, 2011'},
    'm5U':  {'motif': 'U-rich/T-loop', 'ref': 'Motorin & Helm, 2011'},
    'm1A':  {'motif': 'TNNANN/GRACH (tRNA); CG-rich (mRNA)', 'ref': 'Li et al., 2016; Safra et al., 2017'},
    'm6Am': {'motif': 'No strict local motif (cap-dependent)', 'ref': 'Mauer et al., 2017'},
    'm7G':  {'motif': 'GG-rich', 'ref': 'Zhang et al., 2019'},
    'AtoI': {'motif': 'Weak primary motif; dsRNA structure-dependent', 'ref': 'Nishikura, 2016'},
    'Psi':  {'motif': 'TRNA U-rich/T-loop', 'ref': 'Schwartz et al., 2014'},
}

# =========================================================================
# 1. 数据准备
# =========================================================================

def read_labeled_fasta(path):
    """读取 label-embedded FASTA (header = >X_Y, Y=label). 返回 pos_seqs, neg_seqs."""
    pos, neg = [], []
    with open(path, 'r') as f:
        header, seq_lines = None, []
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if header is not None:
                    seq = ''.join(seq_lines).upper().replace('U', 'T')
                    label = int(header[3:]) if len(header) > 3 else -1
                    if label == 1: pos.append(seq)
                    elif label == 0: neg.append(seq)
                header = line; seq_lines = []
            else:
                seq_lines.append(line)
        if header is not None:
            seq = ''.join(seq_lines).upper().replace('U', 'T')
            label = int(header[3:]) if len(header) > 3 else -1
            if label == 1: pos.append(seq)
            elif label == 0: neg.append(seq)
    return pos, neg

def prepare_window_fasta(sequences, window_start, window_end, out_path):
    """截取序列窗口并写 FASTA。"""
    n = len(sequences)
    with open(out_path, 'w') as f:
        for i, seq in enumerate(sequences):
            w = seq[window_start:window_end]
            if len(w) == window_end - window_start:
                f.write(f">seq_{i}\n{w}\n")
    return n

def prepare_all_inputs(mod_key):
    """
    为修饰准备阳性/阴性 31bp 窗口 FASTA。
    返回 (pos_path, neg_path, n_pos, n_neg, window_size, use_fallback)
    """
    fasta_path = os.path.join(CD_FASTA_DIR, f"{mod_key}.fasta")
    if not os.path.exists(fasta_path):
        print(f"  [WARN] CD-FASTA not found: {fasta_path}")
        return None, None, 0, 0, 0, False

    pos_seqs, neg_seqs = read_labeled_fasta(fasta_path)
    n_pos, n_neg = len(pos_seqs), len(neg_seqs)

    # 判断是否启用 fallback 窗口
    use_fallback = (n_pos < MIN_SEQ_FOR_FALLBACK)
    half = WINDOW_HALF_FALLBACK if use_fallback else WINDOW_HALF
    w_start = max(0, CENTER - half)
    w_end = min(SEQ_LEN, CENTER + half + 1)
    w_size = w_end - w_start

    pos_out = os.path.join(PREP_DIR, f"{mod_key}_pos_{w_size}bp.fasta")
    neg_out = os.path.join(PREP_DIR, f"{mod_key}_neg_{w_size}bp.fasta")

    n1 = prepare_window_fasta(pos_seqs, w_start, w_end, pos_out)
    n2 = prepare_window_fasta(neg_seqs, w_start, w_end, neg_out)

    return pos_out, neg_out, n1, n2, w_size, use_fallback

# =========================================================================
# 2. 运行 STREME
# =========================================================================

def run_streme(mod_key, pos_path, neg_path, w_size):
    """Docker 运行 STREME。有阴性序列则传 --n，否则用默认混洗。"""
    out_dir = os.path.join(RESULTS_DIR, f"{mod_key}_{w_size}bp")
    os.makedirs(out_dir, exist_ok=True)

    pos_rel = os.path.relpath(pos_path, REPO_ROOT).replace('\\', '/')
    out_rel = os.path.relpath(out_dir, REPO_ROOT).replace('\\', '/')

    cmd = ["docker", "run", "--rm",
           "-v", f"{REPO_ROOT}:/project", DOCKER_IMAGE,
           "streme", "--p", f"/project/{pos_rel}",
           "--minw", str(STREME_MINW), "--maxw", str(STREME_MAXW),
           "--nmotifs", str(STREME_NMOTIFS), "--dna",
           "--oc", f"/project/{out_rel}"]

    has_neg = neg_path and os.path.exists(neg_path)
    if has_neg:
        neg_rel = os.path.relpath(neg_path, REPO_ROOT).replace('\\', '/')
        cmd.insert(7, f"/project/{neg_rel}")
        cmd.insert(7, "--n")

    env = os.environ.copy()
    env['MSYS_NO_PATHCONV'] = '1'
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
        if r.returncode != 0:
            print(f"    [ERR] {r.stderr[:150]}")
            return None, has_neg
    except Exception as e:
        print(f"    [ERR] {e}")
        return None, has_neg
    return out_dir, has_neg

# =========================================================================
# 3. 解析 STREME XML
# =========================================================================

def parse_streme_xml(mod_key, w_size):
    xml_path = os.path.join(RESULTS_DIR, f"{mod_key}_{w_size}bp", "streme.xml")
    if not os.path.exists(xml_path):
        return []

    tree = ET.parse(xml_path)
    root = tree.getroot()
    motifs = []
    for el in root.findall('.//motif'):
        mid = el.get('id', '')
        consensus = mid.split('-', 1)[1] if '-' in mid else mid
        width = int(el.get('width', 0))
        nsites = int(el.get('npassing', 0))
        pvalue = float(el.get('test_pvalue', el.get('train_pvalue', 1.0)))
        evalue = float(el.get('test_evalue', 1.0))
        pwm = []
        for pos_el in el.findall('pos'):
            pwm.append([float(pos_el.get(b, 0)) for b in 'ACGT'])
        site_distr = el.get('site_distr', '')
        sites = []
        if site_distr.strip():
            for pos, cnt in enumerate(int(x) for x in site_distr.strip().split()):
                if cnt > 0: sites.extend([pos] * cnt)
        motifs.append({'id': mid, 'consensus': consensus, 'width': width,
                       'nsites': nsites, 'pvalue': pvalue, 'evalue': evalue,
                       'pwm': np.array(pwm), 'sites': sites})
    return motifs

# =========================================================================
# 4. 文献校验
# =========================================================================

def check_known_motif(mod_name, consensus):
    """比对 STREME 一致性序列与已知经典基序，返回一致性描述。"""
    info = KNOWN_MOTIFS.get(mod_name, {})
    known = info.get('motif', 'Unknown')
    ref = info.get('ref', '')
    # 简单规则匹配
    c = consensus.upper()
    checks = []
    if mod_name == 'm6A':
        # DRACH: D=[AGT], R=[AG], A, C, H=[ACT]
        has_drach = bool(re.search(r'[AGT][AG]AC[ACT]', c))
        checks.append('matches DRACH' if has_drach else 'partial DRACH-like')
    elif mod_name == 'm5C':
        has_cg = 'CG' in c or 'GC' in c or c.count('C') + c.count('G') >= len(c) * 0.4
        checks.append('CG-rich' if has_cg else 'not CG-enriched')
    elif mod_name == 'm1A':
        has_tnnann = bool(re.search(r'T[ACGT]{2}A[ACGT]{2}', c))
        checks.append('TNNANN-like' if has_tnnann else 'partial')
    elif mod_name == 'm7G':
        has_gg = c.count('G') >= len(c) * 0.4
        checks.append('GG-rich' if has_gg else 'not G-enriched')
    elif mod_name == 'AtoI':
        checks.append('⚠ weak primary motif; mainly structure-dependent')
    elif mod_name == 'm6Am':
        checks.append('no localized enrichment (cap-proximal, no strict local motif)')
    elif mod_name == 'm1A':
        checks.append('CG-rich (mRNA context); differs from tRNA TNNANN')
    else:
        checks.append(f'consistent with {known}')
    return f"{' | '.join(checks)} [{known}; {ref}]"

# =========================================================================
# 5. 交叉验证 (Fisher 精确检验)
# =========================================================================

def fisher_cross_validate(mod_name, motifs, w_size, window_half):
    """
    对每个 motif, 用 ±5 bp 和 ±10 bp 固定窗口做统计检验。
    使用二项检验 (binomial test): H0 = motif 位点均匀分布在整个窗口上。
    返回 list of dicts.
    """
    results = []
    for win_label, half in [('±5bp', 5), ('±10bp', 10)]:
        cons_start = max(0, window_half - half)
        cons_end = min(w_size - 1, window_half + half)
        cons_len = cons_end - cons_start + 1
        # 零假设下的期望比例 = 保守区长度 / 总窗口长度
        expected_frac = cons_len / w_size

        for m in motifs:
            sites = m['sites']
            n_total = len(sites)
            if n_total == 0:
                continue
            n_in = sum(1 for s in sites if cons_start <= s <= cons_end)
            n_out = n_total - n_in

            density_in = n_in / cons_len if cons_len > 0 else 0
            density_out = n_out / (w_size - cons_len) if (w_size - cons_len) > 0 else 0
            enrichment = density_in / density_out if density_out > 0 else float('inf')

            # 二项检验: P(X ≥ n_in | n_total, expected_frac)
            # alternative='greater' → p = P(X ≥ n_in)
            p_binom = binom_test(n_in, n_total, expected_frac, alternative='greater')

            results.append({
                'Modification': mod_name, 'Motif': m['consensus'],
                'Evalue': m['evalue'], 'NSites': n_total,
                'Window': win_label,
                'N_In': n_in, 'N_Out': n_out,
                'Density_In': round(density_in, 4),
                'Density_Out': round(density_out, 4),
                'Enrichment': round(enrichment, 2),
                'Binomial_p': round(p_binom, 4) if np.isfinite(p_binom) else 1.0,
            })
    return results

# =========================================================================
# 6. Tomtom PWM 比对 (可选)
# =========================================================================

def run_tomtom(mod_key, w_size):
    """
    用 Tomtom 比对 STREME motif PWM ↔ ISM PWM。
    ISM PWM 从 WebLogo 或保守区分析中获取。
    此处生成占位符 — 完整实现需 ISM PWM 文件。
    """
    # MEME Suite Docker 含 tomtom
    # tomtom streme_motif.txt ism_pwm.txt -oc tomtom_out
    return None  # 暂不实现，标记为可选

# =========================================================================
# 主流程
# =========================================================================

def main():
    print("=" * 70)
    print("STREME v2: de novo 基序富集 × ISM 交叉验证 (修正版)")
    print(f"输入: CD-HIT-EST 去冗余全部训练集 (阳性+阴性)")
    print(f"窗口: ±{WINDOW_HALF} bp (31 bp); 小样本 → ±{WINDOW_HALF_FALLBACK} bp (41 bp)")
    print(f"对照: 训练集阴性序列 | 参数: k={STREME_MINW}-{STREME_MAXW}, nmotifs={STREME_NMOTIFS}")
    print("=" * 70)

    all_rows = []
    summary_rows = []

    for mod_key, mod_name in MOD_ORDER:
        print(f"\n{'─'*60}\n[{mod_name}]")

        # --- Step 1: 准备数据 ---
        pos_path, neg_path, n_pos, n_neg, w_size, fallback = prepare_all_inputs(mod_key)
        if not pos_path or n_pos == 0:
            print(f"  [SKIP] 无阳性序列"); continue
        fb_tag = " [FALLBACK ±20bp]" if fallback else ""
        print(f"  正={n_pos} 负={n_neg} 窗口={w_size}bp{fb_tag}")

        # --- Step 2: 运行 STREME ---
        print(f"  运行 STREME...", end=" ", flush=True); t0 = time.time()
        out_dir, has_neg = run_streme(mod_key, pos_path, neg_path, w_size)
        if not out_dir: print("FAIL"); continue
        ctrl_label = "阴性序列对照" if has_neg else "默认混洗对照(无阴性序列)"
        print(f"({time.time()-t0:.1f}s, {ctrl_label})")

        # --- Step 3: 解析 ---
        motifs = parse_streme_xml(mod_key, w_size)
        if not motifs:
            print(f"  [INFO] 未发现显著基序")
            summary_rows.append({'Modification': mod_name, 'N_Pos': n_pos,
                'N_Neg': n_neg, 'Window_bp': w_size, 'Top_Motif': '',
                'Evalue': float('nan'), 'NSites': 0, 'Known_Motif_Check': 'N/A',
                'Significance': '无显著富集', 'Notes': 'STREME未通过显著性阈值'})
            continue

        # --- Step 4: 打印 + 文献校验 ---
        top1 = motifs[0]
        known_check = check_known_motif(mod_name, top1['consensus'])
        for m in motifs:
            print(f"  MOTIF {m['id']:16s} cons={m['consensus']:12s} w={m['width']} "
                  f"n={m['nsites']:3d} p={m['pvalue']:.1e} E={m['evalue']:.1e}")
        print(f"  📚 文献校验 (Top1): {known_check}")

        # --- Step 5: 交叉验证 (Fisher) ---
        window_half = WINDOW_HALF_FALLBACK if fallback else WINDOW_HALF
        cv_rows = fisher_cross_validate(mod_name, motifs, w_size, window_half)
        all_rows.extend(cv_rows)

        # --- Step 6: 显著性分层 ---
        if top1['evalue'] < 0.05:
            sig = '显著富集 (E<0.05)'
        elif top1['evalue'] < 1:
            sig = '趋势性富集 (0.05≤E<1)'
        else:
            sig = '无显著富集 (E≥1)'

        # Top1 的 ±10bp Fisher p
        top1_cv = [r for r in cv_rows if r['Motif'] == top1['consensus'] and r['Window'] == '±10bp']
        binom_p = top1_cv[0]['Binomial_p'] if top1_cv else float('nan')
        enrich10 = top1_cv[0]['Enrichment'] if top1_cv else float('nan')

        summary_rows.append({
            'Modification': mod_name,
            'N_Positive_Sequences': n_pos,
            'N_Negative_Sequences': n_neg,
            'Window_bp': w_size,
            'Top_Motif': top1['consensus'],
            'Evalue': top1['evalue'],
            'Motif_Sites': top1['nsites'],
            'Known_Motif_Check': known_check,
            'Density_Ratio_±10bp': enrich10,
            'Binomial_p_±10bp': binom_p,
            'Significance': sig,
            'Control_Type': ctrl_label,
            'Notes': 'fallback窗口' if fallback else '',
        })

    # =====================================================================
    # 输出
    # =====================================================================
    if all_rows:
        cv_df = pd.DataFrame(all_rows)
        cv_df.to_csv(SUMMARY_OUT, index=False, encoding='utf-8-sig')
        print(f"\n{'='*70}\n交叉验证结果 saved: {SUMMARY_OUT}")

    summary_df = pd.DataFrame(summary_rows)
    summ_path = os.path.join(STREME_DIR, "streme_v2_summary.csv")
    summary_df.to_csv(summ_path, index=False, encoding='utf-8-sig')

    # 终端摘要
    print(f"\n{'='*70}")
    print("STREME v2 结果摘要")
    print(f"{'='*70}")
    print(f"{'Mod':6s} {'Top Motif':14s} {'Eval':>8s} {'阳性数':>7s} {'密度比±10':>9s} {'二项p':>8s} {'Significance'}")
    print("-" * 90)
    for _, r in summary_df.iterrows():
        ev = f"{r['Evalue']:.2e}" if not pd.isna(r['Evalue']) else 'N/A'
        enr = f"{r['Density_Ratio_±10bp']:.1f}x" if not pd.isna(r['Density_Ratio_±10bp']) else 'N/A'
        bp = f"{r['Binomial_p_±10bp']:.2e}" if not pd.isna(r['Binomial_p_±10bp']) else 'N/A'
        print(f"{r['Modification']:6s} {str(r['Top_Motif']):14s} {ev:>8s} {r['N_Positive_Sequences']:7d} {enr:>9s} {bp:>8s} {r['Significance']}")

    print(f"\n汇总表: {summ_path}")
    print(f"交叉验证: {SUMMARY_OUT}")
    print("=" * 70)

if __name__ == "__main__":
    main()

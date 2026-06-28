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
WebLogo 批量 PDF 生成器 (v2)
按用户指定的精确参数自动向 WebLogo 官网提交序列并下载 PDF。

参数设定:
  - 文件上传: 对应修饰的 top20pct FASTA (高置信序列)
  - Output Format: PDF (矢量)
  - Sequence type: DNA (序列含 T 非 U)
  - Units: bits (信息含量, Y 轴 0~2 bits)
  - First position number: -10 (截短版) / 1 (全长版)
  - Color scheme: Classic (NA)  (A=绿 C=蓝 G=橙 T=红)
  - Version fineprint: 取消 (去水印)
  - Download to local drive: 勾选
  - Title: XXX High-Confidence Consensus Motif
  - 其余参数: 默认

输出:
  WebLogo_PDF/
    main_figures/   ← 截短版 (-10~+10, 21bp), 正文用
    supplementary/  ← 全长版 (101nt), 补充材料
"""
import os
import sys
import time
import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# =========================================================================
# 全局配置
# =========================================================================
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
FASTA_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "WebLogo_FASTA")
OUTPUT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "WebLogo_PDF")
MAIN_DIR = os.path.join(OUTPUT_DIR, "main_figures")
SUPP_DIR = os.path.join(OUTPUT_DIR, "supplementary")
os.makedirs(MAIN_DIR, exist_ok=True)
os.makedirs(SUPP_DIR, exist_ok=True)

WEBLOGO_URL = "https://weblogo.threeplusone.com/create.cgi"

MOD_SITE = 50  # 修饰位点在 101nt 序列中的位置 (0-indexed)

MOD_TITLES = {
    'hm6A':  'm6A High-Confidence Consensus Motif',
    'hm5C':  'm5C High-Confidence Consensus Motif',
    'hAm':   'Am High-Confidence Consensus Motif',
    'hCm':   'Cm High-Confidence Consensus Motif',
    'hGm':   'Gm High-Confidence Consensus Motif',
    'hTm':   'Tm High-Confidence Consensus Motif',
    'hm5U':  'm5U High-Confidence Consensus Motif',
    'hm1A':  'm1A High-Confidence Consensus Motif',
    'hm6Am': 'm6Am High-Confidence Consensus Motif',
    'hm7G':  'm7G High-Confidence Consensus Motif',
    'AtoI':  'AtoI High-Confidence Consensus Motif',
    'hPsi':  'Psi High-Confidence Consensus Motif',
}

STRONG_CONSERVED = {'hm6A', 'hm5C', 'hm1A', 'hm7G', 'hm5U'}

# =========================================================================
# 工具函数
# =========================================================================
def crop_center_fasta(fasta_content, start_offset=-10, end_offset=10):
    """从全长 FASTA 中截取修饰位点周围区域 (-10 ~ +10 = 21bp)"""
    lines = fasta_content.strip().split('\n')
    new_lines = []
    for line in lines:
        if line.startswith('>'):
            new_lines.append(line)
        else:
            seq = line.strip()
            s = MOD_SITE + start_offset
            e = MOD_SITE + end_offset + 1
            new_lines.append(seq[s:e])
    return '\n'.join(new_lines)

def submit_weblogo(sequences_text, title, first_index):
    """
    向 WebLogo 官网提交表单，返回 PDF 二进制数据。
    所有参数严格按用户指定。
    """
    form_data = {
        # --- 序列数据 ---
        'sequences': sequences_text,

        # --- 用户指定参数 ---
        'logo_title': title,           # XXX High-Confidence Consensus Motif
        'format': 'pdf',               # Output Format: PDF
        'alphabet': 'alphabet_dna',    # Sequence type: DNA
        'unit_name': 'bits',           # Units: bits
        'first_index': str(first_index),  # -10 (截短版) / 1 (全长版)
        'color_scheme': 'color_classic',  # Color scheme: Classic (NA)
        'download': 'true',            # Download to local drive: 勾选

        # --- Version fineprint: 不发送该字段 = 不勾选 ---

        # --- 其余保持默认 ---
        'stack_width': 'medium',
        'stacks_per_line': '40',
        'ignore_lower_case': 'true',
        'scale_width': 'true',
        'show_errorbars': 'true',
        'show_xaxis': 'true',
        'show_yaxis': 'true',
        'yaxis_scale': 'auto',
        'yaxis_label': 'auto',
        'yaxis_tic_interval': '1.0',
    }

    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                WEBLOGO_URL,
                data=form_data,
                verify=False,
                timeout=90,
                allow_redirects=True,
            )
            if resp.status_code == 200 and len(resp.content) > 2000:
                if resp.content[:4] == b'%PDF':
                    return resp.content
                else:
                    # 可能返回了 HTML 错误页
                    text = resp.content[:200].decode('latin-1', errors='replace')
                    print(f"    [WARN] 服务器未返回 PDF (开头: {text[:80]}...)")
                    if attempt < max_retries - 1:
                        time.sleep(2)
            else:
                print(f"    [RETRY {attempt+1}] HTTP {resp.status_code}, size={len(resp.content)}")
                if attempt < max_retries - 1:
                    time.sleep(2)
        except requests.exceptions.RequestException as e:
            print(f"    [RETRY {attempt+1}] {e}")
            if attempt < max_retries - 1:
                time.sleep(3)

    return None

# =========================================================================
# 主流程
# =========================================================================
def main():
    print("=" * 60)
    print("WebLogo PDF 批量生成 v2")
    print("=" * 60)
    print(f"网站: {WEBLOGO_URL}")
    print(f"序列来源: top20pct (高门控权重)")
    print(f"参数: PDF | DNA | bits | Classic(NA) | 无水印")
    print("=" * 60)
    print()

    success = 0
    failed = []

    for mod_key, title in MOD_TITLES.items():
        fasta_path = os.path.join(FASTA_DIR, f"{mod_key}_top20pct.fasta")
        if not os.path.exists(fasta_path):
            print(f"[SKIP] {mod_key}: FASTA 文件不存在")
            failed.append(f"{mod_key}")
            continue

        with open(fasta_path, 'r', encoding='utf-8') as f:
            full_fasta = f.read()

        n_seq = sum(1 for l in full_fasta.split('\n') if l.startswith('>'))
        star = " [BODY]" if mod_key in STRONG_CONSERVED else ""
        print(f"[{mod_key}] {n_seq} seqs -> \"{title}\"")

        # ---- 版本 1: 全长 101nt (补充材料) ----
        # first_index=1, X轴从1开始, 修饰位点在 position 51
        print(f"  [Full 101nt] first_index=1 ...", end=" ")
        pdf = submit_weblogo(full_fasta, "", first_index=1)
        if pdf:
            path = os.path.join(SUPP_DIR, f"{mod_key}_WebLogo_full_101nt.pdf")
            with open(path, 'wb') as f:
                f.write(pdf)
            print(f"OK ({len(pdf)//1024} KB)")
            success += 1
        else:
            print("FAIL")
            failed.append(f"{mod_key}_full")
        time.sleep(1.5)

        # ---- 版本 2: 截短 -10~+10 (正文用) ----
        # first_index=-10, X轴显示 -10 ~ +10, 修饰位点=0
        center_fasta = crop_center_fasta(full_fasta)
        print(f"  [Center 21bp] first_index=-10 ...", end=" ")
        pdf = submit_weblogo(center_fasta, "", first_index=-10)
        if pdf:
            path = os.path.join(MAIN_DIR, f"{mod_key}_WebLogo_center_21bp.pdf")
            with open(path, 'wb') as f:
                f.write(pdf)
            print(f"OK ({len(pdf)//1024} KB){star}")
            success += 1
        else:
            print("FAIL")
            failed.append(f"{mod_key}_center")
        time.sleep(1.5)

    print()
    print("=" * 60)
    print(f"完成: {success}/24 个 PDF 生成成功")
    if failed:
        print(f"失败: {failed}")
    print(f"正文图 (截短): {MAIN_DIR}")
    print(f"补充材料 (全长): {SUPP_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()

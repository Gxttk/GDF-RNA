#!/usr/bin/env python
# coding: utf-8
"""
拼接完整的 Fig 5: interpretability_mutagenesis.pdf
布局: 3行 x 3列
  行1 (A): m6A DeepLIFT热图 | m6A ISM | m6A STREME motif
  行2 (B): m7G DeepLIFT热图 | m7G ISM | m7G STREME motif
  行3 (C): 12修饰全局ISM对比 (全宽)
"""
import os
import fitz  # PyMuPDF
from PIL import Image

PROJECT_DIR = r"D:\论文返修_20260824\04_项目代码与实验结果\GDF-RNA - F"
INTERP_DIR = os.path.join(PROJECT_DIR, "interpretability_output")
MOTIF_DIR = os.path.join(PROJECT_DIR, r"summary_tables\Interpretability\STREME_Analysis\motif_logos")
DST_DIR = r"D:\论文返修_20260824\02_论文修订稿\main_manuscript\figures"

def pdf_to_pil(pdf_path, zoom=2.0):
    """PDF第一页转PIL Image"""
    doc = fitz.open(pdf_path)
    page = doc[0]
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img

def load_img(path, zoom=2.0):
    """加载PNG或PDF"""
    if path.endswith('.pdf') and os.path.exists(path):
        return pdf_to_pil(path, zoom)
    elif path.endswith('.png') and os.path.exists(path):
        return Image.open(path).convert('RGB')
    # 尝试PDF
    pdf_path = path.replace('.png', '.pdf')
    if os.path.exists(pdf_path):
        return pdf_to_pil(pdf_path, zoom)
    return None

def resize_contain(img, target_w, target_h):
    """等比缩放后居中放到目标尺寸"""
    img.thumbnail((target_w, target_h), Image.LANCZOS)
    canvas = Image.new('RGB', (target_w, target_h), 'white')
    x = (target_w - img.width) // 2
    y = (target_h - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas

# 素材路径
panels = {
    'A_heatmap': os.path.join(INTERP_DIR, "hm6A_Heatmap_1.png"),
    'A_ism': os.path.join(INTERP_DIR, "hm6A_ISM_Impact.png"),
    'A_motif': os.path.join(MOTIF_DIR, "m6A_STREME_Top1_motif.pdf"),
    'B_heatmap': os.path.join(INTERP_DIR, "hm7G_Heatmap_1.png"),
    'B_ism': os.path.join(INTERP_DIR, "hm7G_ISM_Impact.png"),
    'B_motif': os.path.join(MOTIF_DIR, "m7G_STREME_Top1_motif.pdf"),
    'C_global': os.path.join(INTERP_DIR, "Fig5C_Global_ISM.png"),
}

# 加载
imgs = {}
for k, v in panels.items():
    img = load_img(v)
    if img:
        imgs[k] = img
        print(f"  加载 {k}: {img.size}")
    else:
        print(f"  缺失 {k}: {v}")

# 布局参数
COL_W = 700
ROW_H = 350
GAP = 15
total_w = COL_W * 3 + GAP * 2
total_h = ROW_H * 3 + GAP * 2

canvas = Image.new('RGB', (total_w, total_h), 'white')

# 行1: m6A
y = 0
for col, key in enumerate(['A_heatmap', 'A_ism', 'A_motif']):
    if key in imgs:
        x = col * (COL_W + GAP)
        canvas.paste(resize_contain(imgs[key], COL_W, ROW_H), (x, y))

# 行2: m7G
y = ROW_H + GAP
for col, key in enumerate(['B_heatmap', 'B_ism', 'B_motif']):
    if key in imgs:
        x = col * (COL_W + GAP)
        canvas.paste(resize_contain(imgs[key], COL_W, ROW_H), (x, y))

# 行3: 全局ISM (全宽)
y = (ROW_H + GAP) * 2
if 'C_global' in imgs:
    canvas.paste(resize_contain(imgs['C_global'], total_w, ROW_H), (0, y))

out_png = os.path.join(DST_DIR, "interpretability_mutagenesis.png")
out_pdf = os.path.join(DST_DIR, "interpretability_mutagenesis.pdf")
canvas.save(out_png, dpi=(300, 300))
canvas.save(out_pdf, "PDF", resolution=300)
print(f"\nFig 5 已保存: {out_pdf}")
print(f"尺寸: {canvas.size}")

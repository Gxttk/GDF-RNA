#!/usr/bin/env python
# coding: utf-8
"""
Step 1: 从训练FASTA中移除独立测试集序列，生成干净训练数据
运行: python prepare_clean_data.py
"""
import os, csv

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']

FASTA_DIR = os.path.join(PROJECT_DIR, "dataset", "CD-fasta", "CD-HIT-EST_fasta_of_all_human_datasets")
TEST_DIR = os.path.join(PROJECT_DIR, "dataset", "independentdata")
OUT_DIR = os.path.join(PROJECT_DIR, "dataset", "CD-fasta", "CD-HIT-EST_clean")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("Step 1: 清理训练数据（移除独立测试集序列）")
print("=" * 60)

total_removed = 0
for mod in MOD_TYPES:
    fasta_path = os.path.join(FASTA_DIR, f"{mod}.fasta")
    test_path = os.path.join(TEST_DIR, f"{mod}_101nt_test_set.csv")
    out_path = os.path.join(OUT_DIR, f"{mod}.fasta")

    if not os.path.exists(fasta_path) or not os.path.exists(test_path):
        print(f"  跳过 {mod}: 文件不存在")
        continue

    # 加载测试集序列
    test_seqs = set()
    with open(test_path) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            seq = ''.join(row[:-1]).upper().replace('U', 'T')
            test_seqs.add(seq)

    # 读取FASTA，过滤掉测试集序列（保留原始header格式 >0_label）
    kept = []
    removed = 0
    label = None
    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                label = line
            elif line:
                seq = line.upper()
                if seq in test_seqs:
                    removed += 1
                else:
                    kept.append((label, seq))

    # 写入干净FASTA（保留原始header，不重新编号）
    with open(out_path, 'w') as f:
        for lab, seq in kept:
            f.write(f"{lab}\n{seq}\n")

    total_removed += removed
    print(f"  {mod}: 原始 {len(kept)+removed} → 干净 {len(kept)} (移除 {removed})")

    # 验证：干净FASTA中不应包含测试集序列
    clean_seqs = set(s for _, s in kept)
    overlap = len(clean_seqs & test_seqs)
    if overlap > 0:
        print(f"    ⚠️ 警告: 仍有 {overlap} 个测试序列残留！")
    else:
        print(f"    ✓ 验证通过: 无测试序列残留")

print(f"\n总计移除 {total_removed} 个测试序列")
print(f"干净FASTA保存到: {OUT_DIR}")
print("=" * 60)

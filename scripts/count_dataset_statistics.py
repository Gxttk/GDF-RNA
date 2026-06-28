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

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from gdf_rna.utils import read_fasta

# =========================================================================
# 📂 1. 路径与全局配置
# =========================================================================FASTA_BASE_DIR = os.path.join(REPO_ROOT, r"dataset\CD-fasta\CD-HIT-EST_fasta_of_all_human_datasets")
OUTPUT_DIR = os.path.join(REPO_ROOT, "summary_tables")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 所有的修饰类型
MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]

# 图例展示的干净名称映射
CLEAN_MOD_NAMES = {
    'hm6A': 'm6A', 'hm5C': 'm5C', 'hAm': 'Am', 'hCm': 'Cm',
    'hGm': 'Gm', 'hTm': 'Tm', 'hm5U': 'm5U', 'hm1A': 'm1A',
    'hm6Am': 'm6Am', 'hm7G': 'm7G', 'AtoI': 'AtoI', 'hPsi': 'hPsi'
}

RANDOM_SEED = 42

FASTA_BASE_DIR = os.path.join(REPO_ROOT, "dataset", "training")

# =========================================================================
# 🚀 2. 核心统计逻辑
# =========================================================================
print("🔍 正在扫描原始 FASTA 文件并统计数据量...\n")

statistics_records = []

for mod_type in MOD_TYPES:
    fasta_path = os.path.join(FASTA_BASE_DIR, f"{mod_type}.fasta")

    if not os.path.exists(fasta_path):
        print(f"  ⚠️ 跳过 [{mod_type}]: 找不到 FASTA 文件 -> {fasta_path}")
        continue

    # 1. 读取全局数据
    all_data = read_fasta(fasta_path)

    # 2. 模拟真实训练时的精准切分 (8:2 分层抽样)
    train_data, val_data = train_test_split(
        all_data,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=all_data['label']
    )

    # 3. 统计各部分的正负样本数量
    total_pos = sum(all_data['label'] == 1)
    total_neg = sum(all_data['label'] == 0)

    train_pos = sum(train_data['label'] == 1)
    train_neg = sum(train_data['label'] == 0)

    val_pos = sum(val_data['label'] == 1)
    val_neg = sum(val_data['label'] == 0)

    clean_name = CLEAN_MOD_NAMES.get(mod_type, mod_type)

    print(f"  ✅ [{clean_name}] 统计完成: 总数 {len(all_data)} (Train: {len(train_data)}, Val: {len(val_data)})")

    # 将统计结果存入字典
    statistics_records.append({
        'Modification': clean_name,
        'Total Samples': len(all_data),
        'Total Positive (+)': total_pos,
        'Total Negative (-)': total_neg,
        'Train Samples (80%)': len(train_data),
        'Train Positive (+)': train_pos,
        'Train Negative (-)': train_neg,
        'Validation Samples (20%)': len(val_data),
        'Validation Positive (+)': val_pos,
        'Validation Negative (-)': val_neg
    })

# =========================================================================
# 💾 3. 导出为 Excel 和 CSV
# =========================================================================
if statistics_records:
    df_stats = pd.DataFrame(statistics_records)

    # 设置输出路径
    excel_output_path = os.path.join(OUTPUT_DIR, "Dataset_Statistics_Table.xlsx")
    csv_output_path = os.path.join(OUTPUT_DIR, "Dataset_Statistics_Table.csv")

    # 保存为 Excel 格式 (.xlsx)
    try:
        df_stats.to_excel(excel_output_path, index=False)
        print(f"\n🎉 完美！Excel 数据统计表已保存至: {excel_output_path}")
    except ModuleNotFoundError:
        print("\n⚠️ 你的环境中没有安装 openpyxl 库，无法直接保存 xlsx 格式。")
        print("💡 已自动回退为您保存为 CSV 格式 (Excel 同样可以直接打开)。")

    # 同时也保存一份 CSV 格式作为双重备份 (带有 utf-8-sig 防止中文乱码)
    df_stats.to_csv(csv_output_path, index=False, encoding='utf-8-sig')
    print(f"🎉 备份 CSV 表格已保存至: {csv_output_path}")

else:
    print("\n❌ 未统计到任何数据，请检查数据集路径。")
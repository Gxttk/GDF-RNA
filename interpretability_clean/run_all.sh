#!/bin/bash
# 依次运行所有可解释性分析脚本
# 用法: bash run_all.sh
# 预计时间: 01约30min, 02约1-2h, 03约1-2h, 04约1h, 05约3-5h
# 总时间约6-10小时（取决于GPU）

set -e
cd "$(dirname "$0")"
cd ..

echo "========================================"
echo "  GDF-RNA Clean 可解释性分析"
echo "========================================"

echo ""
echo "[1/5] 梯度贡献图 (Fig 4)..."
python interpretability_clean/01_gradient_contribution.py

echo ""
echo "[2/5] DeepLIFT归因 (Fig 5/S2/S3)..."
python interpretability_clean/02_deeplift_attribution.py

echo ""
echo "[3/5] ISM突变分析 (Fig 5)..."
python interpretability_clean/03_ism_mutagenesis.py

echo ""
echo "[4/5] 5fold ROC曲线 (Fig S1)..."
python interpretability_clean/04_5fold_roc_curves.py

echo ""
echo "[5/5] 扰动鲁棒性 (Fig S6)..."
python interpretability_clean/05_perturbation_robustness.py

echo ""
echo "========================================"
echo "  全部完成！输出在 interpretability_output/"
echo "========================================"

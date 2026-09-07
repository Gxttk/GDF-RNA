# GDF-RNA Clean 可解释性分析脚本

基于 `results/5fold_cv_clean/` 下的重训模型，重新生成所有可解释性图。

## 脚本说明

| 脚本 | 对应图 | 内容 | 预计时间 |
|------|--------|------|----------|
| 01_gradient_contribution.py | Fig 4 | 12修饰 CNN vs BERT 梯度贡献对比 | ~30min |
| 02_deeplift_attribution.py | Fig 5, S2, S3 | m6A/m7G DeepLIFT+SmoothGrad 归因 | ~1-2h |
| 03_ism_mutagenesis.py | Fig 5 | m6A/m7G 逐位点突变影响分析 | ~1-2h |
| 04_5fold_roc_curves.py | Fig S1 | 12修饰 5fold ROC 曲线网格 | ~1h |
| 05_perturbation_robustness.py | Fig S6 | 12修饰 扰动鲁棒性分析 | ~3-5h |

## 运行方式

```bash
# 方式1：依次运行全部
bash interpretability_clean/run_all.sh

# 方式2：单独运行某个
python interpretability_clean/01_gradient_contribution.py
```

## 输出

所有图保存在项目根目录的 `interpretability_output/` 文件夹下：
- `Fig4_Gradient_Contribution.pdf/png`
- `{mod}_Average_Contribution.pdf/png` (m6A, m7G)
- `{mod}_Heatmap_{idx}.pdf/png`
- `{mod}_ISM_Impact.pdf/png`
- `FigS1_5Fold_ROC_Grid.pdf/png`
- `FigS6_Perturbation_Robustness.pdf/png`
- 中间数据 `.npy` / `.csv`

## 依赖

- 项目根目录下需有 `results/5fold_cv_clean/`（重训模型）
- `results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json`（超参）
- `dataset/CD-fasta/CD-HIT-EST_clean/`（clean数据）
- `dataset/independentdata/`（独立测试集）
- conda 环境 `mrm-bert-38`

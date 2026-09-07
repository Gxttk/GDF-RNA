# GDF-RNA: A Gated Dual-Feature Fusion Framework with LoRA-Adapted DNABERT-2 for Predicting 12 RNA Modification Types

**GDF-RNA** is a deep learning framework for predicting RNA modification sites from sequence. It integrates two complementary feature streams — a multi-branch residual 1D-CNN capturing local physicochemical motifs and DNABERT-2 (fine-tuned via Low-Rank Adaptation) capturing global semantic context — through a feature-wise gated fusion network.

## Key Features

- **Dual-branch architecture**: multi-branch residual CNN (one-hot, NCP, EIIP, ENAC encodings) + LoRA-adapted DNABERT-2 with learned feature-wise gating
- **12 RNA modifications**: m6A, m5C, Am, Cm, Gm, Tm, m5U, m1A, m6Am, m7G, AtoI, Pseudouridine
- **Parameter-efficient fine-tuning**: LoRA reduces trainable parameters while preserving pre-trained representations
- **Comprehensive ablation**: BERT-only, CNN-only, Concat-only, Frozen backbone, Full fine-tuning, and full GDF-RNA
- **Interpretability suite**: gradient attribution, DeepLIFT + SmoothGrad, in silico saturation mutagenesis (ISM), STREME de novo motif discovery
- **Statistical rigor**: bootstrap 95% confidence intervals, learned gate vs. fixed 0.5/0.5 fusion comparison
- **Cross-species generalization**: zero-shot validation on independent mouse datasets

## Installation

```bash
git clone https://github.com/Gxttk/GDF-RNA.git
cd GDF-RNA
pip install -r requirements.txt
```

DNABERT-2 weights are loaded from the local `DNABERT-2-local/` directory (see `DNABERT-2-local/README.md` for download instructions).

## Quick Start

### Prediction with pre-trained models

```python
from gdf_rna import models, utils, train_eval
```

See `example/01_predict.ipynb` for a complete walkthrough.

### Training from scratch

```bash
# 5-fold cross-validation on cleaned data
python retrain_5fold_clean.py

# Independent test set evaluation with bootstrap CI
python evaluate_5fold_ensemble_clean.py

# Frozen / Full fine-tuning ablation
python run_ablation_frozen_fullft.py

# BERT-only / CNN-only / Concat-only ablation
python run_ablation_variants_clean.py
```

### Interpretability analysis

```bash
# DeepLIFT, ISM, global ISM (see interpretability_clean/ for details)
cd interpretability_clean
run_all.bat   # Windows
# or: bash run_all.sh  # Linux
```

## Repository Structure

```
GDF-RNA/
├── models.py                    # DNABERT2Classifier, CustomModel, GatedFusionNet
├── data_utils.py                # Dataset classes, feature extraction
├── utils.py                     # FASTA I/O, evaluation metrics
├── train_eval.py                # Training loops for BERT, CNN, Fusion
├── prepare_clean_data.py        # CD-HIT-EST-2D homology filtering
├── retrain_5fold_clean.py       # 5-fold CV on cleaned data
├── evaluate_5fold_ensemble_clean.py  # Independent test evaluation
├── run_ablation_frozen_fullft.py     # Frozen / FullFT ablation
├── run_ablation_variants_clean.py    # BERT/CNN/Concat ablation
├── reevaluate_clean_models.py   # Bootstrap CI + gated vs fixed
├── interpretability_clean/      # DeepLIFT, ISM, global ISM scripts
├── DNABERT-2-local/             # Local DNABERT-2 weights
├── dataset/                     # Training FASTA + independent test CSVs
├── models/                      # Pre-trained 5-fold weights
├── results/                     # Ablation and evaluation results
├── summary_tables/              # Performance metrics (CSV)
└── example/                     # Jupyter notebooks
```

## Supported Modifications

| Modification | Key | 5-Fold CV AUC | Independent Test AUC |
|-------------|-----|---------------|---------------------|
| N6-methyladenosine | m6A | 0.906 | 0.886 |
| 5-methylcytosine | m5C | 0.934 | 0.964 |
| 2'-O-methyladenosine | Am | 0.963 | 0.958 |
| 2'-O-methylcytidine | Cm | 0.956 | 0.973 |
| 2'-O-methylguanosine | Gm | 0.970 | 0.962 |
| 2'-O-methyluridine | Tm | 0.931 | 0.980 |
| 5-methyluridine | m5U | 0.969 | 0.994 |
| N1-methyladenosine | m1A | 0.956 | 0.961 |
| N6,2'-O-dimethyladenosine | m6Am | 0.949 | 0.964 |
| 7-methylguanosine | m7G | 0.765 | 0.788 |
| Adenosine-to-Inosine | AtoI | 0.835 | 0.868 |
| Pseudouridine | Psi | 0.866 | 0.848 |

## Data Processing

Training sequences were dereplicated using CD-HIT-EST at 90% sequence identity. To ensure strict independence between training and test sets, CD-HIT-EST-2D was additionally applied to remove any training sequences exhibiting at least 90% identity to independent test samples. Cross-species mouse sequences were similarly filtered against human training data.

## Hardware Requirements

- **Inference**: CPU or GPU (GPU recommended for batch processing)
- **Training**: NVIDIA GPU with >=8 GB VRAM recommended
- Training time: ~2-4 hours per modification on a single GPU

## Citation

If you use GDF-RNA in your research, please cite:

```
Gao X, Jia J, Hui C, Lin Y. GDF-RNA: A Gated Dual-Feature Fusion Framework
with LoRA-Adapted DNABERT-2 for Predicting 12 RNA Modification Types.
Journal of Computational Biology (submitted).
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

The DNABERT-2 base model is licensed under Apache 2.0 by its original authors (Zhou et al., 2023).

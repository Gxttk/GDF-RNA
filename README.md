# GDF-RNA: Gated Dual-Feature Fusion for RNA Modification Prediction

**GDF-RNA** is a deep learning framework for predicting RNA modification sites from sequence. It integrates two complementary feature streams — a 1D-CNN capturing local nucleotide motifs and DNABERT-2 capturing global semantic context — through a gated fusion network.

## Key Features

- **Dual-branch architecture**: 1D-CNN (local motif) + DNABERT-2 (global context) with learned gating
- **12 RNA modifications**: m6A, m5C, Am, Cm, Gm, Tm, m5U, m1A, m6Am, m7G, A-to-I, Pseudouridine
- **High accuracy**: AUC > 0.96 on well-conserved modifications
- **Interpretability suite**: gradient attribution, DeepLIFT, gating analysis, in silico mutagenesis, STREME motif discovery
- **Cross-species generalization**: validated on mouse datasets

## Installation

```bash
git clone https://github.com/your-username/GDF-RNA.git
cd GDF-RNA
pip install -r requirements.txt
```

DNABERT-2 will be automatically downloaded from HuggingFace on first use.

## Quick Start

### Prediction with pre-trained models

```python
# See example/01_predict.ipynb for a complete walkthrough
from gdf_rna import models, utils, train_eval
```

Or run the notebook:

```bash
jupyter notebook example/01_predict.ipynb
```

### Training from scratch

```bash
jupyter notebook example/02_train_and_eval.ipynb
```

Or run the 5-fold CV script:

```bash
python scripts/train/run_5fold_cv.py
```

## Repository Structure

```
GDF-RNA/
├── gdf_rna/              # Core Python package
│   ├── models.py          # DNABERT2Classifier, CustomModel, GatedFusionNet
│   ├── data_utils.py      # Dataset classes, feature extraction
│   ├── utils.py           # FASTA I/O, evaluation metrics
│   └── train_eval.py      # Training loops for BERT, CNN, Fusion
├── scripts/               # Executable scripts
│   ├── train/             # Training pipelines
│   ├── evaluate/          # Model evaluation
│   ├── interpretability/  # Attribution & analysis
│   └── motif/             # Motif discovery
├── example/               # Jupyter notebooks
├── dataset/               # Training FASTA + independent test CSVs
├── models/                # Pre-trained weights (Git LFS)
│   ├── 5fold_cv/          # 5-fold cross-validation models
│   └── champion/          # Best hyperparameter models
└── summary_tables/        # Performance metrics (CSV)
```

## Supported Modifications

| Modification | Key | AUC (5-fold CV) |
|-------------|-----|-----------------|
| N6-methyladenosine | m6A | 0.906 |
| 5-methylcytosine | m5C | 0.932 |
| 2'-O-methyladenosine | Am | 0.967 |
| 2'-O-methylcytidine | Cm | 0.959 |
| 2'-O-methylguanosine | Gm | 0.968 |
| 2'-O-methyluridine | Tm | 0.936 |
| 5-methyluridine | m5U | 0.965 |
| N1-methyladenosine | m1A | 0.956 |
| N6,2'-O-dimethyladenosine | m6Am | 0.950 |
| 7-methylguanosine | m7G | 0.761 |
| Adenosine-to-Inosine | A-to-I | 0.836 |
| Pseudouridine | Psi | 0.857 |

## Hardware Requirements

- **Inference**: CPU or GPU (GPU recommended for batch processing)
- **Training**: NVIDIA GPU with >=8 GB VRAM recommended
- Training time: ~2-4 hours per modification on a single GPU

## Citation

If you use GDF-RNA in your research, please cite:

```
[Paper citation — to be added upon publication]
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

The DNABERT-2 base model is licensed under Apache 2.0 by its original authors (Zhou et al., 2023).

# GDF-RNA: Gated Dual-Feature Fusion for RNA Modification Prediction
#
# Core modules:
#   models      - DNABERT2Classifier, CustomModel (1D-CNN), GatedFusionNet
#   data_utils  - CNNDataset, GatedRemixDataset, get_feature
#   utils       - read_fasta, read_data, matrix2, evaluation metrics
#   train_eval  - train_lora_bert, extract_bert_features, train_and_eval_fusion

from .models import DNABERT2Classifier, CustomModel, GatedFusionNet
from .data_utils import CNNDataset, GatedRemixDataset, get_feature
from .utils import read_fasta, read_data, matrix2
from .train_eval import (
    train_lora_bert,
    extract_bert_features,
    train_and_extract_cnn,
    train_and_eval_fusion,
)

__version__ = "1.0.0"

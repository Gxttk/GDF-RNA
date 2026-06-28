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
import json
import torch
import numpy as np
import pandas as pd
import gc
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from gdf_rna.data_utils import CNNDataset
from gdf_rna.models import CustomModel, DNABERT2Classifier, GatedFusionNet
from gdf_rna.train_eval import extract_bert_featuresdevice = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

DATA_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Data")
PLOT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Interpretability", "Gating_Analysis")
os.makedirs(PLOT_DIR, exist_ok=True)

MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]

def batch_extract_raw_g():
    print("=" * 60)
    print(f"⚖️ 启动 [动态门控机制] 原始门控系数(g)批量截获引擎")
    print("=" * 60)

    for mod_type in MOD_TYPES:
        print(f"\n---> 正在截获修饰类型: {mod_type}")

        high_conf_csv = os.path.join(DATA_DIR, f"{mod_type}_high_conf_val_set.csv")
        best_model_dir = os.path.join(REPO_ROOT, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL")

        if not os.path.exists(high_conf_csv) or not os.path.exists(best_model_dir):
            print(f"  ⚠️ 跳过 {mod_type}: 找不到弹药库或模型。")
            continue

        df = pd.read_csv(high_conf_csv).head(2000).copy()

        with open(os.path.join(best_model_dir, "best_params.json"), "r") as f:
            best_params = json.load(f)

        tokenizer = AutoTokenizer.from_pretrained(os.path.join(best_model_dir, "bert"), trust_remote_code=True,
                                                  local_files_only=True)
        temp_bert = DNABERT2Classifier(MODEL_NAME)
        bert_feats = extract_bert_features(temp_bert, os.path.join(best_model_dir, "bert"), tokenizer, df,
                                           batch_size=64, device=device)
        target_bert_feats = torch.tensor(bert_feats, dtype=torch.float32).to(device)

        cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(
            device)
        cnn_model.load_state_dict(torch.load(os.path.join(best_model_dir, "cnn.pt"), map_location=device))
        cnn_model.eval()

        fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                      hidden_dim=best_params["fusion_hidden_dim"]).to(device)
        fusion_model.load_state_dict(torch.load(os.path.join(best_model_dir, "fusion.pt"), map_location=device))
        fusion_model.eval()

        loader = DataLoader(CNNDataset(df), batch_size=64, shuffle=False)
        captured_g_values = []

        def hook_fn(module, input, output):
            if isinstance(output, torch.Tensor) and output.dim() == 2:
                if (output >= 0.0).all() and (output <= 1.0).all():
                    if output.shape[1] > 1:
                        captured_g_values.append(output.mean(dim=1, keepdim=True).detach().cpu().numpy())
                    else:
                        captured_g_values.append(output.detach().cpu().numpy())

        hooks = []
        for name, module in fusion_model.named_modules():
            if isinstance(module, torch.nn.Sigmoid):
                hooks.append(module.register_forward_hook(hook_fn))

        start_idx = 0
        all_raw_g = []

        with torch.no_grad():
            for data, _ in loader:
                inputs = tuple([d.permute(0, 2, 1).to(device) for d in data])
                batch_len = inputs[0].shape[0]
                current_bert = target_bert_feats[start_idx: start_idx + batch_len]
                start_idx += batch_len

                captured_g_values.clear()
                c_feat = cnn_model(inputs[0], inputs[1], inputs[2], inputs[3], extract_feature=True)
                _ = fusion_model(c_feat, current_bert)

                # 直接记录原始 g，不加任何公式转换！
                all_raw_g.extend(captured_g_values[-1].flatten().tolist())

        for h in hooks: h.remove()

        # 🚨 保存为 raw_gating_weights.csv
        df['gating_weight'] = all_raw_g
        export_csv_path = os.path.join(PLOT_DIR, f"{mod_type}_sequences_with_raw_gating_weights.csv")
        df.to_csv(export_csv_path, index=False)
        print(f"  ✅ {mod_type} 原始g值截获完成 -> {export_csv_path}")

        del cnn_model, fusion_model, temp_bert, tokenizer, target_bert_feats, c_feat, _
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    batch_extract_raw_g()
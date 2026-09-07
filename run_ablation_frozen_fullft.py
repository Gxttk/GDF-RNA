#!/usr/bin/env python
# coding: utf-8
"""
消融实验：Frozen BERT 和 Full fine-tuning 两个 baseline
- 全部12修饰 × 5fold × 2变体 = 120次训练
- 支持断点续跑：每个fold完成后写fold_complete.json，重跑自动跳过
- 使用clean数据和已有champion超参（CNN/fusion部分）
- Frozen: 冻结bert，只训classifier，lr=1e-3
- FullFT: 全量微调，lr=2e-5

运行: python run_ablation_frozen_fullft.py
输出: results/ablation_frozen/ 和 results/ablation_fullft/
"""
import os, json, gc, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, recall_score
from transformers import AutoTokenizer, TrainingArguments, Trainer, EarlyStoppingCallback
from datasets import Dataset as HFDataset

from utils import read_fasta
from data_utils import CNNDataset, GatedRemixDataset
from models import DNABERT2Classifier, CustomModel, GatedFusionNet
from train_eval import train_and_extract_cnn

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

MOD_TYPES = ['hm6A','hm5C','hAm','hCm','hGm','hTm','hm5U','hm1A','hm6Am','hm7G','AtoI','hPsi']
RANDOM_SEED = 42
BATCH_SIZE = 32
BERT_EPOCHS = 15
CNN_EPOCHS = 100
FUSION_EPOCHS = 100
PATIENCE = 10

# 消融变体配置
VARIANTS = {
    "frozen": {"bert_lr": 1e-3, "desc": "Frozen BERT (classifier only)"},
    "fullft": {"bert_lr": 2e-5, "desc": "Full fine-tuning"},
}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = os.path.join(PROJECT_DIR, "DNABERT-2-local")


# =========================================================================
# BERT 训练：Frozen（只训classifier）
# =========================================================================
def train_frozen_bert(model, tok_train, tok_val, tokenizer, save_path, epochs, lr, device):
    """冻结bert全部参数，只训练classifier头"""
    for p in model.bert.parameters():
        p.requires_grad = False
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss()

    train_loader = DataLoader(tok_train, batch_size=32, shuffle=True)
    val_loader = DataLoader(tok_val, batch_size=32, shuffle=False)

    best_acc = 0.0
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        # 验证
        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total if total > 0 else 0
        print(f"  FrozenBERT Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        if patience_counter >= 3:
            print(f"  早停于 epoch {epoch+1}, best val acc: {best_acc:.4f}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    tokenizer.save_pretrained(os.path.dirname(save_path))
    print(f"  FrozenBERT 保存到 {save_path}, best acc: {best_acc:.4f}", flush=True)


# =========================================================================
# BERT 训练：Full fine-tuning
# =========================================================================
def train_fullft_bert(model, tok_train, tok_val, tokenizer, save_path, epochs, lr, device):
    """全量微调DNABERT-2所有参数"""
    model.to(device)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple): logits = logits[0]
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": (preds == labels).mean()}

    training_args = TrainingArguments(
        output_dir=f"{save_path}_ckpt",
        learning_rate=lr,
        per_device_train_batch_size=16,  # 全量微调显存大，用小batch
        per_device_eval_batch_size=32,
        num_train_epochs=epochs,
        weight_decay=0.01,
        logging_steps=100,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        remove_unused_columns=False,
        label_names=["labels"],
        evaluation_strategy="epoch",
        save_strategy="epoch",
    )

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=tok_train, eval_dataset=tok_val,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    trainer.train()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    tokenizer.save_pretrained(os.path.dirname(save_path))
    print(f"  FullFT 保存到 {save_path}", flush=True)


# =========================================================================
# 通用特征提取（不依赖PeftModel）
# =========================================================================
def extract_bert_features_generic(state_dict_path, tokenizer, df, batch_size, device):
    """从保存的DNABERT2Classifier state_dict提取CLS特征"""
    model = DNABERT2Classifier(MODEL_NAME)
    model.load_state_dict(torch.load(state_dict_path, map_location=device))
    model.to(device)
    model.eval()
    features = []
    with torch.no_grad():
        for i in range(0, len(df), batch_size):
            batch_seqs = df["sequence"].iloc[i:i+batch_size].tolist()
            if not batch_seqs: continue
            inputs = tokenizer(batch_seqs, padding="max_length", truncation=True,
                               max_length=101, return_tensors="pt").to(device)
            outputs = model.bert(**inputs)
            cls_feat = outputs[0][:, 0, :]
            features.append(cls_feat.cpu().numpy())
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return np.concatenate(features, axis=0) if features else np.array([])


# =========================================================================
# 训练fusion
# =========================================================================
def train_fusion(model, cnn_feats, bert_feats, df_train, df_val, save_path, epochs, lr, patience, device):
    train_loader = DataLoader(GatedRemixDataset(cnn_feats['train'], bert_feats['train'], df_train.label.values),
                              batch_size=256, shuffle=True)
    val_loader = DataLoader(GatedRemixDataset(cnn_feats['val'], bert_feats['val'], df_val.label.values),
                            batch_size=256, shuffle=False)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    best_loss = float('inf'); patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for cx, bx, t in train_loader:
            cx, bx, t = cx.to(device), bx.to(device), t.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(cx, bx), t)
            loss.backward(); optimizer.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for cx, bx, t in val_loader:
                cx, bx, t = cx.to(device), bx.to(device), t.to(device).unsqueeze(1)
                val_loss += criterion(model(cx, bx), t).item() * cx.size(0)
        val_loss /= len(val_loader.dataset)
        if val_loss < best_loss:
            best_loss = val_loss; patience_counter = 0
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
        if patience_counter >= patience:
            break
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    return best_loss


# =========================================================================
# 单个fold训练
# =========================================================================
def run_fold(variant, mod, fold, train_data, val_data, best_params, fold_dir):
    """训练单个fold，返回验证集AUC"""
    bert_save = os.path.join(fold_dir, "bert_model.pt")
    cnn_save = os.path.join(fold_dir, "cnn.pt")
    fusion_save = os.path.join(fold_dir, "fusion.pt")
    complete_file = os.path.join(fold_dir, "fold_complete.json")

    # 断点续跑：检查是否已完成
    if os.path.exists(complete_file):
        with open(complete_file) as f:
            info = json.load(f)
        if info.get("status") == "completed":
            print(f"    跳过（已完成，AUC={info.get('val_auc','?')}）", flush=True)
            return info.get("val_auc")

    os.makedirs(fold_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=True)

    def tok_func(ex):
        return tokenizer(ex["sequence"], padding="max_length", truncation=True, max_length=101, return_attention_mask=True)

    hf_train = HFDataset.from_pandas(train_data).map(tok_func, batched=True).rename_column("label", "labels")
    hf_val = HFDataset.from_pandas(val_data).map(tok_func, batched=True).rename_column("label", "labels")
    cols = ["input_ids", "attention_mask", "labels"]
    hf_train = hf_train.remove_columns([c for c in hf_train.column_names if c not in cols]); hf_train.set_format("torch")
    hf_val = hf_val.remove_columns([c for c in hf_val.column_names if c not in cols]); hf_val.set_format("torch")

    # Stage 1: 训练BERT
    bert_model = DNABERT2Classifier(MODEL_NAME)
    cfg = VARIANTS[variant]
    print(f"    训练BERT ({variant}, lr={cfg['bert_lr']})...", flush=True)
    if variant == "frozen":
        train_frozen_bert(bert_model, hf_train, hf_val, tokenizer, bert_save,
                          BERT_EPOCHS, cfg["bert_lr"], device)
    else:  # fullft
        train_fullft_bert(bert_model, hf_train, hf_val, tokenizer, bert_save,
                          BERT_EPOCHS, cfg["bert_lr"], device)
    del bert_model, hf_train, hf_val
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Stage 2: 提取BERT特征
    print(f"    提取BERT特征...", flush=True)
    bert_feats = {
        "train": extract_bert_features_generic(bert_save, tokenizer, train_data, BATCH_SIZE, device),
        "val": extract_bert_features_generic(bert_save, tokenizer, val_data, BATCH_SIZE, device),
    }

    # Stage 3: 训练CNN
    print(f"    训练CNN...", flush=True)
    cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(device)
    cnn_feats = train_and_extract_cnn(cnn_model, train_data, val_data, {}, cnn_save,
                                      epochs=CNN_EPOCHS, lr=best_params["cnn_lr"],
                                      patience=PATIENCE, batch_size=BATCH_SIZE, device=device)
    del cnn_model
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Stage 4: 训练Fusion
    print(f"    训练Fusion...", flush=True)
    fusion_model = GatedFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                   hidden_dim=best_params["fusion_hidden_dim"]).to(device)
    train_fusion(fusion_model, cnn_feats, bert_feats, train_data, val_data, fusion_save,
                 FUSION_EPOCHS, best_params["fusion_lr"], PATIENCE, device)

    # 验证集AUC
    fusion_model.eval()
    with torch.no_grad():
        cx = torch.tensor(cnn_feats['val'], dtype=torch.float32).to(device)
        bx = torch.tensor(bert_feats['val'], dtype=torch.float32).to(device)
        val_preds = fusion_model(cx, bx).cpu().numpy().squeeze()
        if val_preds.ndim == 0: val_preds = np.expand_dims(val_preds, 0)
        val_auc = roc_auc_score(val_data['label'].values, val_preds)

    # 保存完成标记
    with open(complete_file, "w") as f:
        json.dump({"status": "completed", "val_auc": float(val_auc),
                   "variant": variant, "mod": mod, "fold": fold}, f)

    del fusion_model, bert_feats, cnn_feats, train_data, val_data
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return val_auc


# =========================================================================
# 单个修饰的5fold
# =========================================================================
def run_mod(variant, mod):
    print(f"\n{'='*60}\n[{variant}] {mod}\n{'='*60}", flush=True)

    params_path = os.path.join(PROJECT_DIR, f"results/ultimate_search/{mod}/CHAMPION_MODEL/best_params.json")
    fasta_path = os.path.join(PROJECT_DIR, f"dataset/CD-fasta/CD-HIT-EST_clean/{mod}.fasta")
    out_dir = os.path.join(PROJECT_DIR, f"results/ablation_{variant}/{mod}")

    if not os.path.exists(params_path):
        print(f"  跳过：无超参文件"); return None
    if not os.path.exists(fasta_path):
        print(f"  跳过：无clean FASTA（请先运行prepare_clean_data.py）"); return None

    with open(params_path) as f:
        best_params = json.load(f)

    all_data = read_fasta(fasta_path)
    all_data['sequence'] = all_data['sequence'].apply(lambda x: str(x).upper().replace('U', 'T'))
    X = all_data['sequence'].values
    y = all_data['label'].values.astype(int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    fold_aucs = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        fold_dir = os.path.join(out_dir, f"fold_{fold_idx}")
        print(f"\n  --- Fold {fold_idx}/5 ---", flush=True)
        train_data = all_data.iloc[train_idx].reset_index(drop=True)
        val_data = all_data.iloc[val_idx].reset_index(drop=True)
        try:
            auc = run_fold(variant, mod, fold_idx, train_data, val_data, best_params, fold_dir)
            fold_aucs.append(auc)
            print(f"    Fold {fold_idx} AUC: {auc:.4f}", flush=True)
        except Exception as e:
            print(f"    ❌ Fold {fold_idx} 失败: {e}", flush=True)
            import traceback; traceback.print_exc()
            fold_aucs.append(None)

    valid_aucs = [a for a in fold_aucs if a is not None]
    if valid_aucs:
        print(f"\n  [{variant}] {mod} 完成: {[round(a,4) if a else 'FAIL' for a in fold_aucs]}")
        print(f"  平均AUC: {np.mean(valid_aucs):.4f} ± {np.std(valid_aucs):.4f}", flush=True)
    return fold_aucs


# =========================================================================
# 汇总结果
# =========================================================================
def collect_results():
    """收集所有消融结果到CSV"""
    rows = []
    for variant in VARIANTS:
        for mod in MOD_TYPES:
            aucs = []
            for fold in range(1, 6):
                cf = os.path.join(PROJECT_DIR, f"results/ablation_{variant}/{mod}/fold_{fold}/fold_complete.json")
                if os.path.exists(cf):
                    with open(cf) as f:
                        info = json.load(f)
                    if info.get("status") == "completed":
                        aucs.append(info["val_auc"])
            if aucs:
                rows.append({"variant": variant, "mod": mod,
                             "mean_auc": np.mean(aucs), "std_auc": np.std(aucs),
                             "folds_completed": len(aucs),
                             **{f"fold_{i+1}": aucs[i] if i < len(aucs) else None for i in range(5)}})
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        out = os.path.join(PROJECT_DIR, "results/ablation_summary.csv")
        df.to_csv(out, index=False)
        print(f"\n汇总结果保存到: {out}")
        print(df[["variant","mod","mean_auc","std_auc","folds_completed"]].to_string(index=False))


# =========================================================================
# 主入口
# =========================================================================
if __name__ == "__main__":
    print(f"Device: {device}")
    print(f"变体: {list(VARIANTS.keys())}")
    print(f"修饰: {MOD_TYPES}")
    print(f"断点续跑: 已完成的fold自动跳过\n", flush=True)

    start_time = time.time()
    for variant in VARIANTS:
        for mod in MOD_TYPES:
            run_mod(variant, mod)
            collect_results()  # 每个修饰跑完后汇总一次

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"全部完成！耗时: {elapsed/3600:.1f} 小时")
    collect_results()

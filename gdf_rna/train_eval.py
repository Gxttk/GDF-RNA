# train_eval.py
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix, recall_score
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback
from transformers import __version__ as transformers_version
from packaging import version
from peft import LoraConfig, get_peft_model, PeftModel

from gdf_rna.utils import matrix2
from gdf_rna.data_utils import CNNDataset, GatedRemixDataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple): logits = logits[0]
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}


# 🚀 核心修改：新增 lora_r 参数
def train_lora_bert(base_model, tokenized_train, tokenized_val, tokenizer, save_path, epochs, lr, lora_r, device):
    target_modules = set()
    for name, module in base_model.named_modules():
        if isinstance(module, torch.nn.Linear) and 'classifier' not in name:
            target_modules.add(name.split('.')[-1])

    lora_config = LoraConfig(
        r=lora_r, lora_alpha=32, target_modules=list(target_modules),  # 🚀 这里动态接收传进来的秩
        lora_dropout=0.05, bias="none", modules_to_save=["classifier"]
    )
    model = get_peft_model(base_model, lora_config)
    model.to(device)

    training_args_kwargs = {
        "output_dir": f"{save_path}_checkpoints",
        "learning_rate": lr,
        "per_device_train_batch_size": 32,
        "per_device_eval_batch_size": 32,
        "num_train_epochs": epochs,
        "weight_decay": 0.01,
        "logging_steps": 100,
        "save_total_limit": 2,
        "fp16": torch.cuda.is_available(),
        "load_best_model_at_end": True,
        "metric_for_best_model": "accuracy",
        "greater_is_better": True,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "remove_unused_columns": False,
        "label_names": ["labels"],
    }

    if version.parse(transformers_version) >= version.parse("4.20.0"):
        training_args_kwargs["evaluation_strategy"] = "epoch"
        training_args_kwargs["save_strategy"] = "epoch"
    else:
        training_args_kwargs["eval_strategy"] = "epoch"
        training_args_kwargs["save_strategy"] = "epoch"

    training_args = TrainingArguments(**training_args_kwargs)

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=tokenized_train, eval_dataset=tokenized_val,
        compute_metrics=compute_metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    trainer.train()
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)


def extract_bert_features(base_model, save_path, tokenizer, df, batch_size, device):
    model = PeftModel.from_pretrained(base_model, save_path)
    model.to(device)
    model.eval()
    features = []
    with torch.no_grad():
        for i in range(0, len(df), batch_size):
            batch_seqs = df["sequence"].iloc[i:i + batch_size].tolist()
            if len(batch_seqs) == 0: continue
            inputs = tokenizer(batch_seqs, padding="max_length", truncation=True, max_length=101,
                               return_tensors="pt").to(device)
            outputs = model.base_model.bert(**inputs)
            cls_features = outputs[0][:, 0, :]
            features.append(cls_features.cpu().numpy())
    if not features: return np.array([])
    return np.concatenate(features, axis=0)


def train_and_extract_cnn(model, train_data, val_data, test_dict, save_path, epochs, lr, patience, batch_size, device):
    train_loader = DataLoader(CNNDataset(train_data), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(CNNDataset(val_data), batch_size=batch_size, shuffle=False, drop_last=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    patience_counter = 0

    for i in range(epochs):
        model.train()
        correct_train = 0;
        train_total = 0
        for data, y in train_loader:
            data = [d.permute(0, 2, 1).to(device) for d in data]
            y_pred = model(*data)
            loss = loss_fn(y_pred, y.to(device))
            correct_train += (torch.argmax(y_pred, axis=1) == y.to(device)).sum().item()
            train_total += len(y)
            optimizer.zero_grad();
            loss.backward();
            optimizer.step()

        model.eval()
        correct_val = 0;
        val_total = 0
        with torch.no_grad():
            for data, y in val_loader:
                data = [d.permute(0, 2, 1).to(device) for d in data]
                y_pred = model(*data)
                correct_val += (torch.argmax(y_pred, axis=1) == y.to(device)).sum().item()
                val_total += len(y)

        val_acc = correct_val / val_total if val_total > 0 else 0
        train_acc = correct_train / train_total if train_total > 0 else 0
        print(f"\r  CNN Epoch {i + 1:03d}/{epochs} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}", end="")

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\n  🛑 CNN 触发早停！最佳验证集准确率: {best_acc:.4f}")
            break
    print()

    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    def get_features(dataset):
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        preds = []
        with torch.no_grad():
            for data, _ in loader:
                data = [d.permute(0, 2, 1).to(device) for d in data]
                preds.append(model(*data, extract_feature=True))
        tensors = [t.detach().cpu().numpy() for t in preds]
        return np.concatenate(tensors, axis=0) if tensors else np.array([])

    features = {
        "train": get_features(CNNDataset(train_data)),
        "val": get_features(CNNDataset(val_data)),
        "test": {t_name: get_features(CNNDataset(t_data)) for t_name, t_data in test_dict.items()}
    }
    return features


def train_and_eval_fusion(model, cnn_feats, bert_feats, df_train, df_val, test_dict, save_path, report_path, epochs, lr,
                          patience, device):
    train_loader = DataLoader(GatedRemixDataset(cnn_feats['train'], bert_feats['train'], df_train.label.values),
                              batch_size=256, shuffle=True)
    val_loader = DataLoader(GatedRemixDataset(cnn_feats['val'], bert_feats['val'], df_val.label.values), batch_size=256,
                            shuffle=False)

    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)

    best_loss = float('inf')
    patience_counter = 0

    for i in range(epochs):
        model.train()
        train_loss = 0.0
        for cx, bx, t in train_loader:
            cx, bx, t = cx.to(device), bx.to(device), t.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(cx, bx), t)
            loss.backward();
            optimizer.step()
            train_loss += loss.item() * cx.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for cx, bx, t in val_loader:
                cx, bx, t = cx.to(device), bx.to(device), t.to(device).unsqueeze(1)
                val_loss += criterion(model(cx, bx), t).item() * cx.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        print(f"\r  Fusion Epoch {i + 1:03d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}",
              end="")

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\n  🛑 Fusion 触发早停！最佳验证集 Loss: {best_loss:.4f}")
            break
    print()

    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    all_results = {}
    for t_name, t_data in test_dict.items():
        print(f"\n📊 测试集 [{t_name}] 评估结果:")
        t_labels = t_data.label.values
        with torch.no_grad():
            cx_t = torch.tensor(cnn_feats['test'][t_name], dtype=torch.float32).to(device)
            bx_t = torch.tensor(bert_feats['test'][t_name], dtype=torch.float32).to(device)
            preds = model(cx_t, bx_t).cpu().numpy().squeeze()
            if preds.ndim == 0: preds = np.expand_dims(preds, 0)
            preds_label = (preds > 0.5).astype(int)

        matrix2(preds_label, t_labels, preds)

        acc = accuracy_score(t_labels, preds_label)
        auc_val = roc_auc_score(t_labels, preds)
        mcc = matthews_corrcoef(t_labels, preds_label)
        f1 = f1_score(t_labels, preds_label)
        sn = recall_score(t_labels, preds_label)
        tn, fp, fn, tp = confusion_matrix(t_labels, preds_label).ravel()
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        report_str = (
            f"--- 数据集: {t_name} ---\n"
            f"Accuracy : {acc:.4f}\n"
            f"AUC      : {auc_val:.4f}\n"
            f"MCC      : {mcc:.4f}\n"
            f"F1-Score : {f1:.4f}\n"
            f"Sn (TPR) : {sn:.4f}\n"
            f"Sp (TNR) : {sp:.4f}\n\n"
        )
        with open(report_path, "a", encoding="utf-8") as f:
            f.write(report_str)

        all_results[t_name] = {"preds": preds, "preds_label": preds_label, "labels": t_labels}

    return all_results
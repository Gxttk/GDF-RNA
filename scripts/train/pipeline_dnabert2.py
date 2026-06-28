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
import sys
import shutil
import warnings
import itertools
from collections import Counter

# =========================================================================
# 🛡️ 终极全局离线模式 & 环境配置
# =========================================================================
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

# 🚀 开启官方最高级别的全局断网/离线模式！
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# 引入 HuggingFace 全家桶
from transformers import AutoTokenizer, AutoModel, Trainer, TrainingArguments
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers import __version__ as transformers_version
from packaging import version
from datasets import Dataset as HFDataset

warnings.filterwarnings("ignore")

# 引入自定义的工具库
from gdf_rna.utils import read_data, read_fasta, matrix2

# =========================================================================
# 🌟🌟🌟 一键傻瓜式配置区 🌟🌟🌟
# =========================================================================
TARGET_MODS = ["AtoI", "hm1A"]
OVERWRITE_PREVIOUS = True

BATCH_SIZE = 64
CNN_EPOCHS = 50
FUSION_EPOCHS = 10
RANDOM_SEED = 123
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 🚀 修复 Windows 路径解析 Bug：强制使用绝对路径
# 请确保 DNABERT-2-local 文件夹与当前 python 文件在同一目录下

# =========================================================================
# 🛠️ 手写 DNABERT-2 分类器包装类，彻底绕过原作者的 Config Bug
# =========================================================================
class DNABERT2Classifier(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        # 1. 内部加载绝对安全的 AutoModel (基础骨干)，添加权重兼容参数
        # 注意：这里已经去掉了 local_files_only，因为我们在顶部开启了全局离线
        self.bert = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            ignore_mismatched_sizes=True
        )
        # 2. 手动添加线性分类头
        self.classifier = nn.Linear(768, 2)
        # 3. 欺骗 Trainer，让它以为这是一个标准模型
        self.config = self.bert.config
        self.config.num_labels = 2  # 显式指定分类数

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # 提取 [CLS] token 的隐藏状态作为序列表示
        cls_token_state = outputs[0][:, 0, :]
        logits = self.classifier(cls_token_state)

        loss = None
        # 如果传入了标签，手动计算交叉熵 Loss
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, 2), labels.view(-1))

        # 返回 HuggingFace 官方格式，完美适配 Trainer
        return SequenceClassifierOutput(loss=loss, logits=logits)

# =========================================================================
def tensor2np2(tensor_list):
    """工具函数：将tensor列表转换为numpy数组"""
    if not tensor_list:
        return np.array([])
    return np.concatenate([t.detach().cpu().numpy() for t in tensor_list], axis=0)

def run_pipeline_for_mod(mod_type):
    print("\n" + "★" * 60)
    print(f"🚀 正在启动全景自动化流水线 (DNABERT-2 离线引擎): [ {mod_type} ]")
    print("★" * 60)

    # ==========================================
    # 0. 智能清道夫
    # ==========================================
    if OVERWRITE_PREVIOUS:
        print(f"🧹 正在清理 [{mod_type}] 的历史缓存，准备全新覆盖...")
        for d in [f"./results/dnabert2_models/{mod_type}"]:
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)
        for f in [f"./results/your_models/cnn/{mod_type}.pt", f"./results/your_models/combine/{mod_type}.pt"]:
            if os.path.exists(f):
                os.remove(f)

    bert_epochs = 5 if mod_type in ["hm6A", "Atol", "AtoI", "m5U", "hm5U"] else 15

    # ==========================================
    # 1. 核心：自适应双重测试集切分与加载
    # ==========================================
    print(f"\n[1/5] 加载与切分数据集: {mod_type}...")
    human_data_dir = "./dataset/training"
    fasta_path = f"{human_data_dir}/{mod_type}.fasta"

    if not os.path.exists(fasta_path):
        print(f"❌ 找不到主数据文件 {fasta_path}！已跳过该类型。")
        return

    all_data = read_fasta(fasta_path)

    train_val_data, test_data_human = train_test_split(
        all_data, test_size=0.1, random_state=RANDOM_SEED, stratify=all_data['label']
    )
    train_data, val_data = train_test_split(
        train_val_data, test_size=0.2, random_state=RANDOM_SEED, stratify=train_val_data['label']
    )

    test_dict = {"Human_10_percent": test_data_human}
    print(f"✅ 成功切分 10% 人类独立测试集 (样本数: {len(test_data_human)})")

    base_mod = mod_type[1:] if mod_type.startswith('h') else mod_type
    mouse_test_path = f"./dataset/mouse/{base_mod}.fasta"
    if os.path.exists(mouse_test_path):
        test_dict["Mouse_Cross_Species"] = read_fasta(mouse_test_path)
        print(f"🐭 成功加载小鼠测试集 (样本数: {len(test_dict['Mouse_Cross_Species'])})")

    # ==========================================
    # 2. DNABERT-2 极速微调训练
    # ==========================================
    print(f"\n[2/5] 启动 DNABERT-2 内部微调训练...")
    best_bert_model_path = f"./results/dnabert2_models/{mod_type}/best_model"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    if os.path.exists(best_bert_model_path) and not OVERWRITE_PREVIOUS:
        print(f"✅ 检测到 DNABERT-2 已微调完毕，直接加载！")
    else:
        hf_train = HFDataset.from_pandas(train_data)
        hf_val = HFDataset.from_pandas(val_data)

        def tokenize_function(examples):
            return tokenizer(
                examples["sequence"],
                padding="max_length",
                truncation=True,
                max_length=101,
                return_attention_mask=True  # 显式返回attention_mask
            )

        tokenized_train = hf_train.map(tokenize_function, batched=True).rename_column("label", "labels")
        tokenized_val = hf_val.map(tokenize_function, batched=True).rename_column("label", "labels")

        # 使用我们刚才手写的绝对安全的包装类
        model = DNABERT2Classifier(MODEL_NAME).to(device)

        # 动态构建TrainingArguments，适配不同Transformers版本
        training_args_kwargs = {
            "output_dir": f"./results/dnabert2_models/{mod_type}/checkpoints",
            "learning_rate": 3e-5,
            "per_device_train_batch_size": 32,
            "per_device_eval_batch_size": 32,
            "num_train_epochs": bert_epochs,
            "weight_decay": 0.01,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "logging_dir": f"./results/dnabert2_models/{mod_type}/logs",
            "logging_steps": 100,
            "save_total_limit": 2,
            "fp16": torch.cuda.is_available(),  # GPU下启用混合精度
        }

        # 适配evaluation_strategy/save_strategy参数名
        if version.parse(transformers_version) >= version.parse("4.20.0"):
            training_args_kwargs["evaluation_strategy"] = "epoch"
            training_args_kwargs["save_strategy"] = "epoch"
        else:
            training_args_kwargs["eval_strategy"] = "epoch"
            training_args_kwargs["save_strategy"] = "epoch"

        training_args = TrainingArguments(**training_args_kwargs)

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
        )

        print(f"⏳ 开始训练 (共 {bert_epochs} 轮)...")
        trainer.train()

        print("💾 正在保存最佳微调模型...")
        trainer.save_model(best_bert_model_path)
        tokenizer.save_pretrained(best_bert_model_path)

    # ==========================================
    # 3. 提取生信特征与 DNABERT-2 特征
    # ==========================================
    print(f"\n[3/5] 加载最优权重并提取融合特征...")

    # 从微调后的路径加载 (该路径已经是绝对/本地路径)
    finetuned_tokenizer = AutoTokenizer.from_pretrained(best_bert_model_path, trust_remote_code=True)

    # 重新实例化我们的自制网络，并加载 Trainer 跑出来的权重
    finetuned_bert = DNABERT2Classifier(MODEL_NAME)
    # 修复权重加载：strict=False 允许分类头权重不匹配
    state_dict = torch.load(
        os.path.join(best_bert_model_path, "pytorch_model.bin"),
        map_location=device
    )
    finetuned_bert.load_state_dict(state_dict, strict=False)
    finetuned_bert.to(device)
    finetuned_bert.eval()

    def extract_bert_features(df):
        print(f"  -> 正在使用 {device} 提取 DNABERT-2 特征...")
        features = []
        with torch.no_grad():
            for i in range(0, len(df), BATCH_SIZE):
                batch_seqs = df["sequence"].iloc[i:i + BATCH_SIZE].tolist()
                if len(batch_seqs) == 0:
                    continue
                inputs = finetuned_tokenizer(
                    batch_seqs,
                    padding="max_length",
                    truncation=True,
                    max_length=101,
                    return_tensors="pt"
                ).to(device)

                # 直接调用底层的 bert 提取特征
                outputs = finetuned_bert.bert(**inputs)
                cls_features = outputs[0][:, 0, :]
                features.append(cls_features.cpu().numpy())
        if not features:
            return np.array([])
        return np.concatenate(features, axis=0)

    train_pred_bert = extract_bert_features(train_data)
    val_pred_bert = extract_bert_features(val_data)
    test_bert_preds = {t_name: extract_bert_features(t_data) for t_name, t_data in test_dict.items()}

    # === 理化特征提取函数 (原封不动) ===
    def get_feature(df):
        def CKSNAP(sequence, gap=3):
            AA = 'ACGT';
            code = [];
            aaPairs = [a1 + a2 for a1 in AA for a2 in AA]
            for g in range(gap + 1):
                myDict = {pair: 0 for pair in aaPairs};
                total = 0
                for i in range(len(sequence) - g - 1):
                    if sequence[i] in AA and sequence[i + g + 1] in AA:
                        myDict[sequence[i] + sequence[i + g + 1]] += 1;
                        total += 1
                code.extend([myDict[p] / total if total > 0 else 0 for p in aaPairs])
            return code

        def Kmer(sequence, k=3):
            kmers = [sequence[i:i + k] for i in range(len(sequence) - k + 1)]
            if not kmers:
                return [0.0] * 64
            count = Counter(kmers)
            for key in count:
                count[key] /= len(kmers)
            code = []
            for kmer in itertools.product('ACGT', repeat=3):
                code.append(count.get(''.join(kmer), 0))
            return code

        def binary(s):
            Encode = {'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0], 'G': [0, 0, 1, 0],
                      'U': [0, 0, 0, 1], 'T': [0, 0, 0, 1], 'N': [0, 0, 0, 0]}
            return np.array([Encode.get(x, [0, 0, 0, 0]) for x in s])

        def ENAC(sequence, window=5):
            AA = 'ACGT';
            code = [];
            sequence = "NN" + sequence + "NN"
            for j in range(len(sequence) - window + 1):
                count = Counter(sequence[j:j + window])
                code.extend([count.get(aa, 0) / window for aa in AA])
            return code

        def EIIP(s):
            dic = {'A': [0.1260], 'C': [0.1340], 'G': [0.0806],
                   'T': [0.1335], 'U': [0.1335], 'N': [0]}
            return np.array([dic.get(x, [0]) for x in s])

        def calculate_chem(s):
            bases = {'A': [1, 1, 1], 'C': [0, 1, 0], 'G': [1, 0, 0],
                     'T': [0, 0, 1], 'U': [0, 0, 1], 'N': [0, 0, 0]}
            f = [];
            counts = {'A': 0, 'C': 0, 'G': 0, 'T': 0, 'U': 0}
            for i, c in enumerate(s):
                if c in counts:
                    counts[c] += 1
                p = bases.get(c, [0, 0, 0]).copy()
                if c != 'N':
                    p.append(np.round(counts[c] / float(i + 1), 2))
                else:
                    p.append(0)
                f.append(p)
            return f

        one_hot, chem, eiip, enac, _kmer, cksnap = [], [], [], [], [], []
        for i in df.sequence.values:
            one_hot.append(binary(i));
            chem.append(calculate_chem(i));
            eiip.append(EIIP(i))
            enac.append(np.array(ENAC(i, window=5)).reshape(4, -1).T)
            _kmer.append(Kmer(i, k=3));
            cksnap.append(CKSNAP(i, gap=3))
        return np.array(one_hot), np.array(chem), np.array(eiip), np.array(enac), np.array(_kmer), np.array(cksnap)

    class CNNDataset(Dataset):
        def __init__(self, df):
            W, X, Y, Z, M, N = get_feature(df)
            self.w, self.x, self.y, self.z, self.m, self.n = map(
                lambda t: torch.tensor(t, dtype=torch.float32),
                [W, X, Y, Z, M, N]
            )
            self.len = X.shape[0];
            self.label = df.label.values

        def __getitem__(self, index):
            return (
                self.w[index], self.x[index], self.y[index], self.z[index],
                self.m[index], self.n[index]
            ), torch.tensor(float(self.label[index]), dtype=torch.long)

        def __len__(self):
            return self.len

    train_dataloader = DataLoader(CNNDataset(train_data), batch_size=BATCH_SIZE, shuffle=False, drop_last=True)
    val_dataloader = DataLoader(CNNDataset(val_data), batch_size=BATCH_SIZE, shuffle=False, drop_last=True)
    test_dataloaders = {
        t_name: DataLoader(CNNDataset(t_data), batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        for t_name, t_data in test_dict.items()
    }

    # ==========================================
    # 4. 训练 CNN 模型
    # ==========================================
    print(f"\n[4/5] 构建并训练 CNN 模型...")

    class CustomModel(nn.Module):
        def __init__(self):
            super(CustomModel, self).__init__()
            self.conv1_1 = nn.Conv1d(4, 64, 3, padding=1);
            self.conv1_2 = nn.Conv1d(64, 32, 3, padding=1);
            self.bn1 = nn.BatchNorm1d(32);
            self.max_pool1 = nn.MaxPool1d(2, 2)
            self.conv2_1 = nn.Conv1d(4, 64, 3, padding=1);
            self.conv2_2 = nn.Conv1d(64, 32, 3, padding=1);
            self.bn2 = nn.BatchNorm1d(32);
            self.max_pool2 = nn.MaxPool1d(2, 2)
            self.conv3_1 = nn.Conv1d(1, 64, 3, padding=1);
            self.conv3_2 = nn.Conv1d(64, 16, 3, padding=1);
            self.bn3 = nn.BatchNorm1d(16);
            self.max_pool3 = nn.MaxPool1d(2, 2)
            self.conv4_1 = nn.Conv1d(4, 64, 3, padding=1);
            self.conv4_2 = nn.Conv1d(64, 32, 3, padding=1);
            self.bn4_1 = nn.BatchNorm1d(32);
            self.max_pool4_1 = nn.MaxPool1d(2, 2)
            self.conv4 = nn.Conv1d(112, 32, 3, padding=1);
            self.bn4 = nn.BatchNorm1d(32);
            self.max_pool4 = nn.MaxPool1d(2, 2)
            self.conv5 = nn.Conv1d(32, 16, 3, padding=1);
            self.bn5 = nn.BatchNorm1d(16)
            self.fc1 = nn.Linear(16 * 25, 64);
            self.fc2 = nn.Linear(64 + 16, 32);
            self.fc3 = nn.Linear(32, 2)
            self.fc5 = nn.Linear(64, 32);
            self.bn6 = nn.BatchNorm1d(32);
            self.fc52 = nn.Linear(32, 8)
            self.fc6 = nn.Linear(64, 32);
            self.bn7 = nn.BatchNorm1d(32);
            self.fc62 = nn.Linear(32, 8)
            self.dropout1 = nn.Dropout(0.5);
            self.dropout2 = nn.Dropout(0.3);
            self.dropout3 = nn.Dropout(0.5);
            self.dropout5 = nn.Dropout(0.3);
            self.dropout6 = nn.Dropout(0.3)
            self.flatten = nn.Flatten()

        def forward(self, x1, x2, x3, x4, x5, x6):
            x1 = self.max_pool1(self.bn1(F.relu(self.conv1_2(F.relu(self.conv1_1(x1))))))
            x2 = self.max_pool2(self.bn2(F.relu(self.conv2_2(F.relu(self.conv2_1(x2))))))
            x3 = self.max_pool3(self.bn3(F.relu(self.conv3_2(F.relu(self.conv3_1(x3))))))
            x4 = self.max_pool4_1(self.bn4_1(F.relu(self.conv4_2(F.relu(self.conv4_1(x4))))))
            x5 = self.fc52(self.dropout5(self.bn6(F.relu(self.fc5(x5)))))
            x6 = self.fc62(self.dropout6(self.bn7(F.relu(self.fc6(x6)))))
            x = self.dropout1(torch.cat((x1, x2, x3, x4), dim=1))
            x = self.dropout2(self.max_pool4(self.bn4(F.relu(self.conv4(x)))))
            x = self.flatten(self.bn5(F.relu(self.conv5(x))))
            x = self.dropout3(F.relu(self.fc1(x)))
            return torch.sigmoid(self.fc3(F.relu(self.fc2(torch.cat((x, x5, x6), dim=1)))))

    net = CustomModel().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-5, weight_decay=0.001)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0;
    best_train_pred_cnn = [];
    best_val_pred_cnn = []

    for i in range(CNN_EPOCHS):
        net.train()
        train_pred_cnn_tmp = [];
        correct_train = 0
        train_total = 0
        for _, (data, y) in enumerate(train_dataloader):
            data = [d.permute(0, 2, 1).to(device) if idx < 4 else d.to(device) for idx, d in enumerate(data)]
            y_pred = net(*data)
            train_pred_cnn_tmp.append(y_pred)
            loss = loss_fn(y_pred, y.to(device))
            correct_train += (torch.argmax(y_pred, axis=1) == y.to(device)).sum().item()
            train_total += len(y)
            optimizer.zero_grad();
            loss.backward();
            optimizer.step()

        net.eval()
        val_pred_cnn_tmp = [];
        correct_val = 0
        val_total = 0
        with torch.no_grad():
            for _, (data, y) in enumerate(val_dataloader):
                data = [d.permute(0, 2, 1).to(device) if idx < 4 else d.to(device) for idx, d in enumerate(data)]
                y_pred = net(*data)
                val_pred_cnn_tmp.append(y_pred)
                correct_val += (torch.argmax(y_pred, axis=1) == y.to(device)).sum().item()
                val_total += len(y)

        val_acc = correct_val / val_total if val_total > 0 else 0
        train_acc = correct_train / train_total if train_total > 0 else 0
        print(
            f"\r  Epoch {i + 1:02d}/{CNN_EPOCHS} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}",
            end=""
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_train_pred_cnn = train_pred_cnn_tmp;
            best_val_pred_cnn = val_pred_cnn_tmp
            os.makedirs("./results/your_models/cnn/", exist_ok=True)
            torch.save(net.state_dict(), f"./results/your_models/cnn/{mod_type}.pt")
    print()  # 换行

    # 加载最优CNN模型
    net.load_state_dict(torch.load(f"./results/your_models/cnn/{mod_type}.pt", map_location=device))
    net.eval()
    test_cnn_preds = {}
    with torch.no_grad():
        for t_name, t_loader in test_dataloaders.items():
            preds = []
            for _, (data, _) in enumerate(t_loader):
                data = [d.permute(0, 2, 1).to(device) if idx < 4 else d.to(device) for idx, d in enumerate(data)]
                preds.append(net(*data))
            test_cnn_preds[t_name] = preds

    # ==========================================
    # 5. 训练 MLP 融合网络
    # ==========================================
    print(f"\n[5/5] 训练融合网络并对所有测试集进行终极大考...")

    # 处理特征维度匹配
    train_cnn_np = tensor2np2(best_train_pred_cnn)
    train_bert_np = train_pred_bert[:len(train_cnn_np)]
    X_train = pd.DataFrame(np.hstack((train_cnn_np, train_bert_np)))
    X_train["label"] = train_data.iloc[:len(train_cnn_np)].label.values

    val_cnn_np = tensor2np2(best_val_pred_cnn)
    val_bert_np = val_pred_bert[:len(val_cnn_np)]
    X_val = pd.DataFrame(np.hstack((val_cnn_np, val_bert_np)))
    X_val["label"] = val_data.iloc[:len(val_cnn_np)].label.values

    class FusionNet(nn.Module):
        def __init__(self, input_dim):
            super(FusionNet, self).__init__()
            self.fc1 = nn.Linear(input_dim, 64)
            self.bn1 = nn.BatchNorm1d(64)
            self.dropout = nn.Dropout(0.3)
            self.fc2 = nn.Linear(64, 32)
            self.bn2 = nn.BatchNorm1d(32)
            self.fc3 = nn.Linear(32, 1)
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            x = self.dropout(F.relu(self.bn1(self.fc1(x))))
            x = F.relu(self.bn2(self.fc2(x)))
            return self.sigmoid(self.fc3(x))

    # 确认输入维度 (CNN输出2维 + BERT输出768维 = 770维)
    input_dim = X_train.shape[1] - 1  # 减1是去掉label列
    remix = FusionNet(input_dim=input_dim).to(device)
    criterion = nn.BCELoss()
    optimizer_fusion = torch.optim.Adam(remix.parameters(), lr=0.001, weight_decay=0.0001)

    class RemixDataset(Dataset):
        def __init__(self, data):
            self.data = data.drop(columns=["label"]).values
            self.labels = data.label.values.astype(np.float32)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return torch.tensor(self.data[idx], dtype=torch.float32), torch.tensor(self.labels[idx],
                                                                                   dtype=torch.float32)

    train_loader_fusion = DataLoader(RemixDataset(X_train), batch_size=256, shuffle=True)
    val_loader_fusion = DataLoader(RemixDataset(X_val), batch_size=256, shuffle=False)

    # 训练融合网络
    best_fusion_loss = float('inf')
    for i in range(FUSION_EPOCHS):
        remix.train()
        train_loss = 0.0
        for inputs, targets in train_loader_fusion:
            inputs, targets = inputs.to(device), targets.to(device).unsqueeze(1)
            optimizer_fusion.zero_grad()
            outputs = remix(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer_fusion.step()
            train_loss += loss.item() * inputs.size(0)

        # 验证
        remix.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader_fusion:
                inputs, targets = inputs.to(device), targets.to(device).unsqueeze(1)
                outputs = remix(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader_fusion.dataset)
        val_loss /= len(val_loader_fusion.dataset)

        print(f"\r  Fusion Epoch {i + 1:02d}/{FUSION_EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}",
              end="")

        # 保存最优融合模型
        if val_loss < best_fusion_loss:
            best_fusion_loss = val_loss
            os.makedirs("./results/your_models/combine/", exist_ok=True)
            torch.save(remix.state_dict(), f"./results/your_models/combine/{mod_type}.pt")
    print()  # 换行

    # 加载最优融合模型并评估所有测试集
    remix.load_state_dict(torch.load(f"./results/your_models/combine/{mod_type}.pt", map_location=device))
    remix.eval()

    # 评估函数
    def evaluate_test_set(test_name, test_data, cnn_preds, bert_preds):
        print(f"\n📊 测试集 [{test_name}] 评估结果:")
        # 处理CNN预测
        cnn_np = tensor2np2(cnn_preds)
        bert_np = bert_preds[:len(cnn_np)]
        test_features = np.hstack((cnn_np, bert_np))
        test_labels = test_data.label.values[:len(cnn_np)]

        # 融合模型预测
        with torch.no_grad():
            test_tensor = torch.tensor(test_features, dtype=torch.float32).to(device)
            fusion_preds = remix(test_tensor).cpu().numpy().squeeze()
            fusion_preds_label = (fusion_preds > 0.5).astype(int)

        # 计算指标
        matrix2(fusion_preds_label, test_labels, fusion_preds)
        return fusion_preds, fusion_preds_label

    # 评估所有测试集
    all_results = {}
    for test_name, test_data in test_dict.items():
        preds, preds_label = evaluate_test_set(
            test_name,
            test_data,
            test_cnn_preds[test_name],
            test_bert_preds[test_name]
        )
        all_results[test_name] = {
            "preds": preds,
            "preds_label": preds_label,
            "labels": test_data.label.values[:len(preds)]
        }

    print(f"\n🎉 [{mod_type}] 全流程执行完毕！所有结果已保存至 ./results 目录")
    return all_results

# =========================================================================
# 🚀 主执行入口
# =========================================================================
if __name__ == "__main__":
    print("准备执行的任务队列:", TARGET_MODS)
    all_final_results = {}
    for mod in TARGET_MODS:
        try:
            results = run_pipeline_for_mod(mod)
            all_final_results[mod] = results
        except Exception as e:
            print(f"❌ 执行 [{mod}] 时出错: {str(e)}")
            import traceback

            traceback.print_exc()
            continue

    print("\n" + "=" * 80)
    print("🏁 所有任务执行完成！")
    print("=" * 80)
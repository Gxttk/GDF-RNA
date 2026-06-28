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

import sys

print("=" * 60)
print("🚀 [系统雷达自检] Python 解释器已启动...")

try:
    import os
    import json
    import gc
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, \
        recall_score
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from gdf_rna.utils import read_fasta
    from gdf_rna.data_utils import CNNDataset
    from gdf_rna.models import DNABERT2Classifier, CustomModel, GatedFusionNet
    from gdf_rna.train_eval import extract_bert_features

    print("✅ [系统雷达自检] 依赖库及本地模块全部就绪！\n")
except Exception as e:
    print(f"\n❌ [致命错误] 导入依赖库时崩溃: {e}")
    sys.exit(1)

# =========================================================================
# ⚙️ 1. 全局配置
# =========================================================================# 🚨 将需要做消融的修饰写在这里
MOD_TYPES = [
    'hm6A', 'hm5C', 'hAm', 'hCm', 'hGm', 'hTm',
    'hm5U', 'hm1A', 'hm6Am', 'hm7G', 'AtoI', 'hPsi'
]

GLOBAL_BATCH_SIZE = 16
RANDOM_SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ABLATION_REPORT_DIR = os.path.join(REPO_ROOT, "summary_tables", "Ablation_Reports")
os.makedirs(ABLATION_REPORT_DIR, exist_ok=True)

# =========================================================================
# 🧬 2. 消融对比网络定义
# =========================================================================
class SingleBranchNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.2):
        super(SingleBranchNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.drop(out)
        out = self.fc2(out)
        return self.sigmoid(out)

class ConcatFusionNet(nn.Module):
    def __init__(self, cnn_dim, bert_dim, hidden_dim, dropout=0.2):
        super(ConcatFusionNet, self).__init__()
        self.fc1 = nn.Linear(cnn_dim + bert_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, cnn_x, bert_x):
        merged = torch.cat([cnn_x, bert_x], dim=-1)
        out = self.fc1(merged)
        out = self.relu(out)
        out = self.drop(out)
        out = self.fc2(out)
        return self.sigmoid(out)

# =========================================================================
# 🛠️ 3. 数据处理与指标函数
# =========================================================================
def prepare_test_data(data_path, is_csv=False):
    if is_csv:
        df = pd.read_csv(data_path)
        labels = 1 - df['label'].values.astype(int)
        seq_cols = df.columns[:-1]
        raw_sequences = ["".join([str(x) for x in row]) for row in df[seq_cols].values]
        clean_sequences = [s.upper().replace('U', 'T') for s in raw_sequences]
        return pd.DataFrame({'sequence': clean_sequences, 'label': labels})
    else:
        fasta_df = read_fasta(data_path)
        fasta_df['sequence'] = fasta_df['sequence'].apply(lambda x: str(x).upper().replace('U', 'T'))
        return fasta_df

def calc_all_metrics(y_true, y_prob):
    # 强制压平，确保绝对的一维数组匹配
    y_true = np.array(y_true, dtype=np.float32).flatten()
    y_prob = np.array(y_prob, dtype=np.float32).flatten()

    y_pred = (y_prob > 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    auc_val = roc_auc_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    sn = recall_score(y_true, y_pred)
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    except ValueError:
        sp = 0.0
    return acc, auc_val, mcc, f1, sn, sp

# =========================================================================
# 🚀 4. 核心消融执行逻辑
# =========================================================================
def evaluate_ablation(mod_type):
    print("\n" + "🔥" * 40)
    print(f" 开启 [{mod_type}] 全方位消融实验")
    print("🔥" * 40)

    cv_dir = os.path.join(REPO_ROOT, f"results/5fold_cv/{mod_type}")
    params_path = os.path.join(REPO_ROOT, f"results/ultimate_search/{mod_type}/CHAMPION_MODEL/best_params.json")
    report_path = os.path.join(ABLATION_REPORT_DIR, f"{mod_type}_Ablation_Report.txt")

    if not os.path.exists(params_path) or not os.path.exists(cv_dir):
        print(f"  ⚠️ 跳过 [{mod_type}]！找不到最佳超参文件或 5-Fold 模型文件夹。")
        return

    with open(params_path, "r") as f:
        best_params = json.load(f)

    val_fasta_path = os.path.join(REPO_ROOT,
                                  f"dataset/training/{mod_type}.fasta")
    human_test_path = os.path.join(REPO_ROOT, f"dataset/independentdata/{mod_type}_101nt_test_set.csv")

    if not os.path.exists(val_fasta_path) or not os.path.exists(human_test_path):
        print(f"  ⚠️ 跳过 [{mod_type}]！找不到原始验证 FASTA 或 独立测试 CSV。")
        return

    print("  -> 正在读取并清洗数据集...")
    all_data_df = prepare_test_data(val_fasta_path, is_csv=False)
    human_test_df = prepare_test_data(human_test_path, is_csv=True)

    X = all_data_df['sequence'].values
    y = all_data_df['label'].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    metrics = {
        'BERT_Only': {m: [] for m in ['acc', 'auc', 'mcc', 'f1', 'sn', 'sp']},
        'CNN_Only': {m: [] for m in ['acc', 'auc', 'mcc', 'f1', 'sn', 'sp']},
        'Concat_Only': {m: [] for m in ['acc', 'auc', 'mcc', 'f1', 'sn', 'sp']}
    }

    test_probs_bert = []
    test_probs_cnn = []
    test_probs_concat = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"\n  ================ [ Fold {fold} ] ================")
        print("  -> 加载已保存模型，提取特征与单分支预测...")
        train_data = all_data_df.iloc[train_idx].reset_index(drop=True)
        val_data = all_data_df.iloc[val_idx].reset_index(drop=True)
        fold_dir = os.path.join(cv_dir, f"fold_{fold}")

        bert_path = os.path.join(fold_dir, "bert")
        cnn_path = os.path.join(fold_dir, "cnn.pt")

        tokenizer = AutoTokenizer.from_pretrained(bert_path, trust_remote_code=True, local_files_only=True)

        cnn_model = CustomModel(cnn_out_dim=best_params["cnn_out_dim"], dropout_rate=best_params["cnn_dropout"]).to(
            device)
        cnn_model.load_state_dict(torch.load(cnn_path, map_location=device))
        cnn_model.eval()

        # 🚨 重点修复：处理 (Batch, 2) 输出冲突
        def get_cnn_probs_and_feats(dataset):
            loader = DataLoader(CNNDataset(dataset), batch_size=GLOBAL_BATCH_SIZE, shuffle=False)
            probs, feats = [], []
            with torch.no_grad():
                for data, _ in loader:
                    b_x1, b_x2, b_x3, b_x4 = [d.permute(0, 2, 1).to(device) for d in data]
                    feats.append(cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=True).cpu().numpy())

                    pred = cnn_model(b_x1, b_x2, b_x3, b_x4, extract_feature=False)

                    # 探测维度：如果是多分类输出(B, 2)，进行 softmax 并取阳性概率 [:, 1]
                    if pred.dim() == 2 and pred.shape[1] == 2:
                        pred = torch.softmax(pred, dim=1)[:, 1]

                    probs.append(pred.cpu().numpy())

            # 安全压平，此时每个样本绝对只有一个值
            return np.concatenate(probs).flatten(), np.concatenate(feats)

        val_cnn_probs, val_cnn_feats = get_cnn_probs_and_feats(val_data)
        test_cnn_probs, test_cnn_feats = get_cnn_probs_and_feats(human_test_df)
        _, train_cnn_feats = get_cnn_probs_and_feats(train_data)

        del cnn_model
        torch.cuda.empty_cache()

        # 🟢 提取 BERT 特征
        temp_bert = DNABERT2Classifier(MODEL_NAME)
        train_bert_feats = extract_bert_features(temp_bert, bert_path, tokenizer, train_data,
                                                 batch_size=GLOBAL_BATCH_SIZE, device=device)
        val_bert_feats = extract_bert_features(temp_bert, bert_path, tokenizer, val_data, batch_size=GLOBAL_BATCH_SIZE,
                                               device=device)
        test_bert_feats = extract_bert_features(temp_bert, bert_path, tokenizer, human_test_df,
                                                batch_size=GLOBAL_BATCH_SIZE, device=device)
        del temp_bert
        torch.cuda.empty_cache()

        # -------------------------------------------------------------
        # 🟢 训练单分支与拼接头
        # -------------------------------------------------------------
        print("  -> 正在光速拟合 BERT-Only 和 Concat-Only 的比对网络...")
        bert_head = SingleBranchNet(input_dim=768, hidden_dim=best_params["fusion_hidden_dim"]).to(device)
        concat_model = ConcatFusionNet(cnn_dim=best_params["cnn_out_dim"], bert_dim=768,
                                       hidden_dim=best_params["fusion_hidden_dim"]).to(device)

        opt_bert = torch.optim.Adam(bert_head.parameters(), lr=best_params["fusion_lr"])
        opt_concat = torch.optim.Adam(concat_model.parameters(), lr=best_params["fusion_lr"])
        criterion = nn.BCELoss()

        tr_c_feat = torch.tensor(train_cnn_feats, dtype=torch.float32).to(device)
        tr_b_feat = torch.tensor(train_bert_feats, dtype=torch.float32).to(device)
        tr_y = torch.tensor(train_data['label'].values, dtype=torch.float32).flatten().to(device)

        bert_head.train()
        concat_model.train()
        for epoch in range(50):
            opt_bert.zero_grad()
            out_b = bert_head(tr_b_feat).flatten()
            loss_b = criterion(out_b, tr_y)
            loss_b.backward()
            opt_bert.step()

            opt_concat.zero_grad()
            out_c = concat_model(tr_c_feat, tr_b_feat).flatten()
            loss_c = criterion(out_c, tr_y)
            loss_c.backward()
            opt_concat.step()

        print("  -> 执行本折消融指标评估...")
        bert_head.eval()
        concat_model.eval()
        with torch.no_grad():
            val_b_feat_t = torch.tensor(val_bert_feats, dtype=torch.float32).to(device)
            test_b_feat_t = torch.tensor(test_bert_feats, dtype=torch.float32).to(device)
            val_c_feat_t = torch.tensor(val_cnn_feats, dtype=torch.float32).to(device)
            test_c_feat_t = torch.tensor(test_cnn_feats, dtype=torch.float32).to(device)

            val_bert_probs = bert_head(val_b_feat_t).cpu().numpy().flatten()
            test_bert_probs = bert_head(test_b_feat_t).cpu().numpy().flatten()

            val_concat_probs = concat_model(val_c_feat_t, val_b_feat_t).cpu().numpy().flatten()
            test_concat_probs = concat_model(test_c_feat_t, test_b_feat_t).cpu().numpy().flatten()

        # -------------------------------------------------------------
        # 📊 收集并计算五折验证的所有指标
        # -------------------------------------------------------------
        val_y = val_data['label'].values.astype(int)

        for name, probs in zip(['BERT_Only', 'CNN_Only', 'Concat_Only'],
                               [val_bert_probs, val_cnn_probs, val_concat_probs]):
            acc, auc_val, mcc, f1, sn, sp = calc_all_metrics(val_y, probs)
            metrics[name]['acc'].append(acc)
            metrics[name]['auc'].append(auc_val)
            metrics[name]['mcc'].append(mcc)
            metrics[name]['f1'].append(f1)
            metrics[name]['sn'].append(sn)
            metrics[name]['sp'].append(sp)

        test_probs_bert.append(test_bert_probs)
        test_probs_cnn.append(test_cnn_probs)
        test_probs_concat.append(test_concat_probs)

        del bert_head, concat_model, tr_c_feat, tr_b_feat
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # -------------------------------------------------------------
    # 📈 计算独立测试集集成指标 (Soft Voting) 并写入报告
    # -------------------------------------------------------------
    print(f"\n  -> 汇总 {mod_type} 的五折性能与独立测试集泛化指标...")
    test_y = human_test_df['label'].values.astype(int)

    test_metrics_bert = calc_all_metrics(test_y, np.mean(test_probs_bert, axis=0))
    test_metrics_cnn = calc_all_metrics(test_y, np.mean(test_probs_cnn, axis=0))
    test_metrics_concat = calc_all_metrics(test_y, np.mean(test_probs_concat, axis=0))

    def format_val_str(metrics_dict, model_name):
        return (f"  [{model_name}]\n"
                f"    Accuracy : {np.mean(metrics_dict[model_name]['acc']):.4f} ± {np.std(metrics_dict[model_name]['acc']):.4f}\n"
                f"    AUC      : {np.mean(metrics_dict[model_name]['auc']):.4f} ± {np.std(metrics_dict[model_name]['auc']):.4f}\n"
                f"    MCC      : {np.mean(metrics_dict[model_name]['mcc']):.4f} ± {np.std(metrics_dict[model_name]['mcc']):.4f}\n"
                f"    F1-Score : {np.mean(metrics_dict[model_name]['f1']):.4f} ± {np.std(metrics_dict[model_name]['f1']):.4f}\n"
                f"    Sn (TPR) : {np.mean(metrics_dict[model_name]['sn']):.4f} ± {np.std(metrics_dict[model_name]['sn']):.4f}\n"
                f"    Sp (TNR) : {np.mean(metrics_dict[model_name]['sp']):.4f} ± {np.std(metrics_dict[model_name]['sp']):.4f}\n\n")

    def format_test_str(test_tuple, model_name):
        acc, auc_val, mcc, f1, sn, sp = test_tuple
        return (f"  [{model_name}]\n"
                f"    Accuracy : {acc:.4f}\n"
                f"    AUC      : {auc_val:.4f}\n"
                f"    MCC      : {mcc:.4f}\n"
                f"    F1-Score : {f1:.4f}\n"
                f"    Sn (TPR) : {sn:.4f}\n"
                f"    Sp (TNR) : {sp:.4f}\n\n")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"========== {mod_type} 核心消融实验完整指标报告 ==========\n\n")

        f.write("【1. 内部五折交叉验证 (5-Fold CV Mean ± SD)】\n\n")
        f.write(format_val_str(metrics, 'BERT_Only'))
        f.write(format_val_str(metrics, 'CNN_Only'))
        f.write(format_val_str(metrics, 'Concat_Only'))
        f.write("  💡 (注：最终双分支门控 Gated Fusion 的完整指标请参考此前的系统主报告。)\n\n")
        f.write("-" * 50 + "\n\n")

        f.write("【2. 人类独立测试集 (Independent Test Set Soft Voting Ensemble)】\n\n")
        f.write(format_test_str(test_metrics_bert, 'BERT_Only'))
        f.write(format_test_str(test_metrics_cnn, 'CNN_Only'))
        f.write(format_test_str(test_metrics_concat, 'Concat_Only'))
        f.write("  💡 (注：最终双分支门控 Gated Fusion 的完整指标请参考此前的系统主报告。)\n")

    print(f"🎉 [{mod_type}] 成功！报告已存入: {report_path}\n")

# =========================================================================
# 启动入口 (全局监控)
# =========================================================================
if __name__ == "__main__":
    try:
        print("\n" + "*" * 60)
        print("🟢 主程序启动：即将执行批量消融实验...")
        print("*" * 60)
        for mod in MOD_TYPES:
            evaluate_ablation(mod)
        print(f"\n🏁 恭喜！全部消融实验顺利结束！请前往 {ABLATION_REPORT_DIR} 查看所有结果报告。")
    except Exception as e:
        print(f"\n❌ [执行拦截] 程序运行中发生错误！")
        print(f"错误详情:\n{e}")
        import traceback

        traceback.print_exc()
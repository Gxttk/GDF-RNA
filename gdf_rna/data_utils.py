# data_utils.py
import numpy as np
import torch
from torch.utils.data import Dataset
from collections import Counter


# 提取 4 组理化特征 (剥离冗余频率特征版)
def get_feature(df):
    def binary(s):
        Encode = {'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0], 'G': [0, 0, 1, 0], 'U': [0, 0, 0, 1], 'T': [0, 0, 0, 1],
                  'N': [0, 0, 0, 0]}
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
        dic = {'A': [0.1260], 'C': [0.1340], 'G': [0.0806], 'T': [0.1335], 'U': [0.1335], 'N': [0]}
        return np.array([dic.get(x, [0]) for x in s])

    def calculate_chem(s):
        bases = {'A': [1, 1, 1], 'C': [0, 1, 0], 'G': [1, 0, 0], 'T': [0, 0, 1], 'U': [0, 0, 1], 'N': [0, 0, 0]}
        f = [];
        counts = {'A': 0, 'C': 0, 'G': 0, 'T': 0, 'U': 0}
        for i, c in enumerate(s):
            if c in counts: counts[c] += 1
            p = bases.get(c, [0, 0, 0]).copy()
            if c != 'N':
                p.append(np.round(counts[c] / float(i + 1), 2))
            else:
                p.append(0)
            f.append(p)
        return f

    one_hot, chem, eiip, enac = [], [], [], []
    for i in df.sequence.values:
        one_hot.append(binary(i))
        chem.append(calculate_chem(i))
        eiip.append(EIIP(i))
        enac.append(np.array(ENAC(i, window=5)).reshape(4, -1).T)

    return np.array(one_hot), np.array(chem), np.array(eiip), np.array(enac)


# CNN 的专属数据集
class CNNDataset(Dataset):
    def __init__(self, df):
        W, X, Y, Z = get_feature(df)
        self.w, self.x, self.y, self.z = map(lambda t: torch.tensor(t, dtype=torch.float32), [W, X, Y, Z])
        self.len = X.shape[0]
        self.label = df.label.values

    def __getitem__(self, index):
        return (self.w[index], self.x[index], self.y[index], self.z[index]), torch.tensor(float(self.label[index]),
                                                                                          dtype=torch.long)

    def __len__(self):
        return self.len


# 门控融合网络的专属数据集
class GatedRemixDataset(Dataset):
    def __init__(self, cnn_feats, bert_feats, labels):
        self.cnn_feats = cnn_feats.astype(np.float32)
        self.bert_feats = bert_feats.astype(np.float32)
        self.labels = labels.astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.cnn_feats[idx]), torch.tensor(self.bert_feats[idx]), torch.tensor(self.labels[idx])
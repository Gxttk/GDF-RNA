import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput


# 1. DNABERT-2 分类头包装器
class DNABERT2Classifier(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=True
        )
        self.classifier = nn.Linear(768, 2)
        self.config = self.bert.config
        self.config.num_labels = 2

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_token_state = outputs[0][:, 0, :]
        logits = self.classifier(cls_token_state)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, 2), labels.view(-1).long())
        return SequenceClassifierOutput(loss=loss, logits=logits)


# 2. 带有 GroupNorm (GN) 和 GLU 的一维残差块
class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=8):
        super(ResidualBlock1D, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        # 确保 groups 能够被 out_channels 整除，默认为 8
        gn1_groups = min(groups, out_channels) if out_channels % groups == 0 else 1
        self.gn1 = nn.GroupNorm(num_groups=gn1_groups, num_channels=out_channels)

        # GLU 会使通道数减半，因此卷积输出设为目标的 2 倍
        self.conv2 = nn.Conv1d(out_channels, out_channels * 2, kernel_size, padding=padding)
        gn2_groups = min(groups, out_channels * 2) if (out_channels * 2) % groups == 0 else 1
        self.gn2 = nn.GroupNorm(num_groups=gn2_groups, num_channels=out_channels * 2)

        # 残差捷径 (Shortcut)
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.GroupNorm(num_groups=gn1_groups, num_channels=out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out = F.glu(out, dim=1)  # 门控激活
        out += residual
        return F.relu(out)


# 3. 升级版理化 CNN 网络 (包含残差、GN、GLU)
class CustomModel(nn.Module):
    def __init__(self, cnn_out_dim=32, dropout_rate=0.5):
        super(CustomModel, self).__init__()

        # 四个并行分支 (利用残差块提取 Motif)
        self.res_block1 = ResidualBlock1D(in_channels=4, out_channels=32)
        self.max_pool1 = nn.MaxPool1d(2, 2)

        self.res_block2 = ResidualBlock1D(in_channels=4, out_channels=32)
        self.max_pool2 = nn.MaxPool1d(2, 2)

        self.res_block3 = ResidualBlock1D(in_channels=1, out_channels=16)
        self.max_pool3 = nn.MaxPool1d(2, 2)

        self.res_block4 = ResidualBlock1D(in_channels=4, out_channels=32)
        self.max_pool4_1 = nn.MaxPool1d(2, 2)

        # 融合后的深层残差块 (32+32+16+32 = 112)
        self.res_block_fusion = ResidualBlock1D(in_channels=112, out_channels=32)
        self.max_pool_fusion = nn.MaxPool1d(2, 2)

        self.conv_final = nn.Conv1d(32, 16, 3, padding=1)
        self.gn_final = nn.GroupNorm(num_groups=8, num_channels=16)

        # 101nt 经过两次 MaxPool1d(2,2) 后约为 25
        self.fc1 = nn.Linear(16 * 25, 64)
        self.fc2 = nn.Linear(64, cnn_out_dim)
        self.fc3 = nn.Linear(cnn_out_dim, 2)

        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(0.3)
        self.dropout3 = nn.Dropout(dropout_rate)
        self.flatten = nn.Flatten()

    def forward(self, x1, x2, x3, x4, extract_feature=False):
        x1 = self.max_pool1(self.res_block1(x1))
        x2 = self.max_pool2(self.res_block2(x2))
        x3 = self.max_pool3(self.res_block3(x3))
        x4 = self.max_pool4_1(self.res_block4(x4))

        x = self.dropout1(torch.cat((x1, x2, x3, x4), dim=1))
        x = self.dropout2(self.max_pool_fusion(self.res_block_fusion(x)))

        x = self.flatten(F.relu(self.gn_final(self.conv_final(x))))
        x = self.dropout3(F.relu(self.fc1(x)))

        dense_feature = F.relu(self.fc2(x))
        if extract_feature:
            return dense_feature
        return self.fc3(dense_feature)


# 4. Gated Fusion 门控融合网络
class GatedFusionNet(nn.Module):
    def __init__(self, cnn_dim=32, bert_dim=768, hidden_dim=128):
        super().__init__()
        self.proj_cnn = nn.Linear(cnn_dim, hidden_dim)
        self.proj_bert = nn.Linear(bert_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, cnn_feat, bert_feat):
        h_cnn = F.relu(self.proj_cnn(cnn_feat))
        h_bert = F.relu(self.proj_bert(bert_feat))

        combined = torch.cat([h_cnn, h_bert], dim=1)
        g = torch.sigmoid(self.gate(combined))

        fused_feat = g * h_cnn + (1 - g) * h_bert
        return self.classifier(fused_feat)
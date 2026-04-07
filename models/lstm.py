from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMTextClassifier(nn.Module):
    """
    BiLSTM 对比模型。
    为公平对比，隐藏维度与层数由外部配置传入，训练超参与 Transformer 共用。
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        pad_idx: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)

        out_dim = 1 if num_classes == 2 else num_classes
        self.classifier = nn.Linear(hidden_dim * 2, out_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        out, _ = self.lstm(x)

        # 与 Transformer 一致，取序列首位（对应 <cls>）表示用于分类
        cls_feat = out[:, 0, :]
        cls_feat = self.dropout(cls_feat)
        logits = self.classifier(cls_feat)
        return logits

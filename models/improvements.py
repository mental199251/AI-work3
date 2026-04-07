from __future__ import annotations

import torch
import torch.nn as nn

from models.transformer import TransformerTextClassifier


def build_lightweight_transformer(
    vocab_size: int,
    num_classes: int,
    pad_idx: int,
    embed_dim: int,
    ff_hidden_dim: int,
    dropout: float,
    max_len: int,
) -> TransformerTextClassifier:
    """改进1：精简模型（层数 4->2，头数 8->4）。"""
    return TransformerTextClassifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
        pad_idx=pad_idx,
        embed_dim=embed_dim,
        num_heads=4,
        num_layers=2,
        ff_hidden_dim=ff_hidden_dim,
        dropout=dropout,
        max_len=max_len,
        pos_encoding_type="sinusoidal",
        use_relative_position_bias=False,
    )


def build_enhanced_position_transformer(
    vocab_size: int,
    num_classes: int,
    pad_idx: int,
    embed_dim: int,
    num_heads: int,
    num_layers: int,
    ff_hidden_dim: int,
    dropout: float,
    max_len: int,
) -> TransformerTextClassifier:
    """改进2：可学习位置编码 + 相对位置偏置。"""
    return TransformerTextClassifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
        pad_idx=pad_idx,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_hidden_dim=ff_hidden_dim,
        dropout=dropout,
        max_len=max_len,
        pos_encoding_type="learnable",
        use_relative_position_bias=True,
    )


class ConvFeatureEnhancer(nn.Module):
    """可选第三改进：1D 卷积提取局部特征（默认不启用）。"""

    def __init__(self, embed_dim: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=kernel_size, padding=padding)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D] -> [B, D, L] 做卷积，再转回 [B, L, D]
        residual = x
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.act(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)
        x = self.norm(x + residual)
        return x

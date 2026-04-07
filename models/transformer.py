from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """正弦余弦位置编码（不可学习）。"""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class LearnablePositionalEncoding(nn.Module):
    """可学习位置编码。"""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        if seq_len > self.max_len:
            raise ValueError(f"序列长度 {seq_len} 超过可学习位置编码上限 {self.max_len}")
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
        return x + self.pos_embed(positions)


class RelativePositionBias(nn.Module):
    """相对位置偏置：为每个头提供 [L, L] 的可学习偏置。"""

    def __init__(self, num_heads: int, max_len: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.max_len = max_len
        self.bias_table = nn.Embedding(2 * max_len - 1, num_heads)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        # 构造相对位置索引，范围 [-max_len+1, max_len-1]
        pos = torch.arange(seq_len, device=device)
        rel = pos[:, None] - pos[None, :]
        rel = rel.clamp(-(self.max_len - 1), self.max_len - 1)
        rel_index = rel + (self.max_len - 1)

        # 输出形状 [1, heads, L, L]，用于加到注意力分数上
        bias = self.bias_table(rel_index)  # [L, L, heads]
        bias = bias.permute(2, 0, 1).unsqueeze(0)
        return bias


class SelfAttention(nn.Module):
    """Scaled Dot-Product Attention。"""

    def __init__(self, head_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.scale = math.sqrt(head_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rel_pos_bias: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 自注意力计算逻辑：QK^T / sqrt(dk)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # 可选：在注意力分数中加入相对位置偏置（改进2）
        if rel_pos_bias is not None:
            scores = scores + rel_pos_bias

        # mask 中 0 表示 padding 位置，需要在 softmax 前屏蔽
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 对 Value 做加权求和
        context = torch.matmul(attn_weights, v)
        return context, attn_weights


class MultiHeadAttention(nn.Module):
    """多头注意力：拆分头并行计算，再拼接输出。"""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        use_relative_position_bias: bool = False,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim 必须能被 num_heads 整除")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.attn = SelfAttention(self.head_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

        self.rel_pos = (
            RelativePositionBias(num_heads=num_heads, max_len=max_len)
            if use_relative_position_bias
            else None
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        x = x.view(bsz, seq_len, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)  # [B, H, L, D]

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, seq_len, _ = x.size()
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(bsz, seq_len, self.embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        rel_pos_bias = None
        if self.rel_pos is not None:
            rel_pos_bias = self.rel_pos(seq_len=x.size(1), device=x.device)

        context, attn_weights = self.attn(
            q=q,
            k=k,
            v=v,
            attn_mask=attn_mask,
            rel_pos_bias=rel_pos_bias,
        )

        # 多头注意力拼接：并行头输出 concat 后线性映射
        context = self._merge_heads(context)
        output = self.out_proj(context)
        output = self.dropout(output)
        return output, attn_weights


class PositionwiseFeedForward(nn.Module):
    """前馈网络：Linear -> GELU -> Dropout -> Linear。"""

    def __init__(self, embed_dim: int, ff_hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """标准 Encoder 层：MHA + FFN + Residual + LayerNorm。"""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_hidden_dim: int,
        dropout: float = 0.1,
        use_relative_position_bias: bool = False,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.mha = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            use_relative_position_bias=use_relative_position_bias,
            max_len=max_len,
        )
        self.ffn = PositionwiseFeedForward(embed_dim, ff_hidden_dim, dropout=dropout)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 残差连接 + LayerNorm（注意力子层）
        attn_out, _ = self.mha(x, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # 残差连接 + LayerNorm（前馈子层）
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class TransformerEncoder(nn.Module):
    """堆叠 N 层 Encoder。"""

    def __init__(
        self,
        num_layers: int,
        embed_dim: int,
        num_heads: int,
        ff_hidden_dim: int,
        dropout: float = 0.1,
        use_relative_position_bias: bool = False,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_hidden_dim=ff_hidden_dim,
                    dropout=dropout,
                    use_relative_position_bias=use_relative_position_bias,
                    max_len=max_len,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        return x


class TransformerTextClassifier(nn.Module):
    """完整文本分类模型：Embedding + PosEnc + Encoder + 分类头。"""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        pad_idx: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_hidden_dim: int = 512,
        dropout: float = 0.1,
        max_len: int = 256,
        pos_encoding_type: str = "sinusoidal",
        use_relative_position_bias: bool = False,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.num_classes = num_classes

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_dropout = nn.Dropout(dropout)

        if pos_encoding_type == "sinusoidal":
            self.pos_encoding = SinusoidalPositionalEncoding(embed_dim, max_len=max_len)
        elif pos_encoding_type == "learnable":
            self.pos_encoding = LearnablePositionalEncoding(embed_dim, max_len=max_len)
        else:
            raise ValueError("pos_encoding_type 仅支持 'sinusoidal' 或 'learnable'")

        self.encoder = TransformerEncoder(
            num_layers=num_layers,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            dropout=dropout,
            use_relative_position_bias=use_relative_position_bias,
            max_len=max_len,
        )

        # 分类头：二分类输出 1 维（训练时用 BCEWithLogitsLoss）；多分类输出 C 维
        out_dim = 1 if num_classes == 2 else num_classes
        self.classifier = nn.Linear(embed_dim, out_dim)

    def _build_attention_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        # 构建 padding mask: [B, 1, 1, L]
        mask = (input_ids != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return mask

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        x = self.pos_encoding(x)
        x = self.embed_dropout(x)

        attn_mask = self._build_attention_mask(input_ids)
        x = self.encoder(x, attn_mask=attn_mask)

        # 使用 <cls> 位置特征进行分类
        cls_feat = x[:, 0, :]
        logits = self.classifier(cls_feat)
        return logits

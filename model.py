"""
Transformer (Encoder–Decoder) from scratch.

Implements every component of "Attention Is All You Need" (Vaswani et al., 2017):
  - Scaled Dot-Product Attention  (Section 3.2.1)
  - Multi-Head Attention           (Section 3.2.2)
  - Position-wise Feed-Forward     (Section 3.3)
  - Positional Encoding            (Section 3.5)
  - Encoder / Decoder stacks       (Section 3.1)

No use of nn.Transformer — every component is built from primitives.

Reference: https://arxiv.org/abs/1706.03762
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Positional Encoding (Section 3.5)
# ---------------------------------------------------------------------------
# "Since our model contains no recurrence and no convolution, in order
#  for the model to make use of the order of the sequence, we must inject
#  some information about the relative or absolute position of the tokens."
#
# PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
# PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Section 3.5)."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # (1, max_len, d_model) — broadcasts over batch dimension
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model) → same shape."""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Scaled Dot-Product Attention (Section 3.2.1)
# ---------------------------------------------------------------------------
# Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
#
# "We suspect that for large values of d_k, the dot products grow large
#  in magnitude, pushing the softmax function into regions where it has
#  extremely small gradients."


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core attention computation.

    Args:
        query: (batch, heads, seq_q, d_k)
        key:   (batch, heads, seq_k, d_k)
        value: (batch, heads, seq_k, d_v)
        mask:  broadcastable to (batch, heads, seq_q, seq_k)

    Returns:
        output:  (batch, heads, seq_q, d_v)
        weights: (batch, heads, seq_q, seq_k)
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = F.softmax(scores, dim=-1)

    if dropout is not None:
        weights = dropout(weights)

    output = torch.matmul(weights, value)
    return output, weights


# ---------------------------------------------------------------------------
# Multi-Head Attention (Section 3.2.2)
# ---------------------------------------------------------------------------
# MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
# where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention (Section 3.2.2).

    Splits d_model into h parallel heads of dimension d_k = d_model / h,
    allowing the model to attend to information from different
    representation subspaces simultaneously.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            query: (batch, seq_q, d_model)
            key:   (batch, seq_k, d_model)
            value: (batch, seq_k, d_model)
            mask:  (batch, 1, 1, seq_k) or (batch, 1, seq_q, seq_k)

        Returns:
            (batch, seq_q, d_model)
        """
        batch_size = query.size(0)

        # Project and reshape: (batch, seq, d_model) → (batch, heads, seq, d_k)
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # Attention
        attn_out, _ = scaled_dot_product_attention(Q, K, V, mask, self.dropout)

        # Concat heads: (batch, seq_q, d_model)
        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        )

        return self.W_o(attn_out)


# ---------------------------------------------------------------------------
# Position-wise Feed-Forward Network (Section 3.3)
# ---------------------------------------------------------------------------
# FFN(x) = max(0, xW_1 + b_1) W_2 + b_2


class PositionwiseFeedForward(nn.Module):
    """Two linear transformations with ReLU activation (Section 3.3)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ---------------------------------------------------------------------------
# Encoder (Section 3.1)
# ---------------------------------------------------------------------------
# "Each layer has two sub-layers: multi-head self-attention and a
#  position-wise feed-forward network. We employ a residual connection
#  around each, followed by layer normalization."


class EncoderLayer(nn.Module):
    """Single encoder layer: self-attention → FFN, each with residual + norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        attn = self.self_attn(src, src, src, mask=src_mask)
        src = self.norm1(src + self.dropout1(attn))

        ff = self.feed_forward(src)
        src = self.norm2(src + self.dropout2(ff))

        return src


class Encoder(nn.Module):
    """Full encoder: embedding + positional encoding + N layers."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        max_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Section 3.4: scale embeddings by sqrt(d_model)
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


# ---------------------------------------------------------------------------
# Decoder (Section 3.1)
# ---------------------------------------------------------------------------
# "The decoder inserts a third sub-layer, which performs multi-head attention
#  over the output of the encoder stack."


class DecoderLayer(nn.Module):
    """Single decoder layer: masked self-attn → cross-attn → FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Masked self-attention
        attn = self.self_attn(tgt, tgt, tgt, mask=tgt_mask)
        tgt = self.norm1(tgt + self.dropout1(attn))

        # Cross-attention (queries from decoder, keys/values from encoder)
        cross = self.cross_attn(tgt, enc_output, enc_output, mask=src_mask)
        tgt = self.norm2(tgt + self.dropout2(cross))

        # Feed-forward
        ff = self.feed_forward(tgt)
        tgt = self.norm3(tgt + self.dropout3(ff))

        return tgt


class Decoder(nn.Module):
    """Full decoder: embedding + positional encoding + N layers."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        max_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, enc_output, tgt_mask, src_mask)
        return self.norm(x)


# ---------------------------------------------------------------------------
# Full Transformer
# ---------------------------------------------------------------------------


class Transformer(nn.Module):
    """
    Encoder–Decoder Transformer for sequence-to-sequence tasks.

    Implements the full architecture from "Attention Is All You Need."
    No use of nn.Transformer — every component is built from primitives.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        max_len: int = 5000,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx

        self.encoder = Encoder(
            src_vocab_size, d_model, n_heads, d_ff, n_layers, max_len, dropout
        )
        self.decoder = Decoder(
            tgt_vocab_size, d_model, n_heads, d_ff, n_layers, max_len, dropout
        )
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

        self._init_parameters()

    def _init_parameters(self):
        """Xavier uniform initialization for all parameters."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """Padding mask: (batch, 1, 1, src_len). 1 = attend, 0 = ignore."""
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """Combined padding + causal mask: (batch, 1, tgt_len, tgt_len)."""
        tgt_pad = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        tgt_len = tgt.size(1)
        tgt_causal = (
            torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device))
            .bool()
            .unsqueeze(0)
            .unsqueeze(0)
        )
        return tgt_pad & tgt_causal

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src: (batch, src_len) — source token indices
            tgt: (batch, tgt_len) — target token indices

        Returns:
            logits: (batch, tgt_len, tgt_vocab_size)
        """
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)

        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, tgt_mask, src_mask)

        return self.output_projection(dec_output)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_model(src_vocab_size: int, tgt_vocab_size: int, cfg: "Config") -> Transformer:
    """Construct a Transformer from a Config object."""
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        d_ff=cfg.model.d_ff,
        max_len=cfg.model.max_seq_len,
        dropout=cfg.model.dropout,
        pad_idx=cfg.tokens.PAD_IDX,
    )
    return model

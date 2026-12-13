"""Sequential and non-sequential models for next-pitch prediction.

Tensor shapes (``B`` batch, ``T`` sequence length, ``E`` embedding size,
``H`` hidden size, ``V = 128`` pitch vocabulary)::

    input ids          (B, T)          int64, values 0..127
    embedding          (B, T, E)
    recurrent output   (B, T, H)       one hidden state per position
    final hidden       (B, H)          output at the last time step
    logits             (B, V)          unnormalised next-pitch scores
    loss               scalar          cross_entropy(logits, y), y is (B,)

The recurrent models read the window left-to-right.  Only the final hidden
state is classified: the whole context is summarised into a distribution over
the next pitch.  This mirrors autoregressive generation, where at every step
the model sees the last ``T`` notes and predicts note ``T+1``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import config


class PitchRNN(nn.Module):
    """Embedding -> GRU/LSTM -> linear next-pitch classifier."""

    def __init__(
        self,
        vocab_size: int = config.VOCAB_SIZE,
        embedding_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.2,
        rnn_type: str = "gru",
        tie_weights: bool = False,
    ) -> None:
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        rnn_cls = nn.GRU if self.rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, vocab_size)
        if tie_weights:
            if embedding_dim != vocab_size:
                raise ValueError("weight tying requires embedding_dim == vocab_size")
            self.head.weight = self.embedding.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(x))
        out, _ = self.rnn(emb)
        return self.head(self.dropout(out[:, -1, :]))


class PitchMLP(nn.Module):
    """Non-sequential control: flatten the window and classify with an MLP.

    It sees exactly the same tokens as the RNN but has no weight sharing or
    recurrent state, so a comparison isolates the value of sequence modelling.
    """

    def __init__(
        self,
        seq_len: int,
        vocab_size: int = config.VOCAB_SIZE,
        embedding_dim: int = 64,
        hidden_size: int = 512,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * embedding_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, vocab_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.embedding(x))


class PitchTransformer(nn.Module):
    """Small causal transformer encoder with learned positional embeddings."""

    def __init__(
        self,
        seq_len: int,
        vocab_size: int = config.VOCAB_SIZE,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(pos)
        mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        h = self.encoder(h, mask=mask)
        return self.head(self.norm(h[:, -1, :]))


def build_model(cfg: dict) -> nn.Module:
    """Instantiate a model from a run configuration dictionary."""
    kind = cfg.get("model_type", "gru").lower()
    if kind in ("gru", "lstm"):
        return PitchRNN(
            embedding_dim=cfg.get("embedding_dim", 128),
            hidden_size=cfg.get("hidden_size", 256),
            num_layers=cfg.get("num_layers", 1),
            dropout=cfg.get("dropout", 0.2),
            rnn_type=kind,
            tie_weights=cfg.get("tie_weights", False),
        )
    if kind == "mlp":
        return PitchMLP(
            seq_len=cfg["seq_len"],
            embedding_dim=cfg.get("embedding_dim", 64),
            hidden_size=cfg.get("hidden_size", 512),
            dropout=cfg.get("dropout", 0.3),
        )
    if kind == "transformer":
        return PitchTransformer(
            seq_len=cfg["seq_len"],
            d_model=cfg.get("embedding_dim", 128),
            nhead=cfg.get("nhead", 4),
            num_layers=cfg.get("num_layers", 2),
            dim_feedforward=cfg.get("hidden_size", 256),
            dropout=cfg.get("dropout", 0.15),
        )
    raise ValueError(f"unknown model_type: {kind}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

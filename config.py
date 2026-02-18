"""
Configuration for Transformer (Vaswani et al., 2017).

Architecture defaults follow Table 3 of the paper, scaled down
for single-GPU training on Multi30k (~29k sentence pairs).

Reference: https://arxiv.org/abs/1706.03762
"""

from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class ModelConfig:
    """Section 3: Model Architecture."""

    d_model: int = 256  # Embedding dimension (paper: 512)
    n_heads: int = 8  # Attention heads (paper: 8)
    n_layers: int = 3  # Encoder/Decoder layers (paper: 6)
    d_ff: int = 512  # Feed-forward inner dim (paper: 2048)
    max_seq_len: int = 128  # Maximum sequence length
    dropout: float = 0.1  # Dropout rate (Section 5.4)


@dataclass
class TrainingConfig:
    """Section 5.3: Optimizer & Section 5.4: Regularization."""

    batch_size: int = 128
    num_epochs: int = 20
    label_smoothing: float = 0.1  # Section 5.4
    warmup_steps: int = 4000  # Section 5.3
    adam_betas: tuple = (0.9, 0.98)  # Section 5.3
    adam_eps: float = 1e-9  # Section 5.3
    grad_clip: float = 1.0  # Gradient clipping max norm
    num_workers: int = 2  # DataLoader workers


@dataclass
class DataConfig:
    """Data processing settings."""

    min_freq: int = 2  # Minimum token frequency for vocab
    src_lang: str = "de"  # Source language
    tgt_lang: str = "en"  # Target language


@dataclass
class SpecialTokens:
    """Token indices — must match Vocabulary build order."""

    PAD_IDX: int = 0
    SOS_IDX: int = 1
    EOS_IDX: int = 2
    UNK_IDX: int = 3


@dataclass
class Config:
    """Top-level configuration container."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    tokens: SpecialTokens = field(default_factory=SpecialTokens)

    # Paths
    checkpoint_dir: Path = Path("checkpoints")
    results_dir: Path = Path("results")

    # Device
    device: torch.device = field(
        default_factory=lambda: torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )

    # Reproducibility
    seed: int = 42

    def __post_init__(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        assert self.model.d_model % self.model.n_heads == 0, (
            f"d_model ({self.model.d_model}) must be divisible by "
            f"n_heads ({self.model.n_heads})"
        )

    def __repr__(self) -> str:
        lines = [
            "=" * 50,
            "Transformer Configuration",
            "=" * 50,
            f"  d_model={self.model.d_model}, heads={self.model.n_heads}, "
            f"layers={self.model.n_layers}, d_ff={self.model.d_ff}",
            f"  head_dim={self.model.d_model // self.model.n_heads}",
            f"  dropout={self.model.dropout}, "
            f"label_smoothing={self.training.label_smoothing}",
            f"  batch_size={self.training.batch_size}, "
            f"epochs={self.training.num_epochs}",
            f"  warmup_steps={self.training.warmup_steps}",
            f"  device={self.device}",
            "=" * 50,
        ]
        return "\n".join(lines)

"""
Utilities: learning rate scheduler, checkpoint I/O, plotting,
and reproducibility helpers.
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import Config


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Learning Rate Scheduler (Section 5.3)
# ---------------------------------------------------------------------------
# lrate = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))


class TransformerScheduler:
    """
    Noam learning rate schedule from Section 5.3.

    Linearly increases LR during warmup, then decays proportionally
    to the inverse square root of the step number.
    """

    def __init__(
        self, optimizer: torch.optim.Optimizer, d_model: int, warmup_steps: int
    ):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self._step = 0

    def step(self) -> None:
        self._step += 1
        lr = self._compute_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _compute_lr(self) -> float:
        s = max(self._step, 1)
        return self.d_model ** (-0.5) * min(
            s ** (-0.5), s * self.warmup_steps ** (-1.5)
        )

    def get_last_lr(self) -> float:
        return self._compute_lr()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def save_checkpoint(
    model: torch.nn.Module,
    cfg: Config,
    vocab_src_size: int,
    vocab_tgt_size: int,
    bleu_score: str,
    path: Path | None = None,
) -> Path:
    """Save model weights and config for reproducible loading."""
    if path is None:
        path = cfg.checkpoint_dir / "transformer_best.pt"

    save_dict = {
        "model_state_dict": model.state_dict(),
        "config": {
            "src_vocab_size": vocab_src_size,
            "tgt_vocab_size": vocab_tgt_size,
            "d_model": cfg.model.d_model,
            "n_heads": cfg.model.n_heads,
            "n_layers": cfg.model.n_layers,
            "d_ff": cfg.model.d_ff,
            "max_len": cfg.model.max_seq_len,
            "dropout": cfg.model.dropout,
        },
        "bleu_score": bleu_score,
    }
    torch.save(save_dict, path)
    print(f"Checkpoint saved to {path}")
    return path


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load a checkpoint dictionary."""
    return torch.load(path, map_location=device, weights_only=True)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_training_curves(
    train_losses: list[float], val_losses: list[float], save_path: Path | None = None
) -> None:
    """Plot and optionally save training/validation loss curves."""
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(epochs, train_losses, "b-o", label="Train Loss", markersize=4)
    ax.plot(epochs, val_losses, "r-o", label="Val Loss", markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Transformer Training Curves (DE → EN)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved to {save_path}")
    plt.show()


def count_parameters(model: torch.nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

"""
Training and validation logic.

Implements teacher-forced training with label smoothing,
the Noam LR schedule, and gradient clipping — all per the paper.
"""

from __future__ import annotations

import copy
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from utils import TransformerScheduler


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: TransformerScheduler,
    criterion: nn.Module,
    cfg: Config,
) -> float:
    """
    Train for one epoch with teacher forcing.

    Teacher forcing: input tgt[:, :-1], predict tgt[:, 1:].
    This ensures the model learns to predict the next token given
    all previous ground-truth tokens.
    """
    model.train()
    total_loss = 0.0
    n_tokens = 0

    for src, tgt in loader:
        src = src.to(cfg.device)
        tgt = tgt.to(cfg.device)

        # Teacher forcing shift
        tgt_input = tgt[:, :-1]  # Input: all tokens except last
        tgt_output = tgt[:, 1:]  # Target: all tokens except <sos>

        logits = model(src, tgt_input)

        # Flatten for cross-entropy
        logits_flat = logits.contiguous().view(-1, logits.size(-1))
        target_flat = tgt_output.contiguous().view(-1)

        loss = criterion(logits_flat, target_flat)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        optimizer.step()
        scheduler.step()

        n_tok = (target_flat != cfg.tokens.PAD_IDX).sum().item()
        total_loss += loss.item() * n_tok
        n_tokens += n_tok

    return total_loss / n_tokens


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    cfg: Config,
) -> float:
    """Evaluate on validation set. Returns average loss per token."""
    model.eval()
    total_loss = 0.0
    n_tokens = 0

    for src, tgt in loader:
        src = src.to(cfg.device)
        tgt = tgt.to(cfg.device)

        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        logits = model(src, tgt_input)
        logits_flat = logits.contiguous().view(-1, logits.size(-1))
        target_flat = tgt_output.contiguous().view(-1)

        loss = criterion(logits_flat, target_flat)

        n_tok = (target_flat != cfg.tokens.PAD_IDX).sum().item()
        total_loss += loss.item() * n_tok
        n_tokens += n_tok

    return total_loss / n_tokens


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
) -> tuple[nn.Module, list[float], list[float]]:
    """
    Full training loop.

    Returns:
        model (best weights restored), train_losses, val_losses
    """
    criterion = nn.CrossEntropyLoss(
        ignore_index=cfg.tokens.PAD_IDX,
        label_smoothing=cfg.training.label_smoothing,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0,  # Set by scheduler
        betas=cfg.training.adam_betas,
        eps=cfg.training.adam_eps,
    )

    scheduler = TransformerScheduler(
        optimizer, cfg.model.d_model, cfg.training.warmup_steps
    )

    best_val_loss = float("inf")
    best_state = None
    train_losses: list[float] = []
    val_losses: list[float] = []

    header = f"{'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>10} | {'LR':>12} | {'Time':>6}"
    print("=" * 60)
    print("TRAINING TRANSFORMER (DE → EN)")
    print("=" * 60)
    print(header)
    print("-" * 60)

    for epoch in range(1, cfg.training.num_epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, cfg
        )
        val_loss = validate(model, val_loader, criterion, cfg)
        elapsed = time.time() - t0

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        marker = " *" if val_loss < best_val_loss else ""
        print(
            f"{epoch:>5} | {train_loss:>10.4f} | {val_loss:>10.4f} | "
            f"{scheduler.get_last_lr():>12.6f} | {elapsed:>5.1f}s{marker}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    print("-" * 60)
    print(f"Best validation loss: {best_val_loss:.4f}")

    model.load_state_dict(best_state)
    print("Best model restored.")

    return model, train_losses, val_losses

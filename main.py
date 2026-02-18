"""
Main entry point: train, evaluate, and save results.

Usage:
    python main.py
"""

from config import Config
from data import build_dataloaders
from evaluate import compute_bleu, show_examples, save_examples
from model import build_model
from train import train
from utils import (
    set_seed,
    count_parameters,
    plot_training_curves,
    save_checkpoint,
)


def main() -> None:
    # ── Configuration ──────────────────────────────────────────────
    cfg = Config()
    set_seed(cfg.seed)
    print(cfg)

    # ── Data ───────────────────────────────────────────────────────
    (train_loader, val_loader, test_loader, vocab_de, vocab_en, test_raw) = (
        build_dataloaders(cfg)
    )

    # ── Model ──────────────────────────────────────────────────────
    model = build_model(len(vocab_de), len(vocab_en), cfg).to(cfg.device)
    print(f"\nTrainable parameters: {count_parameters(model):,}")

    # ── Train ──────────────────────────────────────────────────────
    model, train_losses, val_losses = train(model, train_loader, val_loader, cfg)

    # ── Plot ───────────────────────────────────────────────────────
    plot_training_curves(
        train_losses,
        val_losses,
        save_path=cfg.results_dir / "training_curves.png",
    )

    # ── Evaluate ───────────────────────────────────────────────────
    print("\nComputing BLEU score on test set...")
    bleu_result = compute_bleu(model, test_raw, vocab_de, vocab_en, cfg)
    print(f"Test BLEU: {bleu_result}")

    # ── Examples ───────────────────────────────────────────────────
    example_output = show_examples(model, test_raw, vocab_de, vocab_en, cfg, n=10)
    save_examples(example_output, cfg.results_dir / "example_translations.txt")

    # ── Save ───────────────────────────────────────────────────────
    save_checkpoint(
        model,
        cfg,
        vocab_src_size=len(vocab_de),
        vocab_tgt_size=len(vocab_en),
        bleu_score=str(bleu_result),
    )

    print("\n✓ Done.")


if __name__ == "__main__":
    main()

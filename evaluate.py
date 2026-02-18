"""
Evaluation: BLEU score computation and example translation display.
"""

from __future__ import annotations

from pathlib import Path

from sacrebleu.metrics import BLEU

from config import Config
from data import Vocabulary
from model import Transformer
from translate import translate_sentence


def compute_bleu(
    model: Transformer,
    test_data: list[tuple[str, str]],
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    cfg: Config,
    n_samples: int | None = None,
) -> "sacrebleu.BLEUScore":
    """
    Compute corpus-level BLEU on test data using sacrebleu.

    Args:
        model: trained Transformer
        test_data: list of (german, english) raw string pairs
        n_samples: evaluate on first N samples (None = all)

    Returns:
        sacrebleu BLEUScore object
    """
    model.eval()
    data = test_data[:n_samples] if n_samples else test_data

    predictions = []
    references = []

    for de_sent, en_sent in data:
        pred = translate_sentence(de_sent, model, src_vocab, tgt_vocab, cfg)
        predictions.append(pred)
        references.append(en_sent.strip())

    bleu = BLEU()
    return bleu.corpus_score(predictions, [references])


def show_examples(
    model: Transformer,
    test_data: list[tuple[str, str]],
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    cfg: Config,
    n: int = 10,
) -> str:
    """Print and return example translations."""
    lines = []
    lines.append("=" * 70)
    lines.append("EXAMPLE TRANSLATIONS (DE → EN)")
    lines.append("=" * 70)

    for i, (de, en) in enumerate(test_data[:n], 1):
        pred = translate_sentence(de, model, src_vocab, tgt_vocab, cfg)
        lines.append(f"\n--- Example {i} ---")
        lines.append(f"  Source (DE):     {de.strip()}")
        lines.append(f"  Target (EN):     {en.strip()}")
        lines.append(f"  Predicted (EN):  {pred}")

    output = "\n".join(lines)
    print(output)
    return output


def save_examples(output: str, path: Path) -> None:
    """Write example translations to a text file."""
    path.write_text(output, encoding="utf-8")
    print(f"Examples saved to {path}")

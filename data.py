"""
Data pipeline for Multi30k German-English translation.

Handles tokenization (spaCy), vocabulary construction, dataset
creation, and batched DataLoader with dynamic padding.
"""

from __future__ import annotations

import spacy
import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from config import Config


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------


class SpacyTokenizer:
    """Wraps a spaCy model for consistent lowercase tokenization."""

    def __init__(self, model_name: str):
        self.nlp = spacy.load(model_name)

    def __call__(self, text: str) -> list[str]:
        return [tok.text.lower() for tok in self.nlp.tokenizer(text)]


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class Vocabulary:
    """
    Bidirectional mapping between tokens and integer indices.

    Special tokens (indices 0–3) are reserved and inserted before
    any corpus tokens.
    """

    def __init__(self, min_freq: int = 2, special_tokens: dict[int, str] | None = None):
        self.min_freq = min_freq
        if special_tokens is None:
            special_tokens = {0: "<pad>", 1: "<sos>", 2: "<eos>", 3: "<unk>"}
        self.itos: dict[int, str] = dict(special_tokens)
        self.stoi: dict[str, int] = {v: k for k, v in self.itos.items()}

    def build(self, tokenized_sentences: list[list[str]]) -> Vocabulary:
        """Count frequencies and add tokens meeting min_freq threshold."""
        freq: dict[str, int] = {}
        for sent in tokenized_sentences:
            for token in sent:
                freq[token] = freq.get(token, 0) + 1

        idx = len(self.itos)
        for token, count in sorted(freq.items()):
            if count >= self.min_freq and token not in self.stoi:
                self.itos[idx] = token
                self.stoi[token] = idx
                idx += 1
        return self

    def encode(
        self, tokens: list[str], sos_idx: int = 1, eos_idx: int = 2, unk_idx: int = 3
    ) -> list[int]:
        """Token list → index list, wrapped with <sos> and <eos>."""
        indices = [self.stoi.get(t, unk_idx) for t in tokens]
        return [sos_idx] + indices + [eos_idx]

    def decode(self, indices: list[int], special: set[int] | None = None) -> list[str]:
        """Index list → token list, stripping special tokens."""
        if special is None:
            special = {0, 1, 2}
        return [self.itos.get(i, "<unk>") for i in indices if i not in special]

    def __len__(self) -> int:
        return len(self.itos)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class TranslationDataset(Dataset):
    """PyTorch Dataset for paired source–target sequences."""

    def __init__(
        self,
        src_tokens: list[list[str]],
        tgt_tokens: list[list[str]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        cfg: Config,
    ):
        self.src = [
            torch.tensor(
                src_vocab.encode(
                    s, cfg.tokens.SOS_IDX, cfg.tokens.EOS_IDX, cfg.tokens.UNK_IDX
                ),
                dtype=torch.long,
            )
            for s in src_tokens
        ]
        self.tgt = [
            torch.tensor(
                tgt_vocab.encode(
                    t, cfg.tokens.SOS_IDX, cfg.tokens.EOS_IDX, cfg.tokens.UNK_IDX
                ),
                dtype=torch.long,
            )
            for t in tgt_tokens
        ]

    def __len__(self) -> int:
        return len(self.src)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.src[idx], self.tgt[idx]


# ---------------------------------------------------------------------------
# Collation & DataLoader factory
# ---------------------------------------------------------------------------


def _collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor]], pad_idx: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences to the longest in the batch."""
    src_batch, tgt_batch = zip(*batch)
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=pad_idx)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=pad_idx)
    return src_padded, tgt_padded


def build_dataloaders(cfg: Config) -> tuple[
    DataLoader,
    DataLoader,
    DataLoader,
    Vocabulary,
    Vocabulary,
    list[tuple[str, str]],
]:
    """
    End-to-end data pipeline.

    Returns:
        train_loader, val_loader, test_loader,
        vocab_src, vocab_tgt,
        test_data_raw (for BLEU evaluation)
    """
    print("Loading Multi30k dataset...")
    raw = load_dataset("bentrevett/multi30k")

    # Extract raw pairs
    train_raw = [(ex["de"], ex["en"]) for ex in raw["train"]]
    val_raw = [(ex["de"], ex["en"]) for ex in raw["validation"]]
    test_raw = [(ex["de"], ex["en"]) for ex in raw["test"]]
    print(f"  Train: {len(train_raw)}, Val: {len(val_raw)}, Test: {len(test_raw)}")

    # Tokenize
    print("Tokenizing with spaCy...")
    tok_de = SpacyTokenizer("de_core_news_sm")
    tok_en = SpacyTokenizer("en_core_web_sm")

    train_de = [tok_de(de) for de, _ in train_raw]
    train_en = [tok_en(en) for _, en in train_raw]
    val_de = [tok_de(de) for de, _ in val_raw]
    val_en = [tok_en(en) for _, en in val_raw]
    test_de = [tok_de(de) for de, _ in test_raw]
    test_en = [tok_en(en) for _, en in test_raw]

    # Build vocabularies
    vocab_de = Vocabulary(min_freq=cfg.data.min_freq).build(train_de)
    vocab_en = Vocabulary(min_freq=cfg.data.min_freq).build(train_en)
    print(f"  Vocab sizes: DE={len(vocab_de)}, EN={len(vocab_en)}")

    # Datasets
    train_ds = TranslationDataset(train_de, train_en, vocab_de, vocab_en, cfg)
    val_ds = TranslationDataset(val_de, val_en, vocab_de, vocab_en, cfg)
    test_ds = TranslationDataset(test_de, test_en, vocab_de, vocab_en, cfg)

    # DataLoaders
    loader_kwargs = dict(
        collate_fn=lambda b: _collate_fn(b, cfg.tokens.PAD_IDX),
        num_workers=cfg.training.num_workers,
        pin_memory=True,
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.training.batch_size, shuffle=True, **loader_kwargs
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.training.batch_size, shuffle=False, **loader_kwargs
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.training.batch_size, shuffle=False, **loader_kwargs
    )

    return train_loader, val_loader, test_loader, vocab_de, vocab_en, test_raw

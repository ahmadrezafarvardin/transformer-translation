"""
Inference: greedy decoding and sentence-level translation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from config import Config
from data import Vocabulary, SpacyTokenizer
from model import Transformer


@torch.no_grad()
def greedy_decode(
    model: Transformer,
    src: torch.Tensor,
    cfg: Config,
    max_len: int = 50,
) -> list[int]:
    """
    Greedy decoding: pick the highest-probability token at each step.

    Args:
        model: trained Transformer
        src:   (1, src_len) — single source sequence
        cfg:   configuration
        max_len: maximum tokens to generate

    Returns:
        List of token indices (including <sos> and <eos>)
    """
    model.eval()
    src = src.to(cfg.device)

    src_mask = model.make_src_mask(src)
    enc_output = model.encoder(src, src_mask)

    tgt_indices = [cfg.tokens.SOS_IDX]

    for _ in range(max_len):
        tgt_tensor = (
            torch.tensor(tgt_indices, dtype=torch.long).unsqueeze(0).to(cfg.device)
        )

        tgt_mask = model.make_tgt_mask(tgt_tensor)
        dec_output = model.decoder(tgt_tensor, enc_output, tgt_mask, src_mask)
        logits = model.output_projection(dec_output[:, -1, :])

        next_token = logits.argmax(dim=-1).item()
        tgt_indices.append(next_token)

        if next_token == cfg.tokens.EOS_IDX:
            break

    return tgt_indices


def translate_sentence(
    sentence: str,
    model: Transformer,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    cfg: Config,
) -> str:
    """Translate a raw German string to English."""
    tokenizer = SpacyTokenizer("de_core_news_sm")
    tokens = tokenizer(sentence)
    indices = src_vocab.encode(
        tokens, cfg.tokens.SOS_IDX, cfg.tokens.EOS_IDX, cfg.tokens.UNK_IDX
    )
    src_tensor = torch.tensor(indices, dtype=torch.long).unsqueeze(0)

    output_indices = greedy_decode(model, src_tensor, cfg)
    output_tokens = tgt_vocab.decode(output_indices)

    # Detokenize: remove spaces before punctuation
    result = " ".join(output_tokens)
    for punct in [".", ",", "!", "?", ";", ":", "'"]:
        result = result.replace(f" {punct}", punct)

    return result

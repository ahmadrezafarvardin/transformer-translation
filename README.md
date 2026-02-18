# Transformer from Scratch — German→English Translation

A from-scratch PyTorch implementation of **"Attention Is All You Need"**
([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)), trained on
[Multi30k](https://github.com/multi30k/dataset) for German→English translation.

Every component — multi-head attention, positional encoding, masking, the Noam
learning rate schedule — is implemented from primitives. **No use of
`nn.Transformer`.**

![training curves](results/training_curves.png)

---

## Results

| Metric | Value |
|---|---|
| **Test BLEU** | **37.37** |
| Parameters | ~9.5M |
| Training time | ~5 min (20 epochs, T4 GPU) |
| Architecture | 3 layers, 8 heads, d_model=256, d_ff=512 |

### Example Translations

```
DE: Ein Mann sitzt auf einem Stuhl.
EN: a man is sitting on a chair.

DE: Zwei Kinder spielen im Park.
EN: two children play in the park.

DE: Leute Reparieren das Dach eines Hauses.
EN: people repair the roof of a house.
```

---

## Architecture

The implementation follows the paper's encoder-decoder structure exactly:

```
Source (DE) ──→ [Embedding + Positional Encoding]
                        │
                  ┌─────▼─────┐
                  │  Encoder   │ × N layers
                  │  ┌───────┐ │
                  │  │ Self   │ │
                  │  │ Attn   │ │
                  │  └───┬───┘ │
                  │  │Add+Norm│ │
                  │  ┌───▼───┐ │
                  │  │  FFN  │ │
                  │  └───┬───┘ │
                  │  │Add+Norm│ │
                  └─────┬─────┘
                        │
                  Encoder Output
                        │
Target (EN) ──→ [Embedding + Positional Encoding]
                        │
                  ┌─────▼─────┐
                  │  Decoder   │ × N layers
                  │  ┌───────┐ │
                  │  │Masked │ │
                  │  │Self   │ │
                  │  │ Attn  │ │
                  │  └───┬───┘ │
                  │  │Add+Norm│ │
                  │  ┌───▼───┐ │
                  │  │Cross  │◄──── Encoder Output
                  │  │ Attn  │ │
                  │  └───┬───┘ │
                  │  │Add+Norm│ │
                  │  ┌───▼───┐ │
                  │  │  FFN  │ │
                  │  └───┬───┘ │
                  │  │Add+Norm│ │
                  └─────┬─────┘
                        │
                  [Linear + Softmax]
                        │
                  Output Probabilities
```

### Key Components (all from scratch)

| Component | Paper Section | Description |
|---|---|---|
| Scaled Dot-Product Attention | 3.2.1 | `softmax(QKᵀ/√d_k)V` with masking |
| Multi-Head Attention | 3.2.2 | h parallel attention heads, concatenated |
| Positional Encoding | 3.5 | Sinusoidal position signals |
| Position-wise FFN | 3.3 | Two linear layers with ReLU |
| Label Smoothing | 5.4 | ε=0.1 for regularization |
| Noam LR Schedule | 5.3 | Warmup + inverse sqrt decay |

---

## Project Structure

```
transformer-translation/
├── checkpoints/              # Saved model weights
├── config.py                 # All hyperparameters (dataclass)
├── data.py                   # Tokenization, vocabulary, DataLoader
├── evaluate.py               # BLEU scoring, example display
├── main.py                   # Entry point: train + evaluate + save
├── model.py                  # Full Transformer architecture
├── notebooks/
│   └── demo.ipynb            # Colab-friendly demo notebook
├── README.md
├── requirements.txt
├── results/
│   ├── example_translations.txt
│   └── training_curves.png
├── train.py                  # Training loop with validation
├── translate.py              # Greedy decoding + sentence translation
└── utils.py                  # LR scheduler, checkpointing, plotting
```

---

## Quick Start

### Setup

```bash
git clone https://github.com/<your-username>/transformer-translation.git
cd transformer-translation

pip install -r requirements.txt
python -m spacy download de_core_news_sm
python -m spacy download en_core_web_sm
```

### Train & Evaluate

```bash
python main.py
```

### Google Colab

Open `notebooks/demo.ipynb` in Colab — it runs the full pipeline
(install → train → evaluate → translate) in a single session.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/transformer-translation/blob/main/notebooks/demo.ipynb)

---

## Training Details

Following the paper's optimizer configuration (Section 5.3):

- **Optimizer:** Adam with β₁=0.9, β₂=0.98, ε=10⁻⁹
- **LR Schedule:** Noam schedule with 4000 warmup steps
  ```
  lr = d_model^(-0.5) × min(step^(-0.5), step × warmup^(-1.5))
  ```
- **Regularization:** Dropout=0.1, Label Smoothing ε=0.1
- **Gradient Clipping:** Max norm 1.0

The model is scaled down from the paper's base configuration
(d_model=512→256, N=6→3, d_ff=2048→512) to train in ~5 minutes on
a free Colab T4 GPU while preserving architectural fidelity.

---

## Three Types of Attention Masks

Understanding masks is the hardest part of implementing a Transformer:

| Mask | Where | Purpose |
|---|---|---|
| **Padding Mask** | Encoder self-attention, Cross-attention | Ignore `<pad>` tokens |
| **Causal (Look-Ahead) Mask** | Decoder self-attention | Prevent attending to future positions |
| **Combined Mask** | Decoder self-attention | Padding AND causal constraints together |

```python
# Padding mask: (batch, 1, 1, seq_len)
src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(2)

# Causal mask: lower triangular (1, 1, tgt_len, tgt_len)
causal = torch.tril(torch.ones(tgt_len, tgt_len)).bool()

# Combined: both constraints must be satisfied
tgt_mask = padding_mask & causal_mask
```

---

## References

```bibtex
@article{vaswani2017attention,
  title={Attention Is All You Need},
  author={Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and
          Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N and
          Kaiser, Lukasz and Polosukhin, Illia},
  journal={Advances in Neural Information Processing Systems},
  volume={30},
  year={2017}
}
```

---

## License

MIT
```
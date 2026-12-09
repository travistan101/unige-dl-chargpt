"""Character-level dataset for Tiny Shakespeare.

Interface follows the project brief (adapted from minGPT's CharDataset).
Course references:
  [10-1] auto-regression: model P(x_t | x_<t); the target is the input shifted by one.
  [12-3] tokens are integer indices that nn.Embedding looks up.
"""
from types import SimpleNamespace

import torch
from torch.utils.data import Dataset


class CharDataset(Dataset):
    """Emits (x, y) pairs of length block_size, where y is x shifted by one character."""

    def __init__(self, config, data: str, chars=None):
        # Same signature as the brief's interface: config carries block_size
        # Vocabulary = sorted set of characters. Pass `chars` to reuse the training vocab on val.
        self.chars = sorted(set(data)) if chars is None else chars
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # char -> int
        self.itos = {i: ch for ch, i in self.stoi.items()}      # int  -> char
        self.block_size = config.block_size
        # Encode the whole text once as a 1D int64 tensor (N,)
        self.data = torch.tensor([self.stoi[c] for c in data], dtype=torch.long)

    def get_vocab_size(self) -> int:
        return len(self.chars)

    def __len__(self) -> int:
        # Sliding window: every start index that leaves room for block_size + 1 chars
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # Grab block_size + 1 chars; x = first T, y = last T (shifted by one) [10-1]
        chunk = self.data[idx: idx + self.block_size + 1]
        x = chunk[:-1]  # (T,)
        y = chunk[1:]   # (T,)  y[t] is the character that follows x[0..t]
        return x, y

    # helpers for generation
    def encode(self, s: str) -> torch.Tensor:
        return torch.tensor([self.stoi[c] for c in s], dtype=torch.long)

    def decode(self, ids) -> str:
        return ''.join(self.itos[int(i)] for i in ids)


def load_splits(path: str, block_size: int, val_frac: float = 0.1):
    """90/10 contiguous train/val split; val reuses the training vocabulary [2-4 evaluation protocols]."""
    text = open(path, encoding='utf-8').read()
    n = int(len(text) * (1 - val_frac))
    config = SimpleNamespace(block_size=block_size)
    train = CharDataset(config, text[:n], chars=sorted(set(text)))
    val = CharDataset(config, text[n:], chars=train.chars)
    return train, val

"""Sanity checks to show in the oral.

1. Causality [13-2]: changing a FUTURE token must not change the logits at earlier positions.
2. Initial loss ~ ln(V) [10-1]: an untrained model predicts roughly uniformly.
3. Shapes [13-3]: logits are (B, T, V).
"""
import math
import torch
from model import GPT

torch.manual_seed(0)
V, T = 65, 32
m = GPT(V, block_size=T, n_layers=2, n_heads=4, d_model=64, dropout=0.0).eval()

x = torch.randint(V, (2, T))
logits, loss = m(x, x)
assert logits.shape == (2, T, V), logits.shape
print('shape OK', tuple(logits.shape))
print(f'initial loss {loss.item():.3f} vs ln(V) = {math.log(V):.3f}')

t = 20
x2 = x.clone(); x2[:, t] = (x2[:, t] + 1) % V          # perturb position t only
l2, _ = m(x2)
before = (logits[:, :t] - l2[:, :t]).abs().max().item()
after = (logits[:, t:] - l2[:, t:]).abs().max().item()
print(f'max change at positions < {t}: {before:.2e} (must be 0)')
print(f'max change at positions >= {t}: {after:.2e} (should be > 0)')
assert before < 1e-5 and after > 0
print('causal mask OK')

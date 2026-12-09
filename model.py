"""Decoder-only transformer (GPT-like) for character-level language modelling.

Structure follows the project brief exactly; each piece is tied to the course:
  [13-2] attention = softmax_row(Q K^T) V, causal mask j > i => A_ij = 0
  [13-3] scaled dot-product (1/sqrt(d_k)), multi-head + W^O, pre-norm residual blocks,
         per-token one-hidden-layer MLP (hidden = 4 * d_model), GPT = causal decoder
  [6-4]  LayerNorm: per-sample normalisation over features
  [6-3]  Dropout
  [12-3] nn.Embedding for tokens
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float, scale: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.scale = scale  # ablation switch: False removes the 1/sqrt(d_k)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads                      # d_k = d_model / h  [13-3]
        # Q = X W_Q, K = X W_K, V = X W_V (self-attention: X = X')  [13-2]
        # One Linear computes all heads' projections at once; split afterwards.
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)               # W^O applied to the concatenated heads [13-3]
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        # Causal mask: lower-triangular (T,T); position i may attend to j <= i only  [13-2]
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer('mask', mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                 # each (B,T,C)
        # Split into heads: (B,T,C) -> (B,h,T,d_head)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # Scores QK^T / sqrt(d_k): (B,h,T,d) @ (B,h,d,T) -> (B,h,T,T)
        # Scaling keeps the variance of q.k at ~1 so the softmax doesn't saturate [13-3]
        att = q @ k.transpose(-2, -1)
        if self.scale:
            att = att / math.sqrt(self.d_head)
        # Mask the future BEFORE the softmax: -inf -> weight exactly 0 after softmax
        att = att.masked_fill(~self.mask[:, :, :T, :T], float('-inf'))
        att = att.softmax(dim=-1)                             # softmax over keys (each row sums to 1)
        att = self.attn_drop(att)

        y = att @ v                                           # (B,h,T,T) @ (B,h,T,d) -> (B,h,T,d)
        y = y.transpose(1, 2).contiguous().view(B, T, C)      # concat heads -> (B,T,C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """Per-token one-hidden-layer perceptron, hidden size 4*d_model [13-3]."""
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),                                        # rectifier [6-2]
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm residual block: x = x + F(LN(x))  [13-3, Wang et al. 2019]."""
    def __init__(self, d_model, n_heads, block_size, dropout, scale=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout, scale)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual pass-through keeps gradients flowing [6-5]
        x = x + self.mlp(self.ln2(x))
        return x


def sinusoidal_encoding(block_size, d_model):
    """PE[t,2i] = sin(t / 10000^(2i/d)), PE[t,2i+1] = cos(t / 10000^(2i/d))  [13-3]"""
    t = torch.arange(block_size).float().unsqueeze(1)                 # (T,1)
    two_i = torch.arange(0, d_model, 2).float()                        # (d/2,)
    angle = t / (10000 ** (two_i / d_model))                           # (T,d/2)
    pe = torch.zeros(block_size, d_model)
    pe[:, 0::2] = angle.sin()
    pe[:, 1::2] = angle.cos()
    return pe


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size=128, n_layers=6, n_heads=8, d_model=384, dropout=0.1,
                 pos_emb='learned', scale=True):
        super().__init__()
        self.block_size = block_size
        self.pos_emb = pos_emb
        self.wte = nn.Embedding(vocab_size, d_model)   # token embeddings  [12-3]
        # Attention is permutation-equivariant, so position must be given explicitly [13-2]
        if pos_emb == 'learned':
            self.wpe = nn.Embedding(block_size, d_model)               # learned table (GPT / ViT style)
        elif pos_emb == 'sinusoidal':
            self.register_buffer('pe', sinusoidal_encoding(block_size, d_model))  # fixed, not trained [13-3]
        elif pos_emb != 'none':                                        # 'none' = ablation
            raise ValueError(pos_emb)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, block_size, dropout, scale) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)  # -> logits over the vocabulary

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size
        x = self.wte(idx)                              # (B,T,C)
        if self.pos_emb == 'learned':
            x = x + self.wpe(torch.arange(T, device=idx.device))   # + (T,C), broadcast over B
        elif self.pos_emb == 'sinusoidal':
            x = x + self.pe[:T]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                       # (B,T,V)

        loss = None
        if targets is not None:
            # Next-token cross-entropy on every position at once [5-1, 10-1]
            # flatten (B,T,V)->(B*T,V) and (B,T)->(B*T)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, greedy=False):
        """Auto-regressive generation [10-1]: predict, sample, append, repeat."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]       # crop the context to block_size
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                  # only the last position predicts the next char
            if greedy:
                nxt = logits.argmax(dim=-1, keepdim=True)          # highest probability [13-3 GPT-2 demo]
            else:
                dist = torch.distributions.Categorical(logits=logits)  # sample from p [10-1]
                nxt = dist.sample().unsqueeze(1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

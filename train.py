"""Train the character-level GPT on Tiny Shakespeare.

Course references:
  [5-1]  cross-entropy loss, [10-1] perplexity = exp(loss)
  [5-2]  Adam (beta1=0.9, beta2=0.999)
  [12-2] gradient norm clipping
  [13-2] standard loop: forward, loss, zero_grad, backward, step
  [6-3]  model.train() / model.eval() switch dropout on and off
  [2-2, 2-4] held-out validation set; keep the checkpoint with the best val loss (overfitting)
  [6-6]  GPU, mixed precision (--amp)

Main run (Colab GPU):   python train.py --lr_decay --amp --name main
Ablations:              python train.py --lr_decay --amp --pos_emb none --name no_pos
                        python train.py --lr_decay --amp --no_scale --name no_scale
                        python train.py --lr_decay --amp --pos_emb sinusoidal --name sinusoidal
Brief's size:           python train.py --lr_decay --amp --n_layers 12 --d_model 768 --name big
CPU smoke test:         python train.py --steps 50 --n_layers 2 --d_model 64 --n_heads 4 --batch_size 16
"""
import argparse, json, math, time
import torch
from torch.utils.data import DataLoader, RandomSampler

from data import load_splits
from model import GPT

p = argparse.ArgumentParser()
p.add_argument('--data', default='input.txt')
p.add_argument('--name', default='run', help='prefix for <name>.pt and <name>_history.json')
p.add_argument('--block_size', type=int, default=128)   # N in the brief
p.add_argument('--batch_size', type=int, default=128)   # B in the brief
p.add_argument('--n_layers', type=int, default=6)
p.add_argument('--n_heads', type=int, default=8)
p.add_argument('--d_model', type=int, default=384)
p.add_argument('--dropout', type=float, default=0.1)
p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--steps', type=int, default=6000)        # brief's example output is after 6000 steps
p.add_argument('--eval_every', type=int, default=250)
p.add_argument('--eval_batches', type=int, default=50)
p.add_argument('--clip', type=float, default=1.0)
p.add_argument('--lr_decay', action='store_true', help='optional cosine learning-rate decay')
# ablation switches
p.add_argument('--pos_emb', default='learned', choices=['learned', 'sinusoidal', 'none'])
p.add_argument('--no_scale', action='store_true', help='remove the 1/sqrt(d_k) in attention')
p.add_argument('--amp', action='store_true', help='mixed precision on GPU (faster)')
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_amp = args.amp and device == 'cuda'
torch.manual_seed(args.seed)

train_ds, val_ds = load_splits(args.data, args.block_size)
V = train_ds.get_vocab_size()
print(f'vocab {V} | train chars {len(train_ds.data)} | val chars {len(val_ds.data)} | device {device} | amp {use_amp}')

# Random windows with replacement: one pass over all ~1M overlapping windows isn't needed
train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                      sampler=RandomSampler(train_ds, replacement=True, num_samples=args.steps * args.batch_size))
val_dl = DataLoader(val_ds, batch_size=args.batch_size,
                    sampler=RandomSampler(val_ds, replacement=True, num_samples=args.eval_batches * args.batch_size))

model = GPT(V, args.block_size, args.n_layers, args.n_heads, args.d_model, args.dropout,
            pos_emb=args.pos_emb, scale=not args.no_scale).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f'parameters: {n_params/1e6:.2f}M')
print(f'sanity: expected initial loss ~ ln(V) = {math.log(V):.3f}')   # uniform prediction [10-1]

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
scheduler = torch.optim.lr_scheduler.LambdaLR(        # optional cosine decay from lr to ~0
    optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * s / args.steps)) if args.lr_decay else 1.0)
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)  # rescales the loss so fp16 gradients don't underflow


def forward(x, y):
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
        return model(x, y)


@torch.no_grad()
def evaluate():
    """Quick estimate on random val windows (used for monitoring)."""
    model.eval()                       # dropout off [6-3]
    losses = [forward(x.to(device), y.to(device))[1].item() for x, y in val_dl]
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def evaluate_full():
    """Exact val loss: every val character predicted once, using non-overlapping windows."""
    model.eval()
    T, d = args.block_size, val_ds.data
    n = (len(d) - 1) // T
    X, Y = d[:n * T].view(n, T), d[1:n * T + 1].view(n, T)
    tot, cnt = 0.0, 0
    for i in range(0, n, args.batch_size):
        x, y = X[i:i + args.batch_size].to(device), Y[i:i + args.batch_size].to(device)
        tot += forward(x, y)[1].item() * y.numel()
        cnt += y.numel()
    model.train()
    return tot / cnt


def save(path):
    torch.save({'model': model.state_dict(), 'chars': train_ds.chars, 'args': vars(args)}, path)


history, best_val = [], float('inf')
model.train()
t0 = time.time()
for step, (x, y) in enumerate(train_dl, 1):
    x, y = x.to(device), y.to(device)          # (B,T), (B,T)
    _, loss = forward(x, y)                    # forward + cross-entropy
    optimizer.zero_grad()
    scaler.scale(loss).backward()              # autograd computes all gradients [4-2]
    scaler.unscale_(optimizer)                 # clip the true gradients, not the scaled ones
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)   # [12-2]
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()

    if step % args.eval_every == 0 or step == 1 or step == args.steps:
        val = evaluate()
        history.append({'step': step, 'train': loss.item(), 'val': val, 'time': time.time() - t0})
        tag = ''
        if val < best_val:                     # keep the best model, not the last [2-2]
            best_val = val
            save(f'{args.name}.pt')
            tag = ' *saved'
        print(f'step {step:5d} | train {loss.item():.3f} | val {val:.3f} | val ppl {math.exp(val):.2f} '
              f'| lr {scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s{tag}')

# Final: reload the best checkpoint and evaluate it on the whole validation set
model.load_state_dict(torch.load(f'{args.name}.pt', map_location=device)['model'])
full = evaluate_full()
print(f'\nBEST CHECKPOINT | full val loss {full:.4f} | val perplexity {math.exp(full):.3f} | params {n_params/1e6:.2f}M')
json.dump({'args': vars(args), 'params': n_params, 'full_val_loss': full,
           'full_val_ppl': math.exp(full), 'history': history},
          open(f'{args.name}_history.json', 'w'), indent=1)

model.eval()
ctx = train_ds.encode('O God, O God!').unsqueeze(0).to(device)
print(train_ds.decode(model.generate(ctx, 300)[0]))

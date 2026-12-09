"""Generate text from a trained checkpoint.

python generate.py --seed "O God, O God!" --n 500            # sampling [10-1]
python generate.py --seed "O God, O God!" --n 500 --greedy   # argmax   [13-3]
"""
import argparse
import torch
from model import GPT

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default='main.pt')
p.add_argument('--seed', default='O God, O God!')
p.add_argument('--n', type=int, default=500)
p.add_argument('--greedy', action='store_true')
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
ck = torch.load(args.ckpt, map_location=device)
a, chars = ck['args'], ck['chars']
stoi = {c: i for i, c in enumerate(chars)}

model = GPT(len(chars), a['block_size'], a['n_layers'], a['n_heads'], a['d_model'], a['dropout'],
            pos_emb=a.get('pos_emb', 'learned'), scale=not a.get('no_scale', False)).to(device)
model.load_state_dict(ck['model'])
model.eval()

ctx = torch.tensor([[stoi[c] for c in args.seed]], device=device)
out = model.generate(ctx, args.n, greedy=args.greedy)[0]
print(''.join(chars[int(i)] for i in out))

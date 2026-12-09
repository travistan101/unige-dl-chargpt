"""Plot train/val loss curves and print a results table.

python plot.py main_history.json                          # one run
python plot.py main_history.json no_pos_history.json ...  # compare runs (val curves)
Saves loss.png and prints a markdown table to paste into the README.
"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

files = sys.argv[1:] or ['run_history.json']
runs = [(f.replace('_history.json', ''), json.load(open(f))) for f in files]

plt.figure(figsize=(7, 4))
for name, r in runs:
    s = [h['step'] for h in r['history']]
    if len(runs) == 1:
        plt.plot(s, [h['train'] for h in r['history']], label='train')
        plt.plot(s, [h['val'] for h in r['history']], label='val')
    else:
        plt.plot(s, [h['val'] for h in r['history']], label=f'{name} (val)')
plt.xlabel('step'); plt.ylabel('cross-entropy loss'); plt.grid(alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig('loss.png', dpi=150)
print('saved loss.png\n')

print('| run | params | full val loss | val perplexity |')
print('|---|---|---|---|')
for name, r in runs:
    print(f"| {name} | {r['params']/1e6:.2f}M | {r['full_val_loss']:.3f} | {r['full_val_ppl']:.2f} |")

# Miniproject 2: Small character-level language model (GPT-like)

Decoder-only transformer trained on Tiny Shakespeare to predict the next character.
Course: UNIGE 14x050 Deep Learning (F. Fleuret). Code comments cite lectures as [x-y].

## Files
| file | what it does | lectures |
|---|---|---|
| `data.py` | `CharDataset`: vocab, encode/decode, (x, y) windows with y = x shifted by one | 10-1, 12-3 |
| `model.py` | embeddings + learned positions, causal multi-head attention, pre-norm blocks, MLP, LM head, `generate()` | 13-2, 13-3, 6-3, 6-4 |
| `train.py` | Adam, cross-entropy, grad clipping, optional cosine LR decay, mixed precision, best-val checkpoint, exact full-val perplexity, ablation flags | 5-1, 5-2, 10-1, 12-2, 2-2, 6-6 |
| `plot.py` | loss curves (`loss.png`) and a results table from one or more runs | |
| `generate.py` | sample or greedy text from a checkpoint | 10-1, 13-3 |
| `test_causal.py` | proves the mask is causal; checks initial loss ≈ ln(V) and shapes | 13-2, 10-1 |

## Run (Google Colab, GPU runtime)
```
!wget -q https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
!python test_causal.py
!python train.py --lr_decay --amp --name main      # 6 layers, 8 heads, d=384, B=N=128, 6000 steps
!python plot.py main_history.json
!python generate.py --ckpt main.pt --seed "O God, O God!" --n 500
```

### Ablations (one change each, compared to `main`)
```
!python train.py --lr_decay --amp --pos_emb none       --name no_pos      # no positional information
!python train.py --lr_decay --amp --pos_emb sinusoidal --name sinusoidal  # fixed sin/cos encoding [13-3]
!python train.py --lr_decay --amp --no_scale           --name no_scale    # drop the 1/sqrt(d_k)
!python train.py --lr_decay --amp --n_layers 12 --d_model 768 --name big  # the brief's tested size
!python plot.py main_history.json no_pos_history.json sinusoidal_history.json no_scale_history.json
```
CPU smoke test: `python train.py --steps 50 --n_layers 2 --d_model 64 --n_heads 4 --batch_size 16`

Each run saves `<name>.pt` (best val checkpoint) and `<name>_history.json` (curves + exact full-validation loss/perplexity).

## 3-day plan
**Day 1 (today/Wed): understand and run**
- Read `data.py` then `model.py` alongside the notes. You must be able to state every tensor shape.
- Commit in stages (the graders look at your history): dataset, then attention, then block + GPT, then training loop.
- Run `test_causal.py` and a short training run on Colab.

**Day 2: full training and experiments**
- Full run (6000 steps, as in the brief). Save `history.json`, plot train/val loss, record val perplexity.
- 1–2 small ablations to talk about, e.g. no positional embedding, no 1/√d scaling, fewer layers, greedy vs sampling.

**Day 3: results and oral prep**
- Put the sample outputs, loss curve and perplexity in this README.
- Rehearse the 5 oral topics (see the notes file, section 10), then push to GitHub and submit the link on Moodle.

## Results
All runs: 6 layers, 8 heads, d_model = 384, B = N = 128, Adam (lr 3e-4, cosine decay), dropout 0.1, grad clip 1.0,
6000 steps on a Colab T4 GPU with mixed precision (~16 min per run). Loss/perplexity = **best checkpoint, evaluated on the full validation set** (10% held out).
Raw curves are in `results/*_history.json`.

| run | change vs main | params | full val loss | val perplexity |
|---|---|---|---|---|
| **main** | learned positions, 1/√d scaling | 10.74M | **1.490** | **4.44** |
| no_pos | no positional encoding | 10.69M | 1.522 | 4.58 |
| sinusoidal | fixed sin/cos encoding [13-3] | 10.69M | 1.502 | 4.49 |
| no_scale | no 1/√d_k in attention | 10.74M | 1.502 | 4.49 |

Start: loss 4.35 ≈ ln(65) = 4.17, i.e. a uniform guess over 65 characters [10-1]. End: perplexity 4.44, so the model is as uncertain as a choice between about 4.4 characters.

![main run](results/loss_main.png)
![ablations](results/loss_ablations.png)

### Observations
- **Overfitting [2-2]:** train loss keeps falling to 1.14, but val loss plateaus at about 1.49 from step 3500. The best-val checkpoint (step 3500) is kept, not the last one. More dropout or a smaller model would be the next lever.
- **No positional encoding is the worst setting**, and learns visibly slower early (val 2.29 vs 2.12 at step 250). Attention is permutation-equivariant [13-2], so it can't tell positions apart from content alone. The gap is smaller than expected, though: the **causal mask leaks position**, because token *t* averages over exactly *t* tokens. Local character statistics also need little absolute position.
- **Sinusoidal ≈ learned:** it learns slightly faster at first (the encoding is meaningful from step 1), but it ends a bit worse and overfits more after step 3500 (val drifts up to 1.53).
- **Removing 1/√d_k costs a little (1.502 vs 1.490).** With d_k = 48 the unscaled scores have about 7× the standard deviation, which pushes the softmax towards saturation and small gradients [13-3]. Pre-norm LayerNorm keeps q and k small, which limits the damage at this size. The effect should grow with larger d_k.
- **Caveat:** one seed per run. Differences of about 0.01 (sinusoidal, no_scale) are within run-to-run noise. The no_pos gap (0.03, plus the slower start) is the clearest effect.

### Sample (main, seed "O God, O God!", sampling)
```
O God, O God! the duke a while pitch of a greyhood
change of his house shall be reconted time?

BISHOP OF ELY:
O grow! 'twould she is boots! when he beasts again
Upon him the tale hands of York, think
Plantagenet their Lord, impudent in my slaughter,
Dismance yourselves in a fair dead beauty matter

CAMILLO:
Will not I have thee?

PRINCE EDWARD:
No far this dog.
```

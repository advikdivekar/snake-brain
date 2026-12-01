"""Phase 2: train the transformer to imitate the planning teacher.

Run:  uv run python scripts/train.py
Saves checkpoints/step_XXXXX.pt along the way (for later "when did it learn?" questions),
checkpoints/final.pt at the end, and checkpoints/log.json with the learning curve.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from snake_brain.model import make_model, save_checkpoint
from snake_brain.tokens import MOVE_TOKEN

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=float, default=3)
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--eval-every", type=int, default=250)
parser.add_argument("--max-steps", type=int, default=None, help="stop early (for quick tests)")
args = parser.parse_args()

torch.manual_seed(0)
model = make_model()
device = model.cfg.device
print(f"device {device}, parameters {sum(p.numel() for p in model.parameters()):,}")

train = torch.from_numpy(np.load("data/train.npz")["tokens"].astype(np.int64))
val = torch.from_numpy(np.load("data/val.npz")["tokens"].astype(np.int64))[:512]
move_ids = torch.tensor(sorted(MOVE_TOKEN.values()))


def move_loss(model, batch):
    """Next-token loss, counted ONLY where the next token is a move.

    Position i predicts token i+1. Food tokens are decided by the game's dice, not the snake,
    so asking the model to predict them would teach it nothing useful.
    """
    batch = batch.to(device)
    logits = model(batch[:, :-1])
    targets = batch[:, 1:]
    is_move = torch.isin(targets, move_ids.to(device))
    loss = F.cross_entropy(logits[is_move], targets[is_move])
    accuracy = (logits[is_move].argmax(-1) == targets[is_move]).float().mean()
    return loss, accuracy


@torch.no_grad()
def evaluate():
    model.eval()
    losses, accs = [], []
    for i in range(0, len(val), 128):
        l, a = move_loss(model, val[i : i + 128])
        losses.append(l.item())
        accs.append(a.item())
    model.train()
    return float(np.mean(losses)), float(np.mean(accs))


steps_per_epoch = len(train) // args.batch
total = args.max_steps or int(args.epochs * steps_per_epoch)
warmup = min(200, total // 10)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
schedule = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup)))
)

os.makedirs("checkpoints", exist_ok=True)
log = []
t0 = time.time()
step = 0
model.train()
while step < total:
    perm = torch.randperm(len(train))
    for i in range(0, len(perm) - args.batch + 1, args.batch):
        loss, acc = move_loss(model, train[perm[i : i + args.batch]])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        step += 1
        if step % args.eval_every == 0 or step == total or step == 1:
            vl, va = evaluate()
            log.append({"step": step, "train_loss": loss.item(), "val_loss": vl, "val_acc": va,
                        "minutes": (time.time() - t0) / 60})
            print(f"step {step:5d}/{total}  train loss {loss.item():.4f}  val loss {vl:.4f}  "
                  f"val move accuracy {va:.1%}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
            save_checkpoint(model, f"checkpoints/step_{step:05d}.pt", step=step)
            json.dump(log, open("checkpoints/log.json", "w"), indent=1)
        if step >= total:
            break

save_checkpoint(model, "checkpoints/final.pt", step=step)
print("saved checkpoints/final.pt")

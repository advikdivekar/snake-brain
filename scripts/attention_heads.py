"""Phase 4a: what does each of the 16 attention heads look at?

Run:  uv run python scripts/attention_heads.py

For every decision moment (the token just before a move) we measure, per head, how its attention
(which sums to 1) is shared between:
  food     the most recent food token
  bos      the start-of-game token (often used as a "nothing useful here" parking spot)
  recent   the last 3 moves
  tail     moves about one snake-length back: k in [L-1, L+1] moves ago, where L = snake length.
           The tail sits where the head was L moves ago, so a tail-tracking head should look there.
and the correlation between "how far back the head looks" and the snake's length.
"""

import json

import numpy as np
import torch

from snake_brain.model import load_model
from snake_brain.probing import teacher_states
from snake_brain.tokens import BOS, PAD, is_food, is_move, token_str

model = load_model("checkpoints/final.pt")
dev = model.cfg.device
rng = np.random.default_rng(4)
games, picks = teacher_states([40_000_000 + i for i in range(300)], per_game=20, rng=rng)
NL, NH = model.cfg.n_layers, model.cfg.n_heads


def key_info(tokens, pos):
    """For each earlier token j <= pos: its type and, for moves, how many moves back it is (1 = latest)."""
    kinds, back = [], []
    count = 0
    for j in range(pos, -1, -1):
        t = tokens[j]
        if is_move(t):
            count += 1
            kinds.append("move")
            back.append(count)
        else:
            kinds.append("bos" if t == BOS else "food")
            back.append(0)
    return kinds[::-1], np.array(back[::-1])


stats = {f"L{l}H{h}": {"food": [], "bos": [], "recent": [], "tail": [], "mean_back": [], "length": []}
         for l in range(NL) for h in range(NH)}
uniform_tail = []
by_game = {}
for g, pos, body, food in picks:
    by_game.setdefault(g, []).append((pos, len(body)))

with torch.no_grad():
    for start in range(0, len(games), 25):
        idx = list(range(start, min(start + 25, len(games))))
        x = torch.full((len(idx), 512), PAD, dtype=torch.long)
        for r, g in enumerate(idx):
            x[r, : len(games[g])] = torch.tensor(games[g])
        _, cache = model.run_with_cache(x.to(dev), names_filter=lambda n: n.endswith("hook_pattern"))
        for r, g in enumerate(idx):
            for pos, L in by_game.get(g, []):
                kinds, back = key_info(games[g], pos)
                kinds = np.array(kinds)
                food_j = max(j for j in range(pos + 1) if is_food(games[g][j]))
                tail_mask = (back >= L - 1) & (back <= L + 1)
                n_moves = (kinds == "move").sum()
                uniform_tail.append(tail_mask.sum() / max(n_moves, 1))
                for l in range(NL):
                    pat = cache[f"blocks.{l}.attn.hook_pattern"][r, :, pos, : pos + 1].float().cpu().numpy()
                    for h in range(NH):
                        a = pat[h]
                        s = stats[f"L{l}H{h}"]
                        s["food"].append(a[food_j])
                        s["bos"].append(a[kinds == "bos"].sum())
                        s["recent"].append(a[(back >= 1) & (back <= 3)].sum())
                        s["tail"].append(a[tail_mask].sum())
                        mv = kinds == "move"
                        s["mean_back"].append((a[mv] * back[mv]).sum() / max(a[mv].sum(), 1e-9))
                        s["length"].append(L)

summary = {}
print(f"{len(picks)} decision moments. If attention were spread evenly over moves, "
      f"'tail' would get {np.mean(uniform_tail):.1%}.\n")
print(f"{'head':6}{'food':>8}{'start':>8}{'recent 3':>10}{'~L back':>9}{'corr(look-back, length)':>26}")
for name, s in stats.items():
    corr = float(np.corrcoef(s["mean_back"], s["length"])[0, 1])
    summary[name] = {k: float(np.mean(s[k])) for k in ["food", "bos", "recent", "tail", "mean_back"]}
    summary[name]["corr_length"] = corr
    v = summary[name]
    print(f"{name:6}{v['food']:8.1%}{v['bos']:8.1%}{v['recent']:10.1%}{v['tail']:9.1%}{corr:26.2f}")

# One example for the journal: full attention rows of every head at one decision moment
g, pos, body, food = picks[7]
_, cache = model.run_with_cache(torch.tensor([games[g]], device=dev), names_filter=lambda n: n.endswith("hook_pattern"))
kinds, back = key_info(games[g], pos)
example = {
    "tokens": [token_str(t, 8) for t in games[g][: pos + 1]],
    "back": back.tolist(), "length": len(body), "body": [list(c) for c in body], "food": list(food),
    "patterns": {f"L{l}H{h}": cache[f"blocks.{l}.attn.hook_pattern"][0, h, pos, : pos + 1].float().cpu().tolist()
                 for l in range(NL) for h in range(NH)},
}
json.dump({"summary": summary, "uniform_tail": float(np.mean(uniform_tail)), "example": example,
           "n": len(picks)}, open("checkpoints/attention_heads.json", "w"))
print("\nsaved checkpoints/attention_heads.json")

"""Phase 4b: switch off each attention head and measure what breaks.

Run:  uv run python scripts/ablate_heads.py

PREDICTIONS (written before running, from the attention patterns in attention_heads.py):
  1. Layer 0 heads spread attention evenly over all moves, so they act as position counters.
     Switching one off hurts head-position readability and causes more WALL crashes.
  2. L1H1 looks at the food token. Switching it off destroys "food relative to head"
     and lowers the score, but doesn't add body crashes.
  3. Heads that look at the last 3 moves (L1H0, L1H2, L1H3, L2H0) supply recent-body knowledge.
     Switching them off lowers "body near head" readability and causes more BODY crashes.
  4. No head looks one snake-length back, so the model should know RECENT body segments much
     better than OLD ones (near the tail), and its body crashes should mostly hit old segments.

"Switching off" = mean ablation: replace the head's output with its average output over many games,
so the head stops carrying information about THIS moment but the stream keeps its usual size.
"""

import json

import numpy as np
import torch

from snake_brain.model import load_model
from snake_brain.model_play import play_model_games
from snake_brain.probing import EGO_OFFSETS, BoardProbe, ego_labels, teacher_states
from snake_brain.tokens import PAD, TOKEN_MOVE, decode_states, is_move

model = load_model("checkpoints/final.pt")
dev = model.cfg.device
NL, NH = model.cfg.n_layers, model.cfg.n_heads
probes = torch.load("checkpoints/probes.pt", weights_only=False)
PROBE_HOOK = "blocks.2.hook_resid_post"
ego_probe = BoardProbe(model.cfg.d_model, n_cells=24)
ego_probe.load_state_dict(probes[PROBE_HOOK]["ego"])
Wc = probes[PROBE_HOOK]["coords"]

rng = np.random.default_rng(5)
games, picks = teacher_states([50_000_000 + i for i in range(300)], per_game=20, rng=rng)
X = torch.full((len(games), 512), PAD, dtype=torch.long)
for i, t in enumerate(games):
    X[i, : len(t)] = torch.tensor(t)


def body_age(body):
    """For each of the 24 snake's-eye cells: how many moves ago the head was there (0 = not body)."""
    (hr, hc), age = body[0], {tuple(c): i for i, c in enumerate(body) if i > 0}
    return np.array([age.get((hr + dr, hc + dc), 0) for dr, dc in EGO_OFFSETS])


EGO = torch.from_numpy(np.stack([ego_labels(b, f) for _, _, b, f in picks]))
AGE = torch.from_numpy(np.stack([body_age(b) for _, _, b, _ in picks]))
COORD = torch.tensor([[b[0][0], b[0][1], f[0] - b[0][0], f[1] - b[0][1]] for _, _, b, f in picks], dtype=torch.float32)

# average output of every head, over all real positions of these games
with torch.no_grad():
    sums = torch.zeros(NL, NH, model.cfg.d_head, device=dev)
    count = 0
    for s in range(0, len(games), 50):
        _, cache = model.run_with_cache(X[s : s + 50].to(dev), names_filter=lambda n: n.endswith("hook_z"))
        mask = (X[s : s + 50] != PAD).to(dev)
        for l in range(NL):
            sums[l] += cache[f"blocks.{l}.attn.hook_z"][mask].sum(0)
        count += mask.sum().item()
    MEAN_Z = sums / count


def ablate(l, h):
    def hook(z, hook):  # z: [batch, position, head, d_head]
        z[:, :, h, :] = MEAN_Z[l, h]
        return z
    return [(f"blocks.{l}.attn.hook_z", hook)]


def r2(pred, true):
    return float(1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum())


def measure(hooks, n_play=200):
    with torch.no_grad(), model.hooks(fwd_hooks=hooks):
        # agreement with the teacher, and the stream after layer 2 at the probe moments
        correct = total = 0
        acts = []
        by_game = {}
        for k, (g, pos, _, _) in enumerate(picks):
            by_game.setdefault(g, []).append((k, pos))
        order = []
        for s in range(0, len(games), 50):
            x = X[s : s + 50].to(dev)
            logits, cache = model.run_with_cache(x, names_filter=lambda n: n == PROBE_HOOK)
            pred = logits.argmax(-1)[:, :-1]
            tgt = x[:, 1:]
            mv = torch.isin(tgt, torch.tensor(list(TOKEN_MOVE), device=dev))
            correct += (pred[mv] == tgt[mv]).sum().item()
            total += mv.sum().item()
            for r in range(x.shape[0]):
                for k, pos in by_game.get(s + r, []):
                    acts.append(cache[PROBE_HOOK][r, pos].float().cpu())
                    order.append(k)
        A = torch.stack(acts)
        idx = torch.tensor(order)
        ego, age, crd = EGO[idx], AGE[idx], COORD[idx]
        pe = ego_probe(A).argmax(-1)
        body = ego == 1
        recent, old = body & (age <= 4), body & (age > 4)
        pc = torch.cat([A, torch.ones(len(A), 1)], 1) @ Wc
        out = {
            "agreement": correct / total,
            "wall": (pe[ego == 3] == 3).float().mean().item(),
            "body": (pe[body] == 1).float().mean().item(),
            "body recent (1-4 moves ago)": (pe[recent] == 1).float().mean().item(),
            "body old (5+ moves ago)": (pe[old] == 1).float().mean().item(),
            "head position R2": (r2(pc[:, 0], crd[:, 0]) + r2(pc[:, 1], crd[:, 1])) / 2,
            "food minus head R2": (r2(pc[:, 4], crd[:, 2]) + r2(pc[:, 5], crd[:, 3])) / 2,
        }
        # let it play
        played = []
        for s in range(0, n_play, 100):
            played += play_model_games(model, [60_000_000 + i for i in range(s, s + 100)])
    n = len(played)
    out["score"] = float(np.mean([g["score"] for g in played]))
    out["crash body"] = sum(g["death"] == "body" for g in played) / n
    out["crash wall"] = sum(g["death"] == "wall" for g in played) / n
    ages = []
    for g in played:
        if g["death"] == "body":
            _, b, _ = decode_states(g["tokens"], 8)[-1]
            last_move = TOKEN_MOVE[[t for t in g["tokens"] if is_move(t)][-1]]
            from snake_brain.env import neighbor
            target = neighbor(b[0], last_move)
            ages.append(list(b).index(target))
    out["crash ages"] = ages
    return out


results = {"none": measure([])}
b = results["none"]
print(f"no ablation: agreement {b['agreement']:.1%}, score {b['score']:.1f}, crash body {b['crash body']:.0%} wall {b['crash wall']:.0%}")
print(f"  body near head readable: recent segments {b['body recent (1-4 moves ago)']:.0%}, old segments {b['body old (5+ moves ago)']:.0%}")
ages = np.array(b["crash ages"])
print(f"  body crashes hit a segment the head left this many moves ago: median {np.median(ages):.0f}, "
      f"{(ages <= 4).mean():.0%} recent (1-4), {(ages > 4).mean():.0%} old (5+)\n")

print(f"{'off':6}{'agree':>7}{'score':>7}{'body✗':>7}{'wall✗':>7}{'head R²':>9}{'food R²':>9}{'wall':>7}{'body new':>10}{'body old':>10}")
for l in range(NL):
    for h in range(NH):
        r = measure(ablate(l, h))
        results[f"L{l}H{h}"] = r
        print(f"L{l}H{h}  {r['agreement']:7.1%}{r['score']:7.1f}{r['crash body']:7.0%}{r['crash wall']:7.0%}"
              f"{r['head position R2']:9.2f}{r['food minus head R2']:9.2f}{r['wall']:7.0%}"
              f"{r['body recent (1-4 moves ago)']:10.0%}{r['body old (5+ moves ago)']:10.0%}", flush=True)

json.dump(results, open("checkpoints/ablate_heads.json", "w"), indent=1)
print("saved checkpoints/ablate_heads.json")

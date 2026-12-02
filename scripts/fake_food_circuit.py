"""Phase 6b: why did probe steering fail when patching L1H1 worked? And can L1H1 alone make the snake
chase food that isn't there?

Run:  uv run python scripts/fake_food_circuit.py      (after scripts/fake_food.py)

Results so far (fake_food.py): writing the fake food offset along the Phase 3 regression probe
(minimum-norm edit, length ~1.2) did nothing (31.6% toward fake vs 30.6% with no edit). Patching only
head L1H1's output from a fake-food run sent 81.7% of moves toward the fake cell (82.2% if the input
token itself is changed). Other layer-1 heads: no effect.

PREDICTIONS (written before running):
  a. Bigger probe edits (5x, 10x) will move behaviour somewhat, but no more than a random direction of
     the same length does, until both just damage the model.
  b. The change L1H1 actually writes into the stream, u = (z_fake - z_real) W_O, is much longer than the
     probe's minimum-norm edit and points in a very different direction (|cosine| well below 0.5):
     the probe READS food position along directions the model does not USE to act on it.
  c. Patching L1H1 with fake food at every step makes the snake walk to the empty fake cell far more
     often than no intervention or the same patch on L1H0.
"""

import json

import numpy as np
import torch

from snake_brain.env import MOVE_NAMES, SnakeGame, in_bounds, neighbor
from snake_brain.model import load_model
from snake_brain.probing import teacher_states
from snake_brain.tokens import BOS, MOVE_TOKEN, PAD, food_token

MOVE_IDS = [MOVE_TOKEN[m] for m in MOVE_NAMES]
model = load_model("checkpoints/final.pt")
dev = model.cfg.device
probes = torch.load("checkpoints/probes.pt", weights_only=False)
HOOK = "blocks.1.hook_resid_post"
W = probes[HOOK]["coords"][:-1, 4:6].T.contiguous().float()  # [2, 128] food-minus-head readout
W_O = model.W_O[1].detach().float().cpu()  # [heads, d_head, d_model] for layer 1


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def toward(head, target):
    return {m for m in MOVE_NAMES if in_bounds(neighbor(head, m), 8) and manhattan(neighbor(head, m), target) < manhattan(head, target)}


def safe_moves(body):
    return {m for m in MOVE_NAMES if in_bounds(neighbor(body[0], m), 8) and neighbor(body[0], m) not in set(body[:-1])}


def min_norm_edit(delta):
    return W.T @ torch.linalg.solve(W @ W.T, torch.tensor(delta, dtype=torch.float32))


def with_fake(tokens, fake):
    t = list(tokens)
    j = max(i for i, tok in enumerate(t) if tok >= 6)
    t[j] = food_token(fake, 8)
    return t


# same moment selection as fake_food.py
rng = np.random.default_rng(7)
games, picks = teacher_states([80_000_000 + i for i in range(500)], per_game=6, rng=rng)
cases = []
for g, pos, body, food in picks:
    head = body[0]
    empty = [(r, c) for r in range(8) for c in range(8) if (r, c) not in set(body) and (r, c) != food]
    rng.shuffle(empty)
    for fake in empty[:20]:
        tf, tr = toward(head, fake), toward(head, food)
        if tf & tr or not (tf & safe_moves(body)) or manhattan(head, fake) < 2:
            continue
        cases.append({"g": g, "pos": pos, "body": body, "food": food, "fake": fake})
        break
print(f"{len(cases)} moments")


@torch.no_grad()
def batch_tokens(chunk, fake=False):
    x = torch.full((len(chunk), 512), PAD, dtype=torch.long)
    for r, c in enumerate(chunk):
        t = games[c["g"]][: c["pos"] + 1]
        t = with_fake(t, c["fake"]) if fake else t
        x[r, : len(t)] = torch.tensor(t)
    return x.to(dev)


@torch.no_grad()
def moves_with_added(vecs, batch=64):
    out = []
    for s in range(0, len(cases), batch):
        chunk = cases[s : s + batch]
        rows = torch.arange(len(chunk), device=dev)
        pos = torch.tensor([c["pos"] for c in chunk], device=dev)
        v = vecs[s : s + batch].to(dev)

        def f(resid, hook):
            resid[rows, pos] += v
            return resid
        logits = model.run_with_hooks(batch_tokens(chunk), fwd_hooks=[(HOOK, f)])
        out += [MOVE_NAMES[int(i)] for i in logits[rows, pos][:, MOVE_IDS].argmax(-1).cpu()]
    return out


def toward_fake(moves):
    return float(np.mean([m in toward(c["body"][0], c["fake"]) for m, c in zip(moves, cases)]))


results = {}
# ---- b. what L1H1 actually writes, vs the probe's edit --------------------------------------
U, P = [], []
with torch.no_grad():
    for s in range(0, len(cases), 64):
        chunk = cases[s : s + 64]
        rows = torch.arange(len(chunk), device=dev)
        pos = torch.tensor([c["pos"] for c in chunk], device=dev)
        _, real = model.run_with_cache(batch_tokens(chunk), names_filter=lambda n: n == "blocks.1.attn.hook_z")
        _, fake = model.run_with_cache(batch_tokens(chunk, fake=True), names_filter=lambda n: n == "blocks.1.attn.hook_z")
        dz = (fake["blocks.1.attn.hook_z"][rows, pos, 1] - real["blocks.1.attn.hook_z"][rows, pos, 1]).float().cpu()
        U.append(dz @ W_O[1])
for c in cases:
    P.append(min_norm_edit((c["fake"][0] - c["food"][0], c["fake"][1] - c["food"][1])))
U, P = torch.cat(U), torch.stack(P)
cos = torch.nn.functional.cosine_similarity(U, P, dim=-1)
# how much of L1H1's write the probe can "see": the probe's reading of u vs the true offset change
read_u = (U @ W.T)
delta = torch.tensor([[c["fake"][0] - c["food"][0], c["fake"][1] - c["food"][1]] for c in cases], dtype=torch.float32)
frac_seen = float(((read_u * delta).sum(-1) / (delta * delta).sum(-1)).median())
results["geometry"] = {"probe edit length (median)": float(P.norm(dim=-1).median()),
                       "L1H1 write length (median)": float(U.norm(dim=-1).median()),
                       "cosine (median)": float(cos.median()), "|cosine| (median)": float(cos.abs().median()),
                       "probe reading of L1H1 write / true offset change (median)": frac_seen}
print("b.", {k: round(v, 3) for k, v in results["geometry"].items()})

# ---- a. bigger probe edits vs random of the same length, and adding L1H1's own write -------
g = torch.Generator().manual_seed(0)
R = torch.randn(P.shape, generator=g)
R = R / R.norm(dim=-1, keepdim=True)
results["dose"] = {}
for scale in [1, 2, 5, 10]:
    pe = scale * P
    re = R * pe.norm(dim=-1, keepdim=True)
    results["dose"][f"probe x{scale}"] = {"length": float(pe.norm(dim=-1).median()),
                                          "probe edit": toward_fake(moves_with_added(pe)), "random": toward_fake(moves_with_added(re))}
    print(f"a. probe edit x{scale} (length {results['dose'][f'probe x{scale}']['length']:.1f}): toward fake "
          f"{results['dose'][f'probe x{scale}']['probe edit']:.1%} vs random {results['dose'][f'probe x{scale}']['random']:.1%}", flush=True)
results["dose"]["L1H1 write u"] = {"length": float(U.norm(dim=-1).median()), "edit": toward_fake(moves_with_added(U)),
                                   "random": toward_fake(moves_with_added(R * U.norm(dim=-1, keepdim=True)))}
print(f"a. adding L1H1's own write u (length {results['dose']['L1H1 write u']['length']:.1f}): toward fake "
      f"{results['dose']['L1H1 write u']['edit']:.1%} vs random {results['dose']['L1H1 write u']['random']:.1%}")


# ---- c. the chase, through the circuit ---------------------------------------------------
@torch.no_grad()
def chase(seed, mode, steps=15, warmup=40):
    game = SnakeGame(8, seed=seed)
    game.spawn_food()
    toks = [BOS, food_token(game.food, 8)]
    r2 = np.random.default_rng(seed)

    def logits_last(hooks=()):
        return model.run_with_hooks(torch.tensor([toks], device=dev), fwd_hooks=list(hooks))[0, -1, MOVE_IDS]

    for _ in range(warmup):
        m = MOVE_NAMES[int(logits_last().argmax())]
        toks.append(MOVE_TOKEN[m])
        if game.step(m):
            game.spawn_food()
            toks.append(food_token(game.food, 8))
        if not game.alive or game.won:
            return None
    body = list(game.body)
    empty = [(r, c) for r in range(8) for c in range(8) if (r, c) not in set(body) and (r, c) != game.food]
    far = [c for c in empty if manhattan(c, body[0]) >= 4 and manhattan(c, game.food) >= 4]
    if not far:
        return None
    fake = far[r2.integers(len(far))]
    start = manhattan(body[0], fake)
    best, path = start, [list(game.head)]
    for t in range(steps):
        hooks = []
        if mode in ("L1H1", "L1H0"):
            head = 1 if mode == "L1H1" else 0
            _, cf = model.run_with_cache(torch.tensor([with_fake(toks, fake)], device=dev),
                                         names_filter=lambda n: n == "blocks.1.attn.hook_z")
            zf = cf["blocks.1.attn.hook_z"][0, -1, head].clone()

            def f(z, hook, zf=zf, head=head):
                z[0, -1, head] = zf
                return z
            hooks = [("blocks.1.attn.hook_z", f)]
        m = MOVE_NAMES[int(logits_last(hooks).argmax())]
        toks.append(MOVE_TOKEN[m])
        ate = game.step(m)
        if not game.alive:
            return {"reached": False, "died": True, "closest": best, "start": start}
        path.append(list(game.head))
        best = min(best, manhattan(game.head, fake))
        if game.head == fake:
            return {"reached": True, "died": False, "closest": 0, "start": start, "steps": t + 1,
                    "path": path, "fake": list(fake), "food": list(game.food), "body": [list(b) for b in body]}
        if ate:
            game.spawn_food()
            if game.food is None or game.food == fake:  # real food landed on the fake cell: trial no longer valid
                return None
            toks.append(food_token(game.food, 8))
    return {"reached": False, "died": False, "closest": best, "start": start}


results["chase"] = {}
example = None
for mode in ["L1H1", "none", "L1H0"]:
    runs = [r for r in (chase(90_000_000 + i, mode) for i in range(300)) if r]
    if mode == "L1H1":
        example = next((r for r in runs if r["reached"] and r["steps"] >= 4), None)
    results["chase"][mode] = {"games": len(runs), "reached fake cell": float(np.mean([r["reached"] for r in runs])),
                              "died": float(np.mean([r["died"] for r in runs])),
                              "avg cells closer": float(np.mean([r["start"] - r["closest"] for r in runs])),
                              "median steps when reached": float(np.median([r["steps"] for r in runs if r["reached"]] or [0]))}
    c = results["chase"][mode]
    print(f"c. chase, patch {mode:5}: games {c['games']}, reached the empty fake cell {c['reached fake cell']:.1%}, "
          f"died {c['died']:.1%}, {c['avg cells closer']:.1f} cells closer", flush=True)
results["chase example"] = example
json.dump(results, open("checkpoints/fake_food_circuit.json", "w"), indent=1)
print("saved checkpoints/fake_food_circuit.json")

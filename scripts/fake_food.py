"""Phase 6: plant fake food. Is the model's "food relative to me" representation what drives it?

Run:  uv run python scripts/fake_food.py

Phase 5 found no plan to rewrite, so Phase 6 tests the representation we DID find (Phase 3: food minus
head is linearly readable with R^2 = 0.98 after layer 1; Phase 4: head L1H1 puts 96% of its attention on
the latest food token).

PREDICTIONS (written before running):
  1. Steering. Writing a fake food offset into the stream after layer 1 (via the Phase 3 regression probe,
     minimum-norm edit dx = W+ delta) makes the next move head toward the fake food far more often than
     no edit or a random direction of the same length.
  2. Activation patching. Copying ONLY head L1H1's output from a run where the food token points at the
     fake cell redirects the next move toward the fake cell, much more than copying another layer-1 head
     (L1H0). Copying the whole stream after layer 1 does at least as well (upper bound).
  3. The chase. Keeping the steering edit on for up to 15 moves makes the snake reach the empty fake cell
     in a large share of games, versus almost never without the edit or with a random edit.

A move is "toward" a cell if it reduces the Manhattan distance |dr| + |dc| to that cell. We only use
moments where no move is toward both the real and the fake food, so the two can't be confused.
"""

import json

import numpy as np
import torch

from snake_brain.env import MOVE_NAMES, SnakeGame, in_bounds, neighbor
from snake_brain.model import load_model
from snake_brain.probing import teacher_states
from snake_brain.tokens import BOS, MOVE_TOKEN, PAD, TOKEN_MOVE, food_token

MOVE_IDS = [MOVE_TOKEN[m] for m in MOVE_NAMES]
model = load_model("checkpoints/final.pt")
dev = model.cfg.device
probes = torch.load("checkpoints/probes.pt", weights_only=False)
rng = np.random.default_rng(7)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def toward(head, target):
    return {m for m in MOVE_NAMES if in_bounds(neighbor(head, m), 8) and manhattan(neighbor(head, m), target) < manhattan(head, target)}


def safe_moves(body):
    return {m for m in MOVE_NAMES if in_bounds(neighbor(body[0], m), 8) and neighbor(body[0], m) not in set(body[:-1])}


def edit_matrix(hook):
    """W: the 2 x 128 rows of the regression probe that read (food row - head row, food col - head col)."""
    Wc = probes[hook]["coords"]  # [129, 6]: 128 weights + bias row; columns ... 4, 5 = food minus head
    return Wc[:-1, 4:6].T.contiguous().float()  # [2, 128]


def min_norm_edit(W, delta):
    """Smallest change dx with W dx = delta:  dx = W^T (W W^T)^-1 delta  (the pseudo-inverse)."""
    return W.T @ torch.linalg.solve(W @ W.T, torch.tensor(delta, dtype=torch.float32))


# ---- choose test moments: real food on one side, an empty fake cell on the other ------------------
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
print(f"{len(cases)} moments with a fake food cell on the opposite side from the real food")


def run(cases, hooks_for_batch, batch=64, tokens_for=None):
    """Model's chosen move at each case's decision position, with optional per-batch hooks."""
    out = []
    for s in range(0, len(cases), batch):
        chunk = cases[s : s + batch]
        x = torch.full((len(chunk), 512), PAD, dtype=torch.long)
        for r, c in enumerate(chunk):
            t = tokens_for(c) if tokens_for else games[c["g"]]
            x[r, : len(t)] = torch.tensor(t)
        pos = torch.tensor([c["pos"] for c in chunk], device=dev)
        rows = torch.arange(len(chunk), device=dev)
        with torch.no_grad():
            logits = model.run_with_hooks(x.to(dev), fwd_hooks=hooks_for_batch(chunk, rows, pos) if hooks_for_batch else [])
        out += [MOVE_NAMES[int(i)] for i in logits[rows, pos][:, MOVE_IDS].argmax(-1).cpu()]
    return out


def toward_rate(moves, cases, key):
    return float(np.mean([m in toward(c["body"][0], c[key]) for m, c in zip(moves, cases)]))


results = {"n": len(cases)}
clean = run(cases, None)
results["no edit"] = {"toward fake": toward_rate(clean, cases, "fake"), "toward real": toward_rate(clean, cases, "food")}
print(f"no edit: toward fake {results['no edit']['toward fake']:.1%}, toward real {results['no edit']['toward real']:.1%}\n")

# ---- 1. Steering with the probe's pseudo-inverse ------------------------------------------------
print("1. Steering: write the fake food offset into the stream")
results["steer"] = {}
for hook, hname in [("blocks.1.hook_resid_post", "after L1"), ("blocks.2.hook_resid_post", "after L2")]:
    W = edit_matrix(hook)
    deltas = [(c["fake"][0] - c["food"][0], c["fake"][1] - c["food"][1]) for c in cases]
    edits = torch.stack([min_norm_edit(W, d) for d in deltas])
    g = torch.Generator().manual_seed(0)
    rand = torch.randn(len(cases), W.shape[1], generator=g)
    rand = rand / rand.norm(dim=-1, keepdim=True) * edits.norm(dim=-1, keepdim=True)

    def adder(vecs):
        def hooks(chunk, rows, pos, vecs=vecs):
            start = cases.index(chunk[0])
            v = vecs[start : start + len(chunk)].to(dev)

            def f(resid, hook):
                resid[rows, pos] += v
                return resid
            return [(hook, f)]
        return hooks

    for scale in [0.5, 1.0, 2.0]:
        steered = run(cases, adder(scale * edits))
        randomed = run(cases, adder(scale * rand))
        r = {"edit size": float((scale * edits).norm(dim=-1).mean()),
             "toward fake": toward_rate(steered, cases, "fake"), "toward real": toward_rate(steered, cases, "food"),
             "random: toward fake": toward_rate(randomed, cases, "fake")}
        results["steer"][f"{hname} x{scale}"] = r
        print(f"  {hname}, {scale}x the exact edit (length {r['edit size']:.1f}): toward fake {r['toward fake']:.1%} "
              f"(random {r['random: toward fake']:.1%}), toward real {r['toward real']:.1%}", flush=True)

# ---- 2. Activation patching: copy one head's output from a fake-food run ----------------------------
print("\n2. Patching: copy a head's output from the run where the food token points at the fake cell")


def fake_tokens(c):
    t = list(games[c["g"]][: c["pos"] + 1])
    j = max(i for i, tok in enumerate(t) if tok >= 6)  # the latest food token
    t[j] = food_token(c["fake"], 8)
    return t


def counterfactual_cache(name):
    caches = []
    for s in range(0, len(cases), 64):
        chunk = cases[s : s + 64]
        x = torch.full((len(chunk), 512), PAD, dtype=torch.long)
        for r, c in enumerate(chunk):
            t = fake_tokens(c)
            x[r, : len(t)] = torch.tensor(t)
        with torch.no_grad():
            _, cache = model.run_with_cache(x.to(dev), names_filter=lambda n: n == name)
        pos = torch.tensor([c["pos"] for c in chunk], device=dev)
        caches.append(cache[name][torch.arange(len(chunk), device=dev), pos].clone())
    return torch.cat(caches)


fake_run = run(cases, None, tokens_for=fake_tokens)
results["patch"] = {"real fake-food token (input changed)": toward_rate(fake_run, cases, "fake")}
print(f"  upper bound, actually changing the food token: toward fake {results['patch']['real fake-food token (input changed)']:.1%}")
for label, name, head in [("L1H1 output only", "blocks.1.attn.hook_z", 1), ("L1H0 output only (control)", "blocks.1.attn.hook_z", 0),
                          ("L1H2 output only (control)", "blocks.1.attn.hook_z", 2), ("whole stream after L1", "blocks.1.hook_resid_post", None)]:
    cf = counterfactual_cache(name)

    def hooks(chunk, rows, pos, cf=cf, name=name, head=head):
        start = cases.index(chunk[0])
        v = cf[start : start + len(chunk)]

        def f(act, hook):
            if head is None:
                act[rows, pos] = v
            else:
                act[rows, pos, head] = v[:, head]
            return act
        return [(name, f)]
    moves = run(cases, hooks)
    results["patch"][label] = toward_rate(moves, cases, "fake")
    print(f"  {label:30} toward fake {results['patch'][label]:.1%}", flush=True)

# ---- 3. The chase: keep the edit on for up to 15 moves -----------------------------------------
print("\n3. The chase: keep writing the fake food for up to 15 moves")
W1 = edit_matrix("blocks.1.hook_resid_post")


@torch.no_grad()
def chase(seed, mode, steps=15, warmup=40):
    game = SnakeGame(8, seed=seed)
    game.spawn_food()
    toks = [BOS, food_token(game.food, 8)]
    r2 = np.random.default_rng(seed)

    def next_move(hooks=()):
        x = torch.tensor([toks], device=dev)
        logits = model.run_with_hooks(x, fwd_hooks=list(hooks))
        return MOVE_NAMES[int(logits[0, -1, MOVE_IDS].argmax())]

    for _ in range(warmup):  # play normally first, so the snake has some length
        m = next_move()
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
    gen = torch.Generator().manual_seed(seed)
    rand_dir = torch.randn(W1.shape[1], generator=gen)
    start_d = manhattan(body[0], fake)
    best = start_d
    for t in range(steps):
        delta = (fake[0] - game.food[0], fake[1] - game.food[1])
        v = min_norm_edit(W1, delta).to(dev)
        if mode == "random":
            v = rand_dir.to(dev) / rand_dir.norm() * v.norm()

        def f(resid, hook, v=v):
            resid[0, -1] += v
            return resid
        hooks = [] if mode == "none" else [("blocks.1.hook_resid_post", f)]
        m = next_move(hooks)
        toks.append(MOVE_TOKEN[m])
        ate = game.step(m)
        if not game.alive:
            return {"reached": False, "died": True, "closest": best, "start": start_d, "fake": fake}
        best = min(best, manhattan(game.head, fake))
        if game.head == fake:
            return {"reached": True, "died": False, "closest": 0, "start": start_d, "steps": t + 1, "fake": fake}
        if ate:
            game.spawn_food()
            toks.append(food_token(game.food, 8))
    return {"reached": False, "died": False, "closest": best, "start": start_d, "fake": fake}


results["chase"] = {}
for mode in ["steer", "none", "random"]:
    runs = [r for r in (chase(90_000_000 + i, mode) for i in range(300)) if r]
    reached = np.mean([r["reached"] for r in runs])
    died = np.mean([r["died"] for r in runs])
    closer = np.mean([r["start"] - r["closest"] for r in runs])
    results["chase"][mode] = {"games": len(runs), "reached fake cell": float(reached), "died": float(died),
                              "avg cells closer": float(closer),
                              "steps when reached": [r["steps"] for r in runs if r["reached"]]}
    print(f"  {mode:7} games {len(runs)}: reached the empty fake cell {reached:.1%}, died {died:.1%}, "
          f"got {closer:.1f} cells closer on average", flush=True)

json.dump(results, open("checkpoints/fake_food.json", "w"), indent=1)
print("saved checkpoints/fake_food.json")

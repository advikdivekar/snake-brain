"""Phase 5: does the model represent where it will be in the future?

Run:  uv run python scripts/probe_future.py

PREDICTIONS (written before the first run):
  A. Where the head will be 1, 2, 3, 5 moves from now is readable from the stream far better than from
     an untrained model, and gets harder the further ahead we look.
  B. At "fork" moments (several equally short routes to the food, still different 3 moves ahead even
     after knowing the next move) a planning model's stream reveals which route it will take, above a
     probe that only sees the true current board.

After the first run showed that a board-only probe predicts the future as well as the stream does,
we added the decisive test (written before running it):
  C. If the model holds a plan beyond what the current board implies, then giving a probe BOTH the
     board and the stream should predict the future clearly better than the board alone.
     If the stream adds nothing, the model's future is (as far as linear probes can see) just a
     habit applied to the current board: reactive, not planned.

Data: the model's OWN games (it chooses every move), so "the future" is its own future.
Target: the head's future position relative to now, rows and cols each in -5..5: 121 classes.
"""

import json
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from snake_brain.env import MOVE_NAMES, in_bounds, neighbor
from snake_brain.model import load_model, make_model
from snake_brain.model_play import play_model_games
from snake_brain.probing import HOOK_NAMES, HOOKS, collect_activations, ego_labels
from snake_brain.tokens import TOKEN_MOVE, decode_states

KS = [1, 2, 3, 5]
R = 5
N_OFF = (2 * R + 1) ** 2


def off_class(dr, dc):
    return (dr + R) * (2 * R + 1) + (dc + R)


def bfs(start, blocked, goal=None):
    dist = {start: 0}
    q = deque([start])
    while q:
        c = q.popleft()
        for m in MOVE_NAMES:
            n = neighbor(c, m)
            if n in dist or not in_bounds(n, 8) or (n in blocked and n != goal):
                continue
            dist[n] = dist[c] + 1
            q.append(n)
    return dist


def fork_candidates(body, food, first_move, k):
    """Cells the head could reach after k moves on a shortest route to the food starting with first_move."""
    head, blocked = body[0], set(body[:-1])
    dh, df = bfs(head, blocked, food), bfs(food, blocked - {food}, head)
    if food not in dh or dh[food] <= k:
        return []
    D = dh[food]
    n1 = neighbor(head, first_move)
    if dh.get(n1) != 1 or df.get(n1) != D - 1:
        return []
    d1 = bfs(n1, blocked | {head}, food)
    return [c for c, d in dh.items() if d == k and df.get(c) == D - k and d1.get(c) == k - 1]


def fit(X, Y, dev, epochs=60):
    torch.manual_seed(0)
    probe = torch.nn.Linear(X.shape[1], N_OFF).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    X, Y = X.to(dev), Y.to(dev)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for b in range(0, len(X), 2048):
            j = perm[b : b + 2048]
            loss = F.cross_entropy(probe(X[j]), Y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return probe.cpu()


def accuracy(probe, X, Y):
    with torch.no_grad():
        return (probe(X).argmax(-1) == Y).float().mean().item()


def fork_scores(probe, X, idx):
    """At fork moments: restricted to the candidate cells, does the probe pick the route the model took?"""
    with torch.no_grad():
        logits = probe(X)
    hits, chance = [], []
    for row, i in idx:
        m = meta[i]
        cls = [off_class(c[0] - m["head"][0], c[1] - m["head"][1]) for c in m["cand"]]
        hits.append(m["cand"][int(torch.argmax(logits[row, cls]))] == m["fut"][3])
        chance.append(1 / len(m["cand"]))
    return float(np.mean(hits)), float(np.mean(chance))


model = load_model("checkpoints/final.pt")
dev = model.cfg.device
print("model plays 1200 games...")
played = []
for s in range(0, 1200, 100):
    played += play_model_games(model, [70_000_000 + i for i in range(s, s + 100)])
games = [g["tokens"] for g in played]

rng = np.random.default_rng(6)
picks, meta = [], []
for gi, toks in enumerate(games):
    states = decode_states(toks, 8)
    for j, (ti, body, food) in enumerate(states):
        if j + max(KS) >= len(states) or food is None or rng.random() > 0.25:
            continue
        head = body[0]
        fut = {k: states[j + k][1][0] for k in KS}
        if any(abs(fut[k][0] - head[0]) > R or abs(fut[k][1] - head[1]) > R for k in KS):
            continue
        move = TOKEN_MOVE[toks[ti]]
        cand = fork_candidates(body, food, move, 3)
        picks.append((gi, ti - 1, body, food))
        meta.append({"fut": fut, "head": head, "fork": len(cand) >= 2 and fut[3] in cand, "cand": cand,
                     "move": move, "ego": ego_labels(body, food), "food_rel": (food[0] - head[0], food[1] - head[1]),
                     "body": body, "food": food})
print(f"{len(picks)} moments, {sum(m['fork'] for m in meta)} fork moments")


def board_features(order):
    """The true CURRENT board, as a simple rule could use it: head position, food direction,
    the 5x5 snake's-eye view, and the move the model is about to make."""
    rows = []
    for i in order:
        m = meta[i]
        v = np.zeros(8 + 8 + 2 + 24 * 4 + 4, dtype=np.float32)
        v[m["head"][0]] = 1
        v[8 + m["head"][1]] = 1
        v[16:18] = m["food_rel"]
        for c, lab in enumerate(m["ego"]):
            v[18 + c * 4 + lab] = 1
        v[18 + 96 + MOVE_NAMES.index(m["move"])] = 1
        rows.append(v)
    return torch.from_numpy(np.stack(rows))


results = {}
untrained = make_model()
untrained.eval()
for name, mdl in [("trained", model), ("untrained", untrained)]:
    acts, _, gids, order = collect_activations(mdl, games, picks, return_order=True)
    test = gids >= int(len(games) * 0.8)
    T = {k: torch.tensor([off_class(meta[i]["fut"][k][0] - meta[i]["head"][0], meta[i]["fut"][k][1] - meta[i]["head"][1])
                          for i in order]) for k in KS}
    fork_idx = [(row, i) for row, i in enumerate(order) if test[row] and meta[i]["fork"]]
    fork_rows = torch.tensor([r for r, _ in fork_idx])
    results[name] = {}
    for hook, hname in zip(HOOKS, HOOK_NAMES):
        X = acts[hook]
        row = {}
        for k in KS:
            probe = fit(X[~test], T[k][~test], dev)
            row[f"k={k}"] = accuracy(probe, X[test], T[k][test])
            if k == 3:
                row["fork"], row["fork chance"] = fork_scores(probe, X, fork_idx)
        results[name][hname] = row
        print(f"{name:12} {hname:9} " + "  ".join(f"k={k}: {row[f'k={k}']:5.1%}" for k in KS)
              + f"  | fork: {row['fork']:5.1%} (chance {row['fork chance']:4.1%})", flush=True)
    if name == "trained":
        saved = (acts, order, test, T, fork_idx)

# ---- Baselines and the decisive test ------------------------------------------------
acts, order, test, T, fork_idx = saved
B = board_features(order)
for name, X in [("board only", B),
                ("board + stream L2", torch.cat([B, acts[HOOKS[3]]], 1)),
                ("board + stream L3", torch.cat([B, acts[HOOKS[4]]], 1))]:
    row = {}
    for k in KS:
        probe = fit(X[~test], T[k][~test], dev)
        row[f"k={k}"] = accuracy(probe, X[test], T[k][test])
        if k == 3:
            row["fork"], row["fork chance"] = fork_scores(probe, X, fork_idx)
        if name == "board only" and k == 3:
            board_probe3 = probe
        if name == "board + stream L2" and k == 3:
            both_probe3 = probe
    results[name] = row
    print(f"{name:22} " + "  ".join(f"k={k}: {row[f'k={k}']:5.1%}" for k in KS)
          + f"  | fork: {row['fork']:5.1%}", flush=True)

# Hard forks: fork moments where the board-only probe gets the route WRONG. Does the stream rescue them?
with torch.no_grad():
    lb, lboth = board_probe3(B), both_probe3(torch.cat([B, acts[HOOKS[3]]], 1))
hard, rescued = 0, 0
for row, i in fork_idx:
    m = meta[i]
    cls = [off_class(c[0] - m["head"][0], c[1] - m["head"][1]) for c in m["cand"]]
    if m["cand"][int(torch.argmax(lb[row, cls]))] != m["fut"][3]:
        hard += 1
        rescued += m["cand"][int(torch.argmax(lboth[row, cls]))] == m["fut"][3]
results["hard forks"] = {"n": hard, "stream rescues": rescued / max(hard, 1)}
print(f"\nhard forks (board-only probe wrong): {hard}; adding the stream gets {rescued / max(hard, 1):.1%} of them right")

# Example for the journal: decoded future (after L2) vs what really happened, at a test fork moment
probes_k = {k: fit(acts[HOOKS[3]][~test], T[k][~test], dev) for k in KS}
row, i = fork_idx[3]
m = meta[i]
with torch.no_grad():
    dec = {k: int(probes_k[k](acts[HOOKS[3]][row : row + 1]).argmax(-1)) for k in KS}
to_cell = lambda c: (m["head"][0] + c // (2 * R + 1) - R, m["head"][1] + c % (2 * R + 1) - R)
cls = [off_class(c[0] - m["head"][0], c[1] - m["head"][1]) for c in m["cand"]]
with torch.no_grad():
    p_stream = torch.softmax(probes_k[3](acts[HOOKS[3]][row : row + 1])[0, cls], -1).tolist()
    p_board = torch.softmax(board_probe3(B[row : row + 1])[0, cls], -1).tolist()
example = {"body": [list(c) for c in m["body"]], "food": list(m["food"]), "move": m["move"],
           "actual": {k: list(m["fut"][k]) for k in KS}, "decoded": {k: list(to_cell(dec[k])) for k in KS},
           "candidates": [list(c) for c in m["cand"]], "p_stream": p_stream, "p_board": p_board}
json.dump({"results": results, "example": example, "n": len(picks), "n_fork": sum(m["fork"] for m in meta),
           "n_fork_test": len(fork_idx)}, open("checkpoints/probe_future.json", "w"), indent=1)
print("saved checkpoints/probe_future.json")

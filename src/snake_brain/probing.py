"""Phase 3 tools: record the residual stream, and train linear probes that read the board from it."""

import numpy as np
import torch
import torch.nn.functional as F

from .play import play_game
from .tokens import PAD

# Where we read the residual stream: after the embedding, then after each of the 4 layers.
HOOKS = ["blocks.0.hook_resid_pre"] + [f"blocks.{l}.hook_resid_post" for l in range(4)]
HOOK_NAMES = ["embed", "after L0", "after L1", "after L2", "after L3"]

EMPTY, BODY, HEAD, FOOD = 0, 1, 2, 3
CLASS_NAMES = ["empty", "body", "head", "food"]

# Snake's-eye view: a 5x5 window centred on the head (head itself left out), each cell empty/body/food/wall.
EGO_OFFSETS = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if (dr, dc) != (0, 0)]
EGO_CLASSES = ["empty", "body", "food", "wall"]
NEIGHBOR = {"U": EGO_OFFSETS.index((-1, 0)), "D": EGO_OFFSETS.index((1, 0)),
            "L": EGO_OFFSETS.index((0, -1)), "R": EGO_OFFSETS.index((0, 1))}
COORD_NAMES = ["head row", "head col", "food row", "food col", "food − head (rows)", "food − head (cols)"]


def board_labels(body, food, size=8):
    """The true board as 64 numbers (row by row): 0 empty, 1 body, 2 head, 3 food."""
    b = np.zeros(size * size, dtype=np.int64)
    for r, c in body[1:]:
        b[r * size + c] = BODY
    hr, hc = body[0]
    b[hr * size + hc] = HEAD
    if food is not None:
        b[food[0] * size + food[1]] = FOOD
    return b


def ego_labels(body, food, size=8):
    """What the snake would see around its head: 24 cells, each 0 empty, 1 body, 2 food, 3 wall."""
    (hr, hc), occupied = body[0], set(body[1:])
    out = []
    for dr, dc in EGO_OFFSETS:
        r, c = hr + dr, hc + dc
        if not (0 <= r < size and 0 <= c < size):
            out.append(3)
        elif (r, c) in occupied:
            out.append(1)
        elif food is not None and (r, c) == tuple(food):
            out.append(2)
        else:
            out.append(0)
    return np.array(out, dtype=np.int64)


def coords(body, food):
    hr, hc = body[0]
    fr, fc = food if food is not None else (hr, hc)
    return np.array([hr, hc, fr, fc, fr - hr, fc - hc], dtype=np.float32)


def teacher_states(seeds, per_game, rng, size=8):
    """Replay teacher games and pick `per_game` random moments from each.

    Returns token sequences, and for each chosen moment: (game index, position, true board).
    The position is the token just BEFORE the move, because that's where the model decides it.
    """
    games, picks = [], []
    for g_i, seed in enumerate(seeds):
        game = play_game(seed, "teacher", size, record=True)
        games.append(game["tokens"])
        trace = game["trace"]
        chosen = rng.choice(len(trace), size=min(per_game, len(trace)), replace=False)
        for t in chosen:
            st = trace[t]
            picks.append((g_i, st["token_index"] - 1, st["body"], st["food"]))
    return games, picks


@torch.no_grad()
def collect_activations(model, games, picks, batch=50, return_order=False):
    """Run the model on whole games and keep the residual stream at the picked positions, at every hook."""
    device = model.cfg.device
    acts = {h: [] for h in HOOKS}
    by_game = {}
    for k, (g, pos, *_rest) in enumerate(picks):
        by_game.setdefault(g, []).append((k, pos))
    order = []
    for start in range(0, len(games), batch):
        idx = list(range(start, min(start + batch, len(games))))
        x = torch.full((len(idx), 512), PAD, dtype=torch.long)
        for r, g in enumerate(idx):
            x[r, : len(games[g])] = torch.tensor(games[g])
        _, cache = model.run_with_cache(x.to(device), names_filter=lambda n: n in HOOKS)
        rows, cols = [], []
        for r, g in enumerate(idx):
            for k, pos in by_game.get(g, []):
                rows.append(r)
                cols.append(pos)
                order.append(k)
        for h in HOOKS:
            acts[h].append(cache[h][rows, cols].float().cpu())
    acts = {h: torch.cat(v) for h, v in acts.items()}
    states = [(picks[k][2], picks[k][3]) for k in order]
    game_ids = np.array([picks[k][0] for k in order])
    if return_order:
        return acts, states, game_ids, order
    return acts, states, game_ids


def make_labels(states, size=8):
    return {
        "board": torch.from_numpy(np.stack([board_labels(b, f, size) for b, f in states])),
        "ego": torch.from_numpy(np.stack([ego_labels(b, f, size) for b, f in states])),
        "coords": torch.from_numpy(np.stack([coords(b, f) for b, f in states])),
    }


class BoardProbe(torch.nn.Module):
    """A linear probe: for every cell, 4 scores (empty/body/head/food) = W·x + b. Nothing else."""

    def __init__(self, d_model, n_cells=64, n_classes=4):  # board: 64 cells; ego: 24 cells
        super().__init__()
        self.n_cells, self.n_classes = n_cells, n_classes
        self.linear = torch.nn.Linear(d_model, n_cells * n_classes)

    def forward(self, x):
        return self.linear(x).view(-1, self.n_cells, self.n_classes)

    def direction(self, cell, a, b):
        """The direction in the residual stream that moves cell `cell` from class b towards class a."""
        W = self.linear.weight.view(self.n_cells, self.n_classes, -1)
        return (W[cell, a] - W[cell, b]).detach()


def train_probe(X, Y, epochs=40, lr=2e-3, batch=2048, device="cpu", seed=0):
    torch.manual_seed(seed)
    probe = BoardProbe(X.shape[1], n_cells=Y.shape[1]).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    X, Y = X.to(device), Y.to(device)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), batch):
            j = perm[i : i + batch]
            loss = F.cross_entropy(probe(X[j]).reshape(-1, 4), Y[j].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return probe.cpu()


@torch.no_grad()
def score_probe(probe, X, Y, class_names=CLASS_NAMES):
    """Accuracy overall, and separately for each kind of cell (empty cells are easy: most cells are empty)."""
    pred = probe(X).argmax(-1)
    out = {"all cells": (pred == Y).float().mean().item()}
    for c, name in enumerate(class_names):
        mask = Y == c
        out[name] = (pred[mask] == c).float().mean().item()
    return out


def fit_coords(X_train, Y_train, X_test, Y_test):
    """Linear regression (least squares) from the stream to each coordinate. Returns R² and error in cells."""
    A = torch.cat([X_train, torch.ones(len(X_train), 1)], 1)
    W = torch.linalg.lstsq(A, Y_train).solution
    pred = torch.cat([X_test, torch.ones(len(X_test), 1)], 1) @ W
    ss_res = ((pred - Y_test) ** 2).sum(0)
    ss_tot = ((Y_test - Y_test.mean(0)) ** 2).sum(0)
    r2 = (1 - ss_res / ss_tot).tolist()
    err = (pred - Y_test).abs().mean(0).tolist()
    return W, {n: {"r2": r, "mean_error_cells": e} for n, r, e in zip(COORD_NAMES, r2, err)}

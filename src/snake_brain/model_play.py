"""Let the trained model play: it picks the moves, the environment supplies the food."""

import torch

from .env import SnakeGame, in_bounds, neighbor
from .tokens import BOS, MOVE_TOKEN, PAD, TOKEN_MOVE, food_token

MOVE_IDS = sorted(TOKEN_MOVE)  # [2, 3, 4, 5] = U, D, L, R


@torch.no_grad()
def play_model_games(model, seeds, size=8, max_tokens=512):
    """Play one game per seed, all at once in a batch. The model only ever chooses among U/D/L/R."""
    device = model.cfg.device
    games, seqs = [], []
    for seed in seeds:
        g = SnakeGame(size, seed=seed)
        g.spawn_food()
        games.append(g)
        seqs.append([BOS, food_token(g.food, size)])
    death = [None] * len(seeds)
    active = list(range(len(seeds)))
    stall_limit = 4 * size * size

    while active:
        longest = max(len(seqs[i]) for i in active)
        x = torch.full((len(active), longest), PAD, dtype=torch.long)
        for row, i in enumerate(active):
            x[row, : len(seqs[i])] = torch.tensor(seqs[i])
        logits = model(x.to(device))  # [games, positions, vocab]
        last = torch.tensor([len(seqs[i]) - 1 for i in active], device=device)
        move_logits = logits[torch.arange(len(active), device=device), last][:, MOVE_IDS]
        choices = move_logits.argmax(-1).tolist()

        still = []
        for row, i in enumerate(active):
            g, move = games[i], TOKEN_MOVE[MOVE_IDS[choices[row]]]
            target = neighbor(g.head, move)
            seqs[i].append(MOVE_TOKEN[move])
            ate = g.step(move)
            if not g.alive:
                death[i] = "wall" if not in_bounds(target, size) else "body"
                continue
            if ate:
                g.spawn_food()
                if not g.won and len(seqs[i]) < max_tokens:
                    seqs[i].append(food_token(g.food, size))
            if g.won or len(seqs[i]) >= max_tokens or g.steps_since_food > stall_limit:
                continue
            still.append(i)
        active = still

    return [
        {
            "tokens": seqs[i], "score": g.score, "length": len(g.body), "steps": g.steps,
            "died": not g.alive, "won": g.won, "truncated": g.alive and not g.won,
            "death": death[i],
        }
        for i, g in enumerate(games)
    ]

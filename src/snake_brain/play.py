"""Play one game with a policy and record it as tokens (plus, optionally, the policy's plans)."""

import numpy as np

from .env import SnakeGame
from .policies import POLICIES
from .tokens import BOS, MOVE_TOKEN, food_token

MAX_TOKENS = 512  # the transformer's context length; games are cut off here


def play_game(seed, policy="teacher", size=8, max_tokens=MAX_TOKENS, record=False):
    """Play a full game. The same seed always gives the same game (food and tie-breaks).

    Returns a dict with tokens and stats. With record=True also returns, for every move,
    the state before it and the policy's plan and mode at that moment (our ground truth).
    """
    game = SnakeGame(size, seed=seed)
    agent = POLICIES[policy](np.random.default_rng(seed + 1_000_000_007))
    game.spawn_food()
    tokens = [BOS, food_token(game.food, size)]
    trace = []
    stall_limit = 4 * size * size  # stop games where the snake just circles forever

    while game.alive and not game.won and len(tokens) < max_tokens:
        if game.steps_since_food > stall_limit:
            break
        move = agent.act(game)
        if record:
            trace.append({
                "token_index": len(tokens),
                "body": tuple(game.body),
                "food": game.food,
                "plan": list(agent.plan),
                "mode": agent.mode,
            })
        tokens.append(MOVE_TOKEN[move])
        ate = game.step(move)
        if hasattr(agent, "advance"):
            agent.advance()
        if ate:
            game.spawn_food()
            if not game.won and len(tokens) < max_tokens:
                tokens.append(food_token(game.food, size))

    out = {
        "tokens": tokens,
        "score": game.score,
        "length": len(game.body),
        "steps": game.steps,
        "died": not game.alive,
        "won": game.won,
        "truncated": game.alive and not game.won,
    }
    if record:
        out["trace"] = trace
    return out

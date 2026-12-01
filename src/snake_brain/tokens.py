"""Turning games into token sequences (the only thing the transformer ever sees).

A game looks like:
    BOS  FOOD_3_5  R R U U L  FOOD_7_1  D D ...

- BOS marks the start of a game.
- FOOD_r_c says "food appeared at (r, c)". It comes from the environment, never from the model.
- U/D/L/R are the snake's moves. These are the only tokens the model is trained to predict.

There is no board in the input. If the model knows where its body is, it had to work that out
from the history of moves. That is exactly what Phase 3 will test.
"""

from .env import MOVE_NAMES, SnakeGame

PAD, BOS = 0, 1
MOVE_TOKEN = {m: 2 + i for i, m in enumerate(MOVE_NAMES)}  # U=2, D=3, L=4, R=5
TOKEN_MOVE = {t: m for m, t in MOVE_TOKEN.items()}
FOOD_OFFSET = 6


def food_token(cell, size):
    return FOOD_OFFSET + cell[0] * size + cell[1]


def token_food(token, size):
    i = token - FOOD_OFFSET
    return (i // size, i % size)


def vocab_size(size):
    return FOOD_OFFSET + size * size


def is_move(token):
    return token in TOKEN_MOVE


def is_food(token):
    return token >= FOOD_OFFSET


def token_str(token, size):
    if token == PAD:
        return "PAD"
    if token == BOS:
        return "BOS"
    if is_move(token):
        return TOKEN_MOVE[token]
    r, c = token_food(token, size)
    return f"F{r}{c}"


def decode_states(tokens, size):
    """Replay a token sequence and recover the true board before every move.

    Returns a list of (token_index, body, food), one per move token, where body/food are the
    state the snake saw just *before* making the move at token_index. This works for any
    sequence (teacher games or model games) and is how we get ground truth for probes.
    """
    game = SnakeGame(size)
    states = []
    for i, tok in enumerate(tokens):
        if tok == PAD:
            break
        if tok == BOS:
            continue
        if is_food(tok):
            game.food = token_food(tok, size)
            continue
        states.append((i, tuple(game.body), game.food))
        game.step(TOKEN_MOVE[tok])
        if not game.alive:
            break
    return states

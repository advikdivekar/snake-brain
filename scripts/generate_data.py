"""Record many teacher games as token sequences: the transformer's training data.

Run:  uv run python scripts/generate_data.py --games 50000

Saves data/train.npz and data/val.npz with:
  tokens  [N, 512] int16, PAD-padded
  seeds   [N]      the seed of each game. Replaying play_game(seed, record=True) reproduces
                   the teacher's exact plans, so we never have to store them.
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from snake_brain.play import MAX_TOKENS, play_game
from snake_brain.tokens import PAD

VAL_SEED_OFFSET = 10_000_000  # validation games use seeds the training set never sees


def one_game(seed):
    g = play_game(seed, "teacher", SIZE)
    return g["tokens"], g["score"], g["died"]


def build(seeds, path):
    t0 = time.time()
    with Pool() as pool:
        results = pool.map(one_game, seeds, chunksize=200)
    tokens = np.full((len(seeds), MAX_TOKENS), PAD, dtype=np.int16)
    for i, (toks, _, _) in enumerate(results):
        tokens[i, : len(toks)] = toks
    scores = np.array([r[1] for r in results])
    died = np.array([r[2] for r in results])
    np.savez_compressed(path, tokens=tokens, seeds=np.array(seeds), scores=scores, died=died)
    n_tokens = int((tokens != PAD).sum())
    print(f"{path}: {len(seeds)} games, {n_tokens:,} tokens, avg score {scores.mean():.1f}, "
          f"died {died.mean():.0%}  ({time.time() - t0:.0f}s)")


parser = argparse.ArgumentParser()
parser.add_argument("--games", type=int, default=50_000)
parser.add_argument("--val-games", type=int, default=2_000)
parser.add_argument("--size", type=int, default=8)
args = parser.parse_args()
SIZE = args.size

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    build(list(range(args.games)), "data/train.npz")
    build(list(range(VAL_SEED_OFFSET, VAL_SEED_OFFSET + args.val_games)), "data/val.npz")

"""Does planning actually matter? Play many games with each policy and compare.

Run:  uv run python scripts/compare_policies.py --games 300
"""

import argparse
from collections import Counter

import numpy as np

from snake_brain.play import play_game

parser = argparse.ArgumentParser()
parser.add_argument("--games", type=int, default=300)
parser.add_argument("--size", type=int, default=8)
args = parser.parse_args()

print(f"{args.games} games per policy on a {args.size}x{args.size} board (game cut off at 512 tokens)\n")
print(f"{'policy':<9}{'avg score':>10}{'avg len':>9}{'died':>8}{'won':>7}{'cut off':>9}")
for policy in ["random", "greedy", "teacher"]:
    games = [play_game(seed, policy, args.size) for seed in range(args.games)]
    s = np.array([g["score"] for g in games])
    n = len(games)
    died = sum(g["died"] for g in games) / n
    won = sum(g["won"] for g in games) / n
    cut = sum(g["truncated"] for g in games) / n
    print(f"{policy:<9}{s.mean():>10.1f}{s.mean() + 3:>9.1f}{died:>8.0%}{won:>7.0%}{cut:>9.0%}")

# How the teacher spends its time: committed to food, stalling, or desperate?
modes = Counter()
for seed in range(50):
    for step in play_game(seed, "teacher", args.size, record=True)["trace"]:
        modes[step["mode"]] += 1
total = sum(modes.values())
print("\nTeacher's state of mind (share of moves):", {m: f"{c / total:.0%}" for m, c in modes.most_common()})

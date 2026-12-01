"""Watch a policy play in the terminal, with its plan drawn as a cyan ghost trail.

Run:  uv run python scripts/watch.py --policy teacher --seed 3
      uv run python scripts/watch.py --policy greedy --seed 3 --delay 0.05
"""

import argparse
import time

from snake_brain.env import SnakeGame
from snake_brain.play import play_game
from snake_brain.tokens import token_str

parser = argparse.ArgumentParser()
parser.add_argument("--policy", default="teacher", choices=["random", "greedy", "teacher"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--size", type=int, default=8)
parser.add_argument("--delay", type=float, default=0.12)
args = parser.parse_args()

result = play_game(args.seed, args.policy, args.size, record=True)
tokens = result["tokens"]

for step in result["trace"]:
    view = SnakeGame(args.size)
    view.body, view.food = step["body"], step["food"]
    i = step["token_index"]
    recent = " ".join(token_str(t, args.size) for t in tokens[max(0, i - 12): i + 1])
    print("\033[2J\033[H", end="")  # clear the terminal
    print(view.render(plan=step["plan"]))
    print(f"move {i:3d}   mode: {step['mode']:<8}  length: {len(step['body'])}")
    print(f"tokens: ... {recent}")
    time.sleep(args.delay)

outcome = "WON" if result["won"] else "DIED" if result["died"] else "cut off at 512 tokens"
print(f"\n{args.policy}: score {result['score']}, {outcome}")

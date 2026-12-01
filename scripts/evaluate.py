"""Phase 2: did the model learn to play, and does it play like the planner or like the greedy snake?

Run:  uv run python scripts/evaluate.py --ckpt checkpoints/final.pt

Two tests:
 1. Behaviour: let it play 500 games on its own, compare with teacher and greedy.
 2. Agreement with the teacher, split by situation:
      "new plan"      the first move after the teacher picks a route (it picks randomly among
                      equally short routes, so nobody can predict this perfectly)
      "following"     later moves of a committed route (predictable only if the choice is remembered)
      "stalling"      chasing its tail while waiting for a safe route
"""

import argparse
import json

import numpy as np
import torch

from snake_brain.model import load_model
from snake_brain.model_play import play_model_games
from snake_brain.play import play_game
from snake_brain.tokens import PAD

VAL_SEED_OFFSET = 10_000_000

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default="checkpoints/final.pt")
parser.add_argument("--games", type=int, default=500)
args = parser.parse_args()

model = load_model(args.ckpt)
seeds = [VAL_SEED_OFFSET + i for i in range(args.games)]


def summarize(games):
    n = len(games)
    deaths = [g.get("death") for g in games if g["died"]]
    return {
        "avg_score": float(np.mean([g["score"] for g in games])),
        "died": sum(g["died"] for g in games) / n,
        "alive_at_limit": sum(g["truncated"] for g in games) / n,
        "died_wall": deaths.count("wall") / n,
        "died_body": deaths.count("body") / n,
    }


# ---- 1. Behaviour -------------------------------------------------------------
results = {"model": [], "teacher": [], "greedy": []}
for i in range(0, len(seeds), 100):
    results["model"] += play_model_games(model, seeds[i : i + 100])
results["teacher"] = [play_game(s, "teacher") for s in seeds]
results["greedy"] = [play_game(s, "greedy") for s in seeds]
behaviour = {k: summarize(v) for k, v in results.items()}

print(f"\n1. Playing on its own ({args.games} games, cut off at 512 tokens)\n")
print(f"{'':10}{'avg score':>10}{'crashed':>9}{'alive at limit':>16}")
for k, s in behaviour.items():
    print(f"{k:10}{s['avg_score']:>10.1f}{s['died']:>9.0%}{s['alive_at_limit']:>16.0%}")
m = behaviour["model"]
print(f"\nModel crashes: into a wall {m['died_wall']:.1%}, into its own body {m['died_body']:.1%} of games")

# ---- 2. Agreement with the teacher by situation ---------------------------------
agree = {"new plan": [], "following": [], "stalling": []}
batch_tokens, batch_labels = [], []
for s in seeds[:300]:
    g = play_game(s, "teacher", record=True)
    labels = {}
    prev = None
    for st in g["trace"]:
        if st["mode"] == "food":
            new = prev is None or prev["mode"] != "food" or prev["food"] != st["food"]
            labels[st["token_index"]] = "new plan" if new else "following"
        elif st["mode"] == "tail":
            labels[st["token_index"]] = "stalling"
        prev = st
    batch_tokens.append(g["tokens"])
    batch_labels.append(labels)

with torch.no_grad():
    for i in range(0, len(batch_tokens), 50):
        chunk = batch_tokens[i : i + 50]
        x = torch.full((len(chunk), 512), PAD, dtype=torch.long)
        for r, t in enumerate(chunk):
            x[r, : len(t)] = torch.tensor(t)
        preds = model(x.to(model.cfg.device)).argmax(-1).cpu()  # prediction for the NEXT token
        for r, t in enumerate(chunk):
            for idx, label in batch_labels[i + r].items():
                agree[label].append(int(preds[r, idx - 1]) == t[idx])

agreement = {k: (float(np.mean(v)), len(v)) for k, v in agree.items()}
print("\n2. Does it pick the same move as the teacher?\n")
for k, (acc, n) in agreement.items():
    print(f"   {k:<11} {acc:6.1%}   ({n:,} moves)")

json.dump({"behaviour": behaviour, "agreement": agreement,
           "example_tokens": results["model"][0]["tokens"], "example_died": results["model"][0]["died"]},
          open("checkpoints/eval.json", "w"), indent=1)
print("\nsaved checkpoints/eval.json")

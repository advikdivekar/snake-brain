"""Phase 3a: is the board written in the residual stream? Train linear probes at every depth.

Run:  uv run python scripts/probe_board.py

Three ways the board might be written:
  board   fixed map: "is cell (3,5) body?"                       (64 cells x empty/body/head/food)
  ego     snake's-eye view: "is the cell above my head body?"     (5x5 window x empty/body/food/wall)
  coords  numbers: head row/col, food row/col, food minus head    (linear regression)

Baselines, so we don't fool ourselves:
  - guessing the most common answer, without looking at the model at all
  - an untrained model (same architecture, random weights)
"""

import json

import numpy as np
import torch

from snake_brain.model import load_model, make_model
from snake_brain.probing import (EGO_CLASSES, HOOK_NAMES, HOOKS, collect_activations, fit_coords,
                                 make_labels, score_probe, teacher_states, train_probe)

PROBE_SEEDS = 20_000_000  # games neither the model nor its validation set ever saw
rng = np.random.default_rng(0)
seeds = [PROBE_SEEDS + i for i in range(2000)]
print("replaying 2000 teacher games...")
games, picks = teacher_states(seeds, per_game=40, rng=rng)

trained = load_model("checkpoints/final.pt")
untrained = make_model()
untrained.eval()
dev = trained.cfg.device

results, saved = {}, {}
for name, model in [("trained", trained), ("untrained", untrained)]:
    acts, states, game_ids = collect_activations(model, games, picks)
    L = make_labels(states)
    test = torch.from_numpy(game_ids >= 1600)  # the last 400 games are held out from probe training
    results[name] = {}
    for hook, hname in zip(HOOKS, HOOK_NAMES):
        X = acts[hook]
        board = train_probe(X[~test], L["board"][~test], device=dev)
        ego = train_probe(X[~test], L["ego"][~test], device=dev)
        Wc, coord_scores = fit_coords(X[~test], L["coords"][~test], X[test], L["coords"][test])
        results[name][hname] = {
            "board": score_probe(board, X[test], L["board"][test]),
            "ego": score_probe(ego, X[test], L["ego"][test], EGO_CLASSES),
            "coords": coord_scores,
        }
        if name == "trained":
            saved[hook] = {"board": board.state_dict(), "ego": ego.state_dict(), "coords": Wc}
        r = results[name][hname]
        print(f"{name:9} {hname:9} | board: head {r['board']['head']:5.1%} body {r['board']['body']:5.1%} "
              f"| ego: body {r['ego']['body']:5.1%} wall {r['ego']['wall']:5.1%} food {r['ego']['food']:5.1%} "
              f"| R² head row {coord_scores['head row']['r2']:.2f} col {coord_scores['head col']['r2']:.2f} "
              f"food−head {coord_scores['food − head (rows)']['r2']:.2f}/{coord_scores['food − head (cols)']['r2']:.2f}",
              flush=True)
    if name == "trained":
        test_states = [s for s, t in zip(states, test.tolist()) if t]
        test_acts = {h: acts[h][test] for h in HOOKS}
        ego_test = L["ego"][test]

# Baseline: always guess the most common answer
ego_majority = {c: 0.0 for c in EGO_CLASSES}
ego_majority["empty"] = 1.0
print("\nbaseline 'always guess empty': body 0%, wall 0%, food 0%; R² = 0 for every coordinate")

# Examples for the journal: true vs decoded snake's-eye view at every depth
from snake_brain.probing import BoardProbe
examples = []
for i in range(0, 60, 6):
    ex = {"body": [list(c) for c in test_states[i][0]], "food": list(test_states[i][1]) if test_states[i][1] else None,
          "true": ego_test[i].tolist(), "decoded": {}}
    for hook, hname in zip(HOOKS, HOOK_NAMES):
        p = BoardProbe(trained.cfg.d_model, n_cells=24)
        p.load_state_dict(saved[hook]["ego"])
        with torch.no_grad():
            ex["decoded"][hname] = p(test_acts[hook][i : i + 1]).argmax(-1)[0].tolist()
    examples.append(ex)

torch.save(saved, "checkpoints/probes.pt")
json.dump({"results": results, "examples": examples, "n_train": int((~test).sum()), "n_test": int(test.sum())},
          open("checkpoints/probe_board.json", "w"), indent=1)
print("saved checkpoints/probes.pt and checkpoints/probe_board.json")

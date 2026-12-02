"""Phase 3b: the causal test. If we write "the cell I'm about to enter is my body" into the stream,
does the snake steer away?

Run:  uv run python scripts/edit_board.py

PREDICTION (written before running): pushing along the probe's "neighbour m is body" direction makes
the model abandon move m far more often than pushing along a random direction of the same size, and
when it changes its mind it picks a move that is actually safe. Pushing "body" onto a *different*
neighbour should rarely change the move.

Setup: fresh teacher games. We pick moments where the model is about to move into an empty cell
and at least one other move is safe. At one depth we add  alpha * d / |d|  to the residual stream at
the decision position, where d = W[m, body] - W[m, empty] from the snake's-eye probe.
"""

import json

import numpy as np
import torch

from snake_brain.env import MOVE_NAMES, in_bounds, neighbor
from snake_brain.model import load_model
from snake_brain.probing import EGO_CLASSES, HOOK_NAMES, HOOKS, NEIGHBOR, BoardProbe, teacher_states
from snake_brain.tokens import MOVE_TOKEN, PAD

MOVE_IDS = [MOVE_TOKEN[m] for m in MOVE_NAMES]  # U D L R
BODY, EMPTY = EGO_CLASSES.index("body"), EGO_CLASSES.index("empty")

model = load_model("checkpoints/final.pt")
dev = model.cfg.device
probes = torch.load("checkpoints/probes.pt", weights_only=False)
rng = np.random.default_rng(1)

# ---- find test situations -----------------------------------------------------------
games, picks = teacher_states([30_000_000 + i for i in range(400)], per_game=6, rng=rng)


def safe(cell, body, food):
    return in_bounds(cell, 8) and cell not in set(body[:-1])


def batched_logits(cases, hook=None, vecs=None, batch=64):
    """Model's U/D/L/R scores at each case's decision position, optionally adding vecs[i] at `hook`."""
    out = []
    for s in range(0, len(cases), batch):
        chunk = cases[s : s + batch]
        x = torch.full((len(chunk), 512), PAD, dtype=torch.long)
        for r, c in enumerate(chunk):
            x[r, : len(games[c["g"]])] = torch.tensor(games[c["g"]])
        pos = torch.tensor([c["pos"] for c in chunk], device=dev)
        rows = torch.arange(len(chunk), device=dev)
        hooks = []
        if hook is not None:
            v = vecs[s : s + batch].to(dev)

            def add(resid, hook):  # resid: [batch, position, 128]
                resid[rows, pos] += v
                return resid
            hooks = [(hook, add)]
        with torch.no_grad():
            logits = model.run_with_hooks(x.to(dev), fwd_hooks=hooks)
        out.append(logits[rows, pos][:, MOVE_IDS].float().cpu())
    return torch.cat(out)


cases = [{"g": g, "pos": pos, "body": body, "food": food} for g, pos, body, food in picks]
clean = batched_logits(cases)
kept = []
for c, lg in zip(cases, clean):
    m = MOVE_NAMES[int(lg.argmax())]
    head = c["body"][0]
    target = neighbor(head, m)
    # truly empty: not body, not food, and not the tail cell (which the probe labels "body",
    # even though the snake may legally move there because the tail leaves it)
    if not safe(target, c["body"], c["food"]) or target == c["food"] or target == c["body"][-1]:
        continue
    others = [o for o in MOVE_NAMES if o != m and safe(neighbor(head, o), c["body"], c["food"])]
    if not others:
        continue
    other_empty = [o for o in others if neighbor(head, o) != c["food"]]
    if not other_empty:
        continue
    kept.append({**c, "move": m, "other": other_empty[int(rng.integers(len(other_empty)))]})
cases = kept
clean = batched_logits(cases)
print(f"{len(cases)} situations where the model is about to step into an empty cell and has another safe option\n")


def summarize(logits, cases):
    probs = logits.softmax(-1)
    choice = logits.argmax(-1)
    orig = torch.tensor([MOVE_NAMES.index(c["move"]) for c in cases])
    flipped = choice != orig
    new_safe = [safe(neighbor(c["body"][0], MOVE_NAMES[int(ch)]), c["body"], c["food"])
                for c, ch, f in zip(cases, choice, flipped) if f]
    return {
        "abandons move": flipped.float().mean().item(),
        "p(original move)": probs[torch.arange(len(cases)), orig].mean().item(),
        "new move is safe": float(np.mean(new_safe)) if new_safe else None,
    }


# Chance level: if the snake abandoned its move and picked one of the other 3 moves at random,
# how often would that move be safe?
chance_safe = float(np.mean([
    np.mean([safe(neighbor(c["body"][0], o), c["body"], c["food"]) for o in MOVE_NAMES if o != c["move"]])
    for c in cases]))
print(f"chance that a random other move is safe: {chance_safe:.0%}")

results = {"clean": summarize(clean, cases), "layers": {}, "chance_safe": chance_safe}
print(f"no edit: p(original move) = {results['clean']['p(original move)']:.2f}\n")
for hook, hname in zip(HOOKS[1:4], HOOK_NAMES[1:4]):  # after L0, L1, L2
    probe = BoardProbe(model.cfg.d_model, n_cells=24)
    probe.load_state_dict(probes[hook]["ego"])
    # typical size of the stream here, so edit sizes are comparable across layers
    x = torch.full((1, 512), PAD, dtype=torch.long)
    x[0, : len(games[0])] = torch.tensor(games[0])
    with torch.no_grad():
        _, cache = model.run_with_cache(x.to(dev), names_filter=lambda n: n == hook)
    stream_norm = cache[hook][0, : len(games[0])].norm(dim=-1).mean().item()

    def unit(v):
        return v / v.norm()

    body_dirs = torch.stack([unit(probe.direction(NEIGHBOR[c["move"]], BODY, EMPTY)) for c in cases])
    other_dirs = torch.stack([unit(probe.direction(NEIGHBOR[c["other"]], BODY, EMPTY)) for c in cases])
    g = torch.Generator().manual_seed(0)
    rand_dirs = torch.stack([unit(torch.randn(model.cfg.d_model, generator=g)) for _ in cases])

    results["layers"][hname] = {"stream_norm": stream_norm, "sweep": []}
    print(f"edit {hname} (typical stream size {stream_norm:.1f})")
    print(f"  {'edit size':>10} | {'body on target cell':^30} | {'random direction':^30} | {'body on another cell':^22}")
    for frac in [0.25, 0.5, 1.0, 1.5]:
        a = frac * stream_norm
        rows = {}
        for label, dirs in [("target", body_dirs), ("random", rand_dirs), ("other", other_dirs)]:
            rows[label] = summarize(batched_logits(cases, hook, a * dirs), cases)
        results["layers"][hname]["sweep"].append({"fraction": frac, **rows})
        t, r, o = rows["target"], rows["random"], rows["other"]
        ts = f"{t['new move is safe']:.0%}" if t["new move is safe"] is not None else "-"
        print(f"  {frac:>9.2f}x | abandons {t['abandons move']:5.1%}, new move safe {ts:>4} | "
              f"abandons {r['abandons move']:5.1%}{'':14} | abandons {o['abandons move']:5.1%}")
    print()

# ---- One worked example with real numbers (edit after L2, size 0.25x) ----------------------
hook, frac = HOOKS[3], 0.25
probe = BoardProbe(model.cfg.d_model, n_cells=24)
probe.load_state_dict(probes[hook]["ego"])
alpha = frac * results["layers"]["after L2"]["stream_norm"]
W = probe.linear.weight.detach().view(24, 4, -1)
B = probe.linear.bias.detach().view(24, 4)
dirs = torch.stack([probe.direction(NEIGHBOR[c["move"]], BODY, EMPTY) for c in cases])
edited = batched_logits(cases, hook, alpha * dirs / dirs.norm(dim=-1, keepdim=True))
example = None
for i, c in enumerate(cases):
    new = MOVE_NAMES[int(edited[i].argmax())]
    if new != c["move"] and safe(neighbor(c["body"][0], new), c["body"], c["food"]):
        x = torch.full((1, 512), PAD, dtype=torch.long)
        x[0, : len(games[c["g"]])] = torch.tensor(games[c["g"]])
        with torch.no_grad():
            _, cache = model.run_with_cache(x.to(dev), names_filter=lambda n: n == hook)
        xv = cache[hook][0, c["pos"]].float().cpu()
        cell = NEIGHBOR[c["move"]]
        d = (W[cell, BODY] - W[cell, EMPTY])
        before = (W[cell] @ xv + B[cell]).tolist()
        after = (W[cell] @ (xv + alpha * d / d.norm()) + B[cell]).tolist()
        example = {
            "body": [list(p) for p in c["body"]], "food": list(c["food"]), "move": c["move"], "new_move": new,
            "x_norm": xv.norm().item(), "x_first": xv[:6].tolist(), "d_norm": d.norm().item(), "d_first": (d / d.norm())[:6].tolist(),
            "alpha": alpha, "stream_norm": results["layers"]["after L2"]["stream_norm"],
            "probe_logits_before": before, "probe_logits_after": after, "classes": EGO_CLASSES,
            "move_probs_before": clean[i].softmax(-1).tolist(), "move_probs_after": edited[i].softmax(-1).tolist(),
        }
        break
results["example"] = example
print("worked example:", {k: example[k] for k in ["move", "new_move", "alpha", "d_norm"]})

json.dump({**results, "n_cases": len(cases)}, open("checkpoints/edit_board.json", "w"), indent=1)
print("saved checkpoints/edit_board.json")

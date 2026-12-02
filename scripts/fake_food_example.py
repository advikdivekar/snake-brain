"""Phase 6: one worked example with real numbers, for the journal (minimum-norm edit vs L1H1's write)."""
import json

import numpy as np
import torch

from snake_brain.env import MOVE_NAMES, in_bounds, neighbor
from snake_brain.model import load_model
from snake_brain.probing import teacher_states
from snake_brain.tokens import MOVE_TOKEN, food_token

model = load_model("checkpoints/final.pt")
dev = model.cfg.device
probes = torch.load("checkpoints/probes.pt", weights_only=False)
Wc = probes["blocks.1.hook_resid_post"]["coords"]
W, bias = Wc[:-1, 4:6].T.contiguous().float(), Wc[-1, 4:6].float()
W_O = model.W_O[1, 1].detach().float().cpu()
MOVE_IDS = [MOVE_TOKEN[m] for m in MOVE_NAMES]


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def toward(head, t):
    return {m for m in MOVE_NAMES if in_bounds(neighbor(head, m), 8) and manhattan(neighbor(head, m), t) < manhattan(head, t)}


rng = np.random.default_rng(7)
games, picks = teacher_states([80_000_000 + i for i in range(500)], per_game=6, rng=rng)
for g, pos, body, food in picks:
    head = body[0]
    empty = [(r, c) for r in range(8) for c in range(8) if (r, c) not in set(body) and (r, c) != food]
    rng.shuffle(empty)
    fake = None
    for f in empty[:20]:
        safe = {m for m in MOVE_NAMES if in_bounds(neighbor(head, m), 8) and neighbor(head, m) not in set(body[:-1])}
        if toward(head, f) & toward(head, food) or not (toward(head, f) & safe) or manhattan(head, f) < 2:
            continue
        fake = f
        break
    if fake is None:
        continue
    real_t = torch.tensor([games[g][: pos + 1]], device=dev)
    fake_l = list(games[g][: pos + 1])
    j = max(i for i, t in enumerate(fake_l) if t >= 6)
    fake_l[j] = food_token(fake, 8)
    fake_t = torch.tensor([fake_l], device=dev)
    with torch.no_grad():
        lr, cr = model.run_with_cache(real_t)
        lf, cf = model.run_with_cache(fake_t)
        zf = cf["blocks.1.attn.hook_z"][0, -1, 1]

        def patch(z, hook):
            z[0, -1, 1] = zf
            return z
        lp = model.run_with_hooks(real_t, fwd_hooks=[("blocks.1.attn.hook_z", patch)])
    pr, pf, pp = [l[0, -1, MOVE_IDS].softmax(-1).tolist() for l in (lr, lf, lp)]
    mr, mp = MOVE_NAMES[int(np.argmax(pr))], MOVE_NAMES[int(np.argmax(pp))]
    if mr not in toward(head, food) or mp not in toward(head, fake):
        continue  # want a clean illustrative case: real run goes for food, patched run goes for the fake
    x = cr["blocks.1.hook_resid_post"][0, -1].float().cpu()
    delta = torch.tensor([fake[0] - food[0], fake[1] - food[1]], dtype=torch.float32)
    G = W @ W.T
    dx = W.T @ torch.linalg.solve(G, delta)
    dz = (zf - cr["blocks.1.attn.hook_z"][0, -1, 1]).float().cpu()
    u = dz @ W_O
    out = {
        "body": [list(c) for c in body], "food": list(food), "fake": list(fake), "head": list(head),
        "delta": delta.tolist(), "probe_reading": (W @ x + bias).tolist(), "true_offset": [food[0] - head[0], food[1] - head[1]],
        "G": G.tolist(), "W_row_norms": W.norm(dim=1).tolist(), "W_rows_cos": float(torch.nn.functional.cosine_similarity(W[0], W[1], dim=0)),
        "coef": torch.linalg.solve(G, delta).tolist(), "dx_norm": dx.norm().item(), "W_dx": (W @ dx).tolist(),
        "u_norm": u.norm().item(), "W_u": (W @ u).tolist(), "cos_u_dx": float(torch.nn.functional.cosine_similarity(u, dx, dim=0)),
        "x_norm": x.norm().item(), "u_parallel_norm": float((W.T @ torch.linalg.solve(G, W @ u)).norm()),
        "probs_real": pr, "probs_fake_input": pf, "probs_patched": pp, "move_real": mr, "move_patched": mp,
    }
    json.dump(out, open("checkpoints/fake_food_example.json", "w"), indent=1)
    print({k: (np.round(v, 3).tolist() if isinstance(v, list) and k not in ("body",) else (round(v, 3) if isinstance(v, float) else v)) for k, v in out.items() if k != "body"})
    break

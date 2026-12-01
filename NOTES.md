# Snake Brain: lab notebook

For each experiment, write down: what I expected, what I ran, what happened, and what I think it means.

## Phase 0: Setup (2026-12-01)
- Environment: uv, Python 3.12, PyTorch 2.15 on MPS (the M3 GPU), TransformerLens.
- First experiment: gradient descent learned y = 3x + 2 from examples, starting from w=0, b=0. Loss fell to ~0 within ~100 steps.
- Takeaway: "learning" = repeatedly measuring error and nudging the numbers that caused it.

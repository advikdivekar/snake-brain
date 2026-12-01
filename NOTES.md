# Snake Brain: lab notebook

For each experiment, write down: what I expected, what I ran, what happened, and what I think it means.

## Phase 0: Setup (2026-12-01)
- Environment: uv, Python 3.12, PyTorch 2.15 on MPS (the M3 GPU), TransformerLens.
- First experiment: gradient descent learned y = 3x + 2 from examples, starting from w=0, b=0. Loss fell to ~0 within ~100 steps.
- Takeaway: "learning" = repeatedly measuring error and nudging the numbers that caused it.

## Phase 1: Game, teacher, dataset (2026-12-01)
- 8x8 board. Tokens: BOS, FOOD_rc (from the environment), U/D/L/R (from the snake). Games cut at 512 tokens.
- 300 games per policy:
  | policy  | avg score | died | cut off alive |
  |---------|-----------|------|---------------|
  | random  | 3.9       | 81%  | 19%           |
  | greedy  | 20.9      | 100% | 0%            |
  | teacher | 45.7      | 0%   | 100%          |
- Greedy always traps itself; the planning teacher never does. So imitating the teacher well *requires* something plan-like.
- Teacher's state of mind: 67% committed to a food path, 33% stalling by chasing its tail.
- Dataset: 50k train games (25.6M tokens), 2k val games. Only seeds stored: replaying a seed reproduces the teacher's exact plans (ground truth).
- Open question for later: when the teacher commits to a path, it follows it without re-planning. Does the model hold that commitment in memory?

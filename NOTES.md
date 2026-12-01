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

## Phase 2: Train the transformer (2026-12-01)
- Model: TransformerLens 3.9 HookedTransformer (v4 removed it), 4 layers, 4 heads, d_model 128, d_mlp 512, 876,870 parameters.
- Loss only on move tokens (food tokens are the game's dice).
- Run 1 (50k games, 3 epochs, 21 min): val move accuracy 84.6%, but played worse than greedy (score 14.0, crashed 76%). Undertrained.
- Run 2 (100k games, 4 epochs, 56 min): val move accuracy 90.6%, val loss 0.199 (flat at the end).
  | 500 games | avg score | crashed | alive at 512 tokens |
  |-----------|-----------|---------|---------------------|
  | model     | 36.0      | 65%     | 35%                 |
  | teacher   | 45.8      | 0%      | 100%                |
  | greedy    | 20.8      | 100%    | 0%                  |
- Crashes: 63.8% into its own body, 1.0% into a wall. It loses track of its body, not the walls. (Phase 4 question.)
- Agreement with teacher: new plan 80.9%, following a route 94.0%, stalling 87.7%. Following is easier than starting, which is consistent with remembering the chosen route. Behaviour only, not yet evidence of an internal plan.
- In both runs, accuracy jumped sharply around steps 1000-1750. Something was learned suddenly (possible stretch goal: training dynamics).
- Decision: accept this model for Phases 3-6 rather than chase teacher-level play.

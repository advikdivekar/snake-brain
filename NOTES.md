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

## Phase 3: Does it know the board? (2026-12-02)
- Probes trained on 64k moments from 1,600 held-out teacher games, tested on 16k moments from 400 different games. Read at 5 depths: embed, after L0-L3.
- Three formats:
  | best depth | trained | untrained |
  |---|---|---|
  | head row/col as numbers (R²) | 1.00 (after L1) | 0.10 |
  | food minus head (R²) | 0.98 (after L1) | 0.05 |
  | snake's-eye: walls | 99.5% (after L2) | 41% |
  | snake's-eye: body near head | 77.7% (after L2) | 48% |
  | fixed map: head cell | 37.6% (after L2) | 0.3% |
- Finding: no fixed map. The model keeps coordinates (as numbers) plus what's around its head, like Othello-GPT's "mine/theirs" board. Scores fall after L3 (it's converting facts into a move).
- Causal test. PREDICTION (before running): adding "cell ahead is body" makes the snake abandon that move far more than a random direction of equal size, and pick a safe move; "body" on another cell rarely matters.
- Result, 1,539 moments, edit after L2 at 0.25x the stream's typical length (11.1):
  abandons move: target 61.2%, random 11.6%, other cell 6.0%. New move safe: 95% (chance 43%).
  At 0.5x: 97.5% vs 22.0% vs 13.0%; safe 82%. At 1.0x and above, even random edits do damage, so only small or medium edits count as evidence.
- Verdict: confirmed. The model uses its "body nearby" representation to choose moves.
- Limit: body near the head is only 78% readable, which matches its body crashes (Phase 4 question: how does it track its body?).

## Phase 4: How does it remember its tail? (2026-12-02)
- Attention map (6,000 moments, 300 held-out games). Uniform attention would give the "one snake-length back" zone 3.5%.
  - Layer 0, all heads: spread evenly over all moves (position counters?).
  - L1H1: 95.6% on the latest food token (food finder).
  - L1H0/2/3, L2H0, L3H0, L3H2: the last 3 moves.
  - No head looks ~L moves back (max 5.8%). No tail-tracking head.
  - (The corr(look-back, length) column is confounded by game progress, so I'm not using it.)
- Mean ablation of each head (predictions written in ablate_heads.py first):
  1. Layer 0 → wall crashes. CONFIRMED (0% → 26-54%; walls readable 99% → 46-88%).
  2. L1H1 = food. MOSTLY (food-rel R² 0.92 → 0.30, score 0.1), but body crashes rose too (reversing into the neck with length 3).
  3. Recent-move heads carry body. ONLY L2H0 (recent body readable 89% → 60%, body crashes 99%). L1H0/2/3 instead cause WALL crashes 94-96%: they serve position.
  4. No tail head → old body is a blind spot. CONFIRMED: recent body 89% vs old 69% readable; 100% of body crashes hit segments 5+ moves old (median 27).
- Caveat: any early-head ablation wrecks the score (downstream dependence); the evidence is which failure type appears and which probe drops.
- Caveat: hitting segments 1-3 is physically hard, so the crash-age skew is partly geometry; the readability gap is cleaner evidence.

## Phase 5: Does it represent the future? (2026-12-02)
- Model's own games: 1,200 self-play games, 94,905 moments (80/20 split by game). Target: head offset k moves later (121 classes).
- Exact-cell accuracy, held-out games:
  | predictor | k=2 | k=3 | k=5 | forks (route at k=3) |
  |---|---|---|---|---|
  | untrained (after L2) | 40% | 24% | 7% | 72% |
  | trained stream (after L2) | 65% | 51% | 33% | 67% |
  | current board only (+ next move) | 85% | 68% | 39% | 83% |
  | board + stream L2 | 87% | 71% | 44% | 81% |
  Fork chance: 43%. 3,988 test forks.
- First run (looser forks: 76% of moments qualified) gave the same picture; tightened the sampling and added test C.
- A confirmed. B not confirmed. C mostly not: +2/+3/+5 points at k=2/3/5, -1 at forks; on the 698 hard forks (board-only wrong), board+stream gets only 24% right.
- Reading: a reactive player with good habits plus local awareness. No route committed in advance that linear probes can find. The +5 at k=5 may be board info the baseline lacks (body outside the 5x5 window).
- Limits: linear probes only; this is one small, imperfect model (no tail tracking, Phase 4).
- Re-reading Phase 2's "following 94% vs new plan 81%": habits explain this too, so it wasn't evidence of planning.
- Phase 6 plan (same roadmap slot): there's no plan to rewrite, so test whether the food-direction representation is causal ("plant fake food").

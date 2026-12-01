from snake_brain.env import SnakeGame
from snake_brain.play import play_game
from snake_brain.tokens import decode_states


def test_wall_kills():
    g = SnakeGame(8)
    g.food = (0, 0)
    for _ in range(4):
        g.step("R")  # head starts at (4, 3), so the 5th step right leaves the board
    assert g.alive
    g.step("R")
    assert not g.alive


def test_reversing_into_own_body_kills():
    g = SnakeGame(8)
    g.food = (0, 0)
    g.step("L")
    assert not g.alive


def test_can_move_into_the_cell_the_tail_is_leaving():
    g = SnakeGame(8)
    g.food = (0, 0)
    g.body = type(g.body)([(3, 3), (3, 2), (4, 2), (4, 3)])  # a tight hook; tail at (4,3)
    g.step("D")  # head moves into (4,3) on the same step the tail leaves it
    assert g.alive


def test_eating_grows_the_snake():
    g = SnakeGame(8)
    g.food = (4, 4)
    assert g.step("R") is True
    assert len(g.body) == 4 and g.score == 1


def test_same_seed_same_game():
    assert play_game(42)["tokens"] == play_game(42)["tokens"]


def test_tokens_alone_recover_the_true_board():
    """The key guarantee for interpretability: replaying only the tokens rebuilds the exact
    board the teacher saw, so ground truth is never ambiguous."""
    for seed in range(20):
        game = play_game(seed, record=True)
        states = decode_states(game["tokens"], 8)
        assert len(states) == len(game["trace"])
        for (i, body, food), step in zip(states, game["trace"]):
            assert i == step["token_index"]
            assert body == step["body"] and food == step["food"]


def test_teacher_follows_its_committed_food_plan():
    """When the teacher commits to a food path, its next moves follow that path exactly."""
    game = play_game(7, record=True)
    trace = game["trace"]
    for t, step in enumerate(trace[:-1]):
        if step["mode"] == "food":
            assert trace[t + 1]["body"][0] == step["plan"][0]

import torch

from snake_brain.model import make_model
from snake_brain.model_play import play_model_games
from snake_brain.tokens import FOOD_OFFSET, is_move


def test_untrained_model_can_play_and_only_makes_moves():
    model = make_model(device="cpu")
    games = play_model_games(model, seeds=[0, 1, 2])
    for g in games:
        # after BOS + first food, every token is either a move or a food the game placed
        assert all(is_move(t) or t >= FOOD_OFFSET for t in g["tokens"][2:])
        assert g["died"] or g["truncated"] or g["won"]


def test_causal_model_ignores_future_tokens():
    """Changing a later token must not change predictions at earlier positions.
    This is why we can right-pad games of different lengths in one batch."""
    model = make_model(device="cpu")
    a = torch.tensor([[1, 30, 5, 5, 2, 2, 4]])
    b = a.clone()
    b[0, -1] = 3
    with torch.no_grad():
        la, lb = model(a), model(b)
    assert torch.allclose(la[0, :-1], lb[0, :-1], atol=1e-5)

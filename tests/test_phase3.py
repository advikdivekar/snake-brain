from snake_brain.probing import EGO_OFFSETS, NEIGHBOR, board_labels, coords, ego_labels


def test_board_labels():
    b = board_labels([(4, 3), (4, 2), (4, 1)], (0, 0))
    assert b[4 * 8 + 3] == 2 and b[4 * 8 + 2] == 1 and b[4 * 8 + 1] == 1 and b[0] == 3
    assert (b == 0).sum() == 64 - 4


def test_ego_labels_see_body_wall_and_food():
    # head at the top-left corner, body to the right, food just below
    e = ego_labels([(0, 0), (0, 1), (0, 2)], (1, 0))
    assert e[NEIGHBOR["U"]] == 3  # wall
    assert e[NEIGHBOR["L"]] == 3  # wall
    assert e[NEIGHBOR["R"]] == 1  # body
    assert e[NEIGHBOR["D"]] == 2  # food
    assert len(e) == len(EGO_OFFSETS) == 24


def test_coords():
    assert coords([(4, 3), (4, 2)], (1, 7)).tolist() == [4, 3, 1, 7, -3, 4]

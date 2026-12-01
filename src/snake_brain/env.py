"""The Snake world: the rules of the game, nothing else.

Coordinates are (row, col). Row 0 is the top of the board.
The snake's body is stored head-first: body[0] is the head, body[-1] is the tail.
"""

from collections import deque

import numpy as np

MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
MOVE_NAMES = list(MOVES)


def in_bounds(cell, size):
    r, c = cell
    return 0 <= r < size and 0 <= c < size


def neighbor(cell, move):
    dr, dc = MOVES[move]
    return (cell[0] + dr, cell[1] + dc)


class SnakeGame:
    def __init__(self, size=8, seed=None):
        self.size = size
        self.rng = np.random.default_rng(seed)
        mid = size // 2
        # Every game starts the same way: length 3, lying horizontally, facing right.
        # A fixed start means the model can work out where the snake is purely from the moves.
        self.body = deque([(mid, mid - 1), (mid, mid - 2), (mid, mid - 3)])
        self.food = None
        self.alive = True
        self.won = False
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0

    @property
    def head(self):
        return self.body[0]

    def spawn_food(self):
        """Put food on a random empty cell. If there is no empty cell, the snake has won."""
        occupied = set(self.body)
        free = [(r, c) for r in range(self.size) for c in range(self.size) if (r, c) not in occupied]
        if not free:
            self.won = True
            self.food = None
            return
        self.food = free[self.rng.integers(len(free))]

    def is_deadly(self, cell):
        """Would moving the head into `cell` kill the snake right now?

        The tail cell is safe unless we are about to eat, because the tail moves away
        on the same step the head moves in.
        """
        if not in_bounds(cell, self.size):
            return True
        will_eat = cell == self.food
        blocking = list(self.body) if will_eat else list(self.body)[:-1]
        return cell in blocking

    def step(self, move):
        """Apply one move. Returns True if the snake ate food on this step.

        The caller decides where new food goes (spawn_food() when playing,
        or the next FOOD token when replaying a recorded game).
        """
        new_head = neighbor(self.head, move)
        self.steps += 1
        self.steps_since_food += 1
        if self.is_deadly(new_head):
            self.alive = False
            return False
        ate = new_head == self.food
        self.body.appendleft(new_head)
        if ate:
            self.score += 1
            self.steps_since_food = 0
            self.food = None
        else:
            self.body.pop()
        return ate

    def render(self, plan=None):
        """Text picture of the board. H = head, o = body, t = tail, * = food, . = planned path."""
        grid = [["·"] * self.size for _ in range(self.size)]
        for r, c in plan or []:
            if in_bounds((r, c), self.size):
                grid[r][c] = "\033[36m•\033[0m"  # cyan dot: the plan ("ghost trail")
        if self.food:
            grid[self.food[0]][self.food[1]] = "\033[31m*\033[0m"
        for i, (r, c) in enumerate(self.body):
            if in_bounds((r, c), self.size):
                grid[r][c] = "\033[32mH\033[0m" if i == 0 else ("t" if i == len(self.body) - 1 else "o")
        border = "+" + "-" * (2 * self.size + 1) + "+"
        rows = ["| " + " ".join(row) + " |" for row in grid]
        return "\n".join([border, *rows, border])

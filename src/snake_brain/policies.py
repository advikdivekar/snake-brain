"""Three snakes with different "minds":

- RandomPolicy: picks any move that doesn't kill it immediately. No goal at all.
- GreedyPolicy: always takes the shortest path to the food. Never thinks about what happens after.
- PlanningTeacher: finds a path to the food, imagines following it, and only commits if it
  could still reach its own tail afterwards (so it never paints itself into a corner).
  Otherwise it stalls by chasing its tail until a safe route opens up.

The transformer will learn by imitating PlanningTeacher. Because we wrote the teacher, we
know exactly what plan it had at every moment. That is our ground truth for interpretability.
"""

from collections import deque

from .env import MOVE_NAMES, in_bounds, neighbor


def move_between(a, b):
    for m in MOVE_NAMES:
        if neighbor(a, m) == b:
            return m
    raise ValueError(f"{a} and {b} are not adjacent")


def bfs_path(start, goal, blocked, size, move_order):
    """Shortest path from start to goal avoiding `blocked`. Returns the cells after start, or None.

    `move_order` decides which direction is tried first, which breaks ties between equally short paths.
    """
    if start == goal:
        return []
    prev = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for m in move_order:
            nxt = neighbor(cell, m)
            if nxt in prev or not in_bounds(nxt, size) or (nxt in blocked and nxt != goal):
                continue
            prev[nxt] = cell
            if nxt == goal:
                path = [nxt]
                while prev[path[-1]] != start:
                    path.append(prev[path[-1]])
                return path[::-1]
            queue.append(nxt)
    return None


def flood_area(start, blocked, size):
    """How many cells can be reached from `start`? (A rough measure of breathing room.)"""
    seen = {start}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for m in MOVE_NAMES:
            nxt = neighbor(cell, m)
            if nxt not in seen and in_bounds(nxt, size) and nxt not in blocked:
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def body_after_path(body, path, ate_at_end):
    """Imagine walking along `path`: where would the body be afterwards?"""
    length = len(body) + (1 if ate_at_end else 0)
    return (list(reversed(path)) + list(body))[:length]


def tail_reachable(body, size):
    """Can the head still reach the tail? If yes, the snake can always survive by following it."""
    head, tail = body[0], body[-1]
    return bfs_path(head, tail, set(body[1:-1]), size, MOVE_NAMES) is not None


def safe_moves(game):
    return [m for m in MOVE_NAMES if not game.is_deadly(neighbor(game.head, m))]


class RandomPolicy:
    name = "random"

    def __init__(self, rng):
        self.rng = rng
        self.plan, self.mode = [], "random"

    def act(self, game):
        options = safe_moves(game) or MOVE_NAMES
        return options[self.rng.integers(len(options))]


class GreedyPolicy:
    name = "greedy"

    def __init__(self, rng):
        self.rng = rng
        self.plan, self.mode = [], "greedy"

    def act(self, game):
        order = list(self.rng.permutation(MOVE_NAMES))
        body = list(game.body)
        path = bfs_path(game.head, game.food, set(body[:-1]), game.size, order)
        if path:
            self.plan = path
            return move_between(game.head, path[0])
        self.plan = []
        options = safe_moves(game) or MOVE_NAMES
        return options[0]


class PlanningTeacher:
    """The expert we will imitate.

    After every call to act(), `self.plan` holds the cells the teacher intends to visit
    (next cell first) and `self.mode` says why:
      "food"    committed to a safe path to the food (follows it to the end without re-planning)
      "tail"    no safe food path yet, so it stalls by taking the long way towards its tail
      "survive" can't even reach its tail; picks the move with the most open space
    """

    name = "teacher"

    def __init__(self, rng):
        self.rng = rng
        self.plan, self.mode = [], "none"

    def act(self, game):
        size, head, body = game.size, game.head, list(game.body)

        # 1. Keep following a committed food plan. Cells on it can't become blocked
        #    (the body only grows along the path and shrinks from the tail), so it stays valid.
        if self.mode == "food" and self.plan and not game.is_deadly(self.plan[0]):
            return move_between(head, self.plan[0])

        # Random tie-breaking: among equally short paths, which one we pick is a real "choice".
        order = list(self.rng.permutation(MOVE_NAMES))

        # 2. Try for the food, but only if we'd still be able to reach our tail afterwards.
        path = bfs_path(head, game.food, set(body[:-1]), size, order)
        if path and tail_reachable(body_after_path(body, path, ate_at_end=True), size):
            self.plan, self.mode = path, "food"
            return move_between(head, path[0])

        # 3. Stall: pick a safe move that keeps the tail reachable, preferring the longest route to it.
        best = None
        for m in order:
            nxt = neighbor(head, m)
            if game.is_deadly(nxt):
                continue
            new_body = body_after_path(body, [nxt], ate_at_end=(nxt == game.food))
            if not tail_reachable(new_body, size):
                continue
            to_tail = bfs_path(nxt, new_body[-1], set(new_body[1:-1]), size, order) or []
            if best is None or len(to_tail) > len(best[1]):
                best = (nxt, to_tail)
        if best:
            self.plan, self.mode = [best[0], *best[1]], "tail"
            return move_between(head, best[0])

        # 4. Desperate: maximize open space.
        options = safe_moves(game)
        if not options:
            self.plan, self.mode = [], "dead"
            return order[0]
        blocked = set(body[:-1])
        m = max(options, key=lambda m: flood_area(neighbor(head, m), blocked, size))
        self.plan, self.mode = [neighbor(head, m)], "survive"
        return m

    def advance(self):
        """Call after the move is applied: drop the cell we just stepped into."""
        if self.plan:
            self.plan = self.plan[1:]


POLICIES = {"random": RandomPolicy, "greedy": GreedyPolicy, "teacher": PlanningTeacher}

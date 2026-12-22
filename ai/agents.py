"""Agent interface and the Easy (Random, Greedy) and Medium (Minimax) players."""
import math
import random
from collections import deque

from ai.evaluation import EvalWeights, evaluate_board
from core.board import DIRECTIONS


class BaseAgent:
    def __init__(self, name="Agent"):
        self.name = name
        self.last_nodes_searched = 0
        self.last_depth_reached = 0

    def choose_move(self, board):
        """Return a legal move for board.current_player without changing the board."""
        raise NotImplementedError


class RandomAgent(BaseAgent):
    def __init__(self, seed=None):
        super().__init__("Easy (Random)")
        self.rng = random.Random(seed)

    def choose_move(self, board):
        moves = board.get_all_valid_moves()
        self.last_nodes_searched, self.last_depth_reached = len(moves), 0
        return self.rng.choice(moves)


class GreedyAgent(BaseAgent):
    """Takes the pawn move that leaves the shortest path to the goal. Never uses walls."""

    def __init__(self, seed=None):
        super().__init__("Easy (Greedy)")
        self.rng = random.Random(seed)

    def choose_move(self, board):
        player = board.current_player
        scored = []
        for move in board.get_valid_pawn_moves():
            child = board.clone()
            child.apply_move(move, record_history=False)
            scored.append((child.shortest_path_length(player), move))
        self.last_nodes_searched, self.last_depth_reached = len(scored), 1
        if not scored:  # pawn is stuck: only walls are left
            return self.rng.choice(board.get_all_valid_moves())
        best = min(d for d, _ in scored)
        return self.rng.choice([m for d, m in scored if d == best])


def _path_edges(board, player):
    """The steps (square pairs) of one shortest path from the pawn to its goal row."""
    start = board.pawns[player]
    parent = {start: None}
    queue = deque([start])
    while queue:
        here = queue.popleft()
        if here[0] == board.goals[player]:
            edges = []
            while parent[here] is not None:
                edges.append((parent[here], here))
                here = parent[here]
            return edges
        for dr, dc in DIRECTIONS:
            nxt = (here[0] + dr, here[1] + dc)
            if nxt not in parent and board._can_step(here, nxt):
                parent[nxt] = here
                queue.append(nxt)
    return []


def candidate_moves(board):
    """All pawn moves, plus the legal walls that cut the opponent's shortest path.

    Searching all 128 wall slots at depth 3 is far too slow in Python, and a wall
    that does not cut the path rarely helps.
    """
    moves = board.get_valid_pawn_moves()
    player = board.current_player
    if board.walls_left[player] == 0:
        return moves
    walls = set()
    for (r1, c1), (r2, c2) in _path_edges(board, 1 - player):
        if c1 == c2:   # vertical step, cut by a horizontal wall
            top = min(r1, r2)
            walls.update({(top, c1, "H"), (top, c1 - 1, "H")})
        else:          # horizontal step, cut by a vertical wall
            left = min(c1, c2)
            walls.update({(r1, left, "V"), (r1 - 1, left, "V")})
    moves += [("W", *w) for w in sorted(walls) if board.is_valid_wall(*w)]
    return moves or board.get_all_valid_moves()


class MinimaxAgent(BaseAgent):
    """Medium AI: plain minimax (no pruning) with a fixed depth."""

    def __init__(self, depth=3, weights=EvalWeights(), seed=None):
        super().__init__(f"Medium (Minimax d={depth})")
        self.depth = depth
        self.weights = weights
        self.rng = random.Random(seed)

    def choose_move(self, board):
        self.last_nodes_searched = 0
        root = board.current_player
        best_value, best_moves = -math.inf, []
        for move in candidate_moves(board):
            child = board.clone()
            child.apply_move(move, record_history=False)
            value = self._minimax(child, self.depth - 1, root)
            if value > best_value:
                best_value, best_moves = value, [move]
            elif value == best_value:
                best_moves.append(move)
        self.last_depth_reached = self.depth
        return self.rng.choice(best_moves)  # random tie-break avoids identical games

    def _minimax(self, board, depth, root):
        self.last_nodes_searched += 1
        if depth == 0 or board.winner is not None:
            return evaluate_board(board, root, self.weights, depth_remaining=depth)
        values = []
        for move in candidate_moves(board):
            child = board.clone()
            child.apply_move(move, record_history=False)
            values.append(self._minimax(child, depth - 1, root))
        return max(values) if board.current_player == root else min(values)

import math 
import time
from typing import Dict, List, Optional, Tuple

from core.board import Board as QuoridorBoard, SIZE, WALLS_PER_PLAYER as INITIAL_WALLS
from ai.evaluation import EvalWeights, evaluate_board
from ai.agents import BaseAgent

WALL_GRID_SIZE = SIZE - 1
Move = Tuple

class SearchTimeout(Exception):
    """Raised internally when the iterative deepening deadline is reached."""
    pass


# Transposition Table bound flags
TT_EXACT = 0
TT_LOWER = 1  # Beta cutoff: true value >= stored value
TT_UPPER = 2  # Alpha unchanged: true value <= stored value


def _get_ordered_pawn_moves(board: QuoridorBoard, player: int) -> List[Move]:
    """Returns legal pawn moves sorted by shortest BFS distance to the goal. """
    
    scored: List[Tuple[int, Move]] = []
    for pm in board.get_valid_pawn_moves(player): # for each valid move
        board.apply_move(pm, record_history=True) #It temporarily applies the move
        try:
            d = board.shortest_path_length(player)# measures the BFS distance to the goal
        finally:
            board.undo_move() #then restores the original state
        scored.append((d, pm)) # saves the move and its distance
    scored.sort(key=lambda x: x[0]) # sort all valid moves by BFS distance
    return [pm for _, pm in scored]


def _get_candidate_walls(board: QuoridorBoard, radius: int = 2, max_walls: int = 16) -> List[Move]:
    """Returns tactically relevant wall placements near either pawn, sorted closest to opponent."""
    p = board.current_player
    if board.walls_left[p] <= 0:
        return [] # returns [] if player has no remaining walls

    opp_r, opp_c = board.pawns[1 - p]
    my_r, my_c = board.pawns[p]
    candidates = set()
    """instead of testing all 128 possible wall placements, this collects only wall intersections within radius squares of either pawn"""
    for ar, ac in ((opp_r, opp_c), (my_r, my_c)):
        r_min = max(0, ar - radius)
        r_max = min(WALL_GRID_SIZE, ar + radius + 1)
        c_min = max(0, ac - radius)
        c_max = min(WALL_GRID_SIZE, ac + radius + 1)
        for r in range(r_min, r_max):
            for c in range(c_min, c_max):
                candidates.add((r, c))

    sorted_coords = sorted(candidates, key=lambda rc: abs(rc[0] - opp_r) + abs(rc[1] - opp_c)) # sorts candidates by distance to opponent's pawn, closest first
    walls: List[Move] = []
    for r, c in sorted_coords: # validates H & V walls and stops when max_walls are collected
        if board.is_valid_wall(r, c, 'H', p):
            walls.append(('W', r, c, 'H'))
            if len(walls) >= max_walls:
                break
        if board.is_valid_wall(r, c, 'V', p):
            walls.append(('W', r, c, 'V'))
            if len(walls) >= max_walls:
                break
    return walls


class AlphaBetaIDAgent(BaseAgent):
    """
    Hard AI:
    - Minimax with Alpha-Beta Pruning
    - Iterative Deepening with strict 2.0-second time limit
    - Move Ordering (TT/PV move -> Killer moves that caused beta cutoff -> advancing pawns -> opponent-adjacent walls)
    - Bonus: 64-bit Zobrist Transposition Table (toggleable via `use_tt` for benchmarking)
    """

    def __init__(
        self,
        time_limit: float = 2.0,
        max_depth: int = 10,
        use_tt: bool = True,
        weights: EvalWeights = EvalWeights(),
    ):
        label = "Hard (AB+ID+TT)" if use_tt else "Hard (AB+ID)"
        super().__init__(label)
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.use_tt = use_tt
        self.weights = weights

        # TT maps zobrist_hash -> (depth, value, flag, best_move)
        self.tt: Dict[int, Tuple[int, float, int, Optional[Move]]] = {}
        self.killers: Dict[int, List[Move]] = {}
        self._deadline: float = 0.0
        self._last_root_player: Optional[int] = None # for clearing TT in case of alternating side
        self.prev_pawn_pos: Optional[Tuple[int, int]] = None # to penalize oscillating back and forth
    """stores the most 2 recent cutoff moves at depth"""
    def _record_killer(self, depth: int, move: Move) -> None:
        slot = self.killers.setdefault(depth, [])
        if move not in slot:
            slot.insert(0, move)
            if len(slot) > 2:
                slot.pop()

    def _order_moves(
        self,
        board: QuoridorBoard,
        moves: List[Move],
        depth: int,
        tt_move: Optional[Move] = None,
    ) -> List[Move]:
        """Prioritizes TT/PV move, killer moves, advancing pawn moves, then nearby walls."""
        p = board.current_player
        goal_row = board.goals[p]
        opp_r, opp_c = board.pawns[1 - p]
        killer_moves = self.killers.get(depth, ())

        def score(m: Move) -> int:
            if m == tt_move:
                return 10000
            if m in killer_moves:
                return 5000
            if m[0] == 'M':
                return 500 - abs(goal_row - m[1]) * 20
            return 100 - (abs(m[1] - opp_r) + abs(m[2] - opp_c)) * 10

        return sorted(moves, key=score, reverse=True)

    def choose_move(self, board: QuoridorBoard) -> Move:
        self.last_nodes_searched = 0
        self.last_depth_reached = 0
        self.killers.clear()

        # we work on a clone so the caller's board is never mutated
        search_board = board.clone()
        root_player = search_board.current_player
        curr_pos = search_board.pawns[root_player]

        # Clear TT if agent switched sides 
        if self._last_root_player != root_player:
            self.tt.clear()
            self.prev_pawn_pos = None
            self._last_root_player = root_player

        # Reset anti-oscillation memory at the start of a new game
        if search_board.walls_left[0] == INITIAL_WALLS and search_board.walls_left[1] == INITIAL_WALLS:
            if not search_board.h_walls and not search_board.v_walls:
                self.prev_pawn_pos = None

        ordered_pawns = _get_ordered_pawn_moves(search_board, root_player)
        if not ordered_pawns:
            all_moves = search_board.get_all_valid_moves(root_player)
            return all_moves[0]

        # Instant win-in-1 check
        goal_row = search_board.goals[root_player]
        for pm in ordered_pawns:
            if pm[1] == goal_row:
                self.last_nodes_searched = 1
                self.last_depth_reached = 1
                self.prev_pawn_pos = curr_pos
                return pm

        # Guaranteed legal fallback even if timeout occurs immediately
        best_move = ordered_pawns[0]

        # Strict safety margin before hard deadline
        budget = max(0.05, self.time_limit - 0.08) if self.time_limit >= 0.5 else self.time_limit * 0.90
        self._deadline = time.perf_counter() + budget

        if self.use_tt and len(self.tt) > 250_000:
            self.tt.clear()

        for depth in range(1, self.max_depth + 1):
            try:
                val, move = self._search_root(search_board, depth, root_player, best_move, ordered_pawns)
                if move is not None:
                    best_move = move
                    self.last_depth_reached = depth
                if val >= 9000.0:  # Forced win found
                    break
            except SearchTimeout:
                break

        if best_move[0] == 'M':
            self.prev_pawn_pos = curr_pos
        return best_move

    def _search_root(
        self,
        board: QuoridorBoard,
        depth: int,
        root_player: int,
        pv_move: Optional[Move],
        ordered_pawns: List[Move],
    ) -> Tuple[float, Optional[Move]]:
        alpha = -math.inf
        beta = math.inf
        best_val = -math.inf
        best_move = None

        wall_moves = _get_candidate_walls(board, radius=2, max_walls=16)
        moves = self._order_moves(board, ordered_pawns + wall_moves, depth, pv_move)

        for move in moves:
            if time.perf_counter() >= self._deadline:
                raise SearchTimeout()

            board.apply_move(move, record_history=True)
            try:
                val = self._alphabeta(board, depth - 1, alpha, beta, False, root_player)
            finally:
                board.undo_move()

            # Mild anti-oscillation penalty for stepping straight back to previous square
            if move[0] == 'M' and (move[1], move[2]) == self.prev_pawn_pos:
                val -= 6.0

            if val > best_val:
                best_val = val
                best_move = move
            alpha = max(alpha, val)

        return best_val, best_move

    def _alphabeta(
        self,
        board: QuoridorBoard,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
        root_player: int,
    ) -> float:
        self.last_nodes_searched += 1
        # Check clock every 128 nodes to balance precision and overhead
        if (self.last_nodes_searched & 127) == 0 and time.perf_counter() >= self._deadline:
            raise SearchTimeout()

        alpha_orig = alpha
        tt_move = None

        # Transposition Table lookup
        if self.use_tt:
            entry = self.tt.get(board.zobrist_hash)
            if entry is not None:
                e_depth, e_val, e_flag, e_move = entry
                tt_move = e_move
                if e_depth >= depth:
                    if e_flag == TT_EXACT:
                        return e_val
                    elif e_flag == TT_LOWER:
                        alpha = max(alpha, e_val)
                    elif e_flag == TT_UPPER:
                        beta = min(beta, e_val)
                    if alpha >= beta:
                        return e_val

        if depth == 0 or board.winner is not None:
            return evaluate_board(board, root_player, self.weights, depth_remaining=depth)

        pawn_moves = board.get_valid_pawn_moves(board.current_player)
        wall_moves = _get_candidate_walls(board, radius=1, max_walls=12)
        moves = self._order_moves(board, pawn_moves + wall_moves, depth, tt_move)
        best_move = None

        if maximizing:
            best_val = -math.inf
            for m in moves:
                board.apply_move(m, record_history=True)
                try:
                    val = self._alphabeta(board, depth - 1, alpha, beta, False, root_player)
                finally:
                    board.undo_move()

                if val > best_val:
                    best_val = val
                    best_move = m
                alpha = max(alpha, val)
                if alpha >= beta:
                    self._record_killer(depth, m)
                    break
        else:
            best_val = math.inf
            for m in moves:
                board.apply_move(m, record_history=True)
                try:
                    val = self._alphabeta(board, depth - 1, alpha, beta, True, root_player)
                finally:
                    board.undo_move()

                if val < best_val:
                    best_val = val
                    best_move = m
                beta = min(beta, val)
                if alpha >= beta:
                    self._record_killer(depth, m)
                    break

        # Depth-preferred TT replacement
        if self.use_tt:
            old = self.tt.get(board.zobrist_hash)
            if old is None or depth >= old[0]:
                if best_val <= alpha_orig:
                    flag = TT_UPPER
                elif best_val >= beta:
                    flag = TT_LOWER
                else:
                    flag = TT_EXACT
                self.tt[board.zobrist_hash] = (depth, best_val, flag, best_move)

        return best_val
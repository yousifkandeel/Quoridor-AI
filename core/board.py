"""Quoridor rules engine (no UI or AI code here).

Coordinates: squares are (row, col) with 0..8.
Walls use (r, c) with 0..7, naming the crossing point they are centred on:
  'H' lies between rows r and r+1, covering columns c and c+1.
  'V' lies between columns c and c+1, covering rows r and r+1.
Moves: ('M', row, col) or ('W', r, c, 'H' | 'V').
"""
import json
import random
from collections import deque

SIZE = 9
WALLS_PER_PLAYER = 10
NO_PATH = 999
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# Zobrist keys. A fixed seed gives the same hashes on every run.
_rng = random.Random(472)


def _key():
    return _rng.getrandbits(64)


Z_PAWN = [[[_key() for _ in range(SIZE)] for _ in range(SIZE)] for _ in range(2)]
Z_WALL = {(o, r, c): _key() for o in "HV"
          for r in range(SIZE - 1) for c in range(SIZE - 1)}
Z_WALLS_LEFT = [[_key() for _ in range(WALLS_PER_PLAYER + 1)] for _ in range(2)]
Z_TURN = _key()  # XORed in when it is player 1's turn


def _on_board(row, col):
    return 0 <= row < SIZE and 0 <= col < SIZE


class Board:
    def __init__(self):
        self.reset()

    # ---------- state ----------
    def reset(self):
        self.pawns = [(0, 4), (8, 4)]
        self.goals = (8, 0)
        self.walls_left = [WALLS_PER_PLAYER, WALLS_PER_PLAYER]
        self.h_walls = set()
        self.v_walls = set()
        self.current_player = 0
        self.winner = None
        self._history = []
        self._redo = []
        self.zobrist_hash = self._compute_hash()

    def clone(self):
        """Copy of the position, without undo/redo history (for AI search)."""
        other = Board.__new__(Board)
        other.pawns = self.pawns[:]
        other.goals = self.goals
        other.walls_left = self.walls_left[:]
        other.h_walls = set(self.h_walls)
        other.v_walls = set(self.v_walls)
        other.current_player = self.current_player
        other.winner = self.winner
        other.zobrist_hash = self.zobrist_hash
        other._history = []
        other._redo = []
        return other

    def _compute_hash(self):
        h = 0
        for p in (0, 1):
            row, col = self.pawns[p]
            h ^= Z_PAWN[p][row][col] ^ Z_WALLS_LEFT[p][self.walls_left[p]]
        for orient, walls in (("H", self.h_walls), ("V", self.v_walls)):
            for r, c in walls:
                h ^= Z_WALL[orient, r, c]
        if self.current_player == 1:
            h ^= Z_TURN
        return h

    # ---------- movement ----------
    def _blocked(self, a, b):
        """True if a wall separates the adjacent squares a and b."""
        (r1, c1), (r2, c2) = a, b
        if c1 == c2:  # vertical step: look for horizontal walls
            top = min(r1, r2)
            return (top, c1) in self.h_walls or (top, c1 - 1) in self.h_walls
        left = min(c1, c2)  # horizontal step: look for vertical walls
        return (r1, left) in self.v_walls or (r1 - 1, left) in self.v_walls

    def _can_step(self, a, b):
        return _on_board(*b) and not self._blocked(a, b)

    def get_valid_pawn_moves(self, player=None):
        player = self.current_player if player is None else player
        row, col = here = self.pawns[player]
        opponent = self.pawns[1 - player]
        moves = []
        for dr, dc in DIRECTIONS:
            nxt = (row + dr, col + dc)
            if not self._can_step(here, nxt):
                continue
            if nxt != opponent:
                moves.append(("M", *nxt))
                continue
            jump = (nxt[0] + dr, nxt[1] + dc)
            if self._can_step(nxt, jump):
                moves.append(("M", *jump))
                continue
            # Straight jump blocked by a wall or the edge: go diagonally.
            for sr, sc in ((dc, dr), (-dc, -dr)):
                side = (nxt[0] + sr, nxt[1] + sc)
                if self._can_step(nxt, side):
                    moves.append(("M", *side))
        return moves

    # ---------- paths ----------
    def shortest_path_length(self, player):
        """BFS distance to the goal row, ignoring pawns. NO_PATH if blocked."""
        start = self.pawns[player]
        goal = self.goals[player]
        queue = deque([(start, 0)])
        seen = {start}
        while queue:
            here, dist = queue.popleft()
            if here[0] == goal:
                return dist
            for dr, dc in DIRECTIONS:
                nxt = (here[0] + dr, here[1] + dc)
                if nxt not in seen and self._can_step(here, nxt):
                    seen.add(nxt)
                    queue.append((nxt, dist + 1))
        return NO_PATH

    # ---------- walls ----------
    def _wall_fits(self, r, c, orient):
        """Inside the board and not overlapping or crossing another wall."""
        if not (0 <= r < SIZE - 1 and 0 <= c < SIZE - 1) or orient not in ("H", "V"):
            return False
        if (r, c) in self.h_walls or (r, c) in self.v_walls:
            return False
        if orient == "H":
            return (r, c - 1) not in self.h_walls and (r, c + 1) not in self.h_walls
        return (r - 1, c) not in self.v_walls and (r + 1, c) not in self.v_walls

    def _touches(self, x, y):
        """Is grid point (x, y), 0..9, on the border or on an existing wall?"""
        if x in (0, SIZE) or y in (0, SIZE):
            return True
        r, c = x - 1, y - 1  # wall coordinates centred on this point
        return (any((r, k) in self.h_walls for k in (c - 1, c, c + 1))
                or any((k, c) in self.v_walls for k in (r - 1, r, r + 1))
                or (r, c) in self.v_walls or (r, c) in self.h_walls
                or (r, c - 1) in self.h_walls or (r - 1, c) in self.v_walls)

    def _could_block(self, r, c, orient):
        """A wall can only close off a region if it touches the border or
        other walls at 2 or more of its 3 points. Otherwise skip the BFS."""
        x, y = r + 1, c + 1
        if orient == "H":
            points = ((x, y - 1), (x, y), (x, y + 1))
        else:
            points = ((x - 1, y), (x, y), (x + 1, y))
        return sum(self._touches(*p) for p in points) >= 2

    def is_valid_wall(self, r, c, orient, player=None):
        player = self.current_player if player is None else player
        if self.walls_left[player] <= 0 or not self._wall_fits(r, c, orient):
            return False
        if not self._could_block(r, c, orient):
            return True
        walls = self.h_walls if orient == "H" else self.v_walls
        walls.add((r, c))  # try it, check both paths, then remove it
        ok = all(self.shortest_path_length(p) != NO_PATH for p in (0, 1))
        walls.remove((r, c))
        return ok

    def get_all_valid_moves(self, player=None):
        if self.winner is not None:
            return []
        player = self.current_player if player is None else player
        moves = self.get_valid_pawn_moves(player)
        if self.walls_left[player] > 0:
            moves += [("W", r, c, o)
                      for r in range(SIZE - 1) for c in range(SIZE - 1)
                      for o in "HV" if self.is_valid_wall(r, c, o, player)]
        return moves

    # ---------- playing ----------
    def apply_move(self, move, record_history=True):
        """Play a move for the current player. Raises ValueError if illegal."""
        move = tuple(move)
        if self.winner is not None:
            raise ValueError("The game is over")
        if move[0] == "M":
            legal = move in self.get_valid_pawn_moves()
        else:
            legal = move[0] == "W" and self.is_valid_wall(*move[1:])
        if not legal:
            raise ValueError(f"Illegal move: {move}")

        if record_history:
            self._history.append(self._snapshot(move))
            self._redo.clear()
        else:  # older history would no longer match the position
            self._history.clear()
            self._redo.clear()
        self._execute(move)

    def _snapshot(self, move):
        player = self.current_player
        return (move, player, self.pawns[player], self.winner)

    def _execute(self, move):
        player = self.current_player
        if move[0] == "M":
            row, col = self.pawns[player]
            self.zobrist_hash ^= Z_PAWN[player][row][col] ^ Z_PAWN[player][move[1]][move[2]]
            self.pawns[player] = (move[1], move[2])
            if move[1] == self.goals[player]:
                self.winner = player
        else:
            _, r, c, orient = move
            (self.h_walls if orient == "H" else self.v_walls).add((r, c))
            left = self.walls_left[player]
            self.zobrist_hash ^= (Z_WALL[orient, r, c] ^ Z_WALLS_LEFT[player][left]
                                  ^ Z_WALLS_LEFT[player][left - 1])
            self.walls_left[player] -= 1
        self._pass_turn()
        # Rare case: the next player has no legal move at all, so skip them.
        if (self.winner is None and not self.get_valid_pawn_moves()
                and not self.get_all_valid_moves()):
            self._pass_turn()

    def _pass_turn(self):
        self.current_player = 1 - self.current_player
        self.zobrist_hash ^= Z_TURN

    def undo_move(self):
        """Take back one move. Returns False if there is nothing to undo."""
        if not self._history:
            return False
        move, player, previous, winner = self._history.pop()
        if move[0] == "M":
            self.pawns[player] = previous
        else:
            _, r, c, orient = move
            (self.h_walls if orient == "H" else self.v_walls).remove((r, c))
            self.walls_left[player] += 1
        self.current_player = player
        self.winner = winner
        self.zobrist_hash = self._compute_hash()
        self._redo.append(move)
        return True

    def redo_move(self):
        if not self._redo:
            return False
        move = self._redo.pop()
        self._history.append(self._snapshot(move))
        self._execute(move)
        return True

    # ---------- save / load ----------
    def save_to_file(self, path):
        data = {
            "pawns": self.pawns,
            "walls_left": self.walls_left,
            "h_walls": sorted(self.h_walls),
            "v_walls": sorted(self.v_walls),
            "current_player": self.current_player,
            "winner": self.winner,
            "history": self._history,
            "redo": self._redo,
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file)

    def load_from_file(self, path):
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        self.pawns = [tuple(p) for p in data["pawns"]]
        self.walls_left = data["walls_left"]
        self.h_walls = {tuple(w) for w in data["h_walls"]}
        self.v_walls = {tuple(w) for w in data["v_walls"]}
        self.current_player = data["current_player"]
        self.winner = data["winner"]
        self._history = [(tuple(m), p, tuple(prev), w)
                         for m, p, prev, w in data["history"]]
        self._redo = [tuple(m) for m in data["redo"]]
        self.zobrist_hash = self._compute_hash()

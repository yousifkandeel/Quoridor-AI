"""Game session: who controls each pawn, undo/redo, save/load. No drawing here."""
from pathlib import Path

from ai.agents import GreedyAgent, MinimaxAgent
from ai.hard_agent import AlphaBetaIDAgent
from core.board import Board

NAMES = ("Red", "Blue")
# None means a second human. A new agent is built for every game.
MODES = {
    "2 players": None,
    "Easy": GreedyAgent,
    "Medium": lambda: MinimaxAgent(depth=3),
    "Hard": lambda: AlphaBetaIDAgent(time_limit=2.0),
}
SAVE_PATH = Path(__file__).resolve().parent.parent / "saves" / "quicksave.json"


class GameSession:
    def __init__(self, mode="2 players", human=0):
        self.new_game(mode, human)

    def new_game(self, mode, human):
        self.mode, self.human = mode, human
        self.board = Board()
        factory = MODES[mode]
        self.agent = factory() if factory else None
        # Changes whenever the position changes, so late AI replies are dropped.
        self.version = getattr(self, "version", 0) + 1

    def ai_to_move(self):
        return (self.agent is not None and self.board.winner is None
                and self.board.current_player != self.human)

    def name(self, player):
        if self.agent is None:
            return NAMES[player]
        role = "you" if player == self.human else f"{self.mode} AI"
        return f"{NAMES[player]} ({role})"

    def play(self, move):
        self.board.apply_move(move)
        self.version += 1

    def why_wall_illegal(self, r, c, orient):
        """A message explaining why the wall cannot be placed, or None if it can."""
        board = self.board
        if board.walls_left[board.current_player] == 0:
            return "You have no walls left."
        if board.is_valid_wall(r, c, orient):
            return None
        if not board._wall_fits(r, c, orient):
            return "Walls cannot overlap or cross."
        return "That wall would cut off a player's only path."

    def wall_owners(self):
        """Map (r, c, orient) -> the player who placed that wall."""
        return {move[1:]: player for move, player, *_ in self.board._history
                if move[0] == "W"}

    def _step_history(self, step):
        """Undo or redo until it is a human's turn again. False if nothing moved."""
        changed = False
        while step():
            changed = True
            if not self.ai_to_move():
                break
        if changed:
            self.version += 1
        return changed

    def undo(self):
        # Against the AI as Blue, the AI's opening move alone is not worth undoing.
        if self.agent is not None and not any(
                player == self.human for _, player, *_ in self.board._history):
            return False
        return self._step_history(self.board.undo_move)

    def redo(self):
        return self._step_history(self.board.redo_move)

    def save(self, path=SAVE_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.board.save_to_file(path)

    def load(self, path=SAVE_PATH):
        """Keeps the current opponent setting. A bad file leaves the game untouched."""
        board = Board()
        board.load_from_file(path)
        self.board = board
        self.version += 1

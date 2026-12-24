"""Pygame window: drawing and input. Rules live in core/, the AI in ai/."""
import queue
import threading

import pygame

from gui.session import MODES, NAMES, GameSession

CELL, GAP, MARGIN = 60, 12, 24
STEP = CELL + GAP
BOARD_PX = 9 * CELL + 8 * GAP
WIDTH, HEIGHT = BOARD_PX + 2 * MARGIN + 320, BOARD_PX + 2 * MARGIN
PANEL_X = BOARD_PX + 2 * MARGIN + 8

BG = (28, 37, 48)
FRAME = (70, 44, 32)
SQUARE = (139, 94, 62)
GOAL_TINT = ((150, 82, 66), (100, 92, 100))  # Red's goal row, Blue's goal row
TEXT = (238, 236, 230)
MUTED = (150, 163, 178)
BUTTON = (49, 63, 80)
SELECTED = (219, 178, 103)
PLAYERS = ((228, 87, 61), (61, 139, 212))
WALL = (242, 216, 160)
OK, BAD = (126, 211, 140), (235, 80, 80)


# Red (player 0) is drawn at the bottom, so board rows are flipped on screen.
def square_rect(row, col):
    return pygame.Rect(MARGIN + col * STEP, MARGIN + (8 - row) * STEP, CELL, CELL)


def wall_rect(r, c, orient):
    x, y = MARGIN + c * STEP, MARGIN + (7 - r) * STEP
    if orient == "H":
        return pygame.Rect(x, y + CELL, 2 * CELL + GAP, GAP)
    return pygame.Rect(x + CELL, y, GAP, 2 * CELL + GAP)


def hit_test(pos, default_orient):
    """What is under the mouse: ('M', row, col), ('W', r, c, orient) or None."""
    x, y = pos[0] - MARGIN, pos[1] - MARGIN
    if not (0 <= x < BOARD_PX and 0 <= y < BOARD_PX):
        return None
    col, dx = divmod(x, STEP)
    line, dy = divmod(y, STEP)
    in_v, in_h = dx >= CELL, dy >= CELL  # inside a vertical / horizontal groove
    if not (in_v or in_h):
        return ("M", 8 - line, col)
    orient = default_orient if in_v and in_h else ("V" if in_v else "H")
    # In a plain groove, pick the slot whose centre is nearest the mouse.
    if not in_v:
        col = col if dx > CELL / 2 else col - 1
    if not in_h:
        line = line if dy > CELL / 2 else line - 1
    return ("W", 7 - min(max(line, 0), 7), min(max(col, 0), 7), orient)


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Quoridor")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.big = pygame.font.SysFont("segoeui,helvetica,arial", 26, bold=True)
        self.font = pygame.font.SysFont("segoeui,helvetica,arial", 17)
        self.session = GameSession()
        self.results = queue.Queue()
        self.thinking = None       # session.version the AI is working on
        self.orient = "H"          # used when hovering a groove crossing
        self.confirm = None        # setting waiting for a second click
        self.message, self.message_color = "Click a dot to move, or a groove to place a wall.", MUTED
        self.buttons = []          # (rect, action), rebuilt on every draw
        self.running = True

    def say(self, text, color=MUTED):
        self.message, self.message_color = text, color

    # ---------- actions ----------
    def choose_setting(self, mode, human):
        """Restart with these settings; ask twice if a game would be lost."""
        key = (mode, human)
        in_progress = self.session.board._history and self.session.board.winner is None
        if in_progress and self.confirm != key:
            self.confirm = key
            self.say("Click again to abandon this game and start over.", SELECTED)
            return
        self.confirm = None
        self.session.new_game(mode, human)
        self.say("New game.")

    def do(self, action):
        s = self.session
        if action == "new":
            self.choose_setting(s.mode, s.human)
        elif action == "undo":
            self.say("Move undone." if s.undo() else "Nothing to undo.")
        elif action == "redo":
            self.say("Move redone." if s.redo() else "Nothing to redo.")
        elif action == "save":
            try:
                s.save()
                self.say("Game saved.", OK)
            except OSError as error:
                self.say(f"Could not save: {error.strerror}", BAD)
        elif action == "load":
            try:
                s.load()
                self.say("Saved game loaded.", OK)
            except FileNotFoundError:
                self.say("No saved game yet.", BAD)
            except (OSError, ValueError, KeyError, TypeError):
                self.say("The save file is damaged.", BAD)
        elif action == "rotate":
            self.orient = "V" if self.orient == "H" else "H"

    def click(self, pos):
        for rect, action in self.buttons:
            if rect.collidepoint(pos):
                if isinstance(action, tuple):
                    self.choose_setting(*action)
                else:
                    self.confirm = None if action != "new" else self.confirm
                    self.do(action)
                return
        move = hit_test(pos, self.orient)
        s = self.session
        if move is None or s.board.winner is not None:
            return
        if s.ai_to_move():
            self.say("Wait, the AI is thinking.", BAD)
            return
        if move[0] == "W":
            problem = s.why_wall_illegal(*move[1:])
        else:
            legal = move in s.board.get_valid_pawn_moves()
            problem = None if legal else "Invalid move. Pick a highlighted square."
        if problem:
            self.say(problem, BAD)
        else:
            s.play(move)
            self.confirm = None
            self.say("Wall placed." if move[0] == "W" else "Pawn moved.")

    # ---------- AI (in a thread so the window stays responsive) ----------
    def update_ai(self):
        s = self.session
        while not self.results.empty():
            version, move, error = self.results.get()
            if version != s.version:
                continue  # the game was reset, undone or loaded meanwhile
            if error:
                # Leave self.thinking set so the failed search is not repeated.
                self.say(f"AI error: {error}. Press Undo or New game.", BAD)
                return
            s.play(move)
            self.say("The AI placed a wall." if move[0] == "W" else "The AI moved.")
        if s.ai_to_move() and self.thinking != s.version:
            self.thinking = s.version
            threading.Thread(target=self._search, daemon=True,
                             args=(s.agent, s.board.clone(), s.version)).start()

    def _search(self, agent, board, version):
        try:
            self.results.put((version, agent.choose_move(board), None))
        except Exception as error:  # show it rather than freezing the game
            self.results.put((version, None, repr(error)))

    # ---------- drawing ----------
    def text(self, string, pos, color=TEXT, font=None, center=False):
        image = (font or self.font).render(string, True, color)
        rect = image.get_rect(center=pos) if center else image.get_rect(topleft=pos)
        self.screen.blit(image, rect)

    def button(self, rect, label, action, selected=False):
        hover = rect.collidepoint(pygame.mouse.get_pos())
        color = SELECTED if selected else ((66, 84, 106) if hover else BUTTON)
        pygame.draw.rect(self.screen, color, rect, border_radius=6)
        self.text(label, rect.center, BG if selected else TEXT, center=True)
        self.buttons.append((rect, action))

    def draw_board(self):
        s, board = self.session, self.session.board
        pygame.draw.rect(self.screen, FRAME, (8, 8, BOARD_PX + 32, BOARD_PX + 32), border_radius=10)
        for row in range(9):
            for col in range(9):
                color = GOAL_TINT[0] if row == 8 else GOAL_TINT[1] if row == 0 else SQUARE
                pygame.draw.rect(self.screen, color, square_rect(row, col), border_radius=5)

        human_turn = board.winner is None and not s.ai_to_move()
        hover = hit_test(pygame.mouse.get_pos(), self.orient) if human_turn else None
        if human_turn:
            for _, row, col in board.get_valid_pawn_moves():
                rect = square_rect(row, col)
                if hover == ("M", row, col):
                    pygame.draw.rect(self.screen, OK, rect, 4, border_radius=5)
                pygame.draw.circle(self.screen, OK, rect.center, 9)

        owners = s.wall_owners()
        for orient, walls in (("H", board.h_walls), ("V", board.v_walls)):
            for r, c in walls:
                rect = wall_rect(r, c, orient)
                pygame.draw.rect(self.screen, WALL, rect, border_radius=4)
                if (r, c, orient) in owners:  # stripe shows who placed it
                    stripe = rect.inflate(-40, -8) if orient == "H" else rect.inflate(-8, -40)
                    pygame.draw.rect(self.screen, PLAYERS[owners[r, c, orient]], stripe)

        if hover and hover[0] == "W":  # preview: green if legal, red if not
            color = BAD if s.why_wall_illegal(*hover[1:]) else OK
            pygame.draw.rect(self.screen, color, wall_rect(*hover[1:]), border_radius=4)

        for player, (row, col) in enumerate(board.pawns):
            center = square_rect(row, col).center
            pygame.draw.circle(self.screen, TEXT, center, 23)
            pygame.draw.circle(self.screen, PLAYERS[player], center, 19)

    def draw_panel(self):
        s, board = self.session, self.session.board
        x, turn = PANEL_X, board.current_player
        self.text("Quoridor", (x, 20), font=self.big)

        for i, player in enumerate((1, 0)):  # same order as on the board
            card = pygame.Rect(x, 68 + i * 76, 296, 66)
            pygame.draw.rect(self.screen, BUTTON, card, border_radius=8)
            if player == turn and board.winner is None:
                pygame.draw.rect(self.screen, SELECTED, card, 3, border_radius=8)
            pygame.draw.circle(self.screen, PLAYERS[player], (x + 22, card.y + 21), 9)
            self.text(s.name(player), (x + 40, card.y + 9))
            left = board.walls_left[player]
            for k in range(10):
                pygame.draw.rect(self.screen, WALL if k < left else BG,
                                 (x + 40 + k * 14, card.y + 38, 7, 18))
            self.text(f"{left} walls", (x + 200, card.y + 36), MUTED)

        if board.winner is not None:
            status = f"{NAMES[board.winner]} wins!"
        elif s.ai_to_move():
            status = "AI is thinking..."
        else:
            status = f"{NAMES[turn]}'s turn"
        self.text(status, (x, 228), SELECTED, self.big)
        # Word-wrap the message to the panel width.
        line, y = "", 268
        for word in self.message.split():
            if line and self.font.size(f"{line} {word}")[0] > 296:
                self.text(line, (x, y), self.message_color)
                line, y = word, y + 22
            else:
                line = f"{line} {word}".strip()
        self.text(line, (x, y), self.message_color)

        self.text("Opponent", (x, 340), MUTED)
        for i, mode in enumerate(MODES):
            rect = pygame.Rect(x + (i % 2) * 152, 366 + (i // 2) * 42, 144, 34)
            self.button(rect, mode, (mode, s.human), mode == s.mode)
        if s.agent is not None:
            self.text("You play", (x, 456), MUTED)
            for player, label in enumerate(("Red, first", "Blue, second")):
                rect = pygame.Rect(x + player * 152, 482, 144, 34)
                self.button(rect, label, (s.mode, player), player == s.human)

        for i, (label, action) in enumerate(
                (("Undo (Z)", "undo"), ("Redo (Y)", "redo"),
                 ("Save (S)", "save"), ("Load (L)", "load"))):
            self.button(pygame.Rect(x + (i % 2) * 152, 536 + (i // 2) * 42, 144, 34), label, action)
        self.button(pygame.Rect(x, 618, 296, 34), "New game (N)", "new")
        self.text("R or right-click: rotate wall at a crossing", (x, 658), MUTED)

    def draw(self):
        self.buttons = []
        self.screen.fill(BG)
        self.draw_board()
        self.draw_panel()
        winner = self.session.board.winner
        if winner is not None:
            banner = pygame.Rect(0, 0, 440, 110)
            banner.center = (MARGIN + BOARD_PX // 2, HEIGHT // 2)
            pygame.draw.rect(self.screen, BG, banner, border_radius=12)
            pygame.draw.rect(self.screen, PLAYERS[winner], banner, 4, border_radius=12)
            self.text(f"{self.session.name(winner)} wins!", (banner.centerx, banner.y + 40),
                      font=self.big, center=True)
            self.text("Press N for a new game, or Z to undo.", (banner.centerx, banner.y + 78),
                      MUTED, center=True)

    def run(self):
        keys = {pygame.K_n: "new", pygame.K_z: "undo", pygame.K_y: "redo",
                pygame.K_s: "save", pygame.K_l: "load", pygame.K_r: "rotate"}
        clock = pygame.time.Clock()
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN and event.key in keys:
                    self.do(keys[event.key])
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.click(event.pos)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                    self.do("rotate")
            self.update_ai()
            self.draw()
            pygame.display.flip()
            clock.tick(30)
        pygame.quit()

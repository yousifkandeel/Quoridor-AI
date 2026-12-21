import os
import random
import tempfile
import unittest

from core.board import Board, NO_PATH


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.board = Board()

    def test_start(self):
        self.assertEqual(len(self.board.get_all_valid_moves()), 3 + 128)
        self.assertEqual(self.board.shortest_path_length(0), 8)

    def test_straight_jump(self):
        self.board.pawns = [(3, 4), (4, 4)]
        self.assertIn(("M", 5, 4), self.board.get_valid_pawn_moves(0))

    def test_diagonal_when_wall_behind(self):
        self.board.pawns = [(3, 4), (4, 4)]
        self.board.h_walls.add((4, 4))
        moves = self.board.get_valid_pawn_moves(0)
        self.assertIn(("M", 4, 3), moves)
        self.assertIn(("M", 4, 5), moves)
        self.assertNotIn(("M", 5, 4), moves)

    def test_diagonal_at_edge(self):
        self.board.pawns = [(7, 4), (8, 4)]
        moves = self.board.get_valid_pawn_moves(0)
        self.assertIn(("M", 8, 3), moves)
        self.assertIn(("M", 8, 5), moves)

    def test_no_overlap_or_cross(self):
        self.board.apply_move(("W", 3, 3, "H"))
        for wall in ((3, 3, "H"), (3, 3, "V"), (3, 2, "H"), (3, 4, "H")):
            self.assertFalse(self.board.is_valid_wall(*wall))

    def test_path_rule(self):
        for c in (0, 2, 4, 6):
            self.board.h_walls.add((3, c))
        self.board.v_walls.add((3, 7))
        self.assertFalse(self.board.is_valid_wall(4, 7, "H"))

    def test_undo_redo_and_save(self):
        self.board.apply_move(("M", 1, 4))
        self.board.apply_move(("W", 0, 0, "H"))
        after = self.board.zobrist_hash
        self.assertTrue(self.board.undo_move())
        self.assertTrue(self.board.redo_move())
        self.assertEqual(self.board.zobrist_hash, after)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "game.json")
            self.board.save_to_file(path)
            loaded = Board()
            loaded.load_from_file(path)
        self.assertEqual(loaded.zobrist_hash, after)
        self.assertTrue(loaded.undo_move())

    def test_random_games_match_full_path_check(self):
        """The BFS shortcut must agree with always running BFS."""
        rng = random.Random(1)
        for _ in range(8):
            board = Board()
            for _ in range(60):
                if board.winner is not None:
                    break
                for r in range(8):
                    for c in range(8):
                        for o in "HV":
                            if not board._wall_fits(r, c, o) or not board.walls_left[board.current_player]:
                                continue
                            walls = board.h_walls if o == "H" else board.v_walls
                            walls.add((r, c))
                            slow = all(board.shortest_path_length(p) != NO_PATH for p in (0, 1))
                            walls.remove((r, c))
                            self.assertEqual(board.is_valid_wall(r, c, o), slow)
                board.apply_move(rng.choice(board.get_all_valid_moves()))
                self.assertEqual(board.zobrist_hash, board._compute_hash())


if __name__ == "__main__":
    unittest.main()

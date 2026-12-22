import unittest

from ai.agents import GreedyAgent, MinimaxAgent, RandomAgent
from core.board import Board


class AgentTests(unittest.TestCase):
    def test_agents_return_legal_moves_without_changing_board(self):
        board = Board()
        before = board.zobrist_hash
        for agent in (RandomAgent(seed=1), GreedyAgent(seed=1), MinimaxAgent(seed=1)):
            self.assertIn(agent.choose_move(board), board.get_all_valid_moves())
            self.assertEqual(board.zobrist_hash, before)

    def test_minimax_takes_the_win(self):
        board = Board()
        board.pawns = [(7, 0), (4, 4)]
        self.assertEqual(MinimaxAgent(seed=1).choose_move(board)[:2], ("M", 8))


if __name__ == "__main__":
    unittest.main()

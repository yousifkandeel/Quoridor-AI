"""Report section 3.4: changing one weight changes the Medium AI's decision.

Run from the project root:  python -m experiments.weight_sensitivity
"""
from ai.agents import MinimaxAgent
from ai.evaluation import EvalWeights
from core.board import Board


def example_position():
    board = Board()
    board.pawns = [(0, 5), (7, 1)]
    board.h_walls = {(6, 2), (6, 4), (4, 2), (5, 0), (1, 3)}
    board.walls_left = [6, 9]
    board.zobrist_hash = board._compute_hash()
    return board


if __name__ == "__main__":
    for value in (1, 4, 8, 16, 40):
        agent = MinimaxAgent(depth=3, weights=EvalWeights(wall_diff=value), seed=0)
        print(f"wall_diff={value:>2} -> {agent.choose_move(example_position())}")

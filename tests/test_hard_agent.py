import sys
import time
import types
from dataclasses import dataclass
from core.board import Board

# 2. Mock missing modules 
if "ai.evaluation" not in sys.modules:
    try:
        import ai.evaluation  
    except ImportError:
        @dataclass
        class DummyEvalWeights:
            my_path: float = 14.0
            opp_path: float = 10.0
            wall_diff: float = 10.0
            center_control: float = 0.2

        def dummy_evaluate_board(board, perspective_player, weights=DummyEvalWeights(), depth_remaining=0):
            opp = 1 - perspective_player
            if board.winner == perspective_player:
                return 10000.0 + depth_remaining * 100.0
            if board.winner == opp:
                return -10000.0 - depth_remaining * 100.0
            my_d = board.shortest_path_length(perspective_player)
            opp_d = board.shortest_path_length(opp)
            return (opp_d * weights.opp_path - my_d * weights.my_path) + (
                board.walls_left[perspective_player] - board.walls_left[opp]
            ) * weights.wall_diff

        mock_eval = types.ModuleType("ai.evaluation")
        mock_eval.EvalWeights = DummyEvalWeights
        mock_eval.evaluate_board = dummy_evaluate_board
        sys.modules["ai.evaluation"] = mock_eval

if "ai.agents" not in sys.modules:
    try:
        import ai.agents  
    except ImportError:
        class DummyBaseAgent:
            def __init__(self, name: str):
                self.name = name
                self.last_nodes_searched = 0
                self.last_depth_reached = 0

        mock_agents = types.ModuleType("ai.agents")
        mock_agents.BaseAgent = DummyBaseAgent
        sys.modules["ai.agents"] = mock_agents

from ai.hard_agent import AlphaBetaIDAgent


def test_hard_agent():
    # Test 1: Legality, strict 2.0s deadline, and board + Zobrist immutability
    board = Board()
    snapshot = (
        list(board.pawns),
        list(board.walls_left),
        set(board.h_walls),
        set(board.v_walls),
        board.current_player,
        board.zobrist_hash,
    )

    agent = AlphaBetaIDAgent(time_limit=2.0, use_tt=True)
    t0 = time.perf_counter()
    move = agent.choose_move(board)
    elapsed = time.perf_counter() - t0

    assert (
        list(board.pawns),
        list(board.walls_left),
        set(board.h_walls),
        set(board.v_walls),
        board.current_player,
        board.zobrist_hash,
    ) == snapshot, "Member 1's Board was mutated during search!"
    assert move in board.get_all_valid_moves(), f"Illegal move returned: {move}"
    assert elapsed <= 2.0, f"Exceeded 2.0s limit: {elapsed:.3f}s"
    print(f"[PASS 1] Legal move {move} in {elapsed:.3f}s | Depth: {agent.last_depth_reached} | Nodes: {agent.last_nodes_searched}")

    # Test 2: Instant win-in-1 (diagonal jump around Player 1 at (8, 4))
    b_win = Board()
    b_win.pawns[0] = (7, 4)
    b_win.current_player = 0
    t0 = time.perf_counter()
    win_move = agent.choose_move(b_win)
    win_time = time.perf_counter() - t0
    assert win_move[0] == "M" and win_move[1] == 8 and win_time < 0.05, \
        f"Missed instant win: {win_move} in {win_time:.3f}s"
    print(f"[PASS 2] Instant win-in-1 {win_move} in {win_time * 1000:.2f}ms")

    # Test 3: Side-switching TT safety on Board
    b_p1 = Board()
    b_p1.apply_move(("M", 1, 4))  # Now Player 1's turn
    m_p1 = agent.choose_move(b_p1)
    assert m_p1 in b_p1.get_all_valid_moves(), f"Illegal move for Player 1: {m_p1}"
    print(f"[PASS 3] Side-switch move {m_p1} valid for Player 1")

    # Test 4: Depth-6 Alpha-Beta vs Alpha-Beta + TT using Zobrist hash
    ab_no_tt = AlphaBetaIDAgent(time_limit=30.0, max_depth=6, use_tt=False)
    ab_tt = AlphaBetaIDAgent(time_limit=30.0, max_depth=6, use_tt=True)
    ab_no_tt.choose_move(board.clone())
    ab_tt.choose_move(board.clone())
    assert ab_tt.last_nodes_searched <= ab_no_tt.last_nodes_searched, "TT searched more nodes than plain AB"
    print(f"[PASS 4] Depth 6 Nodes — Alpha-Beta: {ab_no_tt.last_nodes_searched} | Alpha-Beta+TT: {ab_tt.last_nodes_searched}")


if __name__ == "__main__":
    test_hard_agent()
"""Hand-designed evaluation function. Higher is better for `perspective_player`."""
from dataclasses import dataclass

WIN_SCORE = 10000.0


@dataclass(frozen=True)
class EvalWeights:
    my_path: float = 14.0         # penalty per step left to my goal
    opp_path: float = 10.0        # reward per step left to the opponent's goal
    wall_diff: float = 8.0        # walls in hand: mine minus opponent's
    mobility: float = 1.0         # pawn moves: mine minus opponent's (includes jumps)
    center_control: float = 0.2   # closeness to the centre column: mine minus opponent's


def evaluate_board(board, perspective_player, weights=EvalWeights(), depth_remaining=0):
    me, opp = perspective_player, 1 - perspective_player
    if board.winner is not None:
        # depth_remaining makes the search prefer faster wins and slower losses
        score = WIN_SCORE + depth_remaining * 100.0
        return score if board.winner == me else -score

    my_dist = board.shortest_path_length(me)
    opp_dist = board.shortest_path_length(opp)
    walls = board.walls_left[me] - board.walls_left[opp]
    mobility = len(board.get_valid_pawn_moves(me)) - len(board.get_valid_pawn_moves(opp))
    center = abs(board.pawns[opp][1] - 4) - abs(board.pawns[me][1] - 4)

    return (weights.opp_path * opp_dist
            - weights.my_path * my_dist
            + weights.wall_diff * walls
            + weights.mobility * mobility
            + weights.center_control * center)

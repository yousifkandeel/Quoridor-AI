# Evaluation Function

score = 10·opp_path − 14·my_path + 8·wall_diff + 1·mobility + 0.2·center

| Feature | Weight | Why |
|---|---|---|
| my_path (BFS steps to my goal) | 14 | Winning is a race; weighted above opp_path so the AI keeps advancing. |
| opp_path (BFS steps to opponent's goal) | 10 | Rewards walls that lengthen the opponent's route. |
| wall_diff (walls in hand) | 8 | A wall that adds only one step is barely worth spending. |
| mobility (pawn moves, incl. jumps) | 1 | Small bonus for jump options and not being boxed in. |
| center (distance from column 4) | 0.2 | Tie-breaker: central pawns are harder to wall off. |

A win scores ±10000, plus 100 per remaining depth so faster wins are preferred.
The weights were chosen by hand from the reasoning above; they were not optimised.

## Weight sensitivity
Run `python -m experiments.weight_sensitivity`. In the same position, with wall_diff
from 1 to 16 the Medium AI places wall ('W', 6, 1, 'V'); with wall_diff = 40 it
keeps the wall and moves to ('M', 1, 5).

# AI Levels
- **Random:** uniform choice among all legal moves.
- **Greedy:** the pawn move with the shortest remaining BFS path; ties are random.
- **Medium:** plain minimax, depth 3, no pruning. To stay fast, it searches all pawn
  moves but only the walls that cut the opponent's current shortest path. This is
  selective search: it can miss defensive or preparatory walls. Ties are random.

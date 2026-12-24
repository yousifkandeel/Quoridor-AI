# Quoridor with Classical AI

A two-player Quoridor game written in Python with a Pygame interface and a computer opponent based on minimax, alpha-beta pruning and iterative deepening. Term project for CSE472s: Artificial Intelligence (Fall 2026), Faculty of Engineering, Ain Shams University.

**Demo video:** [watch on Google Drive](https://drive.google.com/file/d/1IhqD-u-h4xbJRxhqVRVpy9SnJgpA-E2L/view?usp=drive_link)

## The game

Quoridor is played on a 9×9 board. Each player has one pawn, starting at the center of their base line, and 10 walls. The first pawn to reach any square on the opposite side wins.

- On each turn you either **move your pawn** or **place a wall**.
- Pawns move one square up, down, left or right, and cannot pass through walls.
- If the two pawns are adjacent, you can jump over your opponent. If a wall or the board edge blocks the straight jump, you can move diagonally around them.
- Walls are two squares long and cannot overlap or cross.
- A wall may never cut off either player's last path to the goal. This is checked with breadth-first search (BFS).

## Features

- Human vs Human and Human vs Computer, playing as either side
- Three AI levels: Easy, Medium and Hard
- Legal move highlighting and wall previews (green if legal, red if not)
- Turn indicator, walls remaining, game messages and winner banner
- Undo and redo
- Save and load
- Transposition table with Zobrist hashing in the Hard AI

## Screenshots

| Start of a game | Wall preview | Winner |
| --- | --- | --- |
| ![Starting position with legal moves highlighted](docs/screenshots/start.png) | ![Green preview of a legal wall](docs/screenshots/wall-preview.png) | ![Winner banner](docs/screenshots/winner.png) |

## Installation

You need Python 3.10 or newer and Git.

```bash
git clone https://github.com/yousifkandeel/Quoridor-AI.git
cd Quoridor-AI
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirments.txt
```

## Running the game

```bash
python main.py
```

The game opens in **2 players** mode. To play the computer, choose **Easy**, **Medium** or **Hard** in the side panel, then choose **Red, first** or **Blue, second**.

## Controls

| Action | Control |
| --- | --- |
| Move your pawn | Click a highlighted square (green dot) |
| Place a wall | Hover over a groove to preview, then click |
| Rotate a wall at a crossing | `R` or right-click |
| Undo | `Z` or the Undo button |
| Redo | `Y` or the Redo button |
| Save game | `S` or the Save button |
| Load game | `L` or the Load button |
| New game | `N` or the New game button |

- If a game is in progress, starting a new one or changing the opponent or side needs a second press to confirm.
- Against the AI, Undo and Redo step back or forward to your own turn.
- There is one save slot (`saves/quicksave.json`). Loading keeps the currently selected opponent and side.

## AI levels

| Level | How it chooses a move |
| --- | --- |
| **Easy** | Greedy: takes the pawn move with the shortest path to the goal. It never places walls. |
| **Medium** | Minimax at a fixed depth of 3, using the evaluation function. |
| **Hard** | Alpha-beta pruning with iterative deepening, a 2-second limit per move, move ordering (including killer moves) and a transposition table. |

A random-move agent is also included as a baseline for the experiments.

To keep the search fast, Medium and Hard consider all legal pawn moves, but only the walls that cut the opponent's current shortest path.

### Evaluation function

```
score = 10 × opponent_path − 14 × my_path + 8 × wall_difference
        + 1 × mobility_difference + 0.2 × center_difference
```

`my_path` and `opponent_path` are BFS distances to each goal row. `wall_difference` compares walls in hand, `mobility_difference` compares the number of pawn moves, and `center_difference` rewards being closer to the center column than the opponent.

## Results

50 games per pairing, with sides alternating:

| Matchup | Win rate of first agent |
| --- | --- |
| Hard vs Random | 100% |
| Hard vs Greedy | 100% |
| Hard vs Medium | 74% |
| Medium vs Random | 100% |
| Medium vs Greedy | 100% |

## Tests and experiments

Run these from the project root:

```bash
python -m pytest                           # unit tests
python -m experiments.benchmark            # win rates, pruning and depth experiments
python -m experiments.benchmark --help     # options for shorter runs
python -m experiments.weight_sensitivity   # effect of the wall weight on one position
```

The benchmark writes its tables and charts to `saves/`. The full run takes a long time, and results for the timed Hard AI can vary with CPU load.

## Project structure

```
core/board.py      Rules, BFS path check, undo/redo, save/load, Zobrist hashing
ai/agents.py       Random, Greedy and Minimax agents
ai/hard_agent.py   Alpha-beta, iterative deepening, transposition table
ai/evaluation.py   Evaluation function and weights
gui/app.py         Pygame drawing and input
gui/session.py     Game modes, turns, undo/redo and save/load handling
experiments/       Benchmarks and weight-sensitivity example
tests/             Unit tests
main.py            Entry point
```

## Team

- Nada Mohamed Ibrahim
- Ganna Khaled Abdelnasser
- Ibrahim Ahmed Badr Eldeen
- Yousif Abdelhamid Abdelsatar
- Mahmoud Mohamed Samir

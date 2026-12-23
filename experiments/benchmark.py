"""Run with python -m experiments.benchmark. See --help for shorter trial runs.

Tables and plots go to the repository's saves/ directory. The seed determines
the sampled positions and tie breaks. Timed search also depends on CPU load.
The depth section compares Hard with and without its transposition table (TT).
Games still undecided after 200 individual moves count as draws in the win rates.
"""

import argparse
import csv
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product, repeat
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from ai.agents import GreedyAgent, MinimaxAgent, RandomAgent
from ai.hard_agent import AlphaBetaIDAgent, _get_ordered_pawn_moves
from core.board import Board

SAVES = ROOT / "saves"
MATCHUPS = (
    ("Medium", "Hard"),
    ("Random", "Hard"),
    ("Greedy", "Hard"),
    ("Random", "Medium"),
    ("Greedy", "Medium"),
)
TARGETS = {("Random", "Hard"): 90, ("Greedy", "Hard"): 70}
MAX_PLIES = 200


def make_agent(name, seed, time_limit):
    if name == "Hard":
        return AlphaBetaIDAgent(time_limit=time_limit)
    if name == "Medium":
        return MinimaxAgent(depth=3, seed=seed)
    return {"Random": RandomAgent, "Greedy": GreedyAgent}[name](seed=seed)


def play_game(pair, game, seed, time_limit):
    """Start both agents fresh. Game numbers start at 1 and even games swap sides."""
    players = pair if game % 2 else pair[::-1]
    agents = [make_agent(name, seed + pair.index(name), time_limit) for name in players]
    board = Board()
    for ply in range(1, MAX_PLIES + 1):
        move = agents[board.current_player].choose_move(board)
        board.apply_move(move, record_history=False)
        if board.winner is not None:
            break
    return {
        "game": game, "seed": seed, "time_limit_s": time_limit,
        "first": players[0], "second": players[1], "plies": ply,
        "winner": players[board.winner] if board.winner is not None else "Draw",
    }


def run_games(games, seed, time_limit, workers, output):
    """Interleave pairings and save completed games as the tournament runs."""
    schedule = product(range(1, games + 1), MATCHUPS)
    jobs = [(pair, game, seed + 2 * i, time_limit)
            for i, (game, pair) in enumerate(schedule)]
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(play_game, *zip(*jobs))
        with (output / "games.csv").open("w", newline="", encoding="utf-8") as file:
            for row in results:
                if not rows:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                rows.append(row)
                writer.writerow(row)
                file.flush()
                if len(rows) % len(MATCHUPS) == 0:
                    print(f"Games completed: {len(rows)}/{len(jobs)}", flush=True)
    return rows


class UnprunedAgent(AlphaBetaIDAgent):
    """Search Hard's exact move tree without cutting off any sibling moves."""

    def _alphabeta(self, board, depth, alpha, beta, maximizing, root_player):
        # Each child starts with a full window, so a sibling's bound cannot
        # cause a cutoff. Recursion in the parent calls this override again.
        return super()._alphabeta(board, depth, -math.inf, math.inf, maximizing, root_player)


def fixed_search(board, depth, agent):
    """Run one complete depth, bypassing iterative deepening and the clock."""
    board = board.clone()
    agent._deadline = math.inf
    player = board.current_player
    pawns = _get_ordered_pawn_moves(board, player)
    score, _ = agent._search_root(board, depth, player, pawns[0], pawns)
    return score, agent.last_nodes_searched


def measure_pruning(board, depth):
    # Medium filters walls differently, so comparing its raw node count with
    # Hard's would mix the effect of candidate selection with that of pruning.
    plain, plain_nodes = fixed_search(board, depth, UnprunedAgent(use_tt=False))
    ab, ab_nodes = fixed_search(board, depth, AlphaBetaIDAgent(use_tt=False))
    tt, tt_nodes = fixed_search(board, depth, AlphaBetaIDAgent(use_tt=True))
    if not plain == ab == tt:
        raise ValueError(f"Search scores disagree for {board.zobrist_hash}: {plain}, {ab}, {tt}")
    return {"minimax_nodes": plain_nodes, "alpha_beta_nodes": ab_nodes,
            "alpha_beta_tt_nodes": tt_nodes, "score": plain}


def sample_positions(count, seed):
    """Generate distinct legal positions from seeded games with pawn and wall play."""
    rng = random.Random(seed)
    seen = set()
    positions = []
    while len(positions) < count:
        board = Board()
        greedy = GreedyAgent(seed=rng.getrandbits(32))
        # Vary the game phase and balance which side is to move.
        plies = 4 + len(positions) % 20
        for _ in range(plies):
            if rng.random() < 0.45:
                move = rng.choice(board.get_all_valid_moves())
            else:
                move = greedy.choose_move(board)
            board.apply_move(move, record_history=False)
            if board.winner is not None:
                break
        if board.winner is not None or board.zobrist_hash in seen:
            continue
        moves = board.get_valid_pawn_moves()
        if not moves or any(m[1] == board.goals[board.current_player] for m in moves):
            continue  # Hard bypasses search in these positions.
        seen.add(board.zobrist_hash)
        positions.append(board)
    return positions


def save_csv(output, name, rows):
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_pruning(positions, seed, depth, workers, output):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(measure_pruning, positions, repeat(depth))
        for i, (board, result) in enumerate(zip(positions, results), 1):
            rows.append({"position": i, "seed": seed, "hash": hex(board.zobrist_hash),
                         "depth": depth, **result})
            print(f"Fixed-depth positions completed: {i}/{len(positions)}", flush=True)
    save_csv(output, "pruning_positions", rows)
    return rows


def run_depth(positions, seed, time_limit, output):
    """Time both configurations sequentially, alternating which goes first."""
    without_tt, with_tt = [], []
    for i, board in enumerate(positions, 1):
        for use_tt in ((False, True) if i % 2 else (True, False)):
            agent = AlphaBetaIDAgent(time_limit=time_limit, use_tt=use_tt)
            start = perf_counter()
            agent.choose_move(board)
            elapsed = perf_counter() - start
            rows = with_tt if use_tt else without_tt
            rows.append({"position": i, "seed": seed, "hash": hex(board.zobrist_hash),
                         "time_limit_s": time_limit, "elapsed_s": round(elapsed, 6),
                         "completed_depth": agent.last_depth_reached,
                         "nodes": agent.last_nodes_searched})
        print(f"Timed positions completed: {i}/{len(positions)}", flush=True)
    save_csv(output, "depth_no_tt_positions", without_tt)
    save_csv(output, "depth_positions", with_tt)
    return without_tt, with_tt


def win_rates(games):
    rows = []
    for opponent, agent in MATCHUPS:
        results = [g["winner"] for g in games
                   if {g["first"], g["second"]} == {agent, opponent}]
        wins = results.count(agent)
        rate = 100 * wins / len(results)
        target = TARGETS.get((opponent, agent))
        rows.append({
            "agent": agent, "opponent": opponent, "games": len(results),
            "wins": wins, "losses": results.count(opponent), "draws": results.count("Draw"),
            "win_pct": round(rate, 2), "target_pct": target or "",
            "met_target": rate >= target if target else "",
        })
    return rows


def pruning_summary(positions):
    counts = [mean(row[key] for row in positions)
              for key in ("minimax_nodes", "alpha_beta_nodes", "alpha_beta_tt_nodes")]
    rows = []
    for i, name in enumerate(("Minimax", "Alpha-beta", "Alpha-beta + TT")):
        rows.append({
            "search": name, "depth": positions[0]["depth"], "positions": len(positions),
            "mean_nodes": round(counts[i], 2),
            "saved_vs_minimax_pct": round(100 * (1 - counts[i] / counts[0]), 2),
            "saved_vs_alpha_beta_pct": round(100 * (1 - counts[i] / counts[1]), 2) if i == 2 else "",
        })
    return rows


def depth_summary(positions):
    depths = [row["completed_depth"] for row in positions]
    return {
        "positions": len(depths), "time_limit_s": positions[0]["time_limit_s"],
        "mean_depth": round(mean(depths), 2), "min_depth": min(depths),
        "max_depth": max(depths), "mean_time_s": round(mean(r["elapsed_s"] for r in positions), 4),
        "over_limit": sum(r["elapsed_s"] > r["time_limit_s"] for r in positions),
    }


BLUE = "#25589B"
TEAL = "#087F73"
INK = "#183149"
GOLD = "#E99A32"


def chart(title, subtitle, panels=1, grid="y"):
    # Use Figure directly so this also works without a display or GUI toolkit.
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4.6))
    fig.text(0.04, 0.89, title, size=18, weight="bold", color=INK)
    fig.text(0.04, 0.82, subtitle, size=11, color="#45617B")
    axes = fig.subplots(1, panels, squeeze=False)[0]
    fig.subplots_adjust(left=0.09, right=0.96, top=0.75, bottom=0.12, wspace=0.32)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=9, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis=grid, color="#DFE7EF")
    return fig, axes


def report_games(games, output):
    rows = win_rates(games)
    save_csv(output, "win_rates", rows)
    fig, (ax,) = chart("Win rate by opponent",
                       f"{rows[0]['games']} games per pairing. Hard’s targets in gold are "
                       "90% vs Random and 70% vs Greedy.", grid="x")
    fig.subplots_adjust(left=0.25, right=0.89)
    labels = [f"{r['agent']} vs {r['opponent']}" for r in rows]
    bars = ax.barh(labels, [r["win_pct"] for r in rows], height=0.58,
                   color=[BLUE if r["agent"] == "Hard" else TEAL for r in rows])
    ax.invert_yaxis()
    ax.set_xticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)])
    ax.set_xlim(0, 100)
    ax.bar_label(bars, labels=[f"{r['win_pct']:g}%" for r in rows],
                 padding=6, weight="bold", color=INK)
    for i, row in enumerate(rows):
        if row["target_pct"]:
            ax.vlines(row["target_pct"], i - 0.37, i + 0.37, color=GOLD, linewidth=3)
    fig.savefig(output / "win_rates.png", dpi=180)


def report_pruning(positions, output):
    rows = pruning_summary(positions)
    save_csv(output, "pruning", rows)
    fig, axes = chart(
        f"Mean nodes per move at depth {rows[0]['depth']}",
        f"Both comparisons use the same {len(positions)} positions. Each panel has its own scale.",
        panels=2,
    )
    fig.subplots_adjust(left=0.12, top=0.66)
    colors = ["#657B94", BLUE, TEAL]
    for i, ax in enumerate(axes):
        pair = rows[i:i + 2]
        bars = ax.bar([r["search"] for r in pair], [r["mean_nodes"] for r in pair],
                      width=0.6, color=colors[i:i + 2])
        ax.set_ylim(0, max(r["mean_nodes"] for r in pair) * 1.22)
        ax.yaxis.set_major_formatter("{x:,.0f}")
        ax.bar_label(bars, fmt="{:,.2f}", padding=5, weight="bold", color=INK)
    axes[0].set_title(f"Pruning saved {rows[1]['saved_vs_minimax_pct']:g}%", color=INK)
    axes[1].set_title(f"Transposition table saved {rows[2]['saved_vs_alpha_beta_pct']:g}%", color=INK)
    fig.savefig(output / "pruning.png", dpi=180)


def report_depth(positions, output):
    from matplotlib.ticker import MaxNLocator

    stats = depth_summary(positions)
    save_csv(output, "depth", [stats])
    avg = stats["mean_depth"]
    fig, (ax,) = chart(
        "Hard’s completed search depth",
        f"Mean of {avg:g} plies across {len(positions)} positions with a "
        f"{stats['time_limit_s']:g}-second budget per move.",
    )
    fig.subplots_adjust(bottom=0.17)
    indices = [r["position"] for r in positions]
    ax.bar(indices, [r["completed_depth"] for r in positions], width=0.65, color=TEAL)
    ax.axhline(avg, color=GOLD, linewidth=2, linestyle="--")
    ax.set_ylim(0, stats["max_depth"] + 1)
    ax.set_xlim(0.4, len(indices) + 0.6)
    ax.set_xticks(indices[::math.ceil(len(indices) / 20)])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Position", color=INK, labelpad=8)
    ax.set_ylabel("Depth (plies)", color=INK)
    fig.savefig(output / "depth.png", dpi=180)


def report_depth_comparison(without_tt, with_tt, output):
    """Section 7.4 uses the same boards and time budget for both searches."""
    from matplotlib.ticker import MaxNLocator

    def keys(rows):
        return [(r["position"], r["hash"], r["time_limit_s"]) for r in rows]

    if not without_tt or keys(without_tt) != keys(with_tt):
        raise ValueError("Depth comparison requires matching positions and time limits")

    off, on = depth_summary(without_tt), depth_summary(with_tt)
    save_csv(output, "depth_comparison", [
        {"configuration": "Without TT", **off},
        {"configuration": "With TT", **on},
    ])
    fig, (ax,) = chart(
        "Search depth with and without a transposition table",
        f"{off['positions']} paired positions with a {off['time_limit_s']:g}-second limit per move.",
    )
    fig.subplots_adjust(top=0.68, bottom=0.17)
    indices = [r["position"] for r in without_tt]
    for rows, stats, label, color, offset in (
        (without_tt, off, "Without TT", BLUE, -0.2),
        (with_tt, on, "With TT", TEAL, 0.2),
    ):
        ax.bar([i + offset for i in indices], [r["completed_depth"] for r in rows],
               width=0.36, color=color, label=f"{label}  (mean {stats['mean_depth']:.2f})")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    ax.set_ylim(0, max(off["max_depth"], on["max_depth"]) + 1)
    ax.set_xlim(0.4, len(indices) + 0.6)
    ax.set_xticks(indices[::math.ceil(len(indices) / 20)])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Position", color=INK, labelpad=8)
    ax.set_ylabel("Completed depth (plies)", color=INK)
    fig.savefig(output / "depth_comparison.png", dpi=180)


def main(argv=None, output=SAVES):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--section", choices=("all", "games", "pruning", "depth"),
                        default="all", help="Experiment to run")
    parser.add_argument("--games", type=int, default=50, help="Games per pairing")
    parser.add_argument("--positions", type=int, default=20, help="Positions per search experiment")
    parser.add_argument("--depth", type=int, default=4, help="Fixed depth for pruning and TT")
    parser.add_argument("--time-limit", type=float, default=2.0, help="Seconds per Hard move")
    parser.add_argument("--seed", type=int, default=472, help="Base random seed")
    parser.add_argument("--workers", type=int, default=4, help="Processes for games and pruning")
    args = parser.parse_args(argv)
    if min(args.games, args.positions, args.depth, args.workers) < 1:
        parser.error("games, positions, depth and workers must be positive")
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("time limit must be a positive finite number")

    if args.section in ("all", "games"):
        games = run_games(args.games, args.seed, args.time_limit, args.workers, output)
        report_games(games, output)
    if args.section != "games":
        positions = sample_positions(args.positions, args.seed)
        if args.section in ("all", "pruning"):
            counts = run_pruning(positions, args.seed, args.depth, args.workers, output)
            report_pruning(counts, output)
        if args.section in ("all", "depth"):
            without_tt, with_tt = run_depth(positions, args.seed, args.time_limit, output)
            report_depth(with_tt, output)
            report_depth_comparison(without_tt, with_tt, output)
    print(f"Saved CSV tables and PNG charts in {output}")


if __name__ == "__main__":
    main()

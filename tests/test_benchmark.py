import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ai.hard_agent import _get_candidate_walls
from core.board import Board
from experiments import benchmark


class BenchmarkTests(unittest.TestCase):
    def test_sides_alternate_and_draws_stay_in_denominator(self):
        with patch.object(benchmark, "MAX_PLIES", 1):
            games = [benchmark.play_game(("Random", "Greedy"), i, 1, 2) for i in (1, 2)]
        self.assertEqual([g["first"] for g in games], ["Random", "Greedy"])
        self.assertEqual([g["winner"] for g in games], ["Draw", "Draw"])

        rows = [{"first": a, "second": b, "winner": outcome}
                for a, b in benchmark.MATCHUPS for outcome in [b] * 9 + ["Draw"]]
        hard_random = next(r for r in benchmark.win_rates(rows)
                           if r["agent"] == "Hard" and r["opponent"] == "Random")
        self.assertEqual(hard_random["win_pct"], 90)
        self.assertTrue(hard_random["met_target"])

    def test_positions_are_distinct_and_reproducible(self):
        boards = benchmark.sample_positions(4, 472)
        hashes = [b.zobrist_hash for b in boards]
        self.assertEqual(len(set(hashes)), 4)
        self.assertEqual(hashes, [b.zobrist_hash for b in benchmark.sample_positions(4, 472)])
        self.assertEqual([b.current_player for b in boards], [0, 1, 0, 1])
        self.assertTrue(all(b.winner is None and b.zobrist_hash == b._compute_hash() for b in boards))

    def test_unpruned_search_visits_all_children_and_grandchildren(self):
        board = Board()
        children = board.get_valid_pawn_moves() + _get_candidate_walls(board)
        expected = len(children)
        for move in children:
            child = board.clone()
            child.apply_move(move)
            expected += len(child.get_valid_pawn_moves())
            expected += len(_get_candidate_walls(child, radius=1, max_walls=12))

        counts = benchmark.measure_pruning(board, 2)
        self.assertEqual(counts["minimax_nodes"], expected)
        self.assertLess(counts["alpha_beta_nodes"], expected)
        self.assertEqual(board.zobrist_hash, Board().zobrist_hash)

    def test_savings_use_the_correct_baselines(self):
        counts = [{"depth": 4, "minimax_nodes": n, "alpha_beta_nodes": ab,
                   "alpha_beta_tt_nodes": tt} for n, ab, tt in [(120, 20, 18), (80, 30, 22)]]
        _, ab, tt = benchmark.pruning_summary(counts)
        self.assertEqual(ab["saved_vs_minimax_pct"], 75)
        self.assertEqual(tt["saved_vs_alpha_beta_pct"], 20)

    def test_depth_report_creates_directory_and_files(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "saves"
            benchmark.main(["--section", "depth", "--positions", "2", "--time-limit", "0.03"],
                           output=output)
            with (output / "depth_positions.csv").open() as file:
                rows = list(csv.DictReader(file))
            with (output / "depth.csv").open() as file:
                stats = next(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(float(stats["mean_depth"]), sum(int(r["completed_depth"]) for r in rows) / 2)
            self.assertTrue((output / "depth.png").read_bytes().startswith(b"\x89PNG"))

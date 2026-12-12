"""冒烟测试：python -m unittest discover -s tests -v"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import Searcher, get_best_move  # noqa: E402
from config import PATTERNS_5, PATTERNS_6, patterns_for  # noqa: E402
from engine import DIRECTIONS, Board, _slide_left  # noqa: E402
import model_io  # noqa: E402
from value import NTupleNetwork  # noqa: E402

try:
    import core  # noqa: E402

    HAS_CORE = True
except Exception:  # pragma: no cover - 取决于是否编译了扩展
    core = None
    HAS_CORE = False


class EngineTests(unittest.TestCase):
    def test_slide_left(self):
        cases = [
            ((2, 2, 0, 0), ((4, 0, 0, 0), 4)),
            ((2, 2, 2, 2), ((4, 4, 0, 0), 8)),
            ((2, 0, 2, 4), ((4, 4, 0, 0), 4)),
            ((2, 0, 2, 0), ((4, 0, 0, 0), 4)),
            ((2, 0, 0, 2), ((4, 0, 0, 0), 4)),
            ((2, 2, 2, 0), ((4, 2, 0, 0), 4)),
            ((4, 4, 8, 8), ((8, 16, 0, 0), 24)),
            ((0, 0, 0, 0), ((0, 0, 0, 0), 0)),
        ]
        for row, expected in cases:
            self.assertEqual(_slide_left(row), expected, msg=str(row))

    def test_move_directions(self):
        board = Board([[2, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0], [4, 0, 0, 0]])
        up, reward, changed = board.move("up")
        self.assertTrue(changed)
        self.assertEqual(reward, 12)
        self.assertEqual(up.grid[0][0], 4)
        self.assertEqual(up.grid[1][0], 8)

        down, _, changed = board.move("down")
        self.assertTrue(changed)
        self.assertEqual(down.grid[2][0], 4)
        self.assertEqual(down.grid[3][0], 8)

        self.assertFalse(board.move("left")[2])
        right, _, changed = board.move("right")
        self.assertTrue(changed)
        self.assertEqual(right.grid[0][3], 2)


class AgentTests(unittest.TestCase):
    def test_best_move_is_legal(self):
        net = NTupleNetwork.for_tuple_len(5)
        board = Board([
            [2, 4, 8, 16],
            [4, 8, 16, 32],
            [2, 4, 8, 16],
            [4, 8, 16, 0],
        ])
        legal = [d for d in DIRECTIONS if board.move(d)[2]]
        best, value = get_best_move(board, net, depth=1)
        self.assertIn(best, legal)
        self.assertIsInstance(value, float)

    def test_depth_validation(self):
        net = NTupleNetwork.for_tuple_len(5)
        with self.assertRaises(ValueError):
            get_best_move(Board(), net, depth=0)


class ModelFormatTests(unittest.TestCase):
    def test_roundtrip_5tuple(self):
        weights = [np.zeros(16 ** len(p), dtype=np.float32) for p in PATTERNS_5]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m5.npz")
            model_io.save_model(path, weights, 5)

            loaded, tuple_len, patterns = model_io.load_model(path)
            self.assertEqual(tuple_len, 5)
            self.assertEqual(patterns, PATTERNS_5)
            self.assertEqual([len(w) for w in loaded], [len(w) for w in weights])

            net = NTupleNetwork.load(path)
            state = [0] * 16
            state[0], state[1] = 1, 2
            self.assertEqual(net.evaluate(state), 0.0)
            net.update(state, 4.0, 0.1)
            self.assertGreater(net.evaluate(state), 0.0)

            path2 = os.path.join(tmp, "m5_again.npz")
            net.save(path2)
            net2 = NTupleNetwork.load(path2)
            self.assertAlmostEqual(net2.evaluate(state), net.evaluate(state), places=5)

    def test_6tuple_model_io(self):
        pattern = PATTERNS_6[0]
        weights = [np.zeros(16 ** len(pattern), dtype=np.float32)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m6.npz")
            model_io.save_model(path, weights, 6, [pattern])
            loaded, tuple_len, patterns = model_io.load_model(path)
            self.assertEqual(tuple_len, 6)
            self.assertEqual(patterns, (pattern,))
            self.assertEqual(len(loaded[0]), 16 ** 6)

    def test_legacy_model_migration(self):
        weights = [np.zeros(16 ** len(p), dtype=np.float32) for p in PATTERNS_5]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy.npz")
            np.savez_compressed(path, **{f"w{i}": w for i, w in enumerate(weights)})
            loaded, tuple_len, patterns = model_io.load_model(path)
            self.assertEqual(tuple_len, 5)
            self.assertEqual(patterns, PATTERNS_5)
            self.assertEqual(len(loaded), 12)

    def test_save_model_is_atomic(self):
        weights = [np.zeros(16 ** len(p), dtype=np.float32) for p in PATTERNS_5]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.npz")
            model_io.save_model(path, weights, 5)

            weights[0][0] = 2.0
            model_io.save_model(path, weights, 5)

            loaded, tuple_len, _ = model_io.load_model(path)
            self.assertEqual(tuple_len, 5)
            self.assertEqual(loaded[0][0], 2.0)
            self.assertEqual(
                [name for name in os.listdir(tmp) if ".tmp-" in name], []
            )

    def test_episode_metadata_roundtrip(self):
        weights = [np.zeros(16 ** len(p), dtype=np.float32) for p in PATTERNS_5]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "episodes.npz")
            model_io.save_model(path, weights, 5, episodes=1234)
            self.assertEqual(model_io.load_episode_count(path), 1234)

            legacy = os.path.join(tmp, "legacy.npz")
            model_io.save_model(legacy, weights, 5)
            self.assertEqual(model_io.load_episode_count(legacy), 0)

    def test_orphan_temp_files_are_ignored(self):
        weights = [np.zeros(16 ** len(p), dtype=np.float32) for p in PATTERNS_5]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "latest.npz")
            model_io.save_model(path, weights, 5)
            with open(os.path.join(tmp, "latest.npz.tmp-1-2.npz"), "wb") as f:
                f.write(b"partial")

            self.assertEqual(model_io.list_models(tmp), [path])
            self.assertEqual(model_io.find_latest_model(tmp), path)

    def test_async_checkpointer(self):
        weights = [np.zeros(16 ** len(p), dtype=np.float32) for p in PATTERNS_5]
        weights[0][0] = 1.5
        with tempfile.TemporaryDirectory() as tmp:
            path1 = os.path.join(tmp, "a.npz")
            path2 = os.path.join(tmp, "b.npz")
            checkpointer = model_io.AsyncCheckpointer()
            checkpointer.submit(weights, (path1, path2, path1), 5, PATTERNS_5)
            checkpointer.close()

            self.assertTrue(os.path.exists(path1))
            self.assertTrue(os.path.exists(path2))
            loaded, tuple_len, patterns = model_io.load_model(path1)
            self.assertEqual(tuple_len, 5)
            self.assertEqual(patterns, PATTERNS_5)
            self.assertEqual(loaded[0][0], 1.5)

    def test_patterns_for(self):
        self.assertEqual(patterns_for(5), PATTERNS_5)
        self.assertEqual(patterns_for(6), PATTERNS_6)
        with self.assertRaises(ValueError):
            patterns_for(7)


@unittest.skipUnless(HAS_CORE, "core extension not built; run setup.py build_ext --inplace")
class CoreTests(unittest.TestCase):
    def test_patterns_match_python(self):
        self.assertEqual(core.get_patterns(5), [list(p) for p in PATTERNS_5])
        self.assertEqual(core.get_patterns(6), [list(p) for p in PATTERNS_6])

    def test_train_and_resume_changes_weights(self):
        core.init_powers(5)
        weights = core.get_empty_network(5)
        weights2, scores, _ = core.train_parallel(
            weights, 1, 0.001, 0.05, 0.25, 2
        )
        self.assertEqual(len(scores), 2)
        first = np.asarray(weights2[0])
        self.assertFalse(np.all(first == 0.0))

        weights3, scores2, _ = core.train_parallel(
            weights2, 1, 0.001, 0.05, 0.25, 2
        )
        self.assertEqual(len(scores2), 2)
        self.assertFalse(np.array_equal(np.asarray(weights3[0]), first))

    def test_rejects_wrong_table_size(self):
        core.init_powers(5)
        with self.assertRaises(Exception):
            core.train_parallel([[0.0] * 10 for _ in range(12)], 1, 0.001, 0.05, 0.25, 2)

    def test_trainer_roundtrip_and_trains(self):
        trainer = core.Trainer(5)
        self.assertEqual(trainer.table_sizes(), [16 ** len(p) for p in PATTERNS_5])

        scores, max_tiles = trainer.train(1, 0.001, 0.05, 0.25, 2)
        self.assertEqual(len(scores), 2)
        self.assertEqual(len(max_tiles), 2)

        arrays = trainer.get_weights_np()
        self.assertEqual(len(arrays), 12)
        self.assertTrue(any(np.any(a != 0.0) for a in arrays))

        trainer2 = core.Trainer(5)
        trainer2.set_weights_np(arrays)
        before = trainer2.get_weights_np()[0].copy()
        scores2, _ = trainer2.train(1, 0.001, 0.05, 0.25, 2)
        self.assertEqual(len(scores2), 2)
        self.assertFalse(np.array_equal(trainer2.get_weights_np()[0], before))

    def test_move_matches_python(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            grid = [
                [
                    0 if rng.random() < 0.4 else 2 ** int(rng.integers(1, 11))
                    for _ in range(4)
                ]
                for _ in range(4)
            ]
            board = Board(grid)
            flat = board.to_flat_log2()
            for i, direction in enumerate(DIRECTIONS):
                expected, expected_reward, expected_changed = board.move(direction)
                after, reward, changed = core.move(flat, i)
                self.assertEqual(changed, expected_changed)
                self.assertEqual(reward, expected_reward)
                self.assertEqual(tuple(after), expected.to_flat_log2())

    def test_searcher_matches_python(self):
        net = NTupleNetwork.for_tuple_len(5)
        rng = np.random.default_rng(0)
        for i, weights in enumerate(net.weights):
            net.weights[i] = rng.normal(0, 0.01, size=weights.shape).astype(np.float32)

        board = Board([
            [2, 4, 8, 16],
            [4, 8, 16, 32],
            [2, 4, 8, 16],
            [4, 8, 0, 0],
        ])
        searcher = Searcher(net)
        for depth in (1, 2, 3, 4, 5):
            py_dir, py_val = get_best_move(board, net, depth=depth)
            cpp_dir, cpp_val = searcher.best_move(board, depth=depth)
            self.assertEqual(cpp_dir, py_dir)
            self.assertAlmostEqual(cpp_val, py_val, places=5)

    def test_searcher_no_moves(self):
        net = NTupleNetwork.for_tuple_len(5)
        searcher = Searcher(net)
        board = Board([
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 4],
            [4, 2, 4, 2],
        ])
        self.assertEqual(searcher.best_move(board, 2), (None, -float("inf")))

    def test_evaluate_model(self):
        weights = core.Trainer(5).get_weights_np()
        scores, max_tiles = core.evaluate_model(
            weights, 5, [0.1, 0.25], games=2, depth=1, threads=2, seed=0
        )
        self.assertEqual(len(scores), 2)
        self.assertEqual([len(row) for row in scores], [2, 2])
        self.assertTrue(all(score >= 0 for row in scores for score in row))
        for row in max_tiles:
            for tile in row:
                self.assertGreaterEqual(tile, 2)
                self.assertEqual(tile & (tile - 1), 0)

        single_scores, single_tiles = core.evaluate_model(
            weights, 5, [0.1, 0.25], games=2, depth=1, threads=1, seed=0
        )
        self.assertEqual(scores, single_scores)
        self.assertEqual(max_tiles, single_tiles)

    def test_hogwild_trains(self):
        trainer = core.Trainer(5)
        scores, max_tiles = trainer.train_hogwild(1, 0.001, 0.05, 0.25, 2)
        self.assertEqual(len(scores), 2)
        self.assertEqual(len(max_tiles), 2)
        self.assertTrue(any(np.any(a != 0.0) for a in trainer.get_weights_np()))

    def test_hogwild_single_thread_matches_local(self):
        local = core.Trainer(5)
        hogwild = core.Trainer(5)
        local_scores, _ = local.train(2, 0.001, 0.05, 0.25, 1)
        hogwild_scores, _ = hogwild.train_hogwild(2, 0.001, 0.05, 0.25, 1)
        self.assertEqual(local_scores, hogwild_scores)
        for a, b in zip(local.get_weights_np(), hogwild.get_weights_np()):
            np.testing.assert_array_equal(a, b)

    def test_trainer_advances_rng_between_batches(self):
        trainer = core.Trainer(5)
        first, _ = trainer.train(2, 0.0, 0.1, 0.1, 1)
        second, _ = trainer.train(2, 0.0, 0.1, 0.1, 1)
        self.assertNotEqual(first, second)

    def test_trainer_seed_is_reproducible(self):
        first = core.Trainer(5, 123)
        second = core.Trainer(5, 123)
        self.assertEqual(
            first.train(2, 0.001, 0.1, 0.1, 1),
            second.train(2, 0.001, 0.1, 0.1, 1),
        )

    def test_train_max_tiles_are_actual_tiles(self):
        _, max_tiles = core.Trainer(5).train(1, 0.001, 0.1, 0.1, 1)
        for tile in max_tiles:
            self.assertGreaterEqual(tile, 2)
            self.assertEqual(tile & (tile - 1), 0)

    def test_custom_patterns_rejected_by_cpp_searcher(self):
        custom = tuple(tuple(reversed(p)) for p in PATTERNS_5)
        net = NTupleNetwork(custom)
        with self.assertRaises(RuntimeError):
            Searcher(net)


if __name__ == "__main__":
    unittest.main()

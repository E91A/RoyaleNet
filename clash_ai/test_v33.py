"""CPU smoke tests for the published v3.3 simulator policy."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from .obs_extractor import C_BOARD, COLS, F_ENT, F_GLOBAL, F_HAND, N_ENT, ROWS, TILES
from .royalenet_v33 import HISTORY, load_v33

MODELS = Path(__file__).resolve().parents[1] / "models" / "royalenet"
CHECKPOINT = MODELS / "royalenet_hog26_v33.pt"
SHA256 = "bac263fb5a5127b52922d6637e208e815d3d2074df06adeba65664a5a6904a74"


class TestRoyaleNetV33(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(2, threads))
        if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Unexpected v3.3 checkpoint checksum")
        cls.net, cls.catalog, cls.metadata = load_v33(CHECKPOINT)

    def test_release(self):
        self.assertEqual(self.metadata["version"], "3.3")
        self.assertEqual(self.metadata["update"], 102)
        self.assertEqual(sum(p.numel() for p in self.net.parameters()), 2_795_783)
        self.assertIn("HogRider", self.catalog.stats_by_name)
        self.assertFalse(self.net.training)
        with self.assertRaisesRegex(ValueError, "3.3"):
            load_v33(MODELS / "royalenet_hog26_v2.pt")

    def test_public_inputs_and_legal_actions(self):
        # One battle must wait. In the other, only hand slot 2 and tile 37 are legal.
        columns = {key: slice(8 * i, 8 * (i + 1)) for i, key in enumerate([*HISTORY, "enemy_seen"])}
        arena = SimpleNamespace(
            count=2,
            vocabulary=self.net.vocab,
            schema=SimpleNamespace(header=columns),
            observations=np.zeros((2, 2, 48), dtype=np.int32),
            masks=np.zeros((2, 2, 1 + 4 * TILES), dtype=bool),
        )
        arena.observations[:, :, columns["enemy_seen"]] = -1
        arena.observations[:, :, columns["enemy_play_card"]] = -1
        hog = self.net.vocab.index("HogRider")
        for key in ("enemy_play_card", "enemy_seen"):
            arena.observations[1, 0, columns[key]][0] = hog
        arena.observations[1, 0, columns["enemy_play_kind"]][0] = 1
        arena.masks[0, 1, 0] = True
        arena.masks[1, 0, 1 + 2 * TILES + 37] = True
        rows, seats = np.arange(2), np.array([1, 0])
        legal = arena.masks[rows, seats]
        tiles = legal[:, 1:].reshape(2, 4, TILES)
        extractor = Mock()
        extractor.extract.return_value = {
            "board": np.zeros((2, C_BOARD, ROWS, COLS), np.float32),
            "entities": np.zeros((2, N_ENT, F_ENT), np.float32),
            "entity_ids": np.zeros((2, N_ENT), np.int64),
            "entity_mask": np.zeros((2, N_ENT), bool),
            "hand_feats": np.zeros((2, 5, F_HAND), np.float32),
            "hand_ids": np.zeros((2, 5), np.int64),
            "globals": np.zeros((2, F_GLOBAL), np.float32),
            "slot_mask": np.column_stack((legal[:, 0], tiles.any(axis=2))),
            "tile_masks": tiles,
        }
        hidden = self.net.base.initial_state(2)
        actions, forecast, updated = self.net.predict(arena, extractor, seats, hidden)
        args, kwargs = extractor.extract.call_args
        np.testing.assert_array_equal(args[0], arena.observations[rows, seats])
        np.testing.assert_array_equal(args[1], legal)
        self.assertEqual(kwargs, {"compute_priv": False, "compute_potentials": False})
        self.assertEqual(actions.tolist(), [0, 1 + 2 * TILES + 37])
        self.assertEqual(forecast.shape, (2, len(self.net.vocab)))
        self.assertTrue(torch.isfinite(forecast).all())
        torch.testing.assert_close(forecast.exp().sum(1), torch.ones(2))
        self.assertEqual(updated.shape, hidden.shape)
        self.assertTrue(torch.isfinite(updated).all())
        self.assertFalse(torch.equal(updated, hidden))
        arena.vocabulary = list(reversed(self.net.vocab))
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.net.predict(arena, extractor, seats, updated)


if __name__ == "__main__":
    unittest.main()

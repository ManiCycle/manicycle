"""Tests for ACT chunk execution, temporal ensembling, and perception frame transforms."""

from __future__ import annotations

import unittest
import numpy as np

from manicycle.perception.foundationpose import camera_to_world_pose, normalize_se3
from manicycle.policy.chunks import ACTActionBuffer, ACTChunkCursor, TemporalEnsembleBuffer


class PolicyChunksTest(unittest.TestCase):
    def test_chunk_cursor_temporal_blending(self) -> None:
        cursor = ACTChunkCursor(n_action_steps=4, query_dt_s=0.05, temporal_agg_decay=0.01)
        chunk0 = np.full((64, 8), 1.0)
        chunk1 = np.full((64, 8), 3.0)

        cursor.add(0, 0.0, chunk0)
        act0, meta0 = cursor.sample(0.0)
        np.testing.assert_allclose(act0, 1.0)
        self.assertEqual(meta0["request_ids"], [0])

        # Advance to step 4 (t = 0.20s) with a new chunk; both chunks overlap and blend.
        cursor.add(1, 0.20, chunk1)
        act4, meta4 = cursor.sample(0.20)
        self.assertEqual(meta4["request_ids"], [0, 1])
        self.assertAlmostEqual(sum(meta4["weights"]), 1.0)
        self.assertTrue(1.0 < act4[0] < 3.0)

    def test_temporal_ensemble_buffer_so101_window(self) -> None:
        buf = TemporalEnsembleBuffer(window=40, decay=0.0)
        for step in range(45):
            chunk = np.full((64, 6), float(step))
            action, meta = buf.push_and_sample(chunk)
        # At step 44, window=40 averages steps 5..44 -> mean = 24.5
        self.assertEqual(len(meta["request_ids"]), 40)
        np.testing.assert_allclose(action, 24.5)

    def test_action_buffer_rejects_stale_chunk(self) -> None:
        buf = ACTActionBuffer(query_dt_s=0.05, max_age_s=0.2)
        buf.add(0, 1.0, np.zeros((16, 8)))
        with self.assertRaises(ValueError):
            buf.sample(1.5)

    def test_se3_normalization_and_world_transform(self) -> None:
        theta = np.deg2rad(30.0)
        T_wc = np.eye(4)
        T_wc[:3, :3] = [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]]
        T_wc[:3, 3] = [0.5, -0.2, 0.8]
        T_co = np.eye(4)
        T_co[:3, 3] = [0.1, 0.0, 0.2]

        T_wo = camera_to_world_pose(T_wc, T_co)
        np.testing.assert_allclose(T_wo[:3, :3].T @ T_wo[:3, :3], np.eye(3), atol=1e-7)
        np.testing.assert_allclose(np.linalg.det(T_wo[:3, :3]), 1.0, atol=1e-7)
        np.testing.assert_allclose(T_wo[:3, 3], T_wc[:3, :3] @ T_co[:3, 3] + T_wc[:3, 3], atol=1e-7)

        noisy = T_wo.copy()
        noisy[:3, :3] += 1e-3 * np.eye(3)
        clean = normalize_se3(noisy)
        np.testing.assert_allclose(clean[:3, :3].T @ clean[:3, :3], np.eye(3), atol=1e-7)


if __name__ == "__main__":
    unittest.main()

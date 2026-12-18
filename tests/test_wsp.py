"""Tests for Weight-Space Programming (WSP) action-head editing."""

from __future__ import annotations

import unittest
import numpy as np

from manicycle.wsp.editor import (
    fit_action_head_edit,
    fit_single_row_edit,
    verify_linear_replay,
)


class WeightSpaceProgrammingTest(unittest.TestCase):
    def test_single_row_edit_shifts_failure_and_preserves_guards(self) -> None:
        rng = np.random.default_rng(7)
        hidden_dim = 16
        # Guard activations span dims 0..7; failure activations have a distinct component on dim 12.
        guard_h = np.zeros((80, hidden_dim))
        guard_h[:, :8] = rng.normal(0.0, 1.0, size=(80, 8))
        guard_a = rng.uniform(0.008, 0.014, size=80)

        fit_h = np.zeros((30, hidden_dim))
        fit_h[:, :8] = rng.normal(0.0, 0.5, size=(30, 8))
        fit_h[:, 12] = 2.5 + rng.normal(0.0, 0.1, size=30)
        fit_a = np.full(30, 0.015)

        held_h = np.zeros((15, hidden_dim))
        held_h[:, :8] = rng.normal(0.0, 0.5, size=(15, 8))
        held_h[:, 12] = 2.5 + rng.normal(0.0, 0.1, size=15)
        held_a = np.full(15, 0.015)

        edit = fit_single_row_edit(
            row=7,
            fit_features=fit_h,
            fit_actions=fit_a,
            guard_features=guard_h,
            guard_actions=guard_a,
            target_value=0.038,
            held_features=held_h,
            held_actions=held_a,
            ridge=0.01,
            max_guard_change=0.002,
            action_bounds=(0.0, 0.050),
            crossing_thresholds=(0.024, 0.032),
        )
        self.assertTrue(edit.passed, msg=edit.reason)
        self.assertGreater(edit.target_effect_summary["median_eval_after"], 0.032)
        self.assertLessEqual(edit.target_effect_summary["max_guard_change"], 0.002)

        # Verify linear replay on simulated action_head weights
        action_dim = 16
        w0 = rng.normal(0.0, 0.1, size=(action_dim, hidden_dim))
        b0 = rng.normal(0.0, 0.05, size=(action_dim,))
        action_std = np.full(action_dim, 0.02)

        dw_norm, db_norm = edit.normalized_deltas(action_std)
        w1 = w0.copy()
        b1 = b0.copy()
        w1[7] += dw_norm[0]
        b1[7] += db_norm[0]

        replay = verify_linear_replay(w0, b0, w1, b1, action_std, edit, fit_h, guard_h)
        self.assertTrue(replay.passed)
        self.assertLess(replay.max_prediction_error, 1e-10)
        self.assertLessEqual(replay.max_guard_change, 0.002)

    def test_multi_row_action_head_edit_reduces_validation_error(self) -> None:
        rng = np.random.default_rng(11)
        hidden_dim = 12
        action_dim = 8

        guard_h = rng.normal(0.0, 0.3, size=(60, hidden_dim))
        fit_h = rng.normal(0.0, 0.3, size=(40, hidden_dim))
        fit_h[:, -2:] += 2.0
        val_h = rng.normal(0.0, 0.3, size=(20, hidden_dim))
        val_h[:, -2:] += 2.0

        true_delta = np.zeros((hidden_dim, action_dim))
        true_delta[-2, 0] = 0.02
        true_delta[-1, 7] = 0.008

        base_fit = np.zeros((40, action_dim))
        target_fit = (fit_h - guard_h.mean(0)) @ true_delta
        base_val = np.zeros((20, action_dim))
        target_val = (val_h - guard_h.mean(0)) @ true_delta

        edit = fit_action_head_edit(
            fit_features=fit_h,
            fit_base_actions=base_fit,
            fit_target_actions=target_fit,
            guard_features=guard_h,
            val_features=val_h,
            val_base_actions=base_val,
            val_target_actions=target_val,
            max_step_change=[0.06] * 7 + [0.02],
        )
        self.assertTrue(edit.passed)
        self.assertIn(0, edit.target_effect_summary["edited_rows"])
        self.assertIn(7, edit.target_effect_summary["edited_rows"])


if __name__ == "__main__":
    unittest.main()

"""Tests for digital twin clearance screening, xArm G2 gripper control, and SO-101 physical guard."""

from __future__ import annotations

import unittest
import numpy as np

from hardware.so101.guard import HardwareGuard
from hardware.xarm.gripper import BinaryG2Control, HANDOVER_G2
from hardware.xarm.handover import edit_handover_gripper_head, screen_handover_trajectories
from manicycle.twin.screening import BoxObstacle


class TwinAndHardwareTest(unittest.TestCase):
    def test_bimanual_digital_twin_clearance(self) -> None:
        t = np.linspace(0.0, 1.0, 10)
        left_safe = np.stack([np.full_like(t, -0.20), t * 0.1, np.full_like(t, 0.25)], axis=-1)
        right_safe = np.stack([np.full_like(t, 0.20), t * 0.1, np.full_like(t, 0.25)], axis=-1)
        cam_obs = BoxObstacle("overhead_cam", (-0.1, 0.4, 0.4), (0.1, 0.6, 0.6))

        ok = screen_handover_trajectories(left_safe, right_safe, table_z_m=0.0, obstacles=[cam_obs])
        self.assertTrue(ok.passed)
        self.assertGreater(ok.min_inter_arm_clearance_m, 0.05)

        # Colliding arms near centerline
        right_close = np.stack([np.full_like(t, -0.15), t * 0.1, np.full_like(t, 0.25)], axis=-1)
        bad = screen_handover_trajectories(left_safe, right_close, table_z_m=0.0, obstacles=[cam_obs])
        self.assertFalse(bad.passed)
        self.assertTrue(any("inter_arm_clearance" in v for v in bad.violations))

        # Tabletop collision
        left_low = left_safe.copy()
        left_low[:, 2] = 0.02
        low_report = screen_handover_trajectories(left_low, right_safe, table_z_m=0.0)
        self.assertFalse(low_report.passed)
        self.assertTrue(any("table_clearance" in v for v in low_report.violations))

    def test_xarm_binary_g2_hysteresis(self) -> None:
        ctrl = BinaryG2Control(HANDOVER_G2)
        action = np.zeros(16)
        action[7] = 0.020   # <= close_threshold (0.024) -> close
        action[15] = 0.036  # open
        target, closed = ctrl.propose(action)
        self.assertTrue(bool(closed[0]))
        self.assertFalse(bool(closed[1]))
        self.assertAlmostEqual(target[7], HANDOVER_G2.closed_m)
        self.assertAlmostEqual(target[15], HANDOVER_G2.open_m)

    def test_handover_wsp_wrapper(self) -> None:
        rng = np.random.default_rng(3)
        guard_h = np.zeros((40, 8))
        guard_h[:, :4] = rng.normal(0.0, 1.0, size=(40, 4))
        guard_w = np.full(40, 0.010)
        fit_h = np.zeros((20, 8))
        fit_h[:, 6] = 2.0 + rng.normal(0.0, 0.05, size=20)
        fit_w = np.full(20, 0.014)

        res = edit_handover_gripper_head(fit_h, fit_w, guard_h, guard_w, giver_side="left")
        self.assertTrue(res.passed, msg=res.reason)
        self.assertEqual(res.rows, (7,))

    def test_so101_physical_guard(self) -> None:
        guard = HardwareGuard()
        guard.check_action(np.array([0.0, 10.0, -20.0, 5.0, 0.0, 50.0]))
        guard.check_currents({"shoulder_pan": 50.0, "gripper": 20.0})
        with self.assertRaises(ValueError):
            guard.check_action(np.array([0.0, 10.0, -20.0, 5.0, 0.0, 150.0]))
        with self.assertRaises(RuntimeError):
            guard.check_currents({"gripper": 85.0})


if __name__ == "__main__":
    unittest.main()

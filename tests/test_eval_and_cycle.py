"""Tests for demo admission, DAgger aggregation, paired evaluation, and cycle orchestration."""

from __future__ import annotations

import unittest
import numpy as np

from manicycle.agent.cycle import ManiCycleOrchestrator, TaskSpec
from manicycle.data.dataset import (
    TrajectoryRecord,
    admit_demonstrations,
    aggregate_corrective_demos,
    compute_normalization_stats,
    sample_action_chunk,
    split_by_group,
)
from manicycle.eval.protocol import RolloutResult, compare_paired_rollouts


def _make_episode(ep_id: str, group_id: str, *, success: bool = True, steps: int = 20, gap_at: int | None = None) -> TrajectoryRecord:
    times = np.arange(steps, dtype=np.float64) * 0.05
    if gap_at is not None:
        times[gap_at:] += 1.0
    return TrajectoryRecord(
        episode_id=ep_id,
        group_id=group_id,
        states=np.ones((steps, 8), dtype=np.float32),
        actions=np.ones((steps, 8), dtype=np.float32) * 0.5,
        timestamps_s=times,
        task_success=success,
    )


class EvalAndCycleTest(unittest.TestCase):
    def test_admission_and_dagger_aggregation(self) -> None:
        batch0 = [
            _make_episode("e0", "g0", success=True),
            _make_episode("e1", "g1", success=False),
            _make_episode("e2", "g2", success=True, gap_at=10),  # fails Q(tau)
        ]
        d0 = admit_demonstrations(batch0, max_allowed_gap_s=0.5)
        self.assertEqual([e.episode_id for e in d0], ["e0"])

        corr = [_make_episode("e3", "g3", success=True), _make_episode("e0", "g0", success=True)]
        d1 = aggregate_corrective_demos(d0, corr)
        self.assertEqual([e.episode_id for e in d1], ["e0", "e3"])

    def test_grouped_split_and_chunk_boundary_masking(self) -> None:
        eps = [_make_episode(f"e{i}", f"g{i // 2}") for i in range(8)]
        train, val = split_by_group(eps, val_fraction=0.25, seed=0)
        self.assertTrue(train and val)
        self.assertTrue({e.group_id for e in train}.isdisjoint({e.group_id for e in val}))

        stats = compute_normalization_stats(train)
        gapped = _make_episode("gap", "gx", steps=20, gap_at=8)
        _, _, is_pad = sample_action_chunk(gapped, start_index=5, chunk_size=10, stats=stats, max_gap_s=0.25)
        # Valid offsets from t=5 before gap at step 7->8 are 5, 6, 7 (3 valid steps)
        self.assertEqual(int((~is_pad).sum()), 3)

    def test_paired_delta_s_and_orchestrator_round(self) -> None:
        parent = [
            RolloutResult(0, "p", True, 600),
            RolloutResult(1, "p", False, 600),
            RolloutResult(2, "p", False, 600),
            RolloutResult(3, "p", True, 600, assisted_completion=False),
        ]
        cand = [
            RolloutResult(0, "c", True, 600),
            RolloutResult(1, "c", True, 600),   # 0 -> 1
            RolloutResult(2, "c", True, 600),   # 0 -> 1
            RolloutResult(3, "c", False, 600, assisted_completion=True),  # 1 -> 0 (assisted tracked separately)
        ]
        comp = compare_paired_rollouts(parent, cand)
        self.assertEqual(comp.repaired, 2)
        self.assertEqual(comp.regressed, 1)
        self.assertEqual(comp.net_gain, 1)
        self.assertAlmostEqual(comp.delta_success, 0.25)
        self.assertEqual(comp.assisted_candidate, 1)

        task = TaskSpec(name="demo", goal="place object", start_ids_dev=(0, 1, 2, 3))
        orch = ManiCycleOrchestrator(task)
        self.assertTrue(orch.check_teacher_readiness([_make_episode("p0", "g0", success=True)], resets_passed=True))
        self.assertFalse(orch.check_teacher_readiness([_make_episode("p0", "g0", success=True)], resets_passed=False))

        diag = orch.diagnose_rollouts(parent, repeatable_action_error=True)
        proposal = orch.propose_update(diag)
        self.assertEqual(proposal.route, "wsp")

        decision = orch.finalize_round(1, "parent.pt", parent, {"wsp_cand.pt": cand})
        self.assertEqual(decision.promoted_checkpoint, "wsp_cand.pt")


if __name__ == "__main__":
    unittest.main()

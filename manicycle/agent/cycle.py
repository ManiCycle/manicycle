"""Reference autonomous ManiCycle orchestration interface.

This module defines the clean state machine and interfaces used by a coding agent
to run ManiCycle end-to-end:
  1. Screen task and reset programs in the digital twin.
  2. Verify teacher success (> 20%) and reset postcondition, then collect D_0.
  3. Train the initial ACT policy.
  4. Run closed-loop deployment trials, diagnose failures against nearby successes,
     and choose between DAgger corrective fine-tuning, weight-space programming,
     or retaining the parent.
  5. Evaluate candidate checkpoints on paired development starts and promote
     only improving candidates into the next round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

from manicycle.data.dataset import TrajectoryRecord, admit_demonstrations, aggregate_corrective_demos
from manicycle.eval.protocol import (
    PairedComparison,
    RolloutResult,
    compare_paired_rollouts,
    select_best_candidate,
)


@dataclass(frozen=True)
class TaskSpec:
    """Task specification: goal g, start distribution, completion predicate, and reset rule."""

    name: str
    goal: str
    start_ids_dev: tuple[int | str, ...]
    start_ids_test: tuple[int | str, ...] = ()
    reset_postcondition: str = "object_in_start_region"
    min_teacher_success_rate: float = 0.20


@dataclass(frozen=True)
class RolloutDiagnosis:
    """Structured diagnosis comparing failed rollouts with nearby successful rollouts."""

    failed_start_ids: tuple[int | str, ...]
    guard_start_ids: tuple[int | str, ...]
    first_deviation_stage: str
    repeatable_action_error: bool
    unfamiliar_start_pose: bool
    notes: str = ""


@dataclass(frozen=True)
class UpdateProposal:
    """Policy-improvement route selected by the agent for the current round."""

    route: Literal["wsp", "dagger", "both", "retain"]
    target_start_ids: tuple[int | str, ...] = ()
    target_action_rows: tuple[int, ...] = ()
    rationale: str = ""


@dataclass(frozen=True)
class CycleDecision:
    """Recorded promotion decision at the end of a ManiCycle update round."""

    round_index: int
    parent_checkpoint: str
    promoted_checkpoint: str
    promoted_route: str
    comparisons: dict[str, PairedComparison] = field(default_factory=dict)


class ManiCycleOrchestrator:
    """Minimal reference controller for ManiCycle's multi-round policy improvement loop."""

    def __init__(self, task: TaskSpec) -> None:
        self.task = task
        self.dataset: list[TrajectoryRecord] = []
        self.history: list[CycleDecision] = []

    def check_teacher_readiness(self, pilot_rollouts: Sequence[TrajectoryRecord], resets_passed: bool) -> bool:
        """Verify teacher exceeds minimum success rate and passes reset checks before batch collection."""
        if not pilot_rollouts or not resets_passed:
            return False
        success_rate = sum(int(r.task_success) for r in pilot_rollouts) / len(pilot_rollouts)
        return success_rate > self.task.min_teacher_success_rate

    def bootstrap_dataset(self, initial_batch: Sequence[TrajectoryRecord]) -> list[TrajectoryRecord]:
        """Admit verified initial demonstrations D_0."""
        self.dataset = admit_demonstrations(initial_batch)
        return list(self.dataset)

    def diagnose_rollouts(
        self,
        rollouts: Sequence[RolloutResult],
        *,
        repeatable_action_error: bool = False,
        unfamiliar_start_pose: bool = False,
        first_deviation_stage: str = "grasp",
    ) -> RolloutDiagnosis:
        """Partition rollouts into failure cases and successful guard cases."""
        failed = tuple(r.start_id for r in rollouts if not r.unaided_success)
        guards = tuple(r.start_id for r in rollouts if r.unaided_success)
        return RolloutDiagnosis(
            failed_start_ids=failed,
            guard_start_ids=guards,
            first_deviation_stage=first_deviation_stage,
            repeatable_action_error=repeatable_action_error,
            unfamiliar_start_pose=unfamiliar_start_pose,
        )

    def propose_update(self, diagnosis: RolloutDiagnosis) -> UpdateProposal:
        """Choose WSP, DAgger, both, or retain based on rollout evidence."""
        if not diagnosis.failed_start_ids:
            return UpdateProposal(route="retain", rationale="No development failures remaining.")
        if diagnosis.repeatable_action_error and diagnosis.unfamiliar_start_pose:
            return UpdateProposal(
                route="both",
                target_start_ids=diagnosis.failed_start_ids,
                rationale="Failures show both unfamiliar starts and a repeatable action error.",
            )
        if diagnosis.repeatable_action_error and diagnosis.guard_start_ids:
            return UpdateProposal(
                route="wsp",
                target_start_ids=diagnosis.failed_start_ids,
                rationale="Repeatable action error with successful guard rollouts favors WSP.",
            )
        return UpdateProposal(
            route="dagger",
            target_start_ids=diagnosis.failed_start_ids,
            rationale="Unfamiliar failure starts favor targeted teacher demonstration collection.",
        )

    def incorporate_corrective_demos(self, corrective_batch: Sequence[TrajectoryRecord]) -> list[TrajectoryRecord]:
        """Update dataset D_{r+1} with verified corrective demonstrations."""
        self.dataset = aggregate_corrective_demos(self.dataset, corrective_batch)
        return list(self.dataset)

    def finalize_round(
        self,
        round_index: int,
        parent_checkpoint: str,
        parent_rollouts: Sequence[RolloutResult],
        candidate_rollouts: Mapping[str, Sequence[RolloutResult]],
        *,
        min_net_gain: int = 1,
        max_regressions: int | None = None,
    ) -> CycleDecision:
        """Compare all candidates against the frozen parent on development starts."""
        comparisons = {
            name: compare_paired_rollouts(parent_rollouts, rollouts)
            for name, rollouts in candidate_rollouts.items()
        }
        winner = select_best_candidate(
            comparisons,
            min_net_gain=min_net_gain,
            max_regressions=max_regressions,
        )
        decision = CycleDecision(
            round_index=round_index,
            parent_checkpoint=parent_checkpoint,
            promoted_checkpoint=winner if winner is not None else parent_checkpoint,
            promoted_route=winner if winner is not None else "retain_parent",
            comparisons=comparisons,
        )
        self.history.append(decision)
        return decision

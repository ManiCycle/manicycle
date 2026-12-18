"""ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing."""

from manicycle.agent.cycle import (
    CycleDecision,
    ManiCycleOrchestrator,
    RolloutDiagnosis,
    TaskSpec,
    UpdateProposal,
)
from manicycle.data.dataset import (
    TrajectoryRecord,
    admit_demonstrations,
    aggregate_corrective_demos,
    split_by_group,
)
from manicycle.eval.protocol import (
    PairedComparison,
    RolloutResult,
    compare_paired_rollouts,
    should_promote_candidate,
)
from manicycle.wsp.editor import (
    HeadEditResult,
    ReplayCheckResult,
    fit_action_head_edit,
    fit_single_row_edit,
    verify_linear_replay,
)

__all__ = [
    "CycleDecision",
    "HeadEditResult",
    "ManiCycleOrchestrator",
    "PairedComparison",
    "ReplayCheckResult",
    "RolloutDiagnosis",
    "RolloutResult",
    "TaskSpec",
    "TrajectoryRecord",
    "UpdateProposal",
    "admit_demonstrations",
    "aggregate_corrective_demos",
    "compare_paired_rollouts",
    "fit_action_head_edit",
    "fit_single_row_edit",
    "should_promote_candidate",
    "split_by_group",
    "verify_linear_replay",
]

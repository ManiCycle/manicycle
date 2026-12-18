"""Deployment evaluation, paired comparison, and candidate promotion."""

from manicycle.eval.protocol import (
    PairedComparison,
    RolloutResult,
    compare_paired_rollouts,
    select_best_candidate,
    should_promote_candidate,
)

__all__ = [
    "PairedComparison",
    "RolloutResult",
    "compare_paired_rollouts",
    "select_best_candidate",
    "should_promote_candidate",
]

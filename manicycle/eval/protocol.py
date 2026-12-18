"""Deployment verification, paired comparison, and candidate promotion criteria."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RolloutResult:
    """Recorded outcome of a single closed-loop rollout."""

    start_id: str | int
    checkpoint_id: str
    unaided_success: bool
    steps: int
    first_success_step: int | None = None
    assisted_completion: bool = False
    reset_verified: bool = True
    failure_stage: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PairedComparison:
    """Paired candidate-vs-parent comparison on N matched starts.

    Delta S = (1 / N) * sum_i (y_i^c - y_i^p) = (n_{0->1} - n_{1->0}) / N
    where y_i in {0, 1} denotes unaided success (assisted completions are tracked separately).
    """

    num_pairs: int
    parent_successes: int
    candidate_successes: int
    repaired: int          # n_{0->1}
    regressed: int         # n_{1->0}
    assisted_parent: int
    assisted_candidate: int

    @property
    def parent_rate(self) -> float:
        return self.parent_successes / self.num_pairs if self.num_pairs else 0.0

    @property
    def candidate_rate(self) -> float:
        return self.candidate_successes / self.num_pairs if self.num_pairs else 0.0

    @property
    def net_gain(self) -> int:
        return self.repaired - self.regressed

    @property
    def delta_success(self) -> float:
        return self.net_gain / self.num_pairs if self.num_pairs else 0.0

    def to_dict(self) -> dict:
        return {
            "num_pairs": self.num_pairs,
            "parent_successes": self.parent_successes,
            "candidate_successes": self.candidate_successes,
            "parent_rate": round(self.parent_rate, 6),
            "candidate_rate": round(self.candidate_rate, 6),
            "repaired_0_to_1": self.repaired,
            "regressed_1_to_0": self.regressed,
            "net_gain": self.net_gain,
            "delta_s": round(self.delta_success, 6),
            "assisted_parent": self.assisted_parent,
            "assisted_candidate": self.assisted_candidate,
        }


def compare_paired_rollouts(
    parent_rollouts: Sequence[RolloutResult],
    candidate_rollouts: Sequence[RolloutResult],
) -> PairedComparison:
    """Match rollouts by `start_id` and compute paired improvement statistics."""
    parent_by_id = {r.start_id: r for r in parent_rollouts}
    cand_by_id = {r.start_id: r for r in candidate_rollouts}
    shared_ids = sorted(parent_by_id.keys() & cand_by_id.keys(), key=str)
    if not shared_ids:
        raise ValueError("No overlapping start_ids between parent and candidate rollouts")

    repaired = 0
    regressed = 0
    p_wins = 0
    c_wins = 0
    p_assisted = 0
    c_assisted = 0
    for sid in shared_ids:
        p = parent_by_id[sid]
        c = cand_by_id[sid]
        yp = int(bool(p.unaided_success))
        yc = int(bool(c.unaided_success))
        p_wins += yp
        c_wins += yc
        if yp == 0 and yc == 1:
            repaired += 1
        elif yp == 1 and yc == 0:
            regressed += 1
        p_assisted += int(bool(p.assisted_completion))
        c_assisted += int(bool(c.assisted_completion))

    return PairedComparison(
        num_pairs=len(shared_ids),
        parent_successes=p_wins,
        candidate_successes=c_wins,
        repaired=repaired,
        regressed=regressed,
        assisted_parent=p_assisted,
        assisted_candidate=c_assisted,
    )


def should_promote_candidate(
    comparison: PairedComparison,
    *,
    min_net_gain: int = 1,
    max_regressions: int | None = None,
) -> bool:
    """Apply development-set acceptance criterion before promoting a candidate to next parent."""
    if comparison.net_gain < min_net_gain:
        return False
    if max_regressions is not None and comparison.regressed > max_regressions:
        return False
    return True


def select_best_candidate(
    comparisons: Mapping[str, PairedComparison],
    *,
    min_net_gain: int = 1,
    max_regressions: int | None = None,
) -> str | None:
    """Select the candidate with the largest positive net gain on development starts, or None to retain parent."""
    eligible = [
        (name, comp)
        for name, comp in comparisons.items()
        if should_promote_candidate(comp, min_net_gain=min_net_gain, max_regressions=max_regressions)
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda item: (item[1].net_gain, -item[1].regressed, item[1].candidate_rate), reverse=True)
    return eligible[0][0]

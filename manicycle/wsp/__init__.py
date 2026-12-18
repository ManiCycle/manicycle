"""Weight-Space Programming (WSP) for ACT action-head editing."""

from manicycle.wsp.editor import (
    HeadEditResult,
    ReplayCheckResult,
    apply_edit_to_checkpoint,
    apply_edit_to_state_dict,
    fit_action_head_edit,
    fit_single_row_edit,
    verify_linear_replay,
)

__all__ = [
    "HeadEditResult",
    "ReplayCheckResult",
    "apply_edit_to_checkpoint",
    "apply_edit_to_state_dict",
    "fit_action_head_edit",
    "fit_single_row_edit",
    "verify_linear_replay",
]

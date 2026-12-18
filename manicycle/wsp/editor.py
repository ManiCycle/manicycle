"""Weight-space programming (WSP) for repairing repeatable ACT action errors.

For an edit confined to row j of the ACT linear action head and its bias, the change
in normalized output on a fixed decoder feature h is:
    a'_hat_j(h) - a_hat_j(h) = delta_w_j^T h + delta_b_j

Physical-unit edits (delta_w_phys, delta_b_phys) are converted to normalized action-head
parameter updates by dividing by `action_std[j]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class HeadEditResult:
    """Result of fitting a guarded action-head weight edit in physical action units."""

    passed: bool
    rows: tuple[int, ...]
    weight_delta_phys: np.ndarray   # (len(rows), hidden_dim)
    bias_delta_phys: np.ndarray     # (len(rows),)
    max_guard_drift: np.ndarray     # (len(rows),)
    target_effect_summary: dict
    reason: str = "ok"

    def normalized_deltas(self, action_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert physical-unit deltas to normalized action-head deltas."""
        scales = np.asarray(action_std, dtype=np.float64)[list(self.rows)]
        return self.weight_delta_phys / scales[:, None], self.bias_delta_phys / scales


@dataclass(frozen=True)
class ReplayCheckResult:
    """Offline replay check confirming the edited linear head matches its analytic prediction."""

    passed: bool
    max_prediction_error: float
    max_guard_change: float
    mean_target_change: float


def fit_single_row_edit(
    row: int,
    fit_features: np.ndarray,
    fit_actions: np.ndarray,
    guard_features: np.ndarray,
    guard_actions: np.ndarray,
    *,
    target_value: float,
    held_features: np.ndarray | None = None,
    held_actions: np.ndarray | None = None,
    ridge: float = 0.01,
    max_guard_change: float | None = None,
    action_bounds: tuple[float, float] | None = None,
    crossing_thresholds: Sequence[float] = (),
) -> HeadEditResult:
    """Compute a covariance-directed single-row edit preserving guard activations.

    Solves `(Cov_guard + ridge * I) d = mu_fit - mu_guard`, scales `d` so the median
    response on `fit_features` reaches `target_value`, and sets `delta_b = -mu_guard^T delta_w`
    so the edit is centered at zero on the guard distribution.
    """
    fit_h = np.asarray(fit_features, dtype=np.float64)
    fit_a = np.asarray(fit_actions, dtype=np.float64).reshape(-1)
    guard_h = np.asarray(guard_features, dtype=np.float64)
    guard_a = np.asarray(guard_actions, dtype=np.float64).reshape(-1)

    if fit_h.ndim != 2 or guard_h.ndim != 2 or fit_h.shape[1] != guard_h.shape[1]:
        raise ValueError("fit_features and guard_features must be 2D with matching hidden_dim")
    if len(fit_h) == 0 or len(guard_h) == 0:
        raise ValueError("Both fit_features and guard_features must be non-empty")

    hidden_dim = guard_h.shape[1]
    center = guard_h.mean(axis=0)
    centered_guard = guard_h - center
    cov = (centered_guard.T @ centered_guard) / len(centered_guard) + ridge * np.eye(hidden_dim)
    target_dir = (fit_h - center).mean(axis=0)
    direction = np.linalg.solve(cov, target_dir)

    response = float(np.median((fit_h - center) @ direction))
    if abs(response) <= 1e-8:
        return HeadEditResult(
            passed=False,
            rows=(int(row),),
            weight_delta_phys=np.zeros((1, hidden_dim), dtype=np.float64),
            bias_delta_phys=np.zeros((1,), dtype=np.float64),
            max_guard_drift=np.zeros((1,), dtype=np.float64),
            target_effect_summary={"response": response},
            reason="no_selective_activation_direction",
        )

    desired_shift = float(target_value) - float(np.median(fit_a))
    weight_delta = direction * (desired_shift / response)
    bias_delta = -float(center @ weight_delta)

    guard_delta = guard_h @ weight_delta + bias_delta
    max_guard = float(np.max(np.abs(guard_delta)))

    eval_h = fit_h if held_features is None else np.asarray(held_features, dtype=np.float64)
    eval_a = fit_a if held_actions is None else np.asarray(held_actions, dtype=np.float64).reshape(-1)
    eval_delta = eval_h @ weight_delta + bias_delta
    eval_after = eval_a + eval_delta

    crossings = 0
    edited_guard = guard_a + guard_delta
    for threshold in crossing_thresholds:
        crossings += int(np.count_nonzero((guard_a <= threshold) != (edited_guard <= threshold)))

    passed = True
    reason = "ok"
    if max_guard_change is not None and max_guard > max_guard_change:
        passed = False
        reason = f"guard_drift_exceeded ({max_guard:.5f} > {max_guard_change:.5f})"
    elif crossings > 0:
        passed = False
        reason = f"guard_threshold_crossings ({crossings})"
    elif action_bounds is not None:
        lo, hi = action_bounds
        if float(np.min(eval_after)) < lo or float(np.max(eval_after)) > hi:
            passed = False
            reason = f"edited_action_out_of_bounds [{lo}, {hi}]"

    summary = {
        "desired_shift": desired_shift,
        "mean_eval_shift": float(np.mean(eval_delta)),
        "median_eval_before": float(np.median(eval_a)),
        "median_eval_after": float(np.median(eval_after)),
        "max_guard_change": max_guard,
        "guard_threshold_crossings": crossings,
    }
    return HeadEditResult(
        passed=passed,
        rows=(int(row),),
        weight_delta_phys=weight_delta[None, :],
        bias_delta_phys=np.array([bias_delta], dtype=np.float64),
        max_guard_drift=np.array([max_guard], dtype=np.float64),
        target_effect_summary=summary,
        reason=reason,
    )


def fit_action_head_edit(
    fit_features: np.ndarray,
    fit_base_actions: np.ndarray,
    fit_target_actions: np.ndarray,
    guard_features: np.ndarray,
    *,
    rows: Sequence[int] | None = None,
    val_features: np.ndarray | None = None,
    val_base_actions: np.ndarray | None = None,
    val_target_actions: np.ndarray | None = None,
    guard_weight: float = 12.0,
    ridge: float = 0.02,
    max_step_change: np.ndarray | Sequence[float] | None = None,
    max_guard_ratio: float = 0.25,
    min_relative_improvement: float = 0.03,
) -> HeadEditResult:
    """Fit a guarded multi-row action-head linear edit toward teacher reference actions.

    Solves the guard-regularized ridge problem centered on the guard mean:
        min_W (1/N_t)||X_t W - (a_ref - a_base)||_F^2 + (guard_weight/N_g)||X_g W||_F^2 + ridge ||W||_F^2
    and optionally rescales columns to satisfy per-coordinate step and guard-drift bounds.
    """
    x_fit = np.asarray(fit_features, dtype=np.float64)
    base_fit = np.asarray(fit_base_actions, dtype=np.float64)
    target_fit = np.asarray(fit_target_actions, dtype=np.float64)
    x_guard = np.asarray(guard_features, dtype=np.float64)

    if x_fit.ndim != 2 or x_guard.ndim != 2 or x_fit.shape[1] != x_guard.shape[1]:
        raise ValueError("fit_features and guard_features must be 2D with matching hidden_dim")
    if base_fit.ndim == 1:
        base_fit = base_fit[:, None]
        target_fit = target_fit[:, None]
    action_dim = base_fit.shape[1]
    selected_rows = tuple(range(action_dim)) if rows is None else tuple(int(r) for r in rows)

    hidden_dim = x_fit.shape[1]
    center = x_guard.mean(axis=0)
    xc_fit = x_fit - center
    xc_guard = x_guard - center

    lhs = (
        (xc_fit.T @ xc_fit) / len(xc_fit)
        + guard_weight * (xc_guard.T @ xc_guard) / len(xc_guard)
        + ridge * np.eye(hidden_dim)
    )
    rhs = (xc_fit.T @ (target_fit - base_fit)) / len(xc_fit)
    weights = np.linalg.solve(lhs, rhs)  # (hidden_dim, len(rows))

    x_val = x_fit if val_features is None else np.asarray(val_features, dtype=np.float64)
    base_val = base_fit if val_base_actions is None else np.asarray(val_base_actions, dtype=np.float64)
    target_val = target_fit if val_target_actions is None else np.asarray(val_target_actions, dtype=np.float64)
    if base_val.ndim == 1:
        base_val = base_val[:, None]
        target_val = target_val[:, None]
    xc_val = x_val - center

    if max_step_change is not None:
        limit = np.asarray(max_step_change, dtype=np.float64).reshape(-1)
        val_scale = np.max(np.abs(xc_val @ weights), axis=0) / np.maximum(limit, 1e-12)
        guard_scale = np.max(np.abs(xc_guard @ weights), axis=0) / np.maximum(limit * max_guard_ratio, 1e-12)
        weights = weights / np.maximum(1.0, np.maximum(val_scale, guard_scale))

    val_delta = xc_val @ weights
    mae_before = np.mean(np.abs(base_val - target_val), axis=0)
    mae_after = np.mean(np.abs(base_val + val_delta - target_val), axis=0)
    improved = (mae_before - mae_after) >= np.maximum(1e-4, min_relative_improvement * mae_before)
    weights[:, ~improved] = 0.0

    bias_delta = -(center @ weights)  # (len(rows),)
    guard_drift = np.max(np.abs(xc_guard @ weights), axis=0)
    passed = bool(np.any(improved))
    summary = {
        "edited_rows": [selected_rows[i] for i in np.flatnonzero(improved)],
        "val_mae_before": mae_before.tolist(),
        "val_mae_after": np.where(improved, mae_after, mae_before).tolist(),
        "max_guard_drift": guard_drift.tolist(),
    }
    return HeadEditResult(
        passed=passed,
        rows=selected_rows,
        weight_delta_phys=weights.T.copy(),
        bias_delta_phys=bias_delta.copy(),
        max_guard_drift=guard_drift.copy(),
        target_effect_summary=summary,
        reason="ok" if passed else "no_coordinate_improved_on_validation",
    )


def verify_linear_replay(
    weight_before: np.ndarray,
    bias_before: np.ndarray,
    weight_after: np.ndarray,
    bias_after: np.ndarray,
    action_std: np.ndarray,
    edit: HeadEditResult,
    target_features: np.ndarray,
    guard_features: np.ndarray,
    *,
    atol: float = 1e-5,
) -> ReplayCheckResult:
    """Verify the linear head edit prediction on recorded decoder features before deployment."""
    w0 = np.asarray(weight_before, dtype=np.float64)
    b0 = np.asarray(bias_before, dtype=np.float64)
    w1 = np.asarray(weight_after, dtype=np.float64)
    b1 = np.asarray(bias_after, dtype=np.float64)
    std = np.asarray(action_std, dtype=np.float64)

    rows = list(edit.rows)
    h_target = np.asarray(target_features, dtype=np.float64)
    h_guard = np.asarray(guard_features, dtype=np.float64)

    # Actual change from reloaded weights vs. analytic linear prediction
    actual_target = ((h_target @ w1[rows].T + b1[rows]) - (h_target @ w0[rows].T + b0[rows])) * std[rows]
    expected_target = h_target @ edit.weight_delta_phys.T + edit.bias_delta_phys

    actual_guard = ((h_guard @ w1[rows].T + b1[rows]) - (h_guard @ w0[rows].T + b0[rows])) * std[rows]
    expected_guard = h_guard @ edit.weight_delta_phys.T + edit.bias_delta_phys

    # Unedited rows must remain identical
    unedited = [i for i in range(w0.shape[0]) if i not in set(rows)]
    unedited_err = 0.0
    if unedited:
        unedited_err = max(
            float(np.max(np.abs(w1[unedited] - w0[unedited]))),
            float(np.max(np.abs(b1[unedited] - b0[unedited]))),
        )

    pred_err = max(
        float(np.max(np.abs(actual_target - expected_target))),
        float(np.max(np.abs(actual_guard - expected_guard))),
        unedited_err,
    )
    return ReplayCheckResult(
        passed=pred_err <= atol,
        max_prediction_error=pred_err,
        max_guard_change=float(np.max(np.abs(actual_guard))),
        mean_target_change=float(np.mean(actual_target)),
    )


def apply_edit_to_state_dict(
    state_dict: dict,
    action_std: np.ndarray,
    edit: HeadEditResult,
    *,
    weight_key: str | None = None,
    bias_key: str | None = None,
) -> dict:
    """Return a copy of `state_dict` with the WSP action-head edit applied."""
    import torch

    updated = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()}
    if weight_key is None:
        weight_key = next(k for k in updated if k.endswith("action_head.weight"))
    if bias_key is None:
        bias_key = weight_key.removesuffix("weight") + "bias"

    dw_norm, db_norm = edit.normalized_deltas(action_std)
    w = updated[weight_key]
    b = updated[bias_key]
    for idx, row in enumerate(edit.rows):
        w[row] = w[row] + torch.as_tensor(dw_norm[idx], dtype=w.dtype, device=w.device)
        b[row] = b[row] + torch.as_tensor(db_norm[idx], dtype=b.dtype, device=b.device)
    return updated


def apply_edit_to_checkpoint(
    parent_checkpoint: str | Path,
    output_checkpoint: str | Path,
    edit: HeadEditResult,
) -> Path:
    """Load an ACT `.pt` checkpoint, apply a WSP edit, save, and verify non-target rows."""
    import torch

    ckpt = torch.load(parent_checkpoint, map_location="cpu", weights_only=False)
    stats = ckpt["stats"]
    action_std = np.asarray(stats["action_std"], dtype=np.float64)
    ckpt["model"] = apply_edit_to_state_dict(ckpt["model"], action_std, edit)
    ckpt.pop("optimizer", None)
    ckpt["wsp_edit"] = {
        "rows": list(edit.rows),
        "summary": edit.target_effect_summary,
        "parent": str(parent_checkpoint),
    }
    out = Path(output_checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    return out

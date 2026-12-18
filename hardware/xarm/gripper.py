"""Calibrated G2 binary open/close gripper transitions for dual-arm ACT deployment."""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

ACT_CONTROL_HZ = 30
ACT_EXECUTE_STEPS = 32
ACT_TEMPORAL_AGG_DECAY = 0.01

GRIPPER_INDICES = (7, 15)
G2_ARM_SETTLE_S = 0.12
G2_ARM_HOLD_TOLERANCE_RAD = 0.003
G2_ARM_MAX_DRIFT_RAD = 0.010
G2_JAW_SETTLE_S = 0.15
G2_CONTACT_SETTLE_S = 0.35
G2_ENDPOINT_TOLERANCE_M = 0.0015
G2_TRANSITION_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class G2Calibration:
    """Open/close endpoints and hysteresis thresholds (metres) for a G2 gripper."""

    closed_m: float
    open_m: float
    close_threshold_m: float
    open_threshold_m: float
    contact_width_m: tuple[float, float]
    open_settle_s: float = G2_JAW_SETTLE_S

    def __post_init__(self) -> None:
        low, high = self.contact_width_m
        if not (
            0.0 <= self.closed_m <= self.close_threshold_m < self.open_threshold_m <= self.open_m <= 0.084
            and self.closed_m < low <= high < self.open_m
        ):
            raise ValueError("Inconsistent G2 endpoints, hysteresis thresholds, or contact band")


HANDOVER_G2 = G2Calibration(
    closed_m=0.008,
    open_m=0.041,
    close_threshold_m=0.024,
    open_threshold_m=0.032,
    contact_width_m=(0.009, 0.022),
    open_settle_s=0.0,
)


@dataclass(frozen=True)
class G2Transition:
    """Holds an arm steady while its G2 gripper completes an open/close transition."""

    closed: bool
    hold_q: tuple[float, ...]
    started_s: float
    arm_still_since: float
    calibration: G2Calibration = HANDOVER_G2
    jaw_started_s: float | None = None
    width_anchor_m: float | None = None
    width_still_since: float | None = None
    last_jaw_sample_s: float | None = None
    finished_s: float | None = None

    def update(self, arm: dict, applied_jaw: float | None, now: float) -> G2Transition:
        if self.finished_s is not None:
            return self
        if now - self.started_s > G2_TRANSITION_TIMEOUT_S:
            raise TimeoutError("G2 gripper transition did not settle within timeout")
        drift = max(abs(q - hold) for q, hold in zip(arm["joint_q_rad"], self.hold_q, strict=True))
        if self.jaw_started_s is None:
            joint_s = arm["joint_capture_s"]
            if drift > G2_ARM_HOLD_TOLERANCE_RAD:
                return replace(self, arm_still_since=joint_s)
            if joint_s - self.arm_still_since < G2_ARM_SETTLE_S:
                return self
            return replace(self, jaw_started_s=now)
        if drift > G2_ARM_MAX_DRIFT_RAD:
            raise RuntimeError("Arm drifted beyond limit during G2 transition")
        sample_s = arm["jaw_capture_interval_s"][0]
        if sample_s <= self.jaw_started_s or (self.last_jaw_sample_s is not None and sample_s <= self.last_jaw_sample_s):
            return self
        width = arm["jaw_width_m"]
        endpoint = self.calibration.closed_m if self.closed else self.calibration.open_m
        reached = abs(width - endpoint) <= G2_ENDPOINT_TOLERANCE_M
        if reached and not self.closed and self.calibration.open_settle_s == 0.0:
            return replace(self, last_jaw_sample_s=sample_s, finished_s=now)
        low, high = self.calibration.contact_width_m
        contact = self.closed and low <= width <= high and applied_jaw is not None and applied_jaw <= width - 0.002
        if not (reached or contact):
            return replace(self, last_jaw_sample_s=sample_s, width_anchor_m=None, width_still_since=None)
        if self.width_anchor_m is None or abs(width - self.width_anchor_m) > 0.0005:
            return replace(self, last_jaw_sample_s=sample_s, width_anchor_m=width, width_still_since=sample_s)
        settle_s = (G2_JAW_SETTLE_S if reached else G2_CONTACT_SETTLE_S) if self.closed else self.calibration.open_settle_s
        if sample_s - self.width_still_since >= settle_s:
            return replace(self, last_jaw_sample_s=sample_s, finished_s=now)
        return replace(self, last_jaw_sample_s=sample_s)


@dataclass(frozen=True)
class G2Plan:
    target: np.ndarray
    closed: np.ndarray
    pending: list[G2Transition | None]


class BinaryG2Control:
    """Applies hysteresis and stationary-arm gating to continuous ACT gripper predictions."""

    def __init__(self, calibration: G2Calibration = HANDOVER_G2) -> None:
        self.calibration = calibration
        self.closed = np.zeros(len(GRIPPER_INDICES), dtype=bool)
        self.pending: list[G2Transition | None] = [None, None]

    def propose(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        target = np.array(action, dtype=np.float64, copy=True)
        widths = target[list(GRIPPER_INDICES)]
        closed = np.where(
            self.closed,
            widths < self.calibration.open_threshold_m,
            widths <= self.calibration.close_threshold_m,
        )
        target[list(GRIPPER_INDICES)] = np.where(closed, self.calibration.closed_m, self.calibration.open_m)
        return target, closed

    def plan(self, action: np.ndarray, actual_arms: list[dict], jaw_refs: list[float | None], now: float, obs_s: float) -> G2Plan:
        target, closed = self.propose(action)
        pending = self.pending.copy()
        for idx, jaw_col in enumerate(GRIPPER_INDICES):
            arm = actual_arms[idx]
            move = pending[idx]
            if move is not None and move.finished_s is not None and obs_s > move.finished_s:
                move = None
            if move is None and closed[idx] != self.closed[idx]:
                move = G2Transition(
                    closed=bool(closed[idx]),
                    hold_q=tuple(arm["joint_q_rad"]),
                    started_s=now,
                    arm_still_since=arm["joint_capture_s"],
                    calibration=self.calibration,
                )
            if move is None:
                pending[idx] = None
                continue
            move = move.update(arm, jaw_refs[idx], now)
            target[jaw_col - 7 : jaw_col] = move.hold_q
            if move.jaw_started_s is None:
                closed[idx] = self.closed[idx]
                target[jaw_col] = arm["jaw_width_m"] if jaw_refs[idx] is None else jaw_refs[idx]
            else:
                closed[idx] = move.closed
                target[jaw_col] = self.calibration.closed_m if closed[idx] else self.calibration.open_m
            pending[idx] = move
        return G2Plan(target=target, closed=closed, pending=pending)

    def commit(self, plan: G2Plan) -> None:
        self.pending = plan.pending
        self.closed = plan.closed.copy()

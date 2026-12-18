"""Verified demonstration admission, DAgger aggregation, and chunk sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TrajectoryRecord:
    """One recorded rollout linking observations, proprioception, and executed actions."""

    episode_id: str
    group_id: str
    states: np.ndarray                  # (T, state_dim)
    actions: np.ndarray                 # (T, action_dim)
    timestamps_s: np.ndarray            # (T,)
    task_success: bool                  # Completion predicate C_g(tau)
    max_gap_s: float | None = None
    images_path: str | None = None
    start_condition: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return int(len(self.actions))


def recording_quality_ok(
    record: TrajectoryRecord,
    *,
    min_steps: int = 10,
    max_allowed_gap_s: float = 0.5,
) -> bool:
    """Evaluate recording integrity predicate Q(tau).

    Verifies consistent lengths, finite state/action values, strictly increasing
    timestamps, and absence of excessive recording gaps.
    """
    if record.num_steps < min_steps:
        return False
    if len(record.states) != record.num_steps or len(record.timestamps_s) != record.num_steps:
        return False
    if not np.isfinite(record.states).all() or not np.isfinite(record.actions).all():
        return False
    if not np.isfinite(record.timestamps_s).all():
        return False
    if record.num_steps >= 2:
        diffs = np.diff(record.timestamps_s)
        if np.any(diffs <= 0.0):
            return False
        gap = float(np.max(diffs)) if record.max_gap_s is None else float(record.max_gap_s)
        if gap > max_allowed_gap_s:
            return False
    return True


def admit_demonstrations(
    batch: Sequence[TrajectoryRecord],
    *,
    min_steps: int = 10,
    max_allowed_gap_s: float = 0.5,
) -> list[TrajectoryRecord]:
    """Filter a teacher batch to verified demonstrations: D_0 = {tau in B_0 : C_g(tau) = 1, Q(tau) = 1}."""
    return [
        tau
        for tau in batch
        if tau.task_success and recording_quality_ok(tau, min_steps=min_steps, max_allowed_gap_s=max_allowed_gap_s)
    ]


def aggregate_corrective_demos(
    existing: Sequence[TrajectoryRecord],
    corrective_batch: Sequence[TrajectoryRecord],
    *,
    min_steps: int = 10,
    max_allowed_gap_s: float = 0.5,
) -> list[TrajectoryRecord]:
    """Aggregate verified corrective demonstrations: D_{r+1} = D_r U {tau in B_r^corr : C_g=1, Q=1}."""
    admitted = admit_demonstrations(
        corrective_batch,
        min_steps=min_steps,
        max_allowed_gap_s=max_allowed_gap_s,
    )
    seen = {tau.episode_id for tau in existing}
    merged = list(existing)
    for tau in admitted:
        if tau.episode_id not in seen:
            merged.append(tau)
            seen.add(tau.episode_id)
    return merged


def split_by_group(
    episodes: Sequence[TrajectoryRecord],
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[TrajectoryRecord], list[TrajectoryRecord]]:
    """Split episodes into train and validation sets grouped by episode or session ID."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0 and 1")
    groups: dict[str, list[TrajectoryRecord]] = {}
    for ep in episodes:
        groups.setdefault(ep.group_id, []).append(ep)
    group_keys = sorted(groups)
    if len(group_keys) < 2:
        raise ValueError("Need at least two distinct groups to construct a grouped train/validation split")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(group_keys))
    n_val = max(1, min(len(group_keys) - 1, int(round(len(group_keys) * val_fraction))))
    val_keys = {group_keys[i] for i in order[:n_val]}
    train = [ep for key in group_keys if key not in val_keys for ep in groups[key]]
    val = [ep for key in group_keys if key in val_keys for ep in groups[key]]
    return train, val


@dataclass(frozen=True)
class NormalizationStats:
    """Per-coordinate mean and std computed strictly on the training split."""

    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> NormalizationStats:
        return cls(
            state_mean=np.asarray(data["state_mean"], dtype=np.float32),
            state_std=np.asarray(data["state_std"], dtype=np.float32),
            action_mean=np.asarray(data["action_mean"], dtype=np.float32),
            action_std=np.asarray(data["action_std"], dtype=np.float32),
        )


def compute_normalization_stats(
    train_episodes: Sequence[TrajectoryRecord],
    *,
    std_floor: float = 0.01,
) -> NormalizationStats:
    """Compute normalization statistics on the training split only."""
    if not train_episodes:
        raise ValueError("Cannot compute normalization stats from an empty training set")
    states = np.concatenate([ep.states for ep in train_episodes], axis=0).astype(np.float32)
    actions = np.concatenate([ep.actions for ep in train_episodes], axis=0).astype(np.float32)
    return NormalizationStats(
        state_mean=states.mean(axis=0),
        state_std=np.clip(states.std(axis=0), std_floor, None),
        action_mean=actions.mean(axis=0),
        action_std=np.clip(actions.std(axis=0), std_floor, None),
    )


def sample_action_chunk(
    record: TrajectoryRecord,
    start_index: int,
    chunk_size: int,
    stats: NormalizationStats,
    *,
    max_gap_s: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract normalized `(state, action_chunk, is_pad)` truncating/masking at episode boundaries and gaps."""
    t = int(start_index)
    if not 0 <= t < record.num_steps:
        raise IndexError(f"start_index {t} out of range for episode length {record.num_steps}")

    state = (record.states[t].astype(np.float32) - stats.state_mean) / stats.state_std
    indices = t + np.arange(chunk_size)
    is_pad = indices >= record.num_steps

    # Mask offsets that cross a recording timestamp gap within the episode.
    if record.num_steps >= 2:
        step_gaps = np.diff(record.timestamps_s)
        gap_positions = np.flatnonzero(step_gaps > max_gap_s)
        next_gaps = gap_positions[gap_positions >= t]
        if len(next_gaps) > 0:
            cutoff = int(next_gaps[0]) + 1
            is_pad = is_pad | (indices >= cutoff)

    clipped = np.clip(indices, 0, record.num_steps - 1)
    actions = (record.actions[clipped].astype(np.float32) - stats.action_mean) / stats.action_std
    actions[is_pad] = 0.0
    return state, actions, is_pad

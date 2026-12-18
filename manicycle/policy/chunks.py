"""Causal action-chunk execution and temporal ensembling for ACT deployment."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


class ACTActionBuffer:
    """Stores time-stamped action chunks and blends predictions for the same physical timestamp."""

    def __init__(
        self,
        *,
        query_dt_s: float = 0.05,
        coefficient: float = 0.01,
        max_age_s: float = 0.3,
        history_s: float = 0.0,
    ) -> None:
        if query_dt_s <= 0 or coefficient < 0 or max_age_s <= 0 or history_s < 0:
            raise ValueError("Invalid temporal aggregation settings")
        self.query_dt_s = float(query_dt_s)
        self.coefficient = float(coefficient)
        self.max_age_s = float(max_age_s)
        self.history_s = float(history_s)
        self.history: list[tuple[int, float, np.ndarray]] = []

    def reset(self) -> None:
        self.history.clear()

    def add(self, request_id: int, observation_time_s: float, actions: np.ndarray) -> bool:
        chunk = np.asarray(actions, dtype=np.float64)
        if chunk.ndim != 2 or not np.isfinite(chunk).all():
            raise ValueError("Expected finite 2D action chunk (chunk_size, action_dim)")
        stamp = float(observation_time_s)
        if not math.isfinite(stamp):
            raise ValueError("Observation timestamp must be finite")
        if self.history:
            if request_id <= self.history[-1][0]:
                return False
            if stamp <= self.history[-1][1]:
                raise ValueError("Observation timestamps must strictly increase")
            if stamp - self.history[-1][1] > self.max_age_s:
                self.reset()
        self.history = [item for item in self.history if stamp - item[1] < self.history_s]
        self.history.append((int(request_id), stamp, chunk.copy()))
        return True

    def sample(self, now_s: float) -> tuple[np.ndarray, dict]:
        if not self.history or not math.isfinite(now_s):
            raise ValueError("No active action chunk")
        age = now_s - self.history[-1][1]
        if not 0.0 <= age <= self.max_age_s:
            raise ValueError(f"Latest action chunk is stale (age={age:.3f}s > {self.max_age_s:.3f}s)")
        return self._combine(now_s)

    def _combine(self, now_s: float) -> tuple[np.ndarray, dict]:
        values: list[np.ndarray] = []
        ids: list[int] = []
        queries: list[int] = []
        for ident, stamp, chunk in self.history:
            if ident != self.history[-1][0] and now_s - stamp >= self.history_s:
                continue
            query = math.floor((now_s - stamp) / self.query_dt_s + 1e-8)
            if 0 <= query < len(chunk):
                values.append(chunk[query])
                ids.append(ident)
                queries.append(query)
        weights = np.exp(-self.coefficient * np.arange(len(values), dtype=np.float64))
        weights /= weights.sum()
        action = np.sum(np.asarray(values) * weights[:, None], axis=0)
        return action, {
            "request_ids": ids,
            "query_indices": queries,
            "weights": weights.tolist(),
            "latest_query": queries[-1],
        }


class ACTChunkCursor:
    """Executes `n_action_steps` from a committed chunk with optional exponential temporal blending.

    Used for LIBERO (20 Hz) and xArm (30 Hz) closed-loop ACT rollouts.
    """

    def __init__(
        self,
        n_action_steps: int = 32,
        *,
        query_dt_s: float = 0.05,
        temporal_agg_decay: float | None = 0.01,
        max_age_s: float = 0.3,
        interpolate_indices: Sequence[int] | None = None,
    ) -> None:
        if n_action_steps < 1:
            raise ValueError("n_action_steps must be >= 1")
        if temporal_agg_decay is not None and (not math.isfinite(temporal_agg_decay) or temporal_agg_decay < 0):
            raise ValueError("temporal_agg_decay must be finite and non-negative")
        self.n_action_steps = int(n_action_steps)
        self.query_dt_s = float(query_dt_s)
        self.temporal_agg_decay = temporal_agg_decay
        self.interpolate_indices = None if interpolate_indices is None else list(interpolate_indices)
        self.latest = ACTActionBuffer(query_dt_s=query_dt_s, max_age_s=max_age_s)
        self.active: tuple[int, float, np.ndarray] | None = None
        self._previous: list[tuple[int, float, np.ndarray]] = []

    def reset(self) -> None:
        self.latest.reset()
        self.active = None
        self._previous.clear()

    def add(self, request_id: int, observation_time_s: float, actions: np.ndarray) -> bool:
        previous = self.latest.history[-1] if self.latest.history else None
        accepted = self.latest.add(request_id, observation_time_s, actions)
        if accepted and previous is not None and self.temporal_agg_decay is not None:
            if self.latest.history[-1][1] - previous[1] > self.latest.max_age_s:
                self.active = None
                self._previous.clear()
        return accepted

    def _value_at(self, chunk: np.ndarray, query: int, elapsed_s: float, end: int) -> np.ndarray:
        action = chunk[query].copy()
        if self.interpolate_indices and query + 1 < end:
            fraction = min(1.0, max(0.0, elapsed_s / self.query_dt_s - query))
            idx = self.interpolate_indices
            delta = chunk[query + 1, idx] - action[idx]
            action[idx] += fraction * np.where(np.abs(delta) <= np.pi, delta, 0.0)
        return action

    def sample(self, now_s: float) -> tuple[np.ndarray, dict]:
        self.latest.sample(now_s)
        newest = self.latest.history[-1]
        if self.active is None:
            self.active = newest
        elif (
            math.floor((now_s - self.active[1]) / self.query_dt_s + 1e-8) >= self.n_action_steps
            and self.active is not newest
        ):
            if self.temporal_agg_decay is not None:
                self._previous.append(self.active)
            self.active = newest

        ident, stamp, chunk = self.active
        query = math.floor((now_s - stamp) / self.query_dt_s + 1e-8)
        if not 0 <= query < self.n_action_steps:
            raise ValueError("Committed chunk exhausted without a newer observation")

        sources: list[tuple[int, int, float, np.ndarray]] = []
        retained: list[tuple[int, float, np.ndarray]] = []
        for older in self._previous:
            old_id, old_stamp, old_chunk = older
            old_query = math.floor((now_s - old_stamp) / self.query_dt_s + 1e-8)
            if 0 <= old_query < len(old_chunk):
                retained.append(older)
                age_queries = (stamp - old_stamp) / self.query_dt_s
                sources.append((old_id, old_query, age_queries, self._value_at(old_chunk, old_query, now_s - old_stamp, len(old_chunk))))
        self._previous = retained
        sources.append((ident, query, 0.0, self._value_at(chunk, query, now_s - stamp, min(self.n_action_steps, len(chunk)))))

        ids, queries, ages, values = zip(*sources)
        if len(sources) == 1:
            weights = np.ones(1, dtype=np.float64)
            action = values[0]
        else:
            decay = 0.0 if self.temporal_agg_decay is None else self.temporal_agg_decay
            weights = np.exp(-decay * np.asarray(ages, dtype=np.float64))
            weights /= weights.sum()
            action = np.sum(np.stack(values) * weights[:, None], axis=0)

        return action, {
            "request_ids": list(ids),
            "query_indices": list(queries),
            "weights": weights.tolist(),
            "latest_query": query,
        }


class TemporalEnsembleBuffer:
    """Fixed-step temporal ensembling buffer (e.g., SO-101 at 10 Hz averaging up to 40 predictions)."""

    def __init__(self, window: int = 40, decay: float = 0.0) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        if decay < 0:
            raise ValueError("decay must be >= 0")
        self.window = int(window)
        self.decay = float(decay)
        self._chunks: list[np.ndarray] = []

    def reset(self) -> None:
        self._chunks.clear()

    def push_and_sample(self, chunk: np.ndarray) -> tuple[np.ndarray, dict]:
        """Record a new chunk predicted at the current step and return the ensembled action."""
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError("Expected finite 2D action chunk")
        self._chunks.append(arr)
        step = len(self._chunks) - 1
        max_k = min(step + 1, self.window, len(arr))
        values = [self._chunks[step - k][k] for k in range(max_k) if k < len(self._chunks[step - k])]
        request_ids = [step - k for k in range(max_k) if k < len(self._chunks[step - k])]
        query_indices = [k for k in range(max_k) if k < len(self._chunks[step - k])]
        weights = np.exp(-self.decay * np.arange(len(values), dtype=np.float64))
        weights /= weights.sum()
        action = np.sum(np.stack(values) * weights[:, None], axis=0)
        return action, {
            "request_ids": request_ids,
            "query_indices": query_indices,
            "weights": weights.tolist(),
        }

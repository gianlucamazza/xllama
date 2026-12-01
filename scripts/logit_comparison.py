# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Numerical comparison for validated float32 vocabulary rows."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class LogitComparison:
    max_abs_diff: float
    nmse: float
    top1_match: bool
    top_k_overlap: float

    def passes(self, max_abs_diff: float, nmse: float, top_k_min: float) -> bool:
        return (
            math.isfinite(self.max_abs_diff)
            and self.max_abs_diff <= max_abs_diff
            and math.isfinite(self.nmse)
            and self.nmse <= nmse
            and self.top1_match
            and self.top_k_overlap >= top_k_min
        )


def compare_logits(reference: np.ndarray, candidate: np.ndarray, top_k: int) -> LogitComparison:
    """Compare two equally sized, nonempty, finite rows with top_k > 0."""
    wide_reference = reference.astype(np.float64)
    diff = wide_reference - candidate
    max_abs = float(np.max(np.abs(diff)))
    reference_energy = float(np.dot(wide_reference, wide_reference))
    error_energy = float(np.dot(diff, diff))
    if reference_energy == 0:
        nmse = 0.0 if error_energy == 0 else math.inf
    else:
        nmse = error_energy / reference_energy

    k = min(top_k, reference.size)
    top_reference = set(np.argsort(reference)[-k:].tolist())
    top_candidate = set(np.argsort(candidate)[-k:].tolist())
    return LogitComparison(
        max_abs_diff=max_abs,
        nmse=nmse,
        top1_match=bool(np.argmax(reference) == np.argmax(candidate)),
        top_k_overlap=len(top_reference & top_candidate) / k,
    )


@dataclass(frozen=True)
class NoiseFloor:
    """How far one checkpoint's logits move under a legal reordering of the
    same computation on the same pin (prefill one token per micro-batch
    instead of the default batch): the largest per-row difference."""

    max_abs_diff: float
    nmse: float


def noise_floor(reference_rows: np.ndarray, reordered_rows: np.ndarray) -> NoiseFloor:
    """The worst row of reordered_rows against reference_rows (equal shapes)."""
    if reference_rows.shape != reordered_rows.shape or reference_rows.ndim != 2:
        raise ValueError("noise floor needs two equally shaped 2-D row sets")
    rows = [compare_logits(r, o, 1) for r, o in zip(reference_rows, reordered_rows)]
    return NoiseFloor(
        max_abs_diff=max(m.max_abs_diff for m in rows),
        nmse=max(m.nmse for m in rows),
    )


def floor_limits(max_abs_diff: float, nmse: float, floor: NoiseFloor) -> tuple[float, float]:
    """The cross-pin limits for one checkpoint: the fixed thresholds, raised to
    the checkpoint's measured noise floor where that floor is higher. A model
    whose own reordering already moves its logits further than the fixed
    thresholds cannot be judged by them (#741: Qwen3.5-0.8B)."""
    return max(max_abs_diff, floor.max_abs_diff), max(nmse, floor.nmse)

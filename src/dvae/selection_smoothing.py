"""Moving mean of the selection score used for best-epoch and patience.

``selection_smoothing_window`` of 0 or 1 (or blank) is off: the raw score
is the decision, and nothing is stored. ``N >= 2`` keeps the last ``N``
finite raw scores. The decision is their mean, including a short window
right after a reset. The same relative threshold as the unsmoothed path
(``improvement_threshold``) compares that mean with the best.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from dvae.warmup_curriculum import ABS_IMPROVEMENT_FLOOR, improvement_threshold

_OFF = {"", "none", "null", "off"}


def smoothing_window_from_config(cfg) -> int:
    """Blank, 0, and 1 are off. ``N >= 2`` is the window length."""
    if not cfg.has_option("Training", "selection_smoothing_window"):
        return 0
    raw = cfg.get("Training", "selection_smoothing_window", fallback="0")
    text = "" if raw is None else str(raw).strip().lower()
    if text in _OFF:
        return 0
    try:
        value = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "selection_smoothing_window must be a non-negative integer, "
            f"got {raw!r}."
        ) from exc
    if value < 0:
        raise ValueError(
            "selection_smoothing_window must be >= 0, got {value}.".format(
                value=value
            )
        )
    return int(value)


class ScoreSmoother:
    """Last-N finite raw scores. Off (window < 2) stores nothing."""

    def __init__(self, window: int):
        self.window = int(window)
        self.values: list[float] = []

    @property
    def enabled(self) -> bool:
        return self.window >= 2

    def reset(self) -> None:
        self.values.clear()

    def load(self, values) -> None:
        self.values = [float(item) for item in (values or [])]
        if self.enabled and len(self.values) > self.window:
            self.values = self.values[-self.window :]

    def state(self) -> list[float]:
        return [float(item) for item in self.values]

    def push(self, raw) -> float:
        """Append one finite score and return the mean of what is stored.

        A non-finite score is not stored. With an empty window the return
        is that non-finite value. When smoothing is off the raw value is
        returned and the window stays empty.
        """
        value = float(raw)
        if not self.enabled:
            return value
        if not math.isfinite(value):
            if not self.values:
                return value
            return float(sum(self.values) / len(self.values))
        self.values.append(value)
        if len(self.values) > self.window:
            self.values = self.values[-self.window :]
        return float(sum(self.values) / len(self.values))

    def mean(self) -> float:
        if not self.values:
            return float("nan")
        return float(sum(self.values) / len(self.values))


@dataclass
class SelectionStep:
    """One epoch of the best-epoch / patience update."""

    raw: float
    smoothed: float
    decision: float
    delta: float
    threshold: float
    improved: bool
    new_best: bool
    best: float
    cpt_patience: int


def step_selection(
    raw_score,
    *,
    smoother: ScoreSmoother,
    best: float,
    cpt_patience: int,
    rel_delta: float,
    reset: bool,
    skipped: bool,
    abs_floor: float = ABS_IMPROVEMENT_FLOOR,
) -> SelectionStep:
    """Best-epoch and patience step.

    ``reset`` is the existing warm-up flag (``warm_up_happened``): the
    window drops every pre-bump score before this epoch is pushed, and
    the best score is replaced by this epoch's decision when the epoch
    is eligible. That replacement is not an improvement (delta is 0),
    so patience still increments. Smoothing off uses ``raw_score`` for
    every comparison and does not touch the window.
    """
    new_best = False
    if reset and smoother.enabled:
        smoother.reset()
    raw = float(raw_score)
    finite = math.isfinite(raw)
    if smoother.enabled and not skipped and finite:
        smoothed = smoother.push(raw)
    elif smoother.enabled and smoother.values and not skipped and not finite:
        smoothed = smoother.mean()
    else:
        smoothed = raw
    decision = smoothed if smoother.enabled else raw
    best_value = float(best)
    if reset and not skipped:
        best_value = float(decision)
        new_best = True
    if skipped or not math.isfinite(float(decision)) or not math.isfinite(best_value):
        # A skipped epoch stays ineligible. A non-finite best is only the
        # +inf start, and improvement_threshold handles that below when
        # the decision itself is finite.
        if skipped or not math.isfinite(float(decision)):
            delta = float("nan")
        else:
            delta = float(decision) - best_value
    else:
        delta = float(decision) - best_value
    threshold = improvement_threshold(best_value, rel_delta, abs_floor=abs_floor)
    # Same comparison as the unsmoothed trainer: -inf (the +inf best at
    # the start) is an improvement, and NaN is not. isfinite would drop
    # that first epoch.
    improved = (not skipped) and delta < -threshold
    cpt = int(cpt_patience)
    if improved:
        cpt = 0
        best_value = float(decision)
        new_best = True
    else:
        cpt += 1
    return SelectionStep(
        raw=raw,
        smoothed=float(smoothed),
        decision=float(decision),
        delta=float(delta),
        threshold=float(threshold),
        improved=bool(improved),
        new_best=bool(new_best),
        best=float(best_value),
        cpt_patience=int(cpt),
    )

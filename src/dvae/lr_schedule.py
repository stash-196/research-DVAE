"""Fixed learning-rate decay that starts at the p_auto cap.

``[Training] lr_decay_after_cap`` blank or ``none`` leaves the optimizer
learning rate untouched. ``cosine`` and ``step`` are a function of the
epoch and the cap epoch only. They do not read the validation score.

The cap epoch is the first epoch that trains with the autonomous ratio
at ``auto_warm_limit``. On that epoch the multiplier is still 1. Epochs
before it are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_OFF = {"", "none", "null", "off", "false", "no"}


@dataclass(frozen=True)
class LrDecaySchedule:
    """Parsed decay. ``mode`` ``none`` is the historical constant lr."""

    mode: str = "none"
    epochs: int = 100
    min_factor: float = 0.0
    gamma: float = 0.5
    step_epochs: int = 10

    @property
    def enabled(self) -> bool:
        return self.mode != "none"


def _blank(raw) -> str:
    if raw is None:
        return ""
    return str(raw).strip().lower()


def _positive_int(raw, default: int, name: str) -> int:
    text = _blank(raw)
    if text in _OFF:
        return int(default)
    try:
        value = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}.")
    return int(value)


def _unit_factor(raw, default: float, name: str) -> float:
    text = _blank(raw)
    if text in _OFF:
        return float(default)
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float in [0, 1], got {raw!r}.") from exc
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a float in [0, 1], got {raw!r}.")
    return float(value)


def lr_decay_from_config(cfg) -> LrDecaySchedule:
    """Read the decay keys. Missing and blank match ``LrDecaySchedule()``."""
    mode = _blank(cfg.get("Training", "lr_decay_after_cap", fallback="none"))
    if mode in _OFF:
        mode = "none"
    if mode not in ("none", "cosine", "step"):
        raise ValueError(
            "lr_decay_after_cap must be none, cosine, or step, "
            f"got {mode!r}."
        )
    return LrDecaySchedule(
        mode=mode,
        epochs=_positive_int(
            cfg.get("Training", "lr_decay_epochs", fallback=None),
            100,
            "lr_decay_epochs",
        ),
        min_factor=_unit_factor(
            cfg.get("Training", "lr_decay_min_factor", fallback=None),
            0.0,
            "lr_decay_min_factor",
        ),
        gamma=_unit_factor(
            cfg.get("Training", "lr_decay_gamma", fallback=None),
            0.5,
            "lr_decay_gamma",
        ),
        step_epochs=_positive_int(
            cfg.get("Training", "lr_decay_step_epochs", fallback=None),
            10,
            "lr_decay_step_epochs",
        ),
    )


def learning_rate_multiplier(epoch, cap_epoch, schedule: LrDecaySchedule) -> float:
    """Scale applied to each parameter group's original learning rate.

    ``1`` when decay is off, the cap has not been reached, or ``epoch``
    is still before ``cap_epoch``. At the cap epoch the scale is ``1``
    (cosine has not moved; step has not fired).
    """
    if schedule is None or not schedule.enabled:
        return 1.0
    if cap_epoch is None or int(epoch) < int(cap_epoch):
        return 1.0
    elapsed = int(epoch) - int(cap_epoch)
    if schedule.mode == "cosine":
        span = int(schedule.epochs)
        if span <= 0:
            return float(schedule.min_factor)
        progress = min(elapsed / float(span), 1.0)
        floor = float(schedule.min_factor)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule.mode == "step":
        steps = elapsed // int(schedule.step_epochs)
        return float(schedule.gamma) ** int(steps)
    return 1.0


def apply_lr_multiplier(optimizer, base_lrs, factor: float) -> None:
    """Write ``base * factor`` into each param group, in construction order."""
    scale = float(factor)
    for group, base in zip(optimizer.param_groups, base_lrs):
        group["lr"] = float(base) * scale


def at_auto_cap(auto, limit) -> bool:
    """True once the autonomous ratio has reached ``auto_warm_limit``.

    The curriculum stops with ``auto >= limit`` after ``min(limit, ...)``.
    A tiny tolerance covers a value that landed on the limit through the
    ``0.1 * limit`` float steps.
    """
    return float(auto) >= float(limit) - 1e-9

"""What the model was actually fed, from the masks of one epoch.

``mix_inputs_with_outputs`` ignores the mode selector at ``t == 0`` and
returns the (NaN-imputed) input. Later steps are teacher-forced only
when the mode selector is 0. A noise selector above 0 replaces that
input, so those steps are not counted as observed. A missing entry is
imputed before the mix, so it is never an observation.

Stretches are runs of consecutive steps that were not fed an observation,
taken along time and pooled over batch and channel.
"""

from __future__ import annotations

import math

import numpy as np


def _as_array(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def fed_observation_mask(observed, selector, noise_selector=None) -> np.ndarray:
    """Boolean mask, time on axis 0. True where a finite observation is fed.

    ``observed`` is true on finite ground-truth entries. ``selector`` is
    the autonomous mode (0 teacher-forced, 1 autonomous). Both broadcast
    to a common shape.
    """
    observed_arr = _as_array(observed).astype(bool)
    selector_arr = _as_array(selector).astype(np.float64)
    observed_arr, selector_arr = np.broadcast_arrays(observed_arr, selector_arr)
    fed = observed_arr.copy()
    if fed.shape[0] == 0:
        return fed
    not_tf = selector_arr > 0.0
    if fed.shape[0] > 1:
        fed[1:] = fed[1:] & ~not_tf[1:]
    if noise_selector is not None:
        noise = _as_array(noise_selector).astype(np.float64)
        noise = np.broadcast_to(noise, fed.shape)
        if fed.shape[0] > 1:
            fed[1:] = fed[1:] & ~(noise[1:] > 0.0)
    return fed


def stretch_totals(not_fed) -> tuple[int, int, int]:
    """``(sum of run lengths, number of runs, longest run)`` along axis 0."""
    mask = np.asarray(not_fed, dtype=bool)
    if mask.ndim == 0:
        mask = mask.reshape(1, 1)
    elif mask.ndim == 1:
        mask = mask.reshape(-1, 1)
    else:
        mask = mask.reshape(mask.shape[0], -1)
    total = 0
    count = 0
    longest = 0
    for column in range(mask.shape[1]):
        col = mask[:, column]
        if not col.any():
            continue
        edges = np.diff(col.astype(np.int8), prepend=0, append=0)
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        lengths = ends - starts
        total += int(lengths.sum())
        count += int(lengths.size)
        longest = max(longest, int(lengths.max()))
    return total, count, longest


class EpochFeedStats:
    """Accumulates observation rate and autonomous-stretch stats."""

    def __init__(self):
        self.fed = 0
        self.total = 0
        self.stretch_sum = 0
        self.stretch_count = 0
        self.stretch_max = 0

    def update(self, observed, selector, noise_selector=None) -> None:
        fed = fed_observation_mask(observed, selector, noise_selector)
        self.fed += int(fed.sum())
        self.total += int(fed.size)
        total, count, longest = stretch_totals(~fed)
        self.stretch_sum += int(total)
        self.stretch_count += int(count)
        if longest > self.stretch_max:
            self.stretch_max = int(longest)

    def observation_rate(self) -> float:
        if self.total <= 0:
            return float("nan")
        return float(self.fed) / float(self.total)

    def mean_stretch(self) -> float:
        if self.stretch_count <= 0:
            return 0.0
        return float(self.stretch_sum) / float(self.stretch_count)

    def max_stretch(self) -> float:
        return float(self.stretch_max)


def global_grad_norm(parameters) -> float:
    """L2 norm of the gradients, the quantity ``clip_grad_norm_`` returns.

    Does not modify the gradients. Parameters with no gradient are skipped.
    """
    total = 0.0
    for param in parameters:
        grad = getattr(param, "grad", None)
        if grad is None:
            continue
        total += float(grad.detach().float().pow(2).sum().item())
    if total <= 0.0 and not math.isfinite(total):
        return float("nan")
    return float(math.sqrt(total))

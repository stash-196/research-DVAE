"""Held-out test metrics at the selected best epoch.

D_stsp is ``state_space_kl(..., use_gmm=True)``, the corrected GMM
Monte Carlo KL (samples from the true GMM, seed 0), the same call as
``run_geometry_analysis._safe_kld``. D_stsp_binned is the histogram
estimator (``use_gmm=False``) averaged over the same free-run tails,
with the same length floor and NaN rules. A non-finite score or a
raised error leaves that field null. Hellinger is the free-run spectrum
error (``free_run_spectrum_error`` / ``power_spectrum_error``), and d60
is ``error_drift_total_varnorm`` on the same fixed-window protocol as
validation (teacher-forced prefix, then the drift horizon). A missing
test split is a warning and a skip. Any other failure is recorded and
does not raise.
"""

from __future__ import annotations

import json
import logging
import math
import os

import numpy as np
import torch

from dvae.checkpoint_state import clone_module_state_dict
from dvae.dataset.dataset_builder import build_dataloader
from dvae.eval.utils.durstewitz_eval_metrics import state_space_kl
from dvae.eval.utils.local_drift_analysis import (
    fork_tf_and_auto,
    score_fixed_validation_windows,
    x_true_variance,
)
from dvae.eval.utils.spectrum_validation import capture_fixed_spectrum_windows

_log = logging.getLogger(__name__)


def _json_number(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _safe_state_space_kl(gt, pr, use_gmm=True) -> float:
    """State-space KL with the geometry length floor.

    ``use_gmm=True`` matches ``run_geometry_analysis._safe_kld`` (corrected
    GMM). ``use_gmm=False`` is the binned histogram estimator on the same
    arrays. A raised error or a non-finite value is NaN. There is no
    substitute score.
    """
    label = "D_stsp" if use_gmm else "D_stsp_binned"
    min_n = 10
    if gt is None or pr is None or len(gt) < min_n or len(pr) < min_n:
        return float("nan")
    try:
        value = float(state_space_kl(gt, pr, use_gmm=use_gmm))
    except Exception as exc:
        _log.warning("%s state_space_kl failed (%s); leaving it null.", label, exc)
        return float("nan")
    if not math.isfinite(value):
        _log.warning("%s state_space_kl was non-finite; leaving it null.", label)
        return float("nan")
    return value


def _mean_window_kl(truths, autonomous, tf_steps, *, use_gmm) -> float:
    """Mean state-space KL on the free-run tail. Non-finite windows are left out."""
    label = "D_stsp" if use_gmm else "D_stsp_binned"
    scores = []
    for truth, auto in zip(truths, autonomous):
        gt = np.asarray(truth, dtype=np.float64)[int(tf_steps) :]
        pr = np.asarray(auto, dtype=np.float64)[int(tf_steps) :]
        if gt.ndim == 1:
            gt = gt.reshape(-1, 1)
            pr = pr.reshape(-1, 1)
        finite = np.isfinite(gt).all(axis=1) & np.isfinite(pr).all(axis=1)
        gt = gt[finite]
        pr = pr[finite]
        value = _safe_state_space_kl(gt, pr, use_gmm=use_gmm)
        if math.isfinite(value):
            scores.append(float(value))
    if not scores:
        _log.warning(
            "%s left null: state_space_kl was non-finite or failed "
            "on every test window.",
            label,
        )
        return float("nan")
    return float(np.mean(np.asarray(scores, dtype=np.float64)))


def _state_space_distance(truths, autonomous, tf_steps, embed_dim, embed_tau) -> float:
    """Mean GMM D_stsp on the free-run tail. Non-finite windows are left out.

    ``embed_dim`` and ``embed_tau`` are accepted so callers stay stable.
    ``state_space_kl`` is invoked exactly as ``_safe_kld`` invokes it
    (``use_gmm=True``, no other overrides). No finite window means NaN,
    which the JSON writer stores as null.
    """
    del embed_dim, embed_tau
    return _mean_window_kl(truths, autonomous, tf_steps, use_gmm=True)


def _state_space_distance_binned(
    truths, autonomous, tf_steps, embed_dim, embed_tau
) -> float:
    """Mean binned D_stsp on the same free-run tails as ``_state_space_distance``."""
    del embed_dim, embed_tau
    return _mean_window_kl(truths, autonomous, tf_steps, use_gmm=False)


def _trajectories(model, windows, tf_steps, device, observation_process):
    truths = []
    autonomous = []
    with torch.no_grad():
        for window in windows:
            arr = np.asarray(window, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            batch = torch.as_tensor(arr, dtype=torch.float32, device=device).unsqueeze(1)
            _truth, _tf, recon_auto = fork_tf_and_auto(
                model,
                batch,
                flip_point=int(tf_steps),
                device=device,
                observation_process=observation_process,
            )
            truths.append(arr)
            autonomous.append(recon_auto[:, 0, :].detach().cpu().numpy())
    return truths, autonomous


def score_test_windows(
    model,
    dataset,
    *,
    n_windows,
    window_len,
    tf_steps,
    horizon,
    device,
    observation_process,
    embed_dim,
    embed_tau,
) -> dict:
    """D_stsp, D_stsp_binned, Hellinger, and d60 on fixed test windows."""
    windows, info = capture_fixed_spectrum_windows(
        dataset,
        n_windows=int(n_windows),
        window_len=int(window_len),
        tf_steps=int(tf_steps),
        return_info=True,
    )
    variance = x_true_variance(windows, observation_process)
    scored = score_fixed_validation_windows(
        model,
        windows,
        tf_steps=int(tf_steps),
        horizon=int(horizon),
        variance=variance,
        observation_process=observation_process,
        device=device,
        rosenstein=False,
    )
    truths, autonomous = _trajectories(
        model, windows, tf_steps, device, observation_process
    )
    d_stsp = _state_space_distance(
        truths, autonomous, tf_steps, embed_dim, embed_tau
    )
    d_stsp_binned = _state_space_distance_binned(
        truths, autonomous, tf_steps, embed_dim, embed_tau
    )
    return {
        "D_stsp": _json_number(d_stsp),
        "D_stsp_binned": _json_number(d_stsp_binned),
        "hellinger": _json_number(scored.get("spectrum")),
        "d60": _json_number(scored.get("error_drift_total_varnorm")),
        "n_windows": int(len(windows)),
        "window_len": int(window_len),
        "tf_steps": int(tf_steps),
        "horizon": int(horizon),
        "skipped": False,
        "reason": "",
        "window_starts": (
            None
            if info is None
            else [int(value) for value in np.asarray(info["starts"]).tolist()]
        ),
    }


def _write_json(path, payload) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def run_heldout_test_eval(
    model,
    best_state_dict,
    *,
    dataset_name,
    dataset_config,
    save_dir,
    n_windows,
    window_len,
    tf_steps,
    horizon,
    device,
    observation_process,
    embed_dim,
    embed_tau,
    best_epoch,
    cap_epoch,
    selected_before_cap,
    logger=None,
) -> dict:
    """Score the test split with the best weights. Never raises.

    The live weights are restored afterwards. The JSON sits next to the
    saved best model as ``test_metrics.json``.
    """
    path = os.path.join(save_dir, "test_metrics.json")
    base = {
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "p_auto_cap_epoch": None if cap_epoch is None else int(cap_epoch),
        "selected_before_cap": bool(selected_before_cap),
        "D_stsp": None,
        "D_stsp_binned": None,
        "hellinger": None,
        "d60": None,
        "skipped": False,
        "reason": "",
    }

    def finish(payload, level, message):
        if logger is not None and message:
            log = logger.warning if level == "warning" else logger.error
            log(message)
        _write_json(path, payload)
        return payload

    saved_mode = model.training
    saved_state = clone_module_state_dict(model.state_dict())
    try:
        model.load_state_dict(best_state_dict)
        model.eval()
        try:
            loader = build_dataloader(dataset_name, dataset_config, "test")
        except TypeError:
            loader = build_dataloader(dataset_name, dataset_config, "test")
        dataset = getattr(loader, "dataset", None)
        if dataset is None or len(dataset) == 0:
            base["skipped"] = True
            base["reason"] = "test split is empty"
            return finish(
                base,
                "warning",
                "Held-out test eval skipped: the test split is empty.",
            )
        metrics = score_test_windows(
            model,
            dataset,
            n_windows=n_windows,
            window_len=window_len,
            tf_steps=tf_steps,
            horizon=horizon,
            device=device,
            observation_process=observation_process,
            embed_dim=embed_dim,
            embed_tau=embed_tau,
        )
        base.update(metrics)
        if logger is not None:
            logger.info(
                "Held-out test at best epoch {}: D_stsp={} D_stsp_binned={} "
                "hellinger={} d60={} (windows {}, tf_steps {}, horizon {}).".format(
                    base["best_epoch"],
                    base["D_stsp"],
                    base["D_stsp_binned"],
                    base["hellinger"],
                    base["d60"],
                    base.get("n_windows"),
                    base.get("tf_steps"),
                    base.get("horizon"),
                )
            )
        _write_json(path, base)
        return base
    except FileNotFoundError as exc:
        base["skipped"] = True
        base["reason"] = "no test split: {}".format(exc)
        return finish(
            base,
            "warning",
            "Held-out test eval skipped: no test split ({}).".format(exc),
        )
    except Exception as exc:
        text = str(exc)
        missing = (
            "test" in text.lower()
            and (
                "split" in text.lower()
                or "no such file" in text.lower()
                or "not found" in text.lower()
            )
        )
        if missing or isinstance(exc, FileNotFoundError):
            base["skipped"] = True
            base["reason"] = "no test split: {}".format(exc)
            return finish(
                base,
                "warning",
                "Held-out test eval skipped: no test split ({}).".format(exc),
            )
        base["skipped"] = True
        base["reason"] = "test eval failed: {}".format(exc)
        return finish(
            base,
            "error",
            "Held-out test eval failed and was skipped so the saved model "
            "is kept: {}".format(exc),
        )
    finally:
        try:
            model.load_state_dict(saved_state)
            model.train(saved_mode)
        except Exception as exc:
            if logger is not None:
                logger.error(
                    "Could not restore training weights after the held-out "
                    "test eval: {}".format(exc)
                )

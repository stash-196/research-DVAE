"""Appendix B base-error / drift terms on the fixed validation windows.

Synthetic arrays and a fake model. No dataset files.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from dvae.eval.utils.local_drift_analysis import (
    drift_metrics_from_series,
    enforce_drift_span,
    observed_entry_mask,
    score_fixed_validation_windows,
    x_true_variance,
)
from dvae.run_options import (
    parse_val_criteria,
    parse_val_drift_horizon,
    selection_criterion_value,
    spectrum_monitoring_enabled,
)
from dvae.visualizers.visualize_training_metrics import (
    build_val_criteria_figure,
    cross_symlog_linthresh,
)


def _windows():
    truth = np.array(
        [
            [0.0, 1.0, 4.0],
            [1.0, 0.0, 4.0],
            [0.5, 1.5, 4.0],
            [1.5, 0.5, 4.0],
            [0.2, 1.2, 4.0],
            [1.2, 0.2, 4.0],
            [0.8, 1.8, 4.0],
            [1.8, 0.7, 4.0],
            [0.3, 1.1, 4.0],
            [1.1, 0.4, 4.0],
            [0.6, 1.4, 4.0],
            [1.4, 0.9, 4.0],
        ],
        dtype=np.float64,
    )
    teacher = truth + np.array(
        [
            [0.1, -0.2, 0.2],
            [0.0, 0.1, 0.2],
            [-0.1, 0.2, 0.2],
            [0.2, -0.1, 0.2],
            [0.3, 0.1, 0.2],
            [-0.2, 0.4, 0.2],
            [0.1, -0.3, 0.2],
            [0.4, 0.2, 0.2],
            [-0.1, 0.2, 0.2],
            [0.2, -0.2, 0.2],
            [0.0, 0.1, 0.2],
            [0.1, 0.0, 0.2],
        ]
    )
    delta = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.5],
            [0.2, -0.1, 0.5],
            [0.5, 0.2, 0.5],
            [-0.4, 0.3, 0.5],
            [0.1, -0.2, 0.5],
            [0.3, 0.4, 0.5],
            [0.2, 0.1, 0.5],
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.5],
        ]
    )
    autonomous = teacher + delta
    return truth, teacher, autonomous


def test_base_error_cross_and_drift_sum_to_auto_mse():
    truth, teacher, autonomous = _windows()
    flip, horizon = 4, 6
    # An unobserved entry inside the horizon must not enter the means.
    truth = truth.copy()
    teacher = teacher.copy()
    autonomous = autonomous.copy()
    truth[5, 1] = np.nan
    teacher[5, 1] = 80.0
    autonomous[5, 1] = -40.0
    variance = x_true_variance([truth])
    metrics = drift_metrics_from_series(
        [truth], [teacher], [autonomous], flip, horizon, variance
    )
    span = slice(flip, flip + horizon)
    mask = observed_entry_mask(truth[span])
    auto_err = autonomous[span] - truth[span]
    auto_mse = float(np.mean(auto_err[mask] ** 2))
    assert (
        metrics["base_error"]
        + metrics["error_drift_cross"]
        + metrics["auto_drift"]
    ) == pytest.approx(auto_mse)
    assert metrics["error_drift_total"] == pytest.approx(auto_mse)
    assert metrics["recon_k"] == pytest.approx(metrics["error_drift_total"])
    assert metrics["recon_k"] == pytest.approx(auto_mse)
    assert metrics["auto_drift_k"] == pytest.approx(metrics["auto_drift"])
    assert not mask[1, 1]

    blown = autonomous.copy()
    blown[5, 1] = 1.0e6
    again = drift_metrics_from_series(
        [truth], [teacher], [blown], flip, horizon, variance
    )
    assert again["error_drift_total"] == pytest.approx(metrics["error_drift_total"])
    assert again["recon_k"] == pytest.approx(metrics["recon_k"])

    scale = variance.reshape(1, -1)
    usable = mask & np.isfinite(scale) & (scale > 0.0)
    broadcast = np.broadcast_to(scale, auto_err.shape)
    norm_mse = float(np.mean((auto_err[usable] ** 2) / broadcast[usable]))
    assert (
        metrics["base_error_varnorm"]
        + metrics["auto_drift_varnorm"]
        + metrics["error_drift_cross_varnorm"]
    ) == pytest.approx(norm_mse)
    assert metrics["error_drift_total_varnorm"] == pytest.approx(norm_mse)
    assert variance[2] == pytest.approx(0.0)
    assert not usable[:, 2].any()
    assert mask[:, 2].all()

    step = autonomous[flip] - teacher[flip]
    step_mask = observed_entry_mask(truth[flip : flip + 1])[0]
    assert metrics["auto_drift_k1"] == pytest.approx(float(np.mean(step[step_mask] ** 2)))
    prefix = slice(flip, flip + 5)
    prefix_mask = observed_entry_mask(truth[prefix])
    prefix_d = autonomous[prefix] - teacher[prefix]
    assert metrics["auto_drift_k5"] == pytest.approx(
        float(np.mean(prefix_d[prefix_mask] ** 2))
    )
    assert metrics["auto_drift_k5"] != pytest.approx(metrics["auto_drift"])


def test_indicate_mask_ignores_the_mask_channel():
    truth, teacher, autonomous = _windows()
    signal = truth[:, :1]
    mask_channel = np.zeros((truth.shape[0], 1))
    paired = np.concatenate([signal, mask_channel], axis=1)
    tf = paired.copy()
    auto = paired.copy()
    auto[4:10, 0] += 0.5
    auto[4:10, 1] += 10.0
    variance = x_true_variance([paired], "only_x_indicate")
    metrics = drift_metrics_from_series(
        [paired],
        [tf],
        [auto],
        4,
        6,
        variance,
        observation_process="only_x_indicate",
    )
    assert metrics["base_error"] == pytest.approx(0.0)
    assert metrics["auto_drift"] == pytest.approx(0.25)
    assert metrics["error_drift_cross"] == pytest.approx(0.0)
    assert metrics["error_drift_total"] == pytest.approx(0.25)
    assert metrics["recon_k"] == pytest.approx(metrics["error_drift_total"])


class _ShiftAuto:
    device = "cpu"

    def __call__(self, batch, mode_selector=None, inference_mode=None):
        out = batch.clone()
        if mode_selector is None:
            return out
        return torch.where(mode_selector > 0.5, out + 0.5, out)


def test_fixed_windows_score_drift_with_the_same_flip():
    length = 16
    step = np.arange(length, dtype=np.float32)
    window = np.column_stack([step, step + 3.0])
    windows = [window, window + 1.0]
    flip, horizon = 6, 5
    variance = x_true_variance(windows)
    scored = score_fixed_validation_windows(
        _ShiftAuto(), windows, flip, horizon, variance, None, "cpu"
    )
    assert scored["base_error"] == pytest.approx(0.0, abs=1e-6)
    assert scored["auto_drift"] == pytest.approx(0.25, abs=1e-6)
    assert scored["error_drift_cross"] == pytest.approx(0.0, abs=1e-6)
    assert scored["error_drift_total"] == pytest.approx(
        scored["base_error"] + scored["error_drift_cross"] + scored["auto_drift"]
    )
    assert scored["recon_k"] == pytest.approx(scored["error_drift_total"])
    assert scored["auto_drift_k1"] == pytest.approx(scored["auto_drift"])
    assert scored["auto_drift_k"] == pytest.approx(scored["auto_drift"])
    # A constant shift is removed before the periodogram, so the free-run
    # spectrum matches and Hellinger is 0 (clipped, no longer NaN). Drift
    # still sees it.
    assert scored["spectrum"] == pytest.approx(0.0, abs=1e-6)
    for key in (
        "time_val_forward",
        "time_spectrum",
        "time_drift",
        "time_rosenstein",
    ):
        assert key in scored
        assert np.isfinite(scored[key])
        assert scored[key] >= 0.0
    with pytest.raises(ValueError, match="exceeds window length"):
        enforce_drift_span(length, flip, 20)


def test_drift_horizon_and_criteria_defaults():
    assert parse_val_drift_horizon(None) == 60
    assert parse_val_drift_horizon("") == 60
    assert parse_val_drift_horizon("off") == 60
    assert parse_val_drift_horizon("12") == 12
    with pytest.raises(ValueError, match=">= 5"):
        parse_val_drift_horizon("4")
    assert parse_val_criteria(None) == ("recon", "spectrum")
    assert parse_val_criteria("drift") == ("auto_drift",)
    assert parse_val_criteria("cross") == ("error_drift_cross",)
    assert parse_val_criteria("auto_total") == ("error_drift_total",)
    assert parse_val_criteria("recon,base_error,auto_total") == (
        "recon",
        "base_error",
        "error_drift_total",
    )
    assert parse_val_criteria("auto_drift,error_drift_cross") == (
        "auto_drift",
        "error_drift_cross",
    )
    with pytest.raises(ValueError, match="repeats"):
        parse_val_criteria("drift,auto_drift")
    assert spectrum_monitoring_enabled(("recon",), legacy=True) is False
    assert spectrum_monitoring_enabled(("drift",), legacy=True) is True
    assert spectrum_monitoring_enabled(("base_error", "cross"), legacy=True) is True
    assert parse_val_criteria(
        "recon_k,ftle,rosenstein_lle,auto_drift_k1,base_error_varnorm"
    ) == (
        "recon_k",
        "ftle",
        "rosenstein_lle",
        "auto_drift_k1",
        "base_error_varnorm",
    )
    assert parse_val_criteria("error_drift_cross_varnorm,auto_drift_k5,auto_drift_k") == (
        "error_drift_cross_varnorm",
        "auto_drift_k5",
        "auto_drift_k",
    )
    assert spectrum_monitoring_enabled(("recon_k",), legacy=True) is True
    assert spectrum_monitoring_enabled(("ftle",), legacy=True) is True
    assert spectrum_monitoring_enabled(("rosenstein_lle",), legacy=True) is True
    assert spectrum_monitoring_enabled(("auto_drift_k1",), legacy=True) is True
    assert spectrum_monitoring_enabled(("error_drift_cross_varnorm",), legacy=True) is True
    with pytest.raises(ValueError, match="auto_total"):
        parse_val_criteria("energy")


def test_selection_uses_abs_cross_and_distance_to_gt_lle():
    assert selection_criterion_value("recon", 1.5) == 1.5
    assert selection_criterion_value("error_drift_cross", -0.4) == pytest.approx(0.4)
    assert selection_criterion_value(
        "error_drift_cross_varnorm", -0.2
    ) == pytest.approx(0.2)
    assert selection_criterion_value("cross", 0.3) == pytest.approx(0.3)
    assert selection_criterion_value("ftle", 1.2, gt_lle=0.9) == pytest.approx(0.3)
    assert selection_criterion_value(
        "rosenstein_lle", 0.4, gt_lle=0.9
    ) == pytest.approx(0.5)
    assert selection_criterion_value("recon_k", 2.0) == 2.0
    assert selection_criterion_value("auto_drift_k5", 0.2) == 0.2
    with pytest.raises(ValueError, match="GT LLE"):
        selection_criterion_value("ftle", 0.1)


def _warmup_colors(ax):
    colors = []
    for line in ax.lines:
        x = np.asarray(line.get_xdata(), dtype=float)
        if x.size >= 2 and np.allclose(x, x[0]):
            colors.append(line.get_color())
    return colors


def test_drift_layouts_share_range_and_keep_markers():
    from dvae.visualizers.visualize_training_metrics import build_drift_panels_figure

    drift = {
        "base_error": [1.0, 2.0],
        "auto_drift": [0.4, 0.2],
        "error_drift_cross": [0.1, -0.1],
        "error_drift_total": [1.5, 2.1],
        "base_error_varnorm": [0.5, 1.0],
        "auto_drift_varnorm": [0.2, 0.1],
        "error_drift_cross_varnorm": [0.05, -0.05],
        "error_drift_total_varnorm": [0.75, 1.05],
    }
    recon_k = [1.5, 2.1]
    lyapunov = {
        "ftle": [0.02, 0.05],
        "lle_mean": [0.4, 0.3],
        "lle_std": [0.01, 0.02],
        "lle_gt": 0.69,
    }
    fig = build_val_criteria_figure(
        ("recon", "drift"),
        [0.5, 2.5],
        [0.3, 2.3],
        [2.0, 4.0],
        [0, 3],
        [0, 4],
        [0],
        [0, 6],
        "VRNN",
        "ss",
        "none",
        best_epoch=1,
        drift=drift,
        recon_k=recon_k,
        lyapunov=lyapunov,
    )
    titles = [ax.get_legend().get_title().get_text() for ax in fig.axes]
    assert titles == [
        "VRNN: recon (selected)",
        "VRNN: spectrum error",
        "VRNN: drift terms",
        "VRNN: Lyapunov",
        "VRNN: selection score",
    ]
    overlay = fig.axes[2]
    labels = [line.get_label() for line in overlay.lines]
    assert "recon_k" in labels
    assert "auto_drift (selected)" in labels
    assert "error_drift_cross" in labels
    recon_line = next(line for line in overlay.lines if line.get_label() == "recon_k")
    total_line = next(
        line for line in overlay.lines if line.get_label() == "error_drift_total"
    )
    assert recon_line.get_linewidth() > total_line.get_linewidth()
    assert recon_line.get_zorder() < total_line.get_zorder()
    assert list(overlay.lines).index(recon_line) < list(overlay.lines).index(total_line)
    cross = next(
        line for line in overlay.lines if line.get_label() == "error_drift_cross"
    )
    assert float(np.asarray(cross.get_ydata(), dtype=float)[-1]) < 0.0
    lyap = fig.axes[3]
    lyap_labels = [line.get_label() for line in lyap.lines]
    assert "finite-time exponent" in lyap_labels
    assert "Rosenstein LLE" in lyap_labels
    assert "GT LLE" in lyap_labels
    band_labels = [coll.get_label() for coll in lyap.collections]
    assert "Rosenstein ± std" in band_labels
    picked = build_val_criteria_figure(
        ("recon_k", "ftle", "rosenstein_lle"),
        [0.5, 2.5],
        [0.3, 2.3],
        [2.0, 4.0],
        [0, 3],
        [0, 4],
        [0],
        [0, 6],
        "VRNN",
        "ss",
        "none",
        best_epoch=1,
        drift=drift,
        recon_k=recon_k,
        lyapunov=lyapunov,
    )
    picked_overlay = [line.get_label() for line in picked.axes[2].lines]
    assert "recon_k (selected)" in picked_overlay
    assert "auto_drift (selected)" not in picked_overlay
    picked_lyap = [line.get_label() for line in picked.axes[3].lines]
    assert "finite-time exponent (selected)" in picked_lyap
    assert "Rosenstein LLE (selected)" in picked_lyap
    for ax in fig.axes:
        colors = _warmup_colors(ax)
        assert colors.count("c") == 2
        assert colors.count("r") == 2
        assert "g" not in colors
        assert colors.count("m") == 2
    best = [
        [
            float(np.asarray(line.get_ydata(), dtype=float).reshape(-1)[0])
            for line in ax.lines
            if line.get_label() == "best epoch"
        ]
        for ax in fig.axes
    ]
    assert best[0] == [2.5]
    assert best[2] == [2.1]
    assert best[-1] == [4.0]

    log_fig = build_val_criteria_figure(
        ("recon", "auto_drift"),
        [0.5, 2.5],
        [0.3, 2.3],
        [2.0, 4.0],
        [0, 3],
        [0, 4],
        [0],
        [0, 6],
        "VRNN",
        "ss",
        "none",
        best_epoch=1,
        drift=drift,
        recon_k=recon_k,
        lyapunov=lyapunov,
        log_scale=True,
    )
    assert all(ax.get_yscale() == "symlog" for ax in log_fig.axes)
    # |cross| is 0.1 on both epochs, so the 10th percentile is 0.1.
    assert log_fig.axes[2].yaxis._scale.linthresh == pytest.approx(
        cross_symlog_linthresh(drift["error_drift_cross"])
    )
    assert cross_symlog_linthresh([0.1, -0.1]) == pytest.approx(0.1)
    assert cross_symlog_linthresh([1e-8, -1e-8]) == pytest.approx(1e-4)
    log_cross = next(
        line
        for line in log_fig.axes[2].lines
        if line.get_label() == "error_drift_cross"
    )
    assert float(np.asarray(log_cross.get_ydata(), dtype=float)[-1]) < 0.0

    panels = build_drift_panels_figure(
        drift,
        [0, 3],
        [0, 4],
        [0],
        [0, 6],
        "VRNN",
        "ss",
        "none",
        criteria=("drift",),
        best_epoch=1,
    )
    panel_titles = [ax.get_legend().get_title().get_text() for ax in panels.axes]
    assert panel_titles == [
        "VRNN: base_error",
        "VRNN: auto_drift (selected)",
        "VRNN: error_drift_cross",
        "VRNN: error_drift_total",
    ]
    ylims = [ax.get_ylim() for ax in panels.axes]
    assert ylims[0] == ylims[1] == ylims[2] == ylims[3]
    assert ylims[0][0] < 0.0
    log_panels = build_drift_panels_figure(
        drift,
        [0, 3],
        [0, 4],
        [0],
        [0, 6],
        "VRNN",
        "ss",
        "none",
        criteria=("auto_drift",),
        best_epoch=1,
        log_scale=True,
    )
    assert all(ax.get_yscale() == "symlog" for ax in log_panels.axes)
    assert log_panels.axes[2].yaxis._scale.linthresh == pytest.approx(0.1)
    assert [ax.get_ylim() for ax in log_panels.axes][0] == [
        ax.get_ylim() for ax in log_panels.axes
    ][-1]
    var_fig = build_val_criteria_figure(
        ("recon", "auto_drift"),
        [0.5, 2.5],
        [0.3, 2.3],
        [2.0, 4.0],
        [0, 3],
        [0, 4],
        [0],
        [0, 6],
        "VRNN",
        "ss",
        "none",
        best_epoch=1,
        drift=drift,
        recon_k=recon_k,
        lyapunov=lyapunov,
        normalized=True,
    )
    assert [ax.get_legend().get_title().get_text() for ax in var_fig.axes][2] == (
        "VRNN: drift terms / var"
    )
    var_labels = [line.get_label() for line in var_fig.axes[2].lines]
    assert "recon_k / var" in var_labels
    assert "auto_drift / var" in var_labels
    assert "auto_drift / var (selected)" not in var_labels
    var_best = next(
        line for line in var_fig.axes[2].lines if line.get_label() == "best epoch"
    )
    assert float(np.asarray(var_best.get_ydata(), dtype=float).reshape(-1)[0]) == 1.05
    var_panels = build_drift_panels_figure(
        drift,
        [0, 3],
        [0, 4],
        [0],
        [0, 6],
        "VRNN",
        "ss",
        "none",
        criteria=("auto_drift",),
        best_epoch=1,
        normalized=True,
    )
    assert [ax.get_legend().get_title().get_text() for ax in var_panels.axes] == [
        "VRNN: base_error / var",
        "VRNN: auto_drift / var",
        "VRNN: error_drift_cross / var",
        "VRNN: error_drift_total / var",
    ]
    marked = build_drift_panels_figure(
        drift,
        [0, 3],
        [0, 4],
        [0],
        [0, 6],
        "VRNN",
        "ss",
        "none",
        criteria=("auto_drift_varnorm",),
        best_epoch=1,
        normalized=True,
    )
    assert [ax.get_legend().get_title().get_text() for ax in marked.axes][1] == (
        "VRNN: auto_drift / var (selected)"
    )
    var_panel_best = [
        float(np.asarray(line.get_ydata(), dtype=float).reshape(-1)[0])
        for ax in var_panels.axes
        for line in ax.lines
        if line.get_label() == "best epoch"
    ]
    assert var_panel_best == [1.0, 0.1, -0.05, 1.05]
    for ax in list(panels.axes) + list(log_panels.axes):
        colors = _warmup_colors(ax)
        assert "c" in colors and "r" in colors and "m" in colors


def _column_axes(fig, col):
    chosen = [
        ax
        for ax in fig.axes
        if ax.get_subplotspec().colspan.start == col
    ]
    chosen.sort(key=lambda ax: ax.get_subplotspec().rowspan.start)
    return chosen


def test_combined_criteria_drift_figure_is_four_by_two():
    from dvae.visualizers.visualize_training_metrics import (
        build_drift_panels_figure,
        build_val_criteria_drift_combined_figure,
        build_val_criteria_figure,
    )

    drift = {
        "base_error": [1.0, 2.0],
        "auto_drift": [0.4, 0.2],
        "error_drift_cross": [0.1, -0.1],
        "error_drift_total": [1.5, 2.1],
    }
    lyapunov = {
        "ftle": [0.02, 0.05],
        "lle_mean": [0.4, 0.3],
        "lle_std": [0.01, 0.02],
        "lle_gt": 0.69,
    }
    args = dict(
        criteria=("recon",),
        val_loss=[0.5, 2.5],
        val_spectrum=[0.3, 2.3],
        val_criteria_score=[2.0, 4.0],
        kl_warm_epochs=[0, 3],
        auto_warm_epochs=[0, 4],
        noise_warm_epochs=[0],
        sequence_len_epochs=[0, 6],
        model_name="VRNN",
        auto_sampling_method="ss",
        noise_sampling_method="none",
        best_epoch=1,
        drift=drift,
        recon_k=[1.5, 2.1],
        lyapunov=lyapunov,
        log_scale=True,
    )
    criteria = build_val_criteria_figure(**args)
    panels = build_drift_panels_figure(
        drift,
        args["kl_warm_epochs"],
        args["auto_warm_epochs"],
        args["noise_warm_epochs"],
        args["sequence_len_epochs"],
        args["model_name"],
        args["auto_sampling_method"],
        args["noise_sampling_method"],
        criteria=args["criteria"],
        best_epoch=args["best_epoch"],
        log_scale=True,
    )
    combined = build_val_criteria_drift_combined_figure(**args)
    assert len(criteria.axes) == 4
    assert len(panels.axes) == 4
    assert len(combined.axes) == 8
    assert combined.axes[0].get_subplotspec().get_gridspec().get_geometry() == (4, 2)
    width, height = combined.get_size_inches()
    assert width == pytest.approx(18)
    assert height == pytest.approx(5.5 * 4)
    left = _column_axes(combined, 0)
    right = _column_axes(combined, 1)
    assert [ax.get_legend().get_title().get_text() for ax in left] == [
        ax.get_legend().get_title().get_text() for ax in criteria.axes
    ]
    assert [ax.get_legend().get_title().get_text() for ax in right] == [
        ax.get_legend().get_title().get_text() for ax in panels.axes
    ]
    assert all(ax.get_yscale() == "symlog" for ax in right)
    assert right[0].get_ylim() == right[-1].get_ylim()
    assert [ax.get_xlabel() for ax in left] == ["", "", "", "epochs"]
    assert [ax.get_xlabel() for ax in right] == ["", "", "", "epochs"]
    plt.close(criteria)
    plt.close(panels)
    plt.close(combined)


def test_finite_time_exponent_is_the_log_norm_slope():
    from dvae.eval.utils.local_drift_analysis import finite_time_exponent

    horizon = 8
    flip = 2
    length = flip + horizon
    truth = np.zeros((length, 1))
    teacher = np.zeros((length, 1))
    autonomous = np.zeros((length, 1))
    for step in range(horizon):
        autonomous[flip + step, 0] = np.exp(0.1 * (step + 1))
    metrics = drift_metrics_from_series(
        [truth], [teacher], [autonomous], flip, horizon, np.array([1.0])
    )
    assert metrics["ftle"] == pytest.approx(0.1)
    assert metrics["ftle_per_window"] == pytest.approx([0.1])
    assert metrics["recon_k"] == pytest.approx(metrics["error_drift_total"])
    assert finite_time_exponent(
        [np.exp(0.1 * k) for k in range(1, 9)], k_start=1, k_end=8
    ) == pytest.approx(0.1)
    narrowed = drift_metrics_from_series(
        [truth],
        [teacher],
        [autonomous],
        flip,
        horizon,
        np.array([1.0]),
        ftle_k_start=3,
        ftle_k_end=6,
    )
    assert narrowed["ftle"] == pytest.approx(0.1)
    assert narrowed["ftle_per_window"] == pytest.approx([0.1])


def test_ftle_per_window_keeps_each_window_slope():
    horizon = 8
    flip = 2
    length = flip + horizon
    windows = []
    for slope in (0.1, 0.2):
        truth = np.zeros((length, 1))
        teacher = np.zeros((length, 1))
        autonomous = np.zeros((length, 1))
        for step in range(horizon):
            autonomous[flip + step, 0] = np.exp(slope * (step + 1))
        windows.append((truth, teacher, autonomous))
    metrics = drift_metrics_from_series(
        [item[0] for item in windows],
        [item[1] for item in windows],
        [item[2] for item in windows],
        flip,
        horizon,
        np.array([1.0]),
    )
    assert metrics["ftle_per_window"] == pytest.approx([0.1, 0.2])
    assert np.isfinite(metrics["ftle"])


def test_rosenstein_cost_on_a_synthetic_epoch(capsys):
    import time

    from dvae.eval.utils.local_drift_analysis import rosenstein_on_free_run

    # Logistic map at r=4. Ten windows, 1000 free-run steps, one channel.
    windows = []
    state = 0.3
    for index in range(10):
        series = np.empty(2000, dtype=np.float64)
        x = state + 0.01 * index
        for step in range(2000):
            x = 4.0 * x * (1.0 - x)
            series[step] = x
        windows.append(series.reshape(-1, 1))
        state = series[-1]
    started = time.perf_counter()
    mean, std, per_window = rosenstein_on_free_run(
        windows, tf_steps=1000, m=3, tau=5
    )
    elapsed = time.perf_counter() - started
    assert per_window.shape == (10,)
    assert np.isfinite(per_window).all()
    assert mean == pytest.approx(float(np.mean(per_window)))
    assert std == pytest.approx(float(np.std(per_window, ddof=1)))
    gt, _gt_std, gt_windows = rosenstein_on_free_run(
        windows, tf_steps=1000, m=3, tau=5
    )
    assert gt == pytest.approx(mean)
    assert gt_windows.shape == (10,)
    print(f"Rosenstein synthetic cost per epoch: {elapsed:.4f} s")
    captured = capsys.readouterr().out
    assert "Rosenstein synthetic cost per epoch:" in captured


def _lorenz_x(n, dt=0.01):
    """Standard Lorenz x, RK4, after a short transient. dt matches the dataset."""
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    state = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    def deriv(s):
        x, y, z = s
        return np.array(
            [sigma * (y - x), x * (rho - z) - y, x * y - beta * z],
            dtype=np.float64,
        )

    for _ in range(2000):
        k1 = deriv(state)
        k2 = deriv(state + 0.5 * dt * k1)
        k3 = deriv(state + 0.5 * dt * k2)
        k4 = deriv(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    out = np.empty(n, dtype=np.float64)
    for index in range(n):
        k1 = deriv(state)
        k2 = deriv(state + 0.5 * dt * k1)
        k3 = deriv(state + 0.5 * dt * k2)
        k4 = deriv(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[index] = state[0]
    return out


def _ecg_like(n, fs=250.0, hr_bpm=75.0, seed=0):
    """One synthetic lead at 250 Hz: P-QRS-T Gaussians plus a slow baseline."""
    rng = np.random.RandomState(seed)
    t = np.arange(n, dtype=np.float64) / fs
    signal = 0.02 * np.sin(2.0 * np.pi * 0.15 * t)
    waves = (
        (-0.20, 0.025, 0.15),
        (-0.05, 0.010, -0.15),
        (0.00, 0.011, 1.0),
        (0.04, 0.012, -0.25),
        (0.22, 0.040, 0.30),
    )
    cursor = 0.4
    mean_rr = 60.0 / hr_bpm
    while cursor < float(t[-1]) + 0.5:
        rr = max(mean_rr * (1.0 + 0.015 * float(rng.randn())), 0.45)
        for offset, width, amp in waves:
            signal += amp * np.exp(-0.5 * ((t - (cursor + offset)) / width) ** 2)
        cursor += rr
    return signal


def test_rosenstein_cost_on_lorenz_and_ecg(capsys):
    import time

    from dvae.eval.utils.local_drift_analysis import rosenstein_on_free_run

    def windows_from(series):
        series = np.asarray(series, dtype=np.float64).reshape(-1)
        return [
            series[index * 2000 : (index + 1) * 2000].reshape(-1, 1)
            for index in range(10)
        ]

    cases = (
        ("Lorenz x", _lorenz_x(20000), 3, 10, 0.01),
        ("ECG-like 250 Hz", _ecg_like(20000), 3, 5, 1.0 / 250.0),
    )
    for name, series, embed_dim, tau, sample_dt in cases:
        started = time.perf_counter()
        mean, std, per_window = rosenstein_on_free_run(
            windows_from(series), tf_steps=1000, m=embed_dim, tau=tau
        )
        elapsed = time.perf_counter() - started
        assert per_window.shape == (10,)
        assert np.isfinite(mean)
        assert np.isfinite(per_window).all()
        assert std == pytest.approx(float(np.std(per_window, ddof=1)))
        assert std >= 0.0
        print(
            f"Rosenstein {name}: 10 windows, 1000 free steps, "
            f"m={embed_dim}, tau={tau}, dt=1 sample "
            f"(sample interval {sample_dt:.4g} s), "
            f"mean={mean:.6f}, across-window std={std:.6f}, "
            f"cost per epoch={elapsed:.4f} s"
        )
    captured = capsys.readouterr().out
    assert "Rosenstein Lorenz x:" in captured
    assert "Rosenstein ECG-like 250 Hz:" in captured


def test_mean_masked_returns_nan_when_no_observed_entries():
    from dvae.eval.utils.local_drift_analysis import _mean_masked

    values = np.array([[1.0, np.nan], [2.0, 3.0]])
    assert np.isnan(_mean_masked(values, np.zeros_like(values, dtype=bool)))
    assert _mean_masked(values, np.array([[True, False], [False, True]])) == pytest.approx(2.0)


def test_drift_k1_all_missing_reports_nan_instead_of_raising():
    truth, teacher, autonomous = _windows()
    flip, horizon = 4, 6
    truths = [truth.copy(), truth.copy()]
    for window in truths:
        window[flip] = np.nan  # the k=1 step after the flip is missing everywhere
    variance = x_true_variance([truth])
    metrics = drift_metrics_from_series(
        truths,
        [teacher, teacher],
        [autonomous, autonomous],
        flip,
        horizon,
        variance,
    )
    assert np.isnan(metrics["auto_drift_k1"])
    assert np.isfinite(metrics["auto_drift_k5"])
    assert np.isfinite(metrics["auto_drift"])

"""State-space KL: GMM Monte Carlo draws from p, and binned D_stsp is reported.

Synthetic arrays only. No recorded trajectories.
"""

import math

import numpy as np
import yaml
from sklearn.mixture import GaussianMixture

from dvae.eval.aggregate_evaluation_results import (
    build_aggregated_values_table,
    resolve_metrics_to_plot,
)
from dvae.eval.aggregate_plot_style import (
    DEFAULT_AGGREGATE_METRICS,
    DEFAULT_COMPARE_METRICS,
)
from dvae.eval.heldout_test_metrics import (
    _state_space_distance,
    _state_space_distance_binned,
)
from dvae.eval.utils.batch_all_visuals import compute_stitched_kld_metrics
from dvae.eval.utils.durstewitz_eval_metrics import KLD_ESTIMATOR, state_space_kl


def _cloud(rng, n, mean, scale):
    mean = np.broadcast_to(np.asarray(mean, dtype=np.float64), (3,))
    return rng.normal(loc=mean, scale=scale, size=(n, 3))


def _rng_state():
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return (kind, keys.copy(), pos, has_gauss, cached)


def test_identical_3d_trajectories_are_zero():
    cloud = _cloud(np.random.RandomState(3), 400, 0.0, 1.0)
    gmm = state_space_kl(cloud, cloud.copy(), use_gmm=True)
    binned = state_space_kl(cloud, cloud.copy(), use_gmm=False)
    assert float(gmm) == 0.0
    assert abs(float(binned)) < 1e-9
    # Positional arguments stay compatible; new args are keyword-only.
    assert float(state_space_kl(cloud, cloud.copy(), 30, True)) == 0.0


def test_distinct_clouds_are_positive_and_repeatable():
    rng = np.random.RandomState(9)
    true = _cloud(rng, 800, 0.0, 1.0)
    gen = _cloud(rng, 800, 0.8, 1.0)
    gmm_a = state_space_kl(true, gen, use_gmm=True, seed=0)
    gmm_b = state_space_kl(true, gen, use_gmm=True, seed=0)
    binned_a = state_space_kl(true, gen, use_gmm=False, seed=0)
    binned_b = state_space_kl(true, gen, use_gmm=False, seed=0)
    assert gmm_a == gmm_b
    assert binned_a == binned_b
    assert float(gmm_a) > 0.0
    assert float(binned_a) > 0.0


def test_shifted_scaled_gaussians_are_nonnegative_and_monotone():
    rng = np.random.RandomState(11)
    scale = 1.7
    base = _cloud(rng, 2000, 0.0, scale)
    shifts = (0.0, 1.0, 2.0, 4.0)
    values = []
    for shift in shifts:
        if shift == 0.0:
            generated = base
        else:
            generated = _cloud(rng, 2000, (shift, 0.0, 0.0), scale)
        value = float(
            state_space_kl(
                base, generated, use_gmm=True, n_components=1, seed=0
            )
        )
        assert value >= 0.0
        values.append(value)
    assert values[0] == 0.0
    assert values == sorted(values)
    assert all(values[i] < values[i + 1] for i in range(len(values) - 1))

    wider = _cloud(rng, 2000, 0.0, scale * 2.5)
    scaled = float(
        state_space_kl(base, wider, use_gmm=True, n_components=1, seed=0)
    )
    assert scaled > 0.0


def test_far_from_origin_identical_clouds_sample_from_p(monkeypatch):
    """p == q centered near 10 is 0; the Monte Carlo draw is that cloud, not N(0,1)."""
    true = _cloud(np.random.RandomState(5), 500, 10.0, 0.25)
    captured = []
    real_sample = GaussianMixture.sample

    def _sample(self, n_samples=1):
        samples, labels = real_sample(self, n_samples)
        captured.append(np.asarray(samples, dtype=np.float64))
        return samples, labels

    def _reject_standard_normal(*_args, **_kwargs):
        raise AssertionError("state_space_kl must not draw np.random.normal")

    monkeypatch.setattr(GaussianMixture, "sample", _sample)
    monkeypatch.setattr(np.random, "normal", _reject_standard_normal)

    value = state_space_kl(true, true.copy(), use_gmm=True)
    assert float(value) == 0.0
    draws = [samples for samples in captured if samples.shape == (10000, 3)]
    assert len(draws) == 1
    # N(0, 1) samples would sit near the origin. These follow p.
    assert abs(float(draws[0].mean()) - 10.0) < 1.0


def test_call_does_not_advance_global_numpy_rng():
    np.random.seed(123)
    np.random.random(4)
    before = _rng_state()
    cloud = _cloud(np.random.RandomState(0), 120, 0.0, 1.0)
    state_space_kl(cloud, cloud + 0.2, use_gmm=True, n_components=3, n_mc=2000)
    state_space_kl(cloud, cloud, use_gmm=False)
    after = _rng_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_stitched_metrics_include_finite_binned_keys():
    rng = np.random.RandomState(4)
    t = np.arange(280, dtype=np.float64)
    gt = np.sin(0.07 * t)
    tf = gt + 0.05 * rng.normal(size=t.shape)
    auto = np.sin(0.07 * t + 0.6)
    records = []
    for offset in (0.0, 0.15):
        records.append(
            {
                "gt_auto": gt + offset,
                "tf_auto": tf + offset,
                "auto_seg": auto + 0.2 * offset,
                "time_delay": 1,
                "delay_dims": 3,
            }
        )
    # Enough per-window GMM scores that stitched does not refit each window.
    geom = [
        {"kld_tf": 0.1, "kld_auto": 0.4},
        {"kld_tf": 0.2, "kld_auto": 0.5},
    ]
    out = compute_stitched_kld_metrics(records, geom_results_list=geom)
    assert out["kld_estimator"] == KLD_ESTIMATOR == "gmm_mc_from_p_seed0"
    for key in (
        "kld_tf_binned",
        "kld_auto_binned",
        "kld_tf_stitched",
        "kld_auto_stitched",
        "kld_tf",
        "kld_auto",
    ):
        assert key in out
        assert np.isfinite(out[key]), key
    assert out["kld_tf"] == out["kld_tf_stitched"]
    assert out["kld_auto"] == out["kld_auto_stitched"]
    assert out["kld_auto_binned"] > 0.0

    empty = compute_stitched_kld_metrics([])
    assert empty["kld_estimator"] == KLD_ESTIMATOR
    assert math.isnan(empty["kld_tf_binned"])
    assert math.isnan(empty["kld_auto_binned"])


def test_heldout_binned_companion_uses_the_same_window_rules():
    rng = np.random.RandomState(6)
    gt = rng.normal(size=(80, 1))
    same = _state_space_distance([gt], [gt.copy()], 0, 3, 1)
    same_binned = _state_space_distance_binned([gt], [gt.copy()], 0, 3, 1)
    assert same == 0.0
    assert abs(same_binned) < 1e-9

    other = rng.normal(loc=0.7, size=(80, 1))
    assert _state_space_distance([gt], [other], 0, 3, 1) > 0.0
    assert _state_space_distance_binned([gt], [other], 0, 3, 1) > 0.0

    # Length floor is 10 finite rows. A tail shorter than that is left out.
    short = rng.normal(size=(15, 1))
    assert math.isnan(_state_space_distance([short], [short], 6, 3, 1))
    assert math.isnan(_state_space_distance_binned([short], [short], 6, 3, 1))


def test_new_summary_keys_flatten_and_stay_off_default_plots():
    row = {
        "yaml_file": "evaluation_summary.yaml",
        "params": {"sampling_ratio": 0.5},
        "kld_tf": 0.2,
        "kld_auto": 0.4,
        "kld_tf_binned": float("nan"),
        "kld_auto_binned": 1.5,
        "kld_estimator": KLD_ESTIMATOR,
        "spectrum_error_auto": 0.1,
    }
    loaded = yaml.safe_load(yaml.safe_dump(row))
    assert loaded["kld_estimator"] == "gmm_mc_from_p_seed0"
    assert math.isnan(loaded["kld_tf_binned"])
    assert loaded["kld_auto_binned"] == 1.5
    assert isinstance(loaded["kld_tf_binned"], float)
    assert isinstance(loaded["kld_auto_binned"], float)

    table = build_aggregated_values_table([loaded], ["sampling_ratio"])
    assert table[0]["kld_estimator"] == KLD_ESTIMATOR
    assert math.isnan(float(table[0]["kld_tf_binned"]))
    assert table[0]["kld_auto_binned"] == 1.5
    assert table[0]["sampling_ratio"] == 0.5

    plotted = resolve_metrics_to_plot(list(DEFAULT_AGGREGATE_METRICS), [loaded])
    assert "kld_tf_binned" not in plotted
    assert "kld_auto_binned" not in plotted
    assert "kld_estimator" not in plotted
    assert "kld_tf" in plotted and "kld_auto" in plotted
    assert DEFAULT_AGGREGATE_METRICS[:2] == ("kld_tf", "kld_auto")
    assert "kld_tf_binned" not in DEFAULT_AGGREGATE_METRICS
    assert "kld_auto_binned" not in DEFAULT_AGGREGATE_METRICS
    assert DEFAULT_COMPARE_METRICS[0] == "kld_auto"
    assert "kld_auto_binned" not in DEFAULT_COMPARE_METRICS

def test_binned_kl_counts_generated_points_outside_true_range():
    """Generated cloud fully outside the true range: finite, large, positive."""
    rng = np.random.RandomState(8)
    true = _cloud(rng, 1000, 0.0, 1.0)
    far = _cloud(rng, 1000, 8.0, 1.0)
    with np.errstate(all="raise"):
        value = float(state_space_kl(true, far, use_gmm=False))
    assert np.isfinite(value)
    assert value > 1.0
    # 1D inputs behave the same way.
    v1 = float(state_space_kl(true[:, 0], far[:, 0], use_gmm=False, embed_if_1d=False))
    assert np.isfinite(v1) and v1 > 1.0
    # Identical clouds still give ~0.
    assert abs(float(state_space_kl(true, true.copy(), use_gmm=False))) < 1e-9


def test_heldout_binned_keeps_far_windows():
    rng = np.random.RandomState(12)
    near_t = rng.normal(size=(300, 3))
    near_g = rng.normal(loc=0.1, size=(300, 3))
    far_g = rng.normal(loc=8.0, size=(300, 3))
    far_only = _state_space_distance_binned([near_t], [far_g], 0, 3, 1)
    both = _state_space_distance_binned([near_t, near_t], [near_g, far_g], 0, 3, 1)
    near_only = _state_space_distance_binned([near_t], [near_g], 0, 3, 1)
    assert np.isfinite(far_only) and far_only > 1.0
    assert both > near_only

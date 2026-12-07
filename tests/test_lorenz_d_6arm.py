"""Lorenz D 6-arm options: decay, smoothing, orthogonal init, logs, test eval.

New options default off. The stop/resume case checks that the learning-rate
schedule and the smoothing window survive a latest-checkpoint resume.
"""

from __future__ import annotations

import configparser
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("MPLBACKEND", "Agg")

from bin.generate_config_file_for_multiple import (
    lorenz_rho_tag_suffix,
    rho_run_label,
)
from dvae.lr_schedule import LrDecaySchedule, learning_rate_multiplier, lr_decay_from_config
from dvae.mask_stats import EpochFeedStats, fed_observation_mask, global_grad_norm
from dvae.model.rnn import build_RNN
from dvae.recurrent_init import recurrent_init_from_config
from dvae.selection_smoothing import ScoreSmoother, smoothing_window_from_config, step_selection
from tests.test_train_smoke import _base_config, _write_lorenz


def _cfg(text: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    parser.read_string(text)
    return parser


def _trainer(tmp: Path, text: str):
    from dvae.learning_algo import LearningAlgorithm

    cfg_path = tmp / "cfg.ini"
    cfg_path.write_text(text)
    return LearningAlgorithm(
        {
            "cfg": str(cfg_path),
            "job_id": "defaults",
            "reload": False,
            "device_config": {
                "saved_root": str(tmp / "saved"),
                "data_dir": str(tmp / "data"),
                "device_name": "cpu",
            },
        }
    )


def test_defaults_off_keep_constant_lr_raw_score_and_default_init(tmp_path):
    algo = _trainer(tmp_path, _base_config())
    assert algo.lr_decay.mode == "none"
    assert algo.lr_decay.enabled is False
    assert algo.lr_decay.epochs == 100
    assert algo.lr_decay.min_factor == 0.0
    assert algo.lr_decay.gamma == 0.5
    assert algo.lr_decay.step_epochs == 10
    assert algo.selection_smoothing_window == 0
    assert algo.recurrent_init == "default"
    assert learning_rate_multiplier(3, 0, algo.lr_decay) == 1.0
    blank = _cfg(
        "[Training]\n"
        "lr_decay_after_cap =\n"
        "lr_decay_epochs =\n"
        "lr_decay_min_factor =\n"
        "lr_decay_gamma =\n"
        "lr_decay_step_epochs =\n"
        "selection_smoothing_window =\n"
        "[Network]\n"
        "recurrent_init =\n"
    )
    assert lr_decay_from_config(blank) == LrDecaySchedule()
    assert smoothing_window_from_config(blank) == 0
    assert recurrent_init_from_config(blank) == "default"


def test_lr_schedule_waits_for_the_cap_epoch():
    cosine = LrDecaySchedule(mode="cosine", epochs=4, min_factor=0.1, gamma=0.5, step_epochs=2)
    assert learning_rate_multiplier(2, 5, cosine) == 1.0
    assert learning_rate_multiplier(5, 5, cosine) == pytest.approx(1.0)
    # Halfway: floor + (1 - floor) * 0.5.
    assert learning_rate_multiplier(7, 5, cosine) == pytest.approx(0.1 + 0.9 * 0.5)
    assert learning_rate_multiplier(9, 5, cosine) == pytest.approx(0.1)
    assert learning_rate_multiplier(12, 5, cosine) == pytest.approx(0.1)
    assert learning_rate_multiplier(0, None, cosine) == 1.0

    step = LrDecaySchedule(mode="step", epochs=100, min_factor=0.0, gamma=0.5, step_epochs=2)
    assert learning_rate_multiplier(4, 5, step) == 1.0
    assert learning_rate_multiplier(5, 5, step) == pytest.approx(1.0)
    assert learning_rate_multiplier(6, 5, step) == pytest.approx(1.0)
    assert learning_rate_multiplier(7, 5, step) == pytest.approx(0.5)
    assert learning_rate_multiplier(9, 5, step) == pytest.approx(0.25)


def test_smoothing_mean_resets_on_bump_and_drives_the_threshold():
    smoother = ScoreSmoother(3)
    assert smoother.push(1) == pytest.approx(1.0)
    assert smoother.push(2) == pytest.approx(1.5)
    assert smoother.push(3) == pytest.approx(2.0)
    assert smoother.state() == [1.0, 2.0, 3.0]
    smoother.reset()
    assert smoother.state() == []
    assert smoother.push(10) == pytest.approx(10.0)
    assert smoother.push(12) == pytest.approx(11.0)

    # 0.1% of best 1.0 is 0.001. A raw score that would clear it does not
    # when the smoothed mean does not.
    window = ScoreSmoother(2)
    window.push(1.001)
    held = step_selection(
        0.998,
        smoother=window,
        best=1.0,
        cpt_patience=4,
        rel_delta=0.001,
        reset=False,
        skipped=False,
    )
    assert held.smoothed == pytest.approx(0.9995)
    assert held.improved is False
    assert held.cpt_patience == 5
    assert held.best == pytest.approx(1.0)
    cleared = step_selection(
        0.9989,
        smoother=ScoreSmoother(5),
        best=1.0,
        cpt_patience=4,
        rel_delta=0.001,
        reset=False,
        skipped=False,
    )
    assert cleared.improved is True
    assert cleared.cpt_patience == 0
    assert cleared.best == pytest.approx(0.9989)

    resetting = ScoreSmoother(3)
    resetting.push(1)
    resetting.push(2)
    resetting.push(3)
    after = step_selection(
        10,
        smoother=resetting,
        best=2.0,
        cpt_patience=5,
        rel_delta=0.001,
        reset=True,
        skipped=False,
    )
    assert resetting.state() == [10.0]
    assert after.smoothed == pytest.approx(10.0)
    assert after.improved is False
    assert after.new_best is True
    assert after.cpt_patience == 6
    assert after.delta == pytest.approx(0.0)

    off = ScoreSmoother(0)
    raw_step = step_selection(
        0.5,
        smoother=off,
        best=1.0,
        cpt_patience=1,
        rel_delta=0.0,
        reset=False,
        skipped=False,
    )
    assert raw_step.improved is True
    assert off.state() == []
    # The trainer starts from +inf. That first finite score must improve,
    # which is a comparison against -inf, not a finite delta.
    first = step_selection(
        0.5,
        smoother=ScoreSmoother(0),
        best=float("inf"),
        cpt_patience=0,
        rel_delta=0.001,
        reset=False,
        skipped=False,
    )
    assert first.improved is True
    assert first.cpt_patience == 0
    assert first.best == pytest.approx(0.5)
    assert first.new_best is True


def _rnn_cfg(type_rnn: str, mode: str | None) -> configparser.ConfigParser:
    recurrent = "" if mode is None else f"recurrent_init = {mode}\n"
    return _cfg(
        "[Network]\n"
        "x_dim = 1\n"
        "activation = relu\n"
        "dropout_p = 0\n"
        "dense_x =\n"
        "dense_h_x =\n"
        "dim_rnn = 4\n"
        "num_rnn = 1\n"
        f"type_rnn = {type_rnn}\n"
        "hidden_sh_size = 4\n"
        f"{recurrent}"
        "[Training]\n"
        "beta = 1\n"
    )


def _params_equal(left, right) -> bool:
    left_state = left.state_dict()
    right_state = right.state_dict()
    if left_state.keys() != right_state.keys():
        return False
    return all(torch.equal(left_state[key], right_state[key]) for key in left_state)


def test_orthogonal_init_touches_only_recurrent_weights():
    torch.manual_seed(0)
    plain_a = build_RNN(_rnn_cfg("shPLRNN", None), device="cpu")
    torch.manual_seed(0)
    plain_b = build_RNN(_rnn_cfg("shPLRNN", "default"), device="cpu")
    assert _params_equal(plain_a, plain_b)

    torch.manual_seed(0)
    orth = build_RNN(_rnn_cfg("shPLRNN", "orthogonal"), device="cpu")
    # Drawn before orthogonal_, so the leak and the input map stay put.
    assert torch.equal(plain_a.rnn.A_sigmas, orth.rnn.A_sigmas)
    assert torch.equal(plain_a.rnn.linear_C.weight, orth.rnn.linear_C.weight)
    assert not torch.equal(plain_a.rnn.W1, orth.rnn.W1)
    eye = torch.eye(4)
    for name in ("W1", "W2"):
        weight = getattr(orth.rnn, name).detach()
        assert weight.shape == (4, 4)
        assert torch.allclose(weight @ weight.T, eye, atol=1e-5)

    torch.manual_seed(0)
    rnn_plain = build_RNN(_rnn_cfg("RNN", None), device="cpu")
    torch.manual_seed(0)
    rnn_orth = build_RNN(_rnn_cfg("RNN", "orthogonal"), device="cpu")
    assert torch.equal(rnn_plain.rnn.weight_ih_l0, rnn_orth.rnn.weight_ih_l0)
    assert not torch.equal(rnn_plain.rnn.weight_hh_l0, rnn_orth.rnn.weight_hh_l0)
    hh = rnn_orth.rnn.weight_hh_l0.detach()
    assert torch.allclose(hh @ hh.T, torch.eye(hh.shape[0]), atol=1e-5)


def test_observation_rate_and_autonomous_stretches_on_a_hand_made_mask():
    observed = np.array([1, 1, 0, 1])
    selector = np.array([1.0, 0.0, 0.0, 1.0])
    fed = fed_observation_mask(observed, selector)
    assert fed.tolist() == [True, True, False, False]
    stats = EpochFeedStats()
    stats.update(observed, selector)
    assert stats.observation_rate() == pytest.approx(0.5)
    assert stats.mean_stretch() == pytest.approx(2.0)
    assert stats.max_stretch() == pytest.approx(2.0)

    forced = np.ones(4)
    autonomous = np.ones(4)
    fed_auto = fed_observation_mask(forced, autonomous)
    assert fed_auto.tolist() == [True, False, False, False]
    auto_stats = EpochFeedStats()
    auto_stats.update(forced, autonomous)
    assert auto_stats.observation_rate() == pytest.approx(0.25)
    assert auto_stats.mean_stretch() == pytest.approx(3.0)
    assert auto_stats.max_stretch() == pytest.approx(3.0)

    stats.update(observed, selector)
    assert stats.observation_rate() == pytest.approx(0.5)
    assert stats.max_stretch() == pytest.approx(2.0)


def test_preclip_grad_norm_matches_clip_grad_norm_return():
    param = torch.nn.Parameter(torch.zeros(3, 3))
    param.grad = torch.tensor([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    measured = global_grad_norm([param])
    returned = float(torch.nn.utils.clip_grad_norm_([param], 1e9))
    assert measured == pytest.approx(5.0)
    assert measured == pytest.approx(returned)


def test_rho_run_label(monkeypatch):
    import bin.generate_config_file_for_multiple as gen

    assert rho_run_label(0.2, 0.3) == "pm0.2_pa0.3_rho0.56"
    assert rho_run_label(0.5, 0.6) == "pm0.5_pa0.6_rho0.20"
    assert lorenz_rho_tag_suffix("Markov_AvgLen15_0.2", 0.3) == "pm0.2_pa0.3_rho0.56"
    assert lorenz_rho_tag_suffix(None, 0.3) == ""
    assert lorenz_rho_tag_suffix("None", 0.3) == ""
    assert lorenz_rho_tag_suffix("", 0.3) == ""
    # Default flag does not change a Lorenz tag. Opt-in appends the label.
    assert gen.LORENZ_RHO_RUN_LABEL is False
    config = {
        "tag": "shPLRNN",
        "mask_label": "Markov_AvgLen15_0.2",
        "sampling_ratio": 0.3,
    }
    plain = dict(config)
    gen._append_lorenz_rho_tag(plain)
    assert plain == config
    monkeypatch.setattr(gen, "LORENZ_RHO_RUN_LABEL", True)
    opted = dict(config)
    gen._append_lorenz_rho_tag(opted)
    assert opted["tag"] == "shPLRNN_pm0.2_pa0.3_rho0.56"


def test_template_documents_the_new_keys():
    text = (
        Path(__file__).resolve().parents[1]
        / "config/general_signal/cfg_base_template.ini"
    ).read_text()
    for key in (
        "lr_decay_after_cap",
        "lr_decay_epochs",
        "lr_decay_min_factor",
        "lr_decay_gamma",
        "lr_decay_step_epochs",
        "selection_smoothing_window",
        "recurrent_init",
    ):
        assert f"{key} = {{{key}}}" in text


def _arm_config(epochs: int) -> str:
    # Starts at the p_auto cap so the step decay is visible immediately.
    # Window length never grows, and patience never fires, so the smoothing
    # window is not reset. Recon-only plus legacy_defaults skips the
    # per-epoch spectrum pass. The held-out windows stay short.
    return f"""[User]
experiment_name = lorenz6
logger_type = 1
print_model = False

[Network]
name = RNN
tag = RNN
x_dim = 1
activation = relu
dense_x =
dense_h_x =
dim_rnn = 4
num_rnn = 1
type_rnn = RNN
dropout_p = 0
hidden_sh_size =

[Training]
use_cuda = False
optimization = adamW
beta = 1
lr = 0.01
epochs = {epochs}
early_stop_patience = 100
warmup_patience_start = 100
warmup_order = window_first
save_frequency = 1
save_spectrum_comparison = false
gradient_clip = 0
optimize_alphas = False
sampling_method = ss
sampling_ratio = 0.3
auto_warm_start = 0.3
lr_decay_after_cap = step
lr_decay_gamma = 0.5
lr_decay_step_epochs = 1
selection_smoothing_window = 3
val_criteria = recon
val_spectrum_n_windows = 1
val_spectrum_window_len = 24
val_spectrum_tf_steps = 8
val_drift_horizon = 5
val_rosenstein = false

[DataFrame]
dataset_name = Lorenz63
dataset_label = synthetic
mask_label = None
shuffle = False
batch_size = 2
num_workers = 0
sequence_len = 8
initial_sequence_len = 8
sample_rate = 1
skip_rate = 1
val_indices = 0.25
observation_process = only_x
overlap = False
with_nan = False
legacy_defaults = true
"""


def _seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def _train_arm(tmp: Path, epochs: int, *, reload: bool, model_dir, job: str) -> Path:
    from dvae.learning_algo import LearningAlgorithm

    cfg_path = tmp / f"cfg_{job}.ini"
    cfg_path.write_text(_arm_config(epochs))
    params = {
        "cfg": str(cfg_path),
        "job_id": job,
        "reload": reload,
        "device_config": {
            "saved_root": str(tmp / "saved"),
            "data_dir": str(tmp / "data"),
            "device_name": "cpu",
        },
    }
    if model_dir is not None:
        params["model_dir"] = str(model_dir)
    LearningAlgorithm(params).train()
    runs = list((tmp / "saved").rglob("loss_model.pckl"))
    assert len(runs) == 1
    return runs[0].parent


def _history(run_dir: Path) -> dict:
    with open(run_dir / "loss_model.pckl", "rb") as handle:
        return pickle.load(handle)


def test_lr_and_smoothing_resume_matches_uninterrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "dvae.learning_algo.run_post_training_eval",
        lambda *args, **kwargs: {"eval_failed": False},
    )
    for name in ("full", "partial"):
        root = tmp_path / name
        root.mkdir()
        _write_lorenz(root / "data")

    _seed()
    uninterrupted = _train_arm(
        tmp_path / "full", 4, reload=False, model_dir=None, job="full"
    )
    _seed()
    partial = _train_arm(
        tmp_path / "partial", 2, reload=False, model_dir=None, job="part"
    )
    latest = torch.load(
        next(partial.glob("*_latest.pt")), map_location="cpu", weights_only=False
    )
    assert int(latest["format_version"]) == 1
    assert int(latest["epoch"]) == 1
    assert int(latest["p_auto_cap_epoch"]) == 0
    assert len(latest["selection_score_window"]) == 2

    _seed()
    resumed = _train_arm(
        tmp_path / "partial", 4, reload=True, model_dir=partial, job="resume"
    )
    assert resumed == partial

    left = _history(uninterrupted)
    right = _history(resumed)
    expected_lr = np.array([0.01, 0.005, 0.0025, 0.00125], dtype=np.float64)
    for key in (
        "learning_rate",
        "selection_score_raw",
        "selection_score_smoothed",
        "cpt_patience_epochs",
        "best_state_epochs",
    ):
        a = np.asarray(left[key], dtype=np.float64).reshape(-1)
        b = np.asarray(right[key], dtype=np.float64).reshape(-1)
        assert a.shape == b.shape == (4,)
        assert np.allclose(a, b, equal_nan=True), (key, a, b)
    assert np.allclose(left["learning_rate"], expected_lr)
    raw = np.asarray(left["selection_score_raw"], dtype=np.float64)
    smooth = np.asarray(left["selection_score_smoothed"], dtype=np.float64)
    for index in range(raw.size):
        window = raw[max(0, index - 2) : index + 1]
        assert smooth[index] == pytest.approx(float(np.mean(window)))
    assert left["p_auto_cap_epoch"] == right["p_auto_cap_epoch"] == 0
    assert left["selection_score_window"] == right["selection_score_window"]
    assert int(left["best_state_epochs"][-1]) == int(right["best_state_epochs"][-1])
    assert int(left["cpt_patience_epochs"][-1]) == int(right["cpt_patience_epochs"][-1])


def test_dstsp_is_null_when_state_space_kl_fails(monkeypatch):
    from dvae.eval import heldout_test_metrics as heldout

    gt = np.linspace(0.0, 1.0, 24).reshape(-1, 1)
    pr = gt + 0.05
    seen = {}

    def _raise(*_args, **kwargs):
        seen["use_gmm"] = kwargs.get("use_gmm")
        raise RuntimeError("gmm failed")

    monkeypatch.setattr(heldout, "state_space_kl", _raise)
    raised = heldout._state_space_distance([gt], [pr], 0, 3, 1)
    assert heldout._json_number(raised) is None
    assert seen["use_gmm"] is True

    def _nan(*_args, **kwargs):
        seen["use_gmm"] = kwargs.get("use_gmm")
        return float("nan")

    monkeypatch.setattr(heldout, "state_space_kl", _nan)
    missing = heldout._state_space_distance([gt], [pr], 0, 3, 1)
    assert heldout._json_number(missing) is None
    assert seen["use_gmm"] is True
    assert not hasattr(heldout, "_shared_bin_kl")


def test_heldout_test_metrics_at_the_best_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "dvae.learning_algo.run_post_training_eval",
        lambda *args, **kwargs: {"eval_failed": False},
    )
    from dvae.learning_algo import LearningAlgorithm

    _write_lorenz(tmp_path / "data")
    cfg_path = tmp_path / "cfg.ini"
    # Defaults: no decay, no smoothing, ptf so the p_auto cap is never
    # reached. One epoch is enough to write the best-epoch test file.
    cfg_path.write_text(
        _base_config(epochs="1", early_stop_patience="100", save_frequency="1")
    )
    _seed()
    LearningAlgorithm(
        {
            "cfg": str(cfg_path),
            "job_id": "heldout",
            "reload": False,
            "device_config": {
                "saved_root": str(tmp_path / "saved"),
                "data_dir": str(tmp_path / "data"),
                "device_name": "cpu",
            },
        }
    ).train()
    run_dir = next((tmp_path / "saved").rglob("loss_model.pckl")).parent
    payload = json.loads((run_dir / "test_metrics.json").read_text())
    for key in ("D_stsp", "hellinger", "d60", "selected_before_cap", "p_auto_cap_epoch"):
        assert key in payload
    assert payload["skipped"] is False
    assert payload["p_auto_cap_epoch"] is None
    assert payload["best_epoch"] == 0
    assert payload["selected_before_cap"] is True
    # A short smoke window may leave the GMM KL non-finite. Null is kept;
    # a finite value must actually be finite. No substitute is written.
    if payload["D_stsp"] is not None:
        assert np.isfinite(payload["D_stsp"])
    for key in ("hellinger", "d60"):
        assert payload[key] is not None
        assert np.isfinite(payload[key])
    history = _history(run_dir)
    assert history["selected_before_cap"] is True
    assert history["p_auto_cap_epoch"] is None
    assert "heldout_test" in history
    assert history["heldout_test"]["d60"] == payload["d60"]

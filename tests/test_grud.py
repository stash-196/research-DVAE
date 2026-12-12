"""GRU-D (Che et al., Sci. Rep. 2018) on synthetic tensors only."""

from __future__ import annotations

import os
import pickle
from io import StringIO
from pathlib import Path

import pytest
import torch

os.environ.setdefault("MPLBACKEND", "Agg")

from dvae.eval.utils.jacobian_lyapunov import (
    UnsupportedLatentMap,
    build_autonomous_map,
)
from dvae.model.grud import build_GRUD, compute_observed_mean, grud_deltas
from dvae.utils.read_config import myconf

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_INI = REPO_ROOT / "config" / "general_signal" / "cfg_grud_example.ini"
# x_dim=3, dim_rnn=64, empty dense_h_x, one bias per gate:
# decay 262 + 3 * (64*3 + 64 + 64*64 + 64*3) + readout (64*3 + 3)
EXAMPLE_PARAM_COUNT = 14089


def _cfg_text(**overrides) -> str:
    lines = {
        "x_dim": "3",
        "dim_rnn": "5",
        "activation": "relu",
        "dropout_p": "0",
        "dense_h_x": "",
        "beta": "1",
        "grud_delta_unit": "1.0",
        "grud_recurrent_dropout": "0.0",
        "feedback_alignment": "",
    }
    lines.update(overrides)
    network_keys = [
        "x_dim",
        "dim_rnn",
        "activation",
        "dropout_p",
        "dense_h_x",
        "grud_delta_unit",
        "grud_recurrent_dropout",
        "feedback_alignment",
    ]
    body = ["[Network]", "name = GRUD"]
    for key in network_keys:
        if key in lines and lines[key] is not None:
            body.append("{} = {}".format(key, lines[key]))
    body.append("")
    body.append("[Training]")
    body.append("beta = {}".format(lines["beta"]))
    return "\n".join(body) + "\n"


def _model(**overrides):
    cfg = myconf()
    cfg.read_file(StringIO(_cfg_text(**overrides)))
    model = build_GRUD(cfg, device="cpu")
    model.eval()
    return model


def test_delta_matches_hand_made_mask():
    mask = torch.zeros(5, 2, 2)
    mask[:, 0, 0] = torch.tensor([1, 0, 0, 1, 0])
    mask[:, 0, 1] = torch.tensor([0, 0, 1, 1, 0])
    mask[:, 1, 0] = torch.tensor([1, 1, 0, 0, 0])
    mask[:, 1, 1] = torch.tensor([0, 1, 0, 1, 0])
    expected = torch.zeros(5, 2, 2)
    expected[:, 0, 0] = torch.tensor([0, 1, 2, 3, 1])
    expected[:, 0, 1] = torch.tensor([0, 1, 2, 1, 1])
    expected[:, 1, 0] = torch.tensor([0, 1, 1, 2, 3])
    expected[:, 1, 1] = torch.tensor([0, 1, 1, 2, 1])
    assert torch.equal(grud_deltas(mask, delta_unit=1.0), expected)

    expected_scaled = expected * 2.5
    expected_scaled[0] = 0
    assert torch.allclose(grud_deltas(mask, delta_unit=2.5), expected_scaled)

    continued = grud_deltas(
        mask[:2],
        delta_unit=1.0,
        prev_delta=torch.tensor([[4.0, 1.0], [2.0, 0.0]]),
        prev_mask=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    )
    # t=0 continues: missing -> 1+prev, observed -> 1.
    assert torch.equal(
        continued[0],
        torch.tensor([[5.0, 1.0], [1.0, 1.0]]),
    )

    model = _model(x_dim="2", dim_rnn="4")
    x = torch.randn(5, 2, 2)
    x[1, 0, 0] = float("nan")
    x[2, 1, 1] = float("nan")
    x[4, :, 0] = float("nan")
    model(x)
    observed = (~torch.isnan(x)).to(dtype=x.dtype)
    assert torch.equal(model.delta, grud_deltas(observed, delta_unit=1.0))
    assert model.delta.shape == (5, 2, 2)


def test_decay_gammas_shape_and_range():
    model = _model(x_dim="3", dim_rnn="6")
    model.b_gx.data.zero_()
    model.b_gh.data.zero_()
    delta0 = torch.zeros(2, 3)
    gamma_x = model.gamma_x(delta0)
    gamma_h = model.gamma_h(delta0)
    assert gamma_x.shape == (2, 3)
    assert gamma_h.shape == (2, 6)
    assert torch.allclose(gamma_x, torch.ones_like(gamma_x))
    assert torch.allclose(gamma_h, torch.ones_like(gamma_h))

    model.W_gx.data.copy_(torch.tensor([0.4, 0.0, 1.5]))
    delta = torch.tensor([[2.0, 9.0, 0.0], [0.0, 4.0, 1.0]])
    gamma_x = model.gamma_x(delta)
    assert torch.allclose(gamma_x[0, 0], torch.exp(torch.tensor(-0.8)))
    assert torch.allclose(gamma_x[0, 1], torch.tensor(1.0))
    assert torch.allclose(gamma_x[0, 2], torch.tensor(1.0))
    assert torch.allclose(gamma_x[1, 0], torch.tensor(1.0))
    positive = torch.rand(4, 3) * 5
    gamma_x = model.gamma_x(positive)
    gamma_h = model.gamma_h(positive)
    assert gamma_h.shape == (4, 6)
    assert bool((gamma_x > 0).all() and (gamma_x <= 1).all())
    assert bool((gamma_h > 0).all() and (gamma_h <= 1).all())
    assert model.W_gx.shape == (3,)
    assert model.W_gh.shape == (6, 3)


def test_x_hat_observed_long_gap_and_leading_missing():
    model = _model(x_dim="3", dim_rnn="4")
    mean = torch.tensor([1.5, -3.0, 0.25])
    model.set_empirical_mean(mean)
    model.W_gx.data.fill_(10.0)
    model.b_gx.data.zero_()
    steps = 25
    x = torch.randn(steps, 1, 3)
    x[0, 0, 0] = float("nan")
    x[1, 0, 0] = float("nan")
    x[2, 0, 0] = 4.0
    x[0, 0, 1] = 7.0
    x[1:, 0, 1] = float("nan")
    model(x)
    x_hat = model.feature_x[:, 0, :]
    assert torch.allclose(x_hat[0, 0], mean[0])
    assert torch.allclose(x_hat[1, 0], mean[0])
    observed = ~torch.isnan(x[:, 0, :])
    assert torch.equal(x_hat[observed], x[:, 0, :][observed])
    assert torch.allclose(x_hat[-1, 1], mean[1], atol=1e-5)


def test_x_last_keeps_real_observation_not_imputation():
    model = _model(x_dim="1", dim_rnn="3")
    model.set_empirical_mean(torch.zeros(1))
    model.W_gx.data.fill_(1.0)
    model.b_gx.data.fill_(1.0)
    x = torch.tensor([10.0, float("nan"), float("nan")]).view(3, 1, 1)
    model(x)
    x_hat = model.feature_x[:, 0, 0]
    assert torch.equal(x_hat[0], torch.tensor(10.0))

    def gamma(delta):
        raw = 1.0 * delta + 1.0
        return torch.exp(-torch.relu(torch.tensor(raw)))

    correct_t2 = gamma(2.0) * 10.0
    imputed_t1 = gamma(1.0) * 10.0
    # If x_last were replaced by the imputation, the next decay compounds.
    wrong_t2 = gamma(1.0) * imputed_t1
    assert not torch.allclose(correct_t2, wrong_t2)
    assert torch.allclose(x_hat[1], imputed_t1)
    assert torch.allclose(x_hat[2], correct_t2)
    assert model.x_last.shape == (1, 1)
    assert torch.allclose(model.x_last[0, 0], torch.tensor(10.0))


def test_gradients_reach_decay_gates_and_readout_not_x_mean():
    torch.manual_seed(0)
    model = _model(x_dim="3", dim_rnn="5")
    model.train()
    model.set_empirical_mean(torch.tensor([0.3, -0.2, 0.7]))
    x = torch.randn(5, 2, 3)
    x[1, 0, 0] = float("nan")
    x[2, 1, 1] = float("nan")
    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()
    assert "x_mean" not in dict(model.named_parameters())
    assert model.x_mean.grad is None
    assert not model.x_mean.requires_grad
    missing = []
    for name, param in model.named_parameters():
        if param.grad is None or not torch.isfinite(param.grad).all():
            missing.append(name)
        elif float(param.grad.abs().sum()) == 0.0:
            missing.append(name)
    assert missing == []


def test_nan_inputs_stay_finite():
    torch.manual_seed(1)
    model = _model(x_dim="3", dim_rnn="4")
    model.train()
    model.set_empirical_mean(torch.tensor([0.2, 0.0, -0.4]))
    x = torch.randn(5, 2, 3)
    x[:, :, 1] = float("nan")
    x[3] = float("nan")
    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()
    assert torch.isfinite(y).all()
    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_mode_selector_one_matches_nan_and_noise_is_ignored():
    torch.manual_seed(2)
    model = _model()
    model.set_empirical_mean(torch.linspace(-0.5, 0.5, 3))
    x = torch.randn(6, 2, 3)
    mode = torch.zeros_like(x)
    mode[2, :, 0] = 1
    mode[3, 1, :] = 1
    mode[4, 0, 2] = 1
    y_mode = model(x, mode_selector=mode)
    feature_mode = model.feature_x.clone()
    delta_mode = model.delta.clone()
    x_nan = x.clone()
    x_nan[2, :, 0] = float("nan")
    x_nan[3, 1, :] = float("nan")
    x_nan[4, 0, 2] = float("nan")
    y_nan = model(x_nan)
    assert torch.allclose(y_mode, y_nan)
    assert torch.allclose(feature_mode, model.feature_x)
    assert torch.equal(delta_mode, model.delta)

    y_clean = model(x)
    y_noise = model(x, noise_selector=torch.ones_like(x))
    assert torch.allclose(y_clean, y_noise)
    assert torch.equal(model.noise_vals, torch.zeros_like(x))


def test_initialize_states_false_continues():
    torch.manual_seed(3)
    model = _model(x_dim="2", dim_rnn="4")
    model.set_empirical_mean(torch.tensor([0.4, -0.8]))
    x = torch.randn(7, 2, 2)
    x[2:6, :, 0] = float("nan")
    with torch.no_grad():
        y_full = model(x).clone()
        h_full = model.h.clone()
        delta_full = model.delta.clone()
        model(x[:4])
        y_tail = model(x[4:], initialize_states=False)
    assert torch.allclose(y_tail, y_full[4:])
    assert torch.allclose(model.h, h_full[4:])
    assert torch.equal(model.delta, delta_full[4:])
    assert model.h_t.shape == (1, 2, 4)


def test_example_config_parameter_count(tmp_path):
    cfg = myconf()
    read = cfg.read(str(EXAMPLE_INI))
    assert read
    model = build_GRUD(cfg, device="cpu")
    count = model.parameter_count()
    print("GRUD x_dim=3 dim_rnn=64 parameter count:", count)
    assert model.W_gx.shape == (3,)
    assert model.W_gh.shape == (64, 3)
    assert count == EXAMPLE_PARAM_COUNT

    from dvae.learning_algo import LearningAlgorithm

    algo = LearningAlgorithm(
        {
            "cfg": str(EXAMPLE_INI),
            "job_id": "grud-count",
            "reload": False,
            "device_config": {
                "saved_root": str(tmp_path),
                "data_dir": str(tmp_path),
                "device_name": "cpu",
            },
        }
    )
    algo.build_model()
    assert type(algo.model).__name__ == "GRUD"
    assert algo.model.parameter_count() == EXAMPLE_PARAM_COUNT
    assert algo.model.feedback_alignment == "aligned"
    assert algo.model.hidden_block is None
    assert algo.model.alphas_per_unit() is None

    bare = myconf()
    bare.read_file(
        StringIO(
            "\n".join(
                [
                    "[Network]",
                    "name = GRUD",
                    "x_dim = 2",
                    "dim_rnn = 4",
                    "activation = tanh",
                    "dropout_p = 0",
                    "dense_h_x =",
                    "[Training]",
                    "beta = 1",
                    "",
                ]
            )
        )
    )
    fallback = build_GRUD(bare, device="cpu")
    assert fallback.delta_unit == 1.0
    assert fallback.grud_recurrent_dropout == 0.0
    assert fallback.feedback_alignment == "aligned"

    delayed = myconf()
    delayed.read_file(StringIO(_cfg_text(feedback_alignment="delayed")))
    with pytest.raises(NotImplementedError):
        build_GRUD(delayed, device="cpu")


def test_lyapunov_skips_grud():
    model = _model()
    with pytest.raises(UnsupportedLatentMap, match="Jacobian/Lyapunov"):
        build_autonomous_map(model)


def test_compute_observed_mean_skips_missing_entries():
    batch = torch.tensor(
        [
            [[1.0, float("nan")], [3.0, float("nan")]],
            [[5.0, 4.0], [float("nan"), 8.0]],
        ]
    )
    mean = compute_observed_mean([batch])
    assert torch.allclose(mean, torch.tensor([3.0, 6.0]))

    empty_dim = torch.tensor([[[1.0, float("nan")]], [[3.0, float("nan")]]])
    with pytest.warns(RuntimeWarning, match="using 0"):
        mean = compute_observed_mean([empty_dim])
    assert torch.allclose(mean, torch.tensor([2.0, 0.0]))


def test_checkpoint_round_trip_keeps_x_mean(tmp_path):
    model = _model()
    target = torch.tensor([0.2, -0.4, 1.5])
    model.set_empirical_mean(target)
    path = tmp_path / "grud.pt"
    torch.save({"model_state_dict": model.state_dict()}, path)
    other = _model()
    assert not bool(other.x_mean_set.item())
    try:
        loaded = torch.load(path, weights_only=False)
    except TypeError:
        loaded = torch.load(path)
    other.load_state_dict(loaded["model_state_dict"])
    assert bool(other.x_mean_set.item()) is True
    assert torch.allclose(other.x_mean, target)


def test_recurrent_dropout_train_only():
    torch.manual_seed(4)
    model = _model(grud_recurrent_dropout="0.5")
    model.set_empirical_mean(torch.zeros(3))
    x = torch.randn(4, 2, 3)
    model.train()
    torch.manual_seed(5)
    dropped = model(x).clone()
    model.eval()
    first = model(x).clone()
    second = model(x).clone()
    assert torch.equal(first, second)
    assert not torch.allclose(dropped, first)


def test_train_smoke_sets_empirical_mean(tmp_path):
    from tests.test_train_smoke import _base_config
    from dvae.learning_algo import LearningAlgorithm

    data_root = tmp_path / "data"
    saved_root = tmp_path / "saved"
    folder = data_root / "lorenz63" / "data" / "synthetic"
    folder.mkdir(parents=True)
    series = np_full_series()
    for name in ("complete_dataset_train.pkl", "complete_dataset_test.pkl"):
        with open(folder / name, "wb") as handle:
            pickle.dump(series, handle)
    text = _base_config(
        name="GRUD",
        tag="GRUD",
        type_rnn="GRUD",
        epochs="2",
        early_stop_patience="5",
    )
    cfg_path = tmp_path / "cfg.ini"
    cfg_path.write_text(text)
    algo = LearningAlgorithm(
        {
            "cfg": str(cfg_path),
            "job_id": "grud-smoke",
            "reload": False,
            "device_config": {
                "saved_root": str(saved_root),
                "data_dir": str(data_root),
                "device_name": "cpu",
            },
        }
    )
    algo.train()
    assert bool(algo.model.x_mean_set.item()) is True
    assert torch.allclose(algo.model.x_mean, torch.tensor([2.5]), atol=1e-5)
    runs = list(saved_root.rglob("loss_model.pckl"))
    assert len(runs) == 1
    run_dir = runs[0].parent
    assert "x_mean" in (run_dir / "log.txt").read_text()
    finals = list(run_dir.glob("GRUD_final_epoch*.pt"))
    assert finals
    try:
        state = torch.load(finals[0], weights_only=False)
    except TypeError:
        state = torch.load(finals[0])
    assert torch.allclose(state["x_mean"].cpu(), torch.tensor([2.5]), atol=1e-5)
    assert bool(state["x_mean_set"].item()) is True


def np_full_series():
    import numpy as np

    return np.full((256, 3), 2.5, dtype=np.float64)


def test_mode_selector_ignored_on_first_step():
    torch.manual_seed(6)
    model = _model()
    model.set_empirical_mean(torch.zeros(3))
    x = torch.randn(4, 2, 3)
    mode = torch.zeros_like(x)
    mode[0] = 1
    y_mode = model(x, mode_selector=mode)
    y_plain = model(x)
    assert torch.allclose(y_mode, y_plain)


def test_gamma_h_uses_full_nonsymmetric_matrix():
    model = _model()
    with torch.no_grad():
        model.W_gh.copy_(torch.arange(15, dtype=torch.float32).reshape(5, 3) / 10.0 - 0.4)
        model.b_gh.copy_(torch.linspace(-0.2, 0.2, 5))
    delta = torch.tensor([[1.0, 2.0, 0.5], [0.0, 3.0, 1.0]])
    expected = torch.exp(-torch.relu(delta @ model.W_gh.T + model.b_gh))
    assert torch.allclose(model.gamma_h(delta), expected)
    gx = model.gamma_x(delta)
    expected_x = torch.exp(-torch.relu(delta * model.W_gx + model.b_gx))
    assert torch.allclose(gx, expected_x)


def test_recurrent_dropout_mask_reused_every_step():
    torch.manual_seed(7)
    model = _model(grud_recurrent_dropout="0.5")
    model.set_empirical_mean(torch.zeros(3))
    x = torch.randn(3, 2, 3)
    model.train()
    torch.manual_seed(8)
    y = model(x)
    # Rebuild the same mask: forward draws it once before the loop.
    torch.manual_seed(8)
    keep = torch.bernoulli(torch.full((2, model.dim_rnn), 0.5))
    drop = keep / 0.5
    h = torch.zeros(2, model.dim_rnn)
    x_last = torch.zeros(2, 3)
    mask = torch.ones(2, 3)
    ys = []
    for t in range(3):
        ys.append(model.generation_x(h))
        delta = torch.zeros(2, 3) if t == 0 else torch.ones(2, 3)
        h = model.gamma_h(delta) * h
        h = model._gru_step(x[t], mask, h, drop)
    assert torch.allclose(y, torch.stack(ys), atol=1e-6)

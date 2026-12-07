"""Planned-trainings row lorenz_d_6arm: 6 arms x 4 cells x 2 seeds = 48."""

from __future__ import annotations

import configparser
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "bin" / "generate_config_file_for_multiple.py"

EXPERIMENT = "20261207-LorenzD_6arm_valcrit-d60_dxlin_ep1000"
DATASET_LABEL = "sigma10_rho28_beta8d3_N108k_dt0.01"
TAG_PREFIX = "MT_RNN_lorenz_onlyx_dxlin_D_ss-autofirst_aligned_d60_"

# (mask_label, p_auto cap, rho suffix). rho = (1 - p_miss) * (1 - cap).
CELLS = (
    ("Markov_AvgLen15_0.2", 0.3, "pm0.2_pa0.3_rho0.56"),
    ("Markov_AvgLen15_0.2", 0.6, "pm0.2_pa0.6_rho0.32"),
    ("Markov_AvgLen15_0.5", 0.3, "pm0.5_pa0.3_rho0.35"),
    ("Markov_AvgLen15_0.5", 0.6, "pm0.5_pa0.6_rho0.20"),
)
SEEDS = ("1", "2")
# clip, decay mode or None, recurrent init or None, smoothing window or None.
# None means blank (constant lr / default init / no smoothing).
ARMS = {
    "arm1_baseline": (10.0, None, None, None),
    "arm2_clipoff": (0.0, None, None, None),
    "arm3_cosine": (10.0, "cosine", None, None),
    "arm4_orthogonal": (10.0, None, "orthogonal", None),
    "arm5_allin": (10.0, "cosine", "orthogonal", None),
    "arm6_smooth": (10.0, None, None, 5),
}
_RHO = re.compile(r"pm\d\.\d_pa\d\.\d_rho\d\.\d\d")


def _generate(tmp_path: Path, rows: str) -> list[Path]:
    out = tmp_path / rows.replace(".", "_")
    out.mkdir()
    subprocess.run(
        [sys.executable, str(GEN), "--rows", rows, "--output-dir", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return sorted(out.glob("cfg_*.ini"))


def _read(path: Path) -> configparser.ConfigParser:
    cfg = configparser.ConfigParser()
    cfg.read(path)
    return cfg


def _blank(value: str) -> bool:
    return value.strip().lower() in {"", "none", "off", "default"}


def _arm_of(tag: str) -> str:
    # Tag is "..._d60_<arm>_pm...". The underscores keep arm1 from matching arm10.
    hits = [name for name in ARMS if f"_{name}_" in f"_{tag}"]
    assert len(hits) == 1, (tag, hits)
    return hits[0]


def _cell_rho(mask: str, cap: float) -> str:
    for label, ratio, rho in CELLS:
        if label == mask and abs(ratio - cap) < 1e-9:
            return rho
    raise AssertionError(f"unexpected cell mask={mask} cap={cap}")


def _cap_key(cap: float) -> str:
    return f"{cap:.1f}"


def test_help_lists_the_row_and_keeps_bcd_default():
    result = subprocess.run(
        [sys.executable, str(GEN), "--help"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    help_text = result.stdout
    assert "lorenz_d_6arm" in help_text
    # HelpFormatter does not append "(default: ...)". The description and
    # the choice list both keep bcd as the default plan.
    assert "Default bcd" in help_text
    assert "--rows {bcd," in help_text


def test_lorenz_d_6arm_emits_48_unique_inis(tmp_path):
    files = _generate(tmp_path, "lorenz_d_6arm")
    assert len(files) == 48
    assert len({path.name for path in files}) == 48
    names = [path.name for path in files]
    assert len(names) == len(set(names))


def test_shared_nov22_settings_and_1000_epoch_cutoff(tmp_path):
    files = _generate(tmp_path, "lorenz_d_6arm")
    assert len(files) == 48
    for path in files:
        cfg = _read(path)
        net = cfg["Network"]
        train = cfg["Training"]
        frame = cfg["DataFrame"]
        assert cfg["User"]["experiment_name"] == EXPERIMENT
        assert net["name"] == "MT_RNN"
        assert net["type_rnn"] == "RNN"
        assert net["num_rnn"] == "1"
        assert net["dim_rnn"] == "200"
        assert net["hidden_sh_size"] == "80"
        assert float(net["dropout_p"]) == 0.0
        assert net["x_dim"] == "1"
        assert net["dense_x"].strip() == ""
        assert net["feedback_alignment"] == "aligned"
        alphas = [float(part) for part in net["alphas"].split(",") if part.strip()]
        assert alphas == [0.1] * 9
        assert float(train["lr"]) == 0.001
        assert float(train["alpha_lr"]) == 0.01
        assert train["optimize_alphas"].lower() == "true"
        assert train["epochs"] == "1000"
        assert train["early_stop_patience"] == "150"
        assert float(train["patience_rel_delta"]) == 0.001
        assert train["save_frequency"] == "200"
        assert train["checkpoint_every_n_epochs"] == "500"
        assert train["sampling_method"] == "ss"
        assert float(train["auto_warm_start"]) == 0.1
        assert train["mask_autonomous_filled"] == "False"
        assert train["loss_mask_mode"] == "none"
        assert float(train["noise_init_ratio"]) == 0.0
        assert float(train["noise_mix_ratio"]) == 0.0
        assert float(train["noise_std_factor"]) == 1.0
        assert train["noise_target"] == "none"
        assert train["noise_sampling_method"] == "none"
        assert train["tie_noise_to_auto"] == "False"
        assert train["noise_warm_reset_on_window"] == "False"
        assert train["noise_window_size"] == "100"
        assert train["val_criteria"] == "error_drift_total_varnorm"
        assert train["val_spectrum_n_windows"] == "10"
        assert train["val_spectrum_window_len"] == "1000"
        assert train["val_spectrum_tf_steps"] == "500"
        assert train["val_drift_horizon"] == "60"
        assert train["warmup_order"] == "auto_first"
        assert float(train["warmup_patience_start_frac"]) == 0.2
        assert train["warmup_patience_start"].strip() == ""
        assert frame["dataset_name"] == "Lorenz63"
        assert frame["dataset_label"] == DATASET_LABEL
        assert frame["observation_process"] == "only_x"
        assert frame["sequence_len"] == "1000"
        assert frame["initial_sequence_len"] == "1000"
        assert frame["batch_size"] == "128"
        assert frame["num_workers"] == "8"
        assert float(frame["val_indices"]) == 0.2
        assert frame["s_dim"] == "1"
        assert frame["shuffle"] == "True"
        assert frame["overlap"] == "False"
        assert frame["sample_rate"] == "1"
        assert frame["skip_rate"] == "1"
        # p_auto cap is sampling_ratio. The template comment mentions
        # auto_warm_limit; there is no INI key for it.
        assert "auto_warm_limit" not in train
        assert re.search(r"(?m)^auto_warm_limit\s*=", path.read_text()) is None


def test_six_arms_cover_four_cells_and_two_seeds(tmp_path):
    files = _generate(tmp_path, "lorenz_d_6arm")
    by_arm = {name: [] for name in ARMS}
    rho_counts = Counter()
    for path in files:
        cfg = _read(path)
        tag = cfg["Network"]["tag"]
        arm = _arm_of(tag)
        train = cfg["Training"]
        frame = cfg["DataFrame"]
        mask = frame["mask_label"]
        cap = float(train["sampling_ratio"])
        seed = train["seed"].strip()
        rho = _cell_rho(mask, cap)
        assert seed in SEEDS
        assert rho in tag
        assert rho in path.name
        assert arm in tag
        assert arm in path.name
        assert f"seed-{seed}" in path.name
        assert tag.startswith(TAG_PREFIX + arm + "_")
        by_arm[arm].append((mask, _cap_key(cap), seed))
        rho_counts[rho] += 1
        _assert_arm(cfg, arm)
    assert set(rho_counts) == {rho for _label, _cap, rho in CELLS}
    assert all(count == 12 for count in rho_counts.values())
    expected_cells = {
        (label, _cap_key(cap), seed) for label, cap, _rho in CELLS for seed in SEEDS
    }
    for arm, rows in by_arm.items():
        assert len(rows) == 8, arm
        assert set(rows) == expected_cells, arm


def _assert_arm(cfg: configparser.ConfigParser, arm: str) -> None:
    clip, decay, init, smooth = ARMS[arm]
    train = cfg["Training"]
    net = cfg["Network"]
    assert float(train["gradient_clip"]) == clip
    decay_raw = train.get("lr_decay_after_cap", "")
    if decay is None:
        assert _blank(decay_raw)
        assert _blank(train.get("lr_decay_epochs", ""))
    else:
        assert decay_raw.strip() == decay
        assert train["lr_decay_epochs"].strip() == "100"
    # min_factor / gamma / step stay blank so the code defaults apply.
    assert _blank(train.get("lr_decay_min_factor", ""))
    assert _blank(train.get("lr_decay_gamma", ""))
    assert _blank(train.get("lr_decay_step_epochs", ""))
    init_raw = net.get("recurrent_init", "")
    if init is None:
        assert _blank(init_raw)
    else:
        assert init_raw.strip() == init
    smooth_raw = train.get("selection_smoothing_window", "").strip()
    if smooth is None:
        assert smooth_raw in {"", "0"}
    else:
        assert smooth_raw == str(smooth)
    # Every arm, including arm 6, selects on the d60 drift score.
    assert train["val_criteria"] == "error_drift_total_varnorm"


def test_bcd_does_not_pick_up_lorenz_rho_or_this_experiment(tmp_path):
    files = _generate(tmp_path, "bcd")
    assert len(files) == 24
    for path in files:
        text = path.read_text()
        cfg = _read(path)
        assert cfg["User"]["experiment_name"] != EXPERIMENT
        assert "LorenzD_6arm" not in cfg["User"]["experiment_name"]
        assert cfg["DataFrame"]["dataset_name"] == "XhroProper"
        assert cfg["Training"]["val_criteria"] == "recon"
        assert cfg["Training"]["epochs"] == "20000"
        assert cfg["Network"]["type_rnn"] == "RNN"
        assert _RHO.search(cfg["Network"]["tag"]) is None
        assert _RHO.search(path.name) is None
        assert "\nfeedback_alignment =" not in text
        assert "\nseed =" not in text
        assert "\ninitial_sequence_len =" not in text
        assert "pm0.2_pa" not in text
        assert "rho0." not in cfg["Network"]["tag"]

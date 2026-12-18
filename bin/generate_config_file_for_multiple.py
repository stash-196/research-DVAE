from collections import defaultdict
import argparse
import itertools
import os
import sys
import json


class DefaultDict(defaultdict):
    def __missing__(self, key):
        return self.default_factory()


def generate_config_file(
    base_template, output_dir, experiment_name, testing_keys, config
):
    config["test_keys"] = keys_being_compared

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Convert list values to comma-separated strings
    for key, value in config.items():
        if isinstance(value, list):
            config[key] = ", ".join(map(str, value))

    with open(base_template, "r") as file:
        content = file.read()

    # Replace the placeholders with the actual values
    content = content.format_map(DefaultDict(lambda: "", **config))

    # Generating a unique name for the config file based on parameters
    label_keys = [f"{key}-{config[key]}" for key in config if key in testing_keys]

    output_file_name = "_".join([experiment_name, config["tag"], *label_keys]).replace(
        " ", ""
    )
    output_file = os.path.join(output_dir, f"cfg_{output_file_name}.ini")

    with open(output_file, "w") as file:
        file.write(content)

    return output_file


# Opt-in Lorenz run label. False leaves every generated tag unchanged.
# Set True to append pm{p_miss}_pa{p_auto cap}_rho{(1-p_miss)*(1-cap)}
# on Lorenz63 rows only.
LORENZ_RHO_RUN_LABEL = False


def rho_run_label(p_miss, p_auto_cap) -> str:
    """Label ``pm0.2_pa0.3_rho0.56`` from p_miss and the p_auto cap.

    rho is ``(1 - p_miss) * (1 - p_auto_cap)``, printed to two decimals.
    """
    miss = float(p_miss)
    cap = float(p_auto_cap)
    rho = (1.0 - miss) * (1.0 - cap)
    return "pm{:.1f}_pa{:.1f}_rho{:.2f}".format(miss, cap, rho)


def lorenz_rho_tag_suffix(mask_label, p_auto_cap) -> str:
    """Rho suffix for one Lorenz row, or "" when p_miss cannot be read.

    ``mask_label`` like ``Markov_AvgLen15_0.2`` stores p_miss in the last
    underscore field. A blank or ``None`` label adds nothing, so existing
    non-Lorenz names are unchanged when this is not called.
    """
    if mask_label is None or p_auto_cap is None:
        return ""
    text = str(mask_label).strip()
    if text == "" or text.lower() == "none":
        return ""
    if str(p_auto_cap).strip() == "":
        return ""
    tail = text.split("_")[-1]
    try:
        p_miss = float(tail)
    except (TypeError, ValueError):
        return ""
    return rho_run_label(p_miss, p_auto_cap)


def _append_lorenz_rho_tag(config) -> None:
    """Append the rho label once, and only when ``LORENZ_RHO_RUN_LABEL`` is set.

    The default is a no-op so existing generated names stay as they are.
    """
    if not LORENZ_RHO_RUN_LABEL:
        return
    suffix = lorenz_rho_tag_suffix(
        config.get("mask_label"), config.get("sampling_ratio")
    )
    if not suffix:
        return
    tag = "" if config.get("tag") is None else str(config.get("tag"))
    marker = "_" + suffix
    if tag.endswith(marker):
        return
    config["tag"] = suffix if tag == "" else tag + marker


def _insert_dataframe_option(path, key, value):
    """Insert a [DataFrame] key without rewriting or restyling the INI."""
    with open(path, "r") as handle:
        contents = handle.read()
    if f"{key} =" in contents:
        return
    marker = "\n[Evaluation]\n"
    if marker not in contents:
        raise RuntimeError(f"{path} has no [Evaluation] section to insert {key}")
    assignment = f"{key} = {value}"
    with open(path, "w") as handle:
        handle.write(contents.replace(marker, f"\n{assignment}\n{marker}", 1))


def _insert_assignment_before(path, marker, key, value):
    """Insert ``key = value`` before ``marker`` if the key is not already set.

    Used for Lorenz keys that are not ``{placeholders}`` in the shared
    template, so other plans' INI text stays unchanged.
    """
    with open(path, "r") as handle:
        contents = handle.read()
    if f"\n{key} =" in contents or contents.startswith(f"{key} ="):
        return
    if marker not in contents:
        raise RuntimeError(f"{path} has no marker {marker!r} to insert {key}")
    assignment = f"{key} = {value}\n"
    with open(path, "w") as handle:
        handle.write(contents.replace(marker, assignment + marker, 1))


def _insert_after_line(path, line_prefix, key, value):
    """Insert ``key = value`` on the line after the first ``line_prefix``."""
    with open(path, "r") as handle:
        contents = handle.read()
    if f"\n{key} =" in contents or contents.startswith(f"{key} ="):
        return
    start = contents.find(line_prefix)
    if start < 0:
        raise RuntimeError(f"{path} has no line starting {line_prefix!r} to insert {key}")
    end = contents.find("\n", start)
    if end < 0:
        raise RuntimeError(f"{path} line {line_prefix!r} is not terminated")
    updated = contents[: end + 1] + f"{key} = {value}\n" + contents[end + 1 :]
    with open(path, "w") as handle:
        handle.write(updated)


def _insert_lorenz_d_only_keys(path, config):
    """Write seed, feedback alignment, and the initial window length.

    Those three are read by training but are not template placeholders.
    ``overlap = False`` is already hardcoded in the template. Inserting
    here leaves every other plan's INI text unchanged.
    """
    _insert_assignment_before(
        path, "\n[Training]\n", "feedback_alignment", config["feedback_alignment"]
    )
    _insert_after_line(
        path, "checkpoint_every_n_epochs = ", "seed", config["seed"]
    )
    _insert_after_line(
        path, "overlap = False\n", "initial_sequence_len", config["initial_sequence_len"]
    )


def get_configurations_for_model(params):
    param_names = list(params.keys())
    combinations = list(itertools.product(*params.values()))
    return [dict(zip(param_names, values)) for values in combinations]


def xhro_proper_coarse_example():
    """Example overrides for a stage-15 coarse XhroProper run.

    Not part of the default grid. Copy these lists over the matching
    entries above when emitting coarse configs. ``dataset_label`` may be
    a comma-separated list of session folder names. ``x_dim`` is the base
    width (``_indicate`` is doubled later in this file). Column counts must
    match ``COARSE_OBS_COLUMNS`` in ``xhro_proper_dataset.py``.

    Artifact mask is off unless ``coarse_eeg_artifact_mask`` is
    ``log_total_power_robust`` (then set ``coarse_eeg_artifact_k``) and/or
    ``coarse_eeg_max_rel_delta`` is a float. Modes that include
    ``hr_mean_bpm`` need ``coarse_include_hr``. This example is
    ``coarse_eeg_acc_tod`` (no ECG). On the cluster, set ``data_root``
    to the grok_output folder.
    """
    return {
        "dataset_name": ["XhroProper"],
        "dataset_label": ["xhro_04_XH058,xhro_01_XH032"],
        "mask_label": ["None"],
        "corpus": ["multi"],
        "data_root": ["None"],
        "observation_process": ["coarse_eeg_acc_tod"],
        "x_dim": [7],
        "sequence_len": [64],
        "coarse_test_split": ["usable_tail"],
        "coarse_eeg_artifact_mask": ["none"],
        "coarse_eeg_artifact_k": ["None"],
        "coarse_eeg_max_rel_delta": ["None"],
    }


def xhro_proper_waveform_segments_example():
    """Example overrides for a fine-grained XhroProper waveform run.

    Not part of the default grid. ``segments`` is one optional key.
    Inline form, times in seconds from each subject's first timestamp::

        subject:start-end[,start-end]; subject:start-end

    A ``.yaml``, ``.yml``, or ``.csv`` path is the sidecar alternative
    (columns ``subject,start,end``). Leave ``segments`` unset, and use
    ``dataset_label`` plus ``crop_start_sec`` / ``crop_end_sec``, to keep
    the single-session crop. Do not set the crop keys together with
    ``segments``. On the cluster, set ``data_root`` to the grok_output
    folder. ``dataset_label`` here names the same subjects the spec lists.
    """
    return {
        "dataset_name": ["XhroProper"],
        "dataset_label": ["xhro_04_XH058,xhro_01_XH032"],
        "mask_label": ["None"],
        "corpus": ["multi"],
        "data_root": ["None"],
        "observation_process": ["raw_ch1"],
        "x_dim": [1],
        "sequence_len": [256],
        "segments": ["xhro_04_XH058:120-480,900-1200; xhro_01_XH032:0-600"],
        "crop_start_sec": ["None"],
        "crop_end_sec": ["None"],
    }


THESIS_BENCH_FULL_NAME = "20261219-Lorenz_thesis_bench_full_valcrit-recon"

# (folder suffix, observation_process, x_dim, name/tag, type_rnn, dim_rnn,
#  sampling ratios or None for the full grid). Lipton masking feeds the
#  observation indicator as a second input channel, hence x_dim 2.
THESIS_BENCH_FULL_METHODS = (
    ("OTF", "only_x", 1, "RNN", "LSTM", 40, None),
    ("Lipton_obsIndicateMiss", "only_x_indicate", 2, "RNN", "LSTM", 40, None),
    ("Interp_obsInterp", "only_x_interpolate", 1, "RNN", "LSTM", 40, None),
    ("GRUD", "only_x", 1, "GRUD", "GRUD", 46, (0.0,)),
)


def _write_thesis_bench_full(base_template, output_root, keys_being_compared, params):
    """Write the full thesis benchmark: OTF, Lipton, Interp (42 each), GRU-D (6).

    Each method gets its own experiment folder, so
    run_training_multiple.sh and aggregate_evaluation_results.py see one
    method per folder, as in the 2026-05-28 thesis runs. With
    --output-dir the four folders are created under that directory.
    """
    base_configs = get_configurations_for_model(params)
    written_dirs = []
    for suffix, obs, x_dim, name, type_rnn, dim_rnn, ratios in THESIS_BENCH_FULL_METHODS:
        experiment_name = f"{THESIS_BENCH_FULL_NAME}_{suffix}"
        out_dir = (
            os.path.join(output_root, experiment_name)
            if output_root
            else os.path.join("config/general_signal/generated/", experiment_name)
        )
        configs = []
        for base in base_configs:
            if ratios is not None and float(base["sampling_ratio"]) not in ratios:
                continue
            config = dict(base)
            config.update(
                experiment_name=experiment_name,
                observation_process=obs,
                x_dim=x_dim,
                name=name,
                tag=name,
                type_rnn=type_rnn,
                dim_rnn=dim_rnn,
            )
            configs.append(config)
        if os.path.isdir(out_dir) and any(f.endswith(".ini") for f in os.listdir(out_dir)):
            raise RuntimeError(f"{out_dir} already contains .ini files; remove them first")
        print(f"Number of configurations for {suffix}: {len(configs)} -> {out_dir}")
        json_params = []
        for config in configs:
            output_file = generate_config_file(
                base_template, out_dir, experiment_name, keys_being_compared, config
            )
            _insert_after_line(
                output_file, "checkpoint_every_n_epochs = ", "seed", config["seed"]
            )
            json_params.append(
                {
                    "model": name,
                    **{key: config.get(key, None) for key in keys_being_compared},
                }
            )
        with open(os.path.join(out_dir, "params_being_compared.json"), "w") as file:
            json.dump(json_params, file, indent=4)
        written_dirs.append(experiment_name)
    print(
        "Submit with:\n  bash scripts/slurm/train/run_training_multiple.sh "
        + " ".join(written_dirs)
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Generate INI configs for one Planned trainings row group. "
            "Default bcd is the packet-loss XHRO3506 rerun. "
            "k/g use XhroProper (packet-loss or multi). "
            "i/i.2 use XhroProper coarse multi-corpus. "
            "m/n/o use the old Xhro loader and XHRO_02_XH070. "
            "lorenz_d_6arm is the Lorenz D 6-arm d60 dxlin grid."
        )
    )
    parser.add_argument(
        "--rows",
        default="bcd",
        choices=(
            "bcd",
            "k.1",
            "k.2a",
            "k.2b",
            "g",
            "g.2",
            "g.3",
            "i",
            "i.2",
            "m",
            "n",
            "o",
            "lorenz_d_6arm",
            "grud_trial",
            "thesis_bench_full",
        ),
        help=(
            "bcd: rows (b)-(d), 24 INIs. "
            "k.1: packet-loss retrans seg B, 3 EEG inputs x 2 models, 24 INIs. "
            "k.2a: XH070 thesis slice, same 3x2 grid, 24 INIs. "
            "k.2b: XH070 clean 10 min, same 3x2 grid, 24 INIs. "
            "g: XH032 10-min crop, MT-RNN 9 alphas, 4 INIs. "
            "g.2: XH032 five 2-min segments, 4 INIs. "
            "g.3: four subjects pooled, 9 and 200 alphas, 8 INIs. "
            "i: XH032 coarse EEG inputs x 4 ss x L 128/256/512, 36 INIs. "
            "i.2: five subjects pooled, same 3x4x3 grid, 36 INIs. "
            "m: heart/brain block split, 8 INIs. "
            "n: EEG subband loss, 8 INIs. "
            "o: decorrelation hidden+output, 16 INIs. "
            "lorenz_d_6arm: Lorenz D 6-arm valcrit d60 dxlin, 48 INIs."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for the generated INIs. Default is "
            "config/general_signal/generated/<experiment_name>."
        ),
    )
    args = parser.parse_args()
    PLAN_ROWS = args.rows

    # experiment_name = "ep20000_8alphas_esp50_nanBers_ptf_MT-RNN_SampRatios"
    # experiment_name = "20250902_" + "XHRO-01-11_coarse_all_power_alpha3d_ptf_seqlen1000_vary_MT-MTV"
    _BCD_NAME = (
        "20261106-"
        + "XHROproper_pktloss_rowsBCD_segABC_rt-rx_ep20000_ss0-7_MTRNN9d_clip10_raw_all_4d_hdim200_eStop500_valcrit-recon"
        # + "20260930-Lorenz_ep20000_auto0-0.8_miss0.1-0.7_shPLRNN_hdim40_L80_clip10_eStop200_otf"
        # + "20260921-Lorenz_..._indicate"  # prior indicate twin
        # + "XHRO_ep20000_ptf0-7_MTRNN9d_clip10_Subj70_raw_ch1-4_1d_sep_hdim200_eStop500"
    )
    _MNO_NAMES = {
        "m": "20261106-XHRO070_rowM_blocksplit_ss0-7_2models_raw_all_4d_eStop500_valcrit-recon",
        "n": "20261106-XHRO070_rowN_subband_ss0-7_2models_raw_all_4d_eStop500_valcrit-recon",
        "o": "20261106-XHRO070_rowO_decorr_ss0-7_2models_2modes_raw_all_4d_eStop500_valcrit-recon",
    }
    _KG_NAMES = {
        "k.1": (
            "20261106-"
            "XHROproper_pktloss_rowK1_retrans_segB_ep20000_ss0-7_"
            "MTRNN9-200d_clip10_eeg1d_hdim200_eStop500_valcrit-recon"
        ),
        "k.2a": (
            "20261106-"
            "XHROproper_XH070_rowK2a_crop30909-31509_ep20000_ss0-7_"
            "MTRNN9-200d_clip10_eeg1d_hdim200_eStop500_valcrit-recon"
        ),
        "k.2b": (
            "20261106-"
            "XHROproper_XH070_rowK2b_crop33660-34260_ep20000_ss0-7_"
            "MTRNN9-200d_clip10_eeg1d_hdim200_eStop500_valcrit-recon"
        ),
        "g": (
            "20261106-"
            "XHROproper_XH032_rowG_crop53458-54058_ep20000_ss0-7_"
            "MTRNN9d_clip10_raw_all_4d_hdim200_eStop500_valcrit-recon"
        ),
        "g.2": (
            "20261106-"
            "XHROproper_XH032_rowG2_5seg_ep20000_ss0-7_"
            "MTRNN9d_clip10_raw_all_4d_hdim200_eStop500_valcrit-recon"
        ),
        "g.3": (
            "20261106-"
            "XHROproper_4subj_rowG3_pooled_ep20000_ss0-7_"
            "MTRNN9-200d_clip10_raw_all_4d_hdim200_eStop500_valcrit-recon"
        ),
    }
    _I_NAMES = {
        "i": (
            "20261106-"
            "XHROproper_XH032_rowI_coarse_eeg-acc-tod_ep20000_ss0-7_"
            "MTRNN9d_clip10_L128-256-512_hdim200_eStop500_valcrit-recon"
        ),
        "i.2": (
            "20261106-"
            "XHROproper_5subj_rowI2_coarse_eeg-acc-tod_ep20000_ss0-7_"
            "MTRNN9d_clip10_L128-256-512_hdim200_eStop500_valcrit-recon"
        ),
    }
    if PLAN_ROWS == "bcd":
        experiment_name = _BCD_NAME
        dataset_name = [
            # "Xhro",
            # "XhroPacketLoss",
            "XhroProper",  # rows (b)-(d): packet-loss XHRO3506, see row_cells below
            # "PhysioNet2012",
            # "Lorenz63",
            # "SHO",
            # "DampedSHO"
        ]
    elif PLAN_ROWS in _KG_NAMES:
        experiment_name = _KG_NAMES[PLAN_ROWS]
        dataset_name = [
            "XhroProper",
        ]
    elif PLAN_ROWS in _I_NAMES:
        experiment_name = _I_NAMES[PLAN_ROWS]
        dataset_name = [
            "XhroProper",
        ]
    elif PLAN_ROWS == "grud_trial":
        # GRU-D trial: thesis Lorenz LSTM benchmark settings, 3 missing rates.
        experiment_name = "20261212-Lorenz_GRUD_trial_miss0.3-0.7_auto0_clip10_ep20000_valcrit-recon"
        dataset_name = ["Lorenz63"]
        models = ["RNN"]
    elif PLAN_ROWS == "thesis_bench_full":
        # Full thesis benchmark (2026-05-28 Lorenz LSTM grids): written as
        # four experiment folders by _write_thesis_bench_full below.
        experiment_name = THESIS_BENCH_FULL_NAME
        dataset_name = ["Lorenz63"]
    elif PLAN_ROWS == "lorenz_d_6arm":
        # Module-level flag. Other plans leave the default False, so their
        # tags do not grow a Lorenz rho suffix.
        LORENZ_RHO_RUN_LABEL = True
        experiment_name = "20261207-LorenzD_6arm_valcrit-d60_dxlin_ep1000"
        dataset_name = ["Lorenz63"]
    else:
        experiment_name = _MNO_NAMES[PLAN_ROWS]
        dataset_name = [
            "Xhro",  # old default loader; XHRO_02_XH070 10-min slice is built in
        ]
    print("Plan rows:", PLAN_ROWS)
    print("Experiment name:", experiment_name)
    #  <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< data name >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    models = [
        # "RNN",
        # "VRNN",
        "MT_RNN",
        # "MT_VRNN"
    ]
    rnn_types = [
        # "PLRNN",
        "RNN",
        # "shPLRNN",  # Hess/Durstewitz shallow PLRNN cell; no GTF. Set hidden_sh_size (L).
        # "LSTM",
    ]

    # Change to dictionary of lists
    # Network
    x_dim = [4]  # raw_all: ch1, ch2 ECG; ch3, ch4 EEG
    if dataset_name[0] == "PhysioNet2012":
        x_dim = [5]
    # dense_x = [1]
    dense_x = x_dim
    z_dim = [9]
    dense_z = [[16, 32]]

    dim_rnn = [200]  # usual MT-RNN; was 40 for Lorenz shPLRNN. M — match prior Lorenz LSTM/RNN hdim40 sweeps
    # shPLRNN hidden width L (typically L >= M = dim_rnn). Unused when type_rnn=RNN.
    hidden_sh_size = [80]  # L = 2M
    alphas = [
        # [0.1, 0.1, 0.1],
        # [0.1],
        # [0.1, 0.1],
        # [0.1, 0.1, 0.1],
        # [ 0.09183, 0.64830, 0.73307, ],
        # [0.00490695, 0.02916397, 0.01453569], [0.1, 0.01, 0.00267],[0.1, 0.1, 0.1], [0.1], [0.01, 0.01], [0.9, 0.9]]
        [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, ]
    ]
    activation = ["relu"]
    dropout_p = [
        0.0,
        # 0.1,
    ]

    # Training
    lr = [0.001]
    alpha_lr = [0.01]
    epochs = [20000]
    if dataset_name[0] in ("Xhro", "XhroPacketLoss", "XhroProper", "PhysioNet2012"):
        early_stop_patience = [500]
    else:
        early_stop_patience = [200]
    # 0 keeps the absolute 1e-4 patience floor. A single value does not
    # multiply the grid.
    patience_rel_delta = [0.0]
    save_frequency = [200]
    gradient_clip = [10.0]
    optimize_alphas = [True]
    sampling_method = [
        "ss",
        # "ptf",
        # 'mtf',
        # "sm"
    ]

    if dataset_name[0] in ("Xhro", "XhroPacketLoss", "XhroProper", "PhysioNet2012"):
        sampling_ratio = [
            0.0,
            # 0.1,
            # 0.2,
            0.3,
            # 0.4,
            0.5,
            # 0.6,
            0.7,
            # 0.8,
            # 0.9,
        ]
    else: # Lorenz
        sampling_ratio = [
            0.0,
            0.3,
            0.5,
            0.7,
            # 0.8,
        ]
    auto_warm_start = [
        0.0,
        # 0.1,
        # 0.2,
        # 0.5,
    ]

    mask_autonomous_filled = [False]
    loss_mask_mode = [
        "none",
        # "weighted",
        # "strict",
    ]

    noise_init_ratio = [0.0]
    noise_mix_ratio = [
        0.0,
        # 0.2, 0.5, 0.8
    ]
    noise_std_factor = [1.0]
    noise_target = [
        "none",
        # "both",
        # "tf_only",
        # "ar_only", "hybrid_ar",
        #
    ]
    noise_sampling_method = ["none"]
    tie_noise_to_auto = [False]
    noise_warm_reset_on_window = [False]
    noise_window_size = [100]

    # DataFrame

    if dataset_name[0] == "Lorenz63":
        dataset_label = [
            # "None",
            "sigma10_rho28_beta8d3_N108k_dt0.01",
            # "sigma10_rho24_beta8d3_N108k_dt0.01",
            # "sigma10_rho25_beta8d3_N108k_dt0.01",
            # "sigma10_rho26_beta8d3_N108k_dt0.01",
            # "sigma10_rho27_beta8d3_N108k_dt0.01",
            # "sigma10_rho30_beta8d3_N108k_dt0.01",
            # "sigma10_rho35_beta8d3_N108k_dt0.01",
            # "sigma10_rho40_beta8d3_N108k_dt0.01",
            # "sigma10_rho28_beta8d3_N108k_dt0.005",
            # "sigma10_rho28_beta8d3_N108k_dt0.02",
            # "sigma10_rho28_beta8d3_N108k_dt0.03",
            # "sigma10_rho28_beta8d3_N108k_dt0.04",
        ]
    elif dataset_name[0] == "Xhro":
        dataset_label = [
            # "None",
            # "XHRO_01_XH006",
            # "XHRO_04_XH057",
            "XHRO_02_XH070",
        ]
    elif dataset_name[0] in ("XhroPacketLoss", "XhroProper"):
        dataset_label = [
            "XHRO3506_20260622T142410000+0900",
        ]
    elif dataset_name[0] == "PhysioNet2012":
        dataset_label = [
            "hourly_v1",
        ]
    elif dataset_name[0] == "SHO":
        dataset_label = [
            # "None",
            # "amp1,2,0.1_freq1,0.5,20_phas0,piD2,0_N10000_dt0.01",
            "amp1,2,0.5_freq1,0.5,20_phas0,piD2,0_N10000_dt0.01",
            # "amp1,2_freq1,0.5_phas0,piD2_N10000_dt0.01",
        ]
    elif dataset_name[0] == "DampedSHO":
        dataset_label = [
            # "None",
            # "omegas2pi,pi_gammas0.5,0.2_inst100_N1k_dt0.01",
            "omegas2pi_gammas0.5_inst100_N1k_dt0.01",
        ]
    else:
        # error
        raise ValueError(f"Unknown dataset_name: {dataset_name[0]}")

    if dataset_name[0] == "Xhro":
        mask_label = [
            "None",
        ]
    elif dataset_name[0] == "XhroPacketLoss":
        mask_label = [
            "realtime",
            # "recovered",
        ]
    elif dataset_name[0] == "XhroProper":
        mask_label = [
            "realtime",
            # "retrans",
        ]
    elif dataset_name[0] == "PhysioNet2012":
        mask_label = [
            "None",
        ]
    elif dataset_name[0] == "Lorenz63":
        mask_label = [
            # "None",
            "Markov_AvgLen15_0.1",
            "Markov_AvgLen15_0.3",
            "Markov_AvgLen15_0.5",
            "Markov_AvgLen15_0.7",
        ]
    else:
        mask_label = [
            "None",
        ]

    # XhroProper session parent. Other datasets ignore these. "None" keeps
    # {data_dir}/xhro_packet_loss/grok_output/{dataset_label}_{variant}.
    # corpus "multi": {data_dir}/suntory/xhro_dataset_v2/grok_output/{dataset_label}
    # (no variant suffix; mask_label ignored). data_root overrides that parent.
    corpus = ["None"]
    data_root = ["None"]
    # Waveform crop / block mask / selection / warm-up keys. Single values
    # (blank = template default) unless row_cells below overrides them.
    crop_start_sec = [""]
    crop_end_sec = [""]
    # Blank keeps the stored stage05/06 arrays. Blank min-run is 2.0 s.
    filter_bank = [""]
    filter_min_run_sec = [""]
    block_mask_file = [""]
    block_mask_mode = [""]
    val_criteria = ["recon"]  # rows (b)-(d) rerun: recon-only selection, patience, and bumps
    warmup_order = ["window_first"]
    warmup_patience_start_frac = [0.2]
    warmup_patience_start = [""]

    # Rows (b)-(d) of the Planned trainings table: one cell per stream x
    # segment. realtime and retrans have different recording ids, so the
    # pair is listed here instead of crossing dataset_label x mask_label.
    # Each cell is merged into every config and suffixed onto the tag.
    # Empty list = the plain grid above.
    XHRO_PKTLOSS_SESSIONS = {
        "realtime": "XHRO3506_20260622T142410000+0900",
        "retrans": "XHRO3506_20260622T142411000+0900",
    }
    PKTLOSS_SEGMENTS = {  # seconds from each session's first timestamp
        "segA": (4440.0, 4740.0),  # row (b)
        "segB": (5070.0, 5670.0),  # row (c)
        "segC": (5670.0, 6270.0),  # row (d)
    }
    # v2 block flags (keys t0, dirty, lowamp, good; 643 rows, from
    # pl_flags_v2.py); not_good rows -> NaN / present=false. A missing file
    # raises at load, so these configs cannot train unmasked by accident.
    PKTLOSS_BLOCK_MASK_FILE = "/flash/DoyaU/stash/grok_scratch/xhro_pl_windows/pl_representative_flags_v2.npz"
    row_cells = []
    if PLAN_ROWS == "bcd":
        for _seg, (_lo, _hi) in PKTLOSS_SEGMENTS.items():
            for _stream, _rec in XHRO_PKTLOSS_SESSIONS.items():
                row_cells.append(
                    {
                        "dataset_label": _rec,
                        "mask_label": _stream,
                        "crop_start_sec": _lo,
                        "crop_end_sec": _hi,
                        "block_mask_file": PKTLOSS_BLOCK_MASK_FILE,
                        "block_mask_mode": "not_good",
                        # Contiguous validation stretch (0.64n..0.8n) and
                        # 1000-step fixed val windows (500 TF + 500 free run)
                        # at stride 500, both halves finite-checked.
                        "contiguous_val_split": "true",
                        "val_spectrum_window_len": 1000,
                        "val_spectrum_tf_steps": 500,
                        "val_window_stride": 500,
                        "val_window_max_gap_steps": 10,
                        "_tag_suffix": f"{_stream}_{_seg}",
                    }
                )

    # Rows (m)/(n)/(o): old Xhro loader, XHRO_02_XH070, built-in 10-min
    # slice 2023-10-29 22:12-22:22 JST (150,001 rows at 250 Hz). Two
    # model variants (MT-RNN 9 alphas and MT-RNN max alphas) x ss in
    # {0.0, 0.3, 0.5, 0.7}. One seed per run (no seed sweep). shPLRNN
    # is parked (Stash 2026-11-06) after the 20260930 XHRO NaN losses.
    # Do not set contiguous_val_split: that flag is implemented only
    # for XhroProper.
    _NINE_ALPHAS = [0.1] * 9
    _MAX_ALPHAS = [0.1] * 200
    _HEART9 = "0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1"
    # Calibrated 2026-11-06 on Studio (30-epoch 9-alpha XH070 tests):
    # choose each weight so weight x raw term is about 20% of recon
    # (range 10-30%). subband 170, hidden decorr 0.9, output decorr 1.2
    # replace the provisional 0.2 / 0.1. Unit tests in
    # tests/test_hidden_block_regularizers.py keep their own fixtures.
    # subband_low_hz 4.0 is above a physiological heart-rate fundamental
    # (~0.7-3.3 Hz, 42-200 bpm) so the band starts past HR and its
    # lowest harmonics. subband_high_hz blank = Nyquist (125 Hz at 250 Hz).
    _SUBBAND_WEIGHT = 170
    _DECORR_WEIGHT_HIDDEN = 0.9
    _DECORR_WEIGHT_OUTPUT = 1.2
    _SUBBAND_LOW_HZ = 4.0

    def _variant_mtrnn9():
        return {
            "name": "MT_RNN",
            "type_rnn": "RNN",
            "dim_rnn": 200,
            "hidden_sh_size": 80,
            "alphas": list(_NINE_ALPHAS),
            "optimize_alphas": True,
            "lr": 0.001,
            "gradient_clip": 10.0,
            "batch_size": 128,
            "sequence_len": 1000,
            "_variant": "mtrnn9",
        }

    def _variant_mtrnn_max():
        cell = _variant_mtrnn9()
        cell["alphas"] = list(_MAX_ALPHAS)
        cell["_variant"] = "mtrnn_max"
        return cell

    if PLAN_ROWS in ("m", "n", "o"):
        row_cells = []
        for _var in (_variant_mtrnn9(), _variant_mtrnn_max()):
            if PLAN_ROWS == "m":
                cell = {
                    **_var,
                    "hidden_block_split": "half",
                    "ecg_channels": "0,1",
                    "eeg_channels": "2,3",
                    "_tag_suffix": f"m_{_var['_variant']}",
                }
                if _var["_variant"] == "mtrnn9":
                    # 9+9 per-block initial values tiled onto the shared sigmas.
                    cell["heart_alphas"] = _HEART9
                    cell["brain_alphas"] = _HEART9
                # mtrnn_max: heart/brain_alphas blank so each 100-unit
                # half keeps its slice of the 200 shared alphas.
                row_cells.append(cell)
            elif PLAN_ROWS == "n":
                row_cells.append(
                    {
                        **_var,
                        "subband_loss_weight": _SUBBAND_WEIGHT,
                        "subband_loss_warmup": "true",
                        "subband_channels": "2,3",
                        "subband_fs": 250,
                        "subband_low_hz": _SUBBAND_LOW_HZ,
                        "_tag_suffix": f"n_{_var['_variant']}",
                    }
                )
            else:
                # hidden mode needs the heart/brain split.
                row_cells.append(
                    {
                        **_var,
                        "hidden_block_split": "half",
                        "ecg_channels": "0,1",
                        "eeg_channels": "2,3",
                        "decorr_loss_weight": _DECORR_WEIGHT_HIDDEN,
                        "decorr_loss_warmup": "true",
                        "decorr_mode": "hidden",
                        "_tag_suffix": f"o_{_var['_variant']}_hidden",
                    }
                )
                row_cells.append(
                    {
                        **_var,
                        "decorr_loss_weight": _DECORR_WEIGHT_OUTPUT,
                        "decorr_loss_warmup": "true",
                        "decorr_mode": "output",
                        "decorr_groups": "0,1|2,3",
                        "_tag_suffix": f"o_{_var['_variant']}_output",
                    }
                )

    # Shared validation-window keys. Same 1000-step fixed windows as (b)-(d):
    # 500 teacher-forced plus 500 autonomous, stride 500.
    _CONTIGUOUS_VAL = {
        "contiguous_val_split": "true",
        "val_spectrum_window_len": 1000,
        "val_spectrum_tf_steps": 500,
        "val_window_stride": 500,
        "val_window_max_gap_steps": 10,
    }
    # Observation-process names (column names in parentheses):
    # bipolar_eeg (eeg), ecg_removed_eeg_scale (eeg_clean_scale),
    # ecg_removed_eeg (eeg_clean_template). Each is 1-D.
    _K_OBS = (
        "bipolar_eeg",
        "ecg_removed_eeg_scale",
        "ecg_removed_eeg",
    )
    # Multi-corpus parent. Training runs on Deigo at this absolute path.
    # device_paths data_dir is research-DVAE/data, which has no suntory/
    # tree, so leaving data_root unset would miss the files on both
    # machines. On the Studio the same bucket path is
    # /Users/stashtomonaga/mounts/bucket/DoyaU/stash/suntory/xhro_dataset_v2/grok_output.
    _MULTI_DATA_ROOT = (
        "/bucket/DoyaU/stash/suntory/xhro_dataset_v2/grok_output"
    )
    # Waveform segments times are inclusive seconds from each subject's
    # first timestamp (not row indices). Do not set crop_* together
    # with segments.
    _G2_SEGMENTS = (
        "xhro_01_XH032:46080-46200,65460-65580,123450-123570,"
        "180000-180120,213360-213480"
    )
    _G3_SEGMENTS = (
        "xhro_01_XH032:180180-180300; "
        "xhro_04_XH058:57810-57930; "
        "xhro_01_XH048:204150-204270; "
        "xhro_02_XH039:112560-112680"
    )
    _G3_LABEL = (
        "xhro_01_XH032,xhro_04_XH058,xhro_01_XH048,xhro_02_XH039"
    )

    def _k_obs_cells(base, tag_prefix, variants):
        cells = []
        for _var in variants:
            for _obs in _K_OBS:
                cell = {
                    **base,
                    **_var,
                    **_CONTIGUOUS_VAL,
                    "observation_process": _obs,
                    "x_dim": 1,
                    "dense_x": 1,
                    "_tag_suffix": f"{tag_prefix}_{_var['_variant']}_{_obs}",
                }
                cells.append(cell)
        return cells

    def _g_model_cells(base, tag_prefix, variants):
        cells = []
        for _var in variants:
            cell = {
                **base,
                **_var,
                **_CONTIGUOUS_VAL,
                "observation_process": "raw_all",
                "x_dim": 4,
                "dense_x": 4,
                "_tag_suffix": f"{tag_prefix}_{_var['_variant']}",
            }
            cells.append(cell)
        return cells

    if PLAN_ROWS == "k.1":
        # Packet-loss retrans only, seg B (5070-5670 s), not_good mask.
        row_cells = _k_obs_cells(
            {
                "dataset_label": XHRO_PKTLOSS_SESSIONS["retrans"],
                "mask_label": "retrans",
                "crop_start_sec": 5070.0,
                "crop_end_sec": 5670.0,
                "block_mask_file": PKTLOSS_BLOCK_MASK_FILE,
                "block_mask_mode": "not_good",
            },
            "k1",
            (_variant_mtrnn9(), _variant_mtrnn_max()),
        )
    elif PLAN_ROWS == "k.2a":
        row_cells = _k_obs_cells(
            {
                "dataset_label": "xhro_02_XH070",
                "mask_label": "None",
                "corpus": "multi",
                "data_root": _MULTI_DATA_ROOT,
                "crop_start_sec": 30909.713,
                "crop_end_sec": 31509.713,
                "block_mask_file": "",
                "block_mask_mode": "",
            },
            "k2a",
            (_variant_mtrnn9(), _variant_mtrnn_max()),
        )
    elif PLAN_ROWS == "k.2b":
        row_cells = _k_obs_cells(
            {
                "dataset_label": "xhro_02_XH070",
                "mask_label": "None",
                "corpus": "multi",
                "data_root": _MULTI_DATA_ROOT,
                "crop_start_sec": 33660.0,
                "crop_end_sec": 34260.0,
                "block_mask_file": "",
                "block_mask_mode": "",
            },
            "k2b",
            (_variant_mtrnn9(), _variant_mtrnn_max()),
        )
    elif PLAN_ROWS == "g":
        row_cells = _g_model_cells(
            {
                "dataset_label": "xhro_01_XH032",
                "mask_label": "None",
                "corpus": "multi",
                "data_root": _MULTI_DATA_ROOT,
                "crop_start_sec": 53458.0,
                "crop_end_sec": 54058.0,
                "block_mask_file": "",
                "block_mask_mode": "",
            },
            "g",
            (_variant_mtrnn9(),),
        )
    elif PLAN_ROWS == "g.2":
        row_cells = _g_model_cells(
            {
                "dataset_label": "xhro_01_XH032",
                "mask_label": "None",
                "corpus": "multi",
                "data_root": _MULTI_DATA_ROOT,
                "segments": _G2_SEGMENTS,
                "crop_start_sec": "",
                "crop_end_sec": "",
                "block_mask_file": "",
                "block_mask_mode": "",
            },
            "g2",
            (_variant_mtrnn9(),),
        )
    elif PLAN_ROWS == "g.3":
        row_cells = _g_model_cells(
            {
                "dataset_label": _G3_LABEL,
                "mask_label": "None",
                "corpus": "multi",
                "data_root": _MULTI_DATA_ROOT,
                "segments": _G3_SEGMENTS,
                "crop_start_sec": "",
                "crop_end_sec": "",
                "block_mask_file": "",
                "block_mask_mode": "",
            },
            "g3",
            (_variant_mtrnn9(), _variant_mtrnn_max()),
        )
    elif PLAN_ROWS == "lorenz_d_6arm":
        # Blank decay / init / window keep constant lr, default init, and
        # the raw selection score. Do not put smoothing on arms 1-5.
        _lorenz_tag = "lorenz_onlyx_dxlin_D_ss-autofirst_aligned_d60"

        def _lorenz_arm(suffix, **overrides):
            cell = {
                "gradient_clip": 10.0,
                "lr_decay_after_cap": "",
                "lr_decay_epochs": "",
                "recurrent_init": "",
                "selection_smoothing_window": "",
                "_tag_suffix": f"{_lorenz_tag}_{suffix}",
            }
            cell.update(overrides)
            return cell

        row_cells = [
            _lorenz_arm("arm1_baseline"),
            _lorenz_arm("arm2_clipoff", gradient_clip=0.0),
            _lorenz_arm(
                "arm3_cosine",
                lr_decay_after_cap="cosine",
                lr_decay_epochs=100,
            ),
            _lorenz_arm("arm4_orthogonal", recurrent_init="orthogonal"),
            _lorenz_arm(
                "arm5_allin",
                gradient_clip=0.0,
                lr_decay_after_cap="cosine",
                lr_decay_epochs=100,
                recurrent_init="orthogonal",
            ),
            _lorenz_arm("arm6_smooth", selection_smoothing_window=5),
        ]
    # Rows (i)/(i.2): XhroProper coarse 30 s epochs, shuffled val windows
    # stratified per subject (val_split_per_subject=true) so each subject
    # keeps an ~80/20 train/val cut. contiguous_val_split is not
    # implemented for coarse (Stash 2026-11-06), so it stays unset.
    # sequence_len is a grid sweep {128, 256, 512} so
    # run names include it. 9-alpha MT-RNN only (optimize_alphas=True)
    # times 4 scheduled-sampling ratios. Missing values stay NaN.
    # Training on Deigo needs this absolute grok_output parent: device_paths
    # data_dir is research-DVAE/data, which has no suntory/ tree.
    _I_DATA_ROOT = (
        "/bucket/DoyaU/stash/suntory/xhro_dataset_v2/grok_output"
    )
    _I_OBS = (
        ("coarse_eeg", 4),
        ("coarse_eeg_acc", 5),
        ("coarse_eeg_acc_tod", 7),
    )
    _I_SUBJECTS = {
        "i": "xhro_01_XH032",
        "i.2": (
            "xhro_01_XH032,xhro_04_XH058,xhro_01_XH048,"
            "xhro_01_XH006,xhro_02_XH039"
        ),
    }
    if PLAN_ROWS in ("i", "i.2"):
        _prefix = "i" if PLAN_ROWS == "i" else "i2"
        row_cells = []
        for _obs, _xdim in _I_OBS:
            row_cells.append(
                {
                    "dataset_label": _I_SUBJECTS[PLAN_ROWS],
                    "mask_label": "None",
                    "corpus": "multi",
                    "data_root": _I_DATA_ROOT,
                    "observation_process": _obs,
                    "x_dim": _xdim,
                    "dense_x": _xdim,
                    "val_split_per_subject": "true",
                    "_tag_suffix": f"{_prefix}_{_obs}",
                }
            )
    # Coarse XhroProper only (other datasets ignore these). Single values so
    # the existing grid does not grow. See xhro_proper_coarse_example().
    # Waveform multi-range runs are also off this grid. See
    # xhro_proper_waveform_segments_example(): segments is
    # "subject:start-end[,start-end]; subject:start-end" or a yaml/csv path.
    # Times are seconds from that subject's first timestamp. Unset segments
    # keeps dataset_label plus crop_start_sec/crop_end_sec.
    coarse_test_split = ["usable_tail"]
    coarse_eeg_artifact_mask = ["none"]
    coarse_eeg_artifact_k = ["None"]
    coarse_eeg_max_rel_delta = ["None"]

    s_dim = [1]
    shuffle = [True]
    batch_size = [128]
    num_workers = [8]
    sequence_len = [1000]
    if dataset_name[0] == "PhysioNet2012":
        sequence_len = [48]
    if PLAN_ROWS in ("i", "i.2"):
        sequence_len = [128, 256, 512]
    val_indices = [0.2]

    if dataset_name[0] in ("Xhro", "XhroPacketLoss"):
        observation_process = [
            # "raw_all",
            "raw_ch1",
            "raw_ch2",
            "raw_ch3",
            "raw_ch4",
            # "raw_all_interpolate",
            # "raw_all_indicate",
            # "raw_ch1_interpolate",
            # "raw_ch2_interpolate",
            # "raw_ch3_interpolate",
            # "raw_ch4_interpolate",
            # "raw_ch1_indicate",
            # "raw_ch2_indicate",
            # "raw_ch3_indicate",
            # "raw_ch4_indicate",
            # "ch4_relative_powers",
            # "ch4_3_vars",
            # "ch4_alpha",
            # "all_ch_relative_powers",
            # "mixed_1d",
        ]
    elif dataset_name[0] == "XhroProper":
        observation_process = [
            "raw_all",
            # "raw_ch1",
            # "raw_ch1_indicate",
            # "raw_ecg",
            # "bipolar_ecg",
            # "bipolar_ecg_indicate",
            # "bipolar_eeg",
            # "bipolar_both",
            # "ppg_ch1",
            # "ppg_primary",
            # "acc_xyz",
            # "acc_motion",
            # Stage-15 coarse modes (see xhro_proper_coarse_example()):
            # "coarse_hr",
            # "coarse_hr_acc",
            # "coarse_hr_acc_tod",
            # "coarse_eeg",
            # "coarse_eeg_hr",
            # "coarse_eeg_hr_acc",
            # "coarse_eeg_hr_acc_tod",
            # "coarse_full",
            # "ecg_removed_eeg",
            # "ecg_removed_eeg_scale",
        ]
    elif dataset_name[0] == "PhysioNet2012":
        observation_process = [
            "raw_vitals",
            # "raw_hr",
            # "raw_hr_indicate",
            # "raw_vitals_interpolate",
            # "raw_vitals_indicate",
        ]
    elif dataset_name[0] == "Lorenz63":
        observation_process = [
            "only_x",  # OTF (no mask channel); twin of Sep-21 only_x_indicate
            # "only_xy",
            # "only_xz",
            # "all_xyz",
            # "only_x_interpolate",
            # "only_x_indicate",
            # "only_x_w_noise",
            # "raw_noisy",
            # "relative_powers",
            # "3_vars",
            # "alpha",
        ]
    else:
        observation_process = [
            "raw",
            # "raw_noisy",
            # "relative_powers",
            # "3_vars",
            # "alpha",
        ]

    # Lorenz column slices fix observed width. only_x stays 1; indicate is
    # handled below. Keep in sync with LORENZ63_SLICE_CHANNELS.
    _lorenz_slice_x_dim = {
        "only_x": 1,
        "only_xy": 2,
        "only_xz": 2,
        "all_xyz": 3,
    }
    if dataset_name[0] == "Lorenz63":
        _width = _lorenz_slice_x_dim.get(observation_process[0])
        if _width is not None and _width != x_dim[0]:
            x_dim = [_width]
            dense_x = [_width]

    # Keep in sync with COARSE_OBS_COLUMNS in xhro_proper_dataset.py.
    # Indicate doubling below still applies. Default raw_all does not match.
    _xhro_proper_coarse_x_dim = {
        "coarse_hr": 1,
        "coarse_hr_acc": 2,
        "coarse_hr_acc_tod": 4,
        "coarse_eeg": 4,
        "coarse_eeg_acc": 5,
        "coarse_eeg_acc_tod": 7,
        "coarse_eeg_hr": 5,
        "coarse_eeg_hr_acc": 6,
        "coarse_eeg_hr_acc_tod": 8,
        "coarse_full": 15,
    }
    if dataset_name[0] == "XhroProper":
        _obs = observation_process[0]
        _base = _obs
        for _suf in ("_interpolate", "_indicate"):
            if _base.endswith(_suf):
                _base = _base[: -len(_suf)]
                break
        _width = _xhro_proper_coarse_x_dim.get(_base)
        if _width is not None and _width != x_dim[0]:
            x_dim = [_width]
            dense_x = [_width]

    # Masked-var (indicate): one observation mask per signal channel → x_dim doubles.
    # (1d: [x, m] → 2; 4d raw_all_indicate: 8). Shared +1 mask is not used here.
    if observation_process[0] == "only_x_indicate" or observation_process[0].endswith(
        "indicate"
    ):
        x_dim = [dim * 2 for dim in x_dim]
        dense_x = x_dim

    # Rows (m)/(n)/(o) train on the four raw waveforms together so the
    # heart block can decode ECG (ch1, ch2) and the brain block EEG (ch3, ch4).
    if PLAN_ROWS in ("m", "n", "o"):
        observation_process = ["raw_all"]
        x_dim = [4]
        dense_x = [4]

    if PLAN_ROWS == "lorenz_d_6arm":
        # Must stay after the generic Lorenz assignments. dxlin is a blank
        # dense_x (identity readout), not dense_x = 1.
        x_dim = [1]
        dense_x = [""]
        epochs = [1000]
        early_stop_patience = [150]
        patience_rel_delta = [0.001]
        auto_warm_start = [0.1]
        warmup_order = ["auto_first"]
        sampling_ratio = [0.3, 0.6]
        mask_label = [
            "Markov_AvgLen15_0.2",
            "Markov_AvgLen15_0.5",
        ]
        val_criteria = ["error_drift_total_varnorm"]
        observation_process = ["only_x"]
        seed = [1, 2]

    if PLAN_ROWS == "thesis_bench_full":
        # Same settings as grud_trial, widened to the full 6 x 7 thesis grid.
        # The per-method overrides (Lipton x_dim 2, GRU-D) are applied on write.
        models = ["RNN"]
        rnn_types = ["LSTM"]
        dim_rnn = [40]
        dense_x = [1]
        x_dim = [1]
        epochs = [20000]
        early_stop_patience = [200]
        gradient_clip = [10.0]
        sampling_method = ["ptf"]
        sampling_ratio = [0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9]
        mask_label = [
            "None",  # miss rate 0.0, as in the 2026-05-28 runs
            "Markov_AvgLen15_0.1",
            "Markov_AvgLen15_0.3",
            "Markov_AvgLen15_0.5",
            "Markov_AvgLen15_0.7",
            "Markov_AvgLen15_0.8",
        ]
        observation_process = ["only_x"]
        val_criteria = ["recon"]
        seed = [1]

    if PLAN_ROWS == "grud_trial":
        # Thesis reference: 20260528-Lorenz_auto0-0.8_miss0-0.7_clip10_ep20000_LossNone_LSTM_hdim40.
        # dim_rnn 46 gives 6903 GRU-D parameters vs 6923 for the thesis LSTM (hdim 40).
        models = ["RNN"]
        rnn_types = ["GRUD"]
        dim_rnn = [46]
        dense_x = [1]
        epochs = [20000]
        early_stop_patience = [200]
        gradient_clip = [10.0]
        sampling_method = ["ptf"]
        sampling_ratio = [0.0]
        mask_label = [
            "Markov_AvgLen15_0.3",
            "Markov_AvgLen15_0.5",
            "Markov_AvgLen15_0.7",
        ]
        observation_process = ["only_x"]
        val_criteria = ["recon"]
        seed = [1]

    model_params = {
        "RNN": {
            # User
            "experiment_name": [experiment_name],
            # Network
            "name": ["RNN"],
            "tag": ["RNN"],
            "type_rnn": rnn_types,
            "dropout_p": dropout_p,
            "x_dim": x_dim,
            "dense_x": dense_x,
            "dim_rnn": dim_rnn,
            "hidden_sh_size": hidden_sh_size,
            "activation": activation,
            # Training
            "lr": lr,
            "epochs": epochs,
            "early_stop_patience": early_stop_patience,
            "patience_rel_delta": patience_rel_delta,
            "save_frequency": save_frequency,
            "gradient_clip": gradient_clip,
            "sampling_method": sampling_method,
            "sampling_ratio": sampling_ratio,
            "mask_autonomous_filled": mask_autonomous_filled,
            "auto_warm_start": auto_warm_start,
            "loss_mask_mode": loss_mask_mode,
            ###### Noise parameters
            "noise_init_ratio": noise_init_ratio,
            "noise_mix_ratio": noise_mix_ratio,
            "noise_std_factor": noise_std_factor,
            "noise_target": noise_target,
            "noise_sampling_method": noise_sampling_method,
            "tie_noise_to_auto": tie_noise_to_auto,
            "noise_warm_reset_on_window": noise_warm_reset_on_window,
            "noise_window_size": noise_window_size,
            # DataFrame
            "dataset_name": dataset_name,
            "dataset_label": dataset_label,
            "mask_label": mask_label,
            # XhroProper only (other datasets ignore these). None keeps
            # {data_dir}/xhro_packet_loss/grok_output/{dataset_label}_{variant}.
            # "multi" → suntory/xhro_dataset_v2/grok_output/{dataset_label}
            # with no variant suffix. data_root overrides that parent.
            "corpus": corpus,
            "data_root": data_root,
            "crop_start_sec": crop_start_sec,
            "crop_end_sec": crop_end_sec,
            "filter_bank": filter_bank,
            "filter_min_run_sec": filter_min_run_sec,
            "block_mask_file": block_mask_file,
            "block_mask_mode": block_mask_mode,
            "val_criteria": val_criteria,
            "warmup_order": warmup_order,
            "warmup_patience_start_frac": warmup_patience_start_frac,
            "warmup_patience_start": warmup_patience_start,
            "coarse_test_split": coarse_test_split,
            "coarse_eeg_artifact_mask": coarse_eeg_artifact_mask,
            "coarse_eeg_artifact_k": coarse_eeg_artifact_k,
            "coarse_eeg_max_rel_delta": coarse_eeg_max_rel_delta,
            "s_dim": s_dim,
            "shuffle": shuffle,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "sequence_len": sequence_len,
            "val_indices": val_indices,
            "observation_process": observation_process,
        },
        "VRNN": {
            # Network
            "name": ["VRNN"],
            "tag": ["VRNN"],
            "z_dim": z_dim,
            "dense_z": dense_z,
        },
        "MT_RNN": {
            # Network
            "name": ["MT_RNN"],
            "tag": ["MT_RNN"],
            "alphas": alphas,
            # Training
            "alpha_lr": alpha_lr,
            "optimize_alphas": optimize_alphas,
        },
        "MT_VRNN": {
            # Network
            "name": ["MT_VRNN"],
            "tag": ["MT_VRNN"],
        },
    }

    if PLAN_ROWS in ("lorenz_d_6arm", "grud_trial", "thesis_bench_full"):
        # Seed is the third axis of the 2x2x2 grid. Adding it only here
        # keeps it out of every other plan's model_params and filenames.
        model_params["RNN"]["seed"] = seed

    # Copy all components of "RNN" to "VRNN", "MT_RNN", and "MT_VRNN"
    # except for the ones that are specific to each model
    for model_name, params in model_params.items():
        if model_name != "RNN":
            for key, value in model_params["RNN"].items():
                if key not in params:
                    model_params[model_name][key] = value
    # Copy all components of "VRNN" to "MT_VRNN"
    # except for the ones that are specific to each model
    for key, value in model_params["VRNN"].items():
        if key not in model_params["MT_VRNN"]:
            model_params["MT_VRNN"][key] = value
    # Copy all components of "MT_RNN" to "MT_VRNN"
    # except for the ones that are specific to each model
    for key, value in model_params["MT_RNN"].items():
        if key not in model_params["MT_VRNN"]:
            model_params["MT_VRNN"][key] = value

    # Get all the parameters
    all_params = model_params["MT_VRNN"]

    # Get keys for which the len of the values is greater than 1 in "MT_VRNN"
    keys_being_compared = [
        key for key, value in model_params["MT_VRNN"].items() if len(value) > 1
    ]

    print("Parameters being compared (len > 1) for models:")
    for key in keys_being_compared:
        values = model_params["MT_VRNN"][key]
        print(f"> {key} (n={len(values)}): {values}")

    # exclude models that are not in models. Don't run this before getting `params_being`
    model_params = {key: value for key, value in model_params.items() if key in models}

    base_template = "config/general_signal/cfg_base_template.ini"
    output_dir = args.output_dir or os.path.join(
        "config/general_signal/generated/", experiment_name
    )

    if PLAN_ROWS == "thesis_bench_full":
        _write_thesis_bench_full(
            base_template, args.output_dir, keys_being_compared, model_params["RNN"]
        )
        sys.exit(0)

    all_configs = {
        model_name: get_configurations_for_model(params)
        for model_name, params in model_params.items()
    }
    if PLAN_ROWS == "grud_trial":
        for configs in all_configs.values():
            for config in configs:
                config["name"] = "GRUD"
                config["tag"] = "GRUD"

    if row_cells:
        _expanded = {}
        for model_name, configs in all_configs.items():
            _expanded[model_name] = []
            for config in configs:
                for cell in row_cells:
                    merged = {**config, **cell}
                    merged.pop("_variant", None)
                    merged["tag"] = f"{config['tag']}_{merged.pop('_tag_suffix')}"
                    _expanded[model_name].append(merged)
        all_configs = _expanded

    # Couple the fixed val-spectrum windows to each run's sequence_len.
    # Do not put these lengths on the cartesian grid: that would cross
    # with sequence_len and emit 9 length pairs. tf_steps = L // 2 keeps
    # the same ratio as the waveform 2000/1000 defaults and leaves a
    # free-run tail of at least 60 steps at L=128.
    if PLAN_ROWS in ("i", "i.2"):
        for configs in all_configs.values():
            for config in configs:
                seq = int(config["sequence_len"])
                config["val_spectrum_window_len"] = seq
                config["val_spectrum_tf_steps"] = seq // 2

    # Template keys that must not be added to the shared model_params
    # lists: a new key there would show up in every other plan's INI.
    if PLAN_ROWS == "lorenz_d_6arm":
        _lorenz_fixed = {
            "feedback_alignment": "aligned",
            "val_spectrum_n_windows": 10,
            "val_spectrum_window_len": 1000,
            "val_spectrum_tf_steps": 500,
            "val_drift_horizon": 60,
            "checkpoint_every_n_epochs": 500,
            "initial_sequence_len": 1000,
        }
        for configs in all_configs.values():
            for config in configs:
                config.update(_lorenz_fixed)

    # Lorenz only, and only when the opt-in flag is set. The default
    # leaves existing generated names unchanged.
    if dataset_name[0] == "Lorenz63" and LORENZ_RHO_RUN_LABEL:
        for configs in all_configs.values():
            for config in configs:
                _append_lorenz_rho_tag(config)

    for model_name, configs in all_configs.items():
        print(f"Number of configurations for {model_name}: {len(configs)}")
        for config in configs:
            output_file = generate_config_file(
                base_template, output_dir, experiment_name, keys_being_compared, config
            )
            # Keep this key out of the shared template so bcd/m/n/o INIs
            # stay byte-identical to master.
            if PLAN_ROWS in ("i", "i.2"):
                _insert_dataframe_option(
                    output_file, "val_split_per_subject", "true"
                )
            if PLAN_ROWS == "lorenz_d_6arm":
                _insert_lorenz_d_only_keys(output_file, config)
            if PLAN_ROWS == "grud_trial":
                _insert_after_line(
                    output_file, "checkpoint_every_n_epochs = ", "seed", config["seed"]
                )

    # Save parameters in JSON format
    json_params = []
    for model_name, configs in all_configs.items():
        for config in configs:
            json_params.append(
                {
                    "model": model_name,
                    **{key: config.get(key, None) for key in keys_being_compared},
                }
            )

    with open(os.path.join(output_dir, "params_being_compared.json"), "w") as file:
        json.dump(json_params, file, indent=4)

    print(
        "Submit with:\n"
        f"  bash scripts/slurm/train/run_training_multiple.sh {experiment_name}"
    )

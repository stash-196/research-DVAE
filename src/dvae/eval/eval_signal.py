#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (c) 2020 by Inria
Authoried by Xiaoyu BIE (xiaoyu.bie@inria.fr)
License agreement in LICENSE.txt
"""

import contextlib
import io
import os
import uuid
import torch
import argparse
import json
import yaml
import sys
import time
import numpy as np
from dvae.learning_algo import LearningAlgorithm
from dvae.dataset import sinusoid_dataset, lorenz63_dataset
from dvae.utils import (
    loss_MSE,
    create_autonomous_mode_selector,
    run_parallel_visualizations,
    power_spectrum_error,
    calculate_power_spectrum_error,
    calculate_expected_accuracy,
    rmse,
    r_squared,
    expand_autonomous_mode_selector,
    load_device_paths,
)
from dvae.visualizers import (
    visualize_variable_evolution,
    visualize_sequences,
    visualize_spectral_analysis,
    visualize_teacherforcing_2_autonomous,
    visualize_embedding_space,
    visualize_accuracy_over_time,
    visualize_delay_embedding,
    visualize_alpha_history_and_spectrums,
    visualize_errors_from_lst,
)
from dvae.visualizers import get_plot_config
from dvae.eval.utils import (
    run_spectrum_analysis,
    run_mse_analysis,
    run_geometry_analysis,
    compute_delay_embedding,
    state_space_kl,
    compute_local_drift_statistics,
    run_forward_with_mode,
    get_flip_point_for_mode,
    get_channel_benchmarks,
    merge_batch_metric_dicts,
    flatten_analysis_to_batch_metrics,
)
from dvae.eval.utils.batch_all_visuals import (
    collect_batch_visual_record,
    compute_reference_channel_errors,
    compute_stitched_kld_metrics,
    render_batch_all_visuals,
    render_summary_error_bars,
)
from dvae.eval.utils.durstewitz_eval_metrics import KLD_ESTIMATOR
from dvae.eval.utils.forward_modes import mode_selector_to_1d

from torch.nn.functional import mse_loss
import pickle
import configparser
from typing import Any, Optional
from dataclasses import replace
from dvae.dataset.dataset_builder import build_dataloader, DatasetConfig
from dvae.dataset.xhro_proper_dataset import (
    coarse_dataframe_kwargs,
    optional_config_float,
    optional_config_str,
    training_initial_sequence_len,
    windowing_from_config,
)
from dvae.eval.window_length import (
    METRICS_WINDOW_FLOOR,
    apply_eval_seq_len,
    block_len_after_autofit,
    choose_metrics_window_length,
    dataset_max_window_length,
    subject_window_counts,
)
from dvae.run_options import eval_output_dir, resolve_mask_label_override
from dvae.eval.alpha_vs_spectrum import save_alpha_vs_spectrum_figures
from dvae.eval.maybe_alphas import alphas_to_metric_list, maybe_alphas_per_unit
from dvae.eval.utils.delay_dim_selection import (
    collect_gt_auto_segments,
    delay_choice_summary_fields,
    make_gt_fingerprint,
    resolve_delay_embedding,
)
from dvae.eval.utils.intrinsic_dim import (
    ID_HIDDEN_JOINT_GT_NOTE,
    hidden_joint_id_from_benchmarks,
    snapshot_hidden_state,
)
from dvae.eval.utils.jacobian_lyapunov import (
    attach_lyapunov_metrics,
    resolve_lyapunov_settings,
)
from dvae.eval.utils.free_run_metrics import (
    free_run_window_metrics,
    resolve_compute_emd_rosenstein,
    resolve_free_run_metric_settings,
)


class Options:
    def __init__(self):
        self.parser = argparse.ArgumentParser()
        self.opt = None

    def _initial(self):
        self.parser.add_argument("--cfg", type=str, default=None, help="config path")
        self.parser.add_argument(
            "--saved_dict", type=str, required=True, help="trained model dict"
        )
        self.parser.add_argument(
            "--save-3d",
            dest="save_3d",
            type=lambda s: str(s).lower() in ("true", "1", "yes", "y"),
            default=False,
            help="Whether to save 3D visualizations (True/False). Default: False",
        )
        self.parser.add_argument(
            "--max-eval-batches",
            type=int,
            default=20,
            help="Max test batches for quantitative metrics (default: 20).",
        )
        self.parser.add_argument(
            "--auto-eval-mode",
            type=str,
            default="half_half",
            help=(
                "Mode selector for autonomous metrics: half_half (default; TF then Auto, "
                "window length 2*block_len), alternating_blocks, even_bursts, "
                "flip_at_index, all_1."
            ),
        )
        self.parser.add_argument(
            "--auto-eval-flip-point",
            type=int,
            default=None,
            help="Flip point for flip_at_index auto eval mode (optional).",
        )
        self.parser.add_argument(
            "--auto-eval-block-len",
            type=int,
            default=None,
            help=(
                "Block length for alternating_blocks. Omitted means 1000 "
                "(paper protocol). Also used as the even_bursts flip interval "
                "when --auto-eval-mode even_bursts and ratio is not set via "
                "the legacy path. Passing this or --metrics-seq-len turns off "
                "automatic window shrinking: if that length yields no window, "
                "metrics are skipped with no_windows, as before."
            ),
        )
        self.parser.add_argument(
            "--auto-eval-ratio",
            type=float,
            default=0.1,
            help="Autonomous ratio for even_bursts / flip_at_middle metrics (default: 0.1).",
        )
        self.parser.add_argument(
            "--metrics-seq-len",
            type=int,
            default=None,
            help=(
                "Override sequence length for quantitative metrics windows. "
                "If omitted, length is chosen from --auto-eval-mode: "
                "half_half/flip_at_index -> 2*block_len; "
                "alternating_blocks -> min(10*block_len, data); "
                "else min(20000, data)."
            ),
        )
        self.parser.add_argument(
            "--skip-metrics-viz-after-batch-0",
            dest="skip_metrics_viz_after_batch_0",
            type=lambda s: str(s).lower() in ("true", "1", "yes", "y"),
            default=True,
            help=(
                "Only save metric figures (MSE/KLD/spectrum/GIFs) for window 0; "
                "later windows compute scalars only (default: True)."
            ),
        )
        self.parser.add_argument(
            "--weights-source",
            type=str,
            default=None,
            help=(
                "Origin of weights file: 'final' or 'checkpoint'. "
                "Stamped into evaluation_summary.yaml as weights_source."
            ),
        )
        self.parser.add_argument(
            "--no-viz",
            dest="no_viz",
            action="store_true",
            default=False,
            help=(
                "Skip all qualitative plots and figure/GIF writing "
                "(short/long/3d, metric figs, batch_all renders). "
                "Still computes scalar metrics + evaluation_summary.yaml."
            ),
        )
        self.parser.add_argument(
            "--delay-dim-method",
            dest="delay_dim_method",
            type=str,
            choices=["fixed", "twonn_scan"],
            default="fixed",
            help=(
                "How to choose the delay-embedding dimension m. "
                "'fixed' (default) uses _get_delay_params so existing evals "
                "replicate. 'twonn_scan' picks m* from a TwoNN-vs-m scan on "
                "GT only, cached at the experiment root."
            ),
        )
        self.parser.add_argument(
            "--auto-delay-dim",
            dest="auto_delay_dim",
            action="store_true",
            default=False,
            help="Shortcut for --delay-dim-method twonn_scan.",
        )
        self.parser.add_argument(
            "--delay-dims",
            dest="delay_dims",
            type=int,
            default=None,
            help=(
                "Override the hardcoded embedding dimension m when "
                "--delay-dim-method=fixed. Ignored as the chosen m under "
                "twonn_scan (still used if the scan cannot estimate m*)."
            ),
        )
        self.parser.add_argument(
            "--time-delay",
            dest="time_delay",
            type=int,
            default=None,
            help=(
                "Override the hardcoded delay tau. Tau stays fixed (no AMI); "
                "a GT-scan cache hit reuses the tau stored in that cache."
            ),
        )
        self.parser.add_argument(
            "--twonn-m-max",
            dest="twonn_m_max",
            type=int,
            default=10,
            help="Largest embedding dimension in the GT TwoNN-vs-m scan (default: 10).",
        )
        self.parser.add_argument(
            "--gt-delay-cache",
            dest="gt_delay_cache",
            type=str,
            default=None,
            help=(
                "Path to the GT delay-embed cache. Default: "
                "gt_delay_embed_params.yaml on the experiment root "
                "(parent of the run directory)."
            ),
        )
        self.parser.add_argument(
            "--force-gt-delay-rescan",
            dest="force_gt_delay_rescan",
            action="store_true",
            default=False,
            help="Ignore an existing GT delay cache and scan again.",
        )
        self.parser.add_argument(
            "--compute-emd-rosenstein",
            dest="compute_emd_rosenstein",
            type=lambda s: str(s).lower() in ("true", "1", "yes", "y", "on"),
            default=None,
            help=(
                "Per-dimension Wasserstein W1, sliced Wasserstein, and "
                "Rosenstein LLE on the free run. Default on. Pass false "
                "to skip them, or set [Evaluation] compute_emd_rosenstein "
                "to false. Does not change the other eval scores."
            ),
        )
        self.parser.add_argument(
            "--compute-lyapunov",
            dest="compute_lyapunov",
            type=lambda s: str(s).lower() in ("true", "1", "yes", "y"),
            default=None,
            help=(
                "Autonomous Jacobian summaries and Benettin Lyapunov spectrum "
                "(Hess et al. ICML 2023). Default off, unless "
                "[Evaluation] compute_lyapunov is true. Pass true or false "
                "to override the config. Does not change the default eval."
            ),
        )
        self.parser.add_argument(
            "--lyap-n-steps",
            dest="lyap_n_steps",
            type=int,
            default=None,
            help=(
                "Benettin QR steps after the transient "
                "(default 1000, or [Evaluation] lyap_n_steps)."
            ),
        )
        self.parser.add_argument(
            "--lyap-n-transient",
            dest="lyap_n_transient",
            type=int,
            default=None,
            help=(
                "Autonomous steps discarded before accumulating exponents "
                "(default 100, or [Evaluation] lyap_n_transient)."
            ),
        )
        self.parser.add_argument(
            "--lyap-n-warmup",
            dest="lyap_n_warmup",
            type=int,
            default=None,
            help=(
                "Teacher-forced steps used only to choose z0 "
                "(default 50, or [Evaluation] lyap_n_warmup). "
                "The spectrum is an autonomous free-run with the external "
                "observation held at 0; warmup is not accumulated."
            ),
        )
        self.parser.add_argument(
            "--lyap-k",
            dest="lyap_k",
            type=int,
            default=None,
            help=(
                "How many Lyapunov exponents to keep "
                "(default: full latent dimension)."
            ),
        )
        self.parser.add_argument(
            "--mask-label",
            dest="mask_label",
            type=str,
            default=None,
            help=(
                "Override [DataFrame] mask_label for this eval so a model can "
                "be scored on another variant. When the override differs from "
                "the config, artifacts are written under eval_mask_<suffix>/ "
                "and the in-domain evaluation_summary.yaml is left in place."
            ),
        )
        self.parser.add_argument(
            "--eval-output-suffix",
            dest="eval_output_suffix",
            type=str,
            default=None,
            help=(
                "Suffix used when --mask-label differs from the config. "
                "Ignored when the override is omitted or matches the config."
            ),
        )

    def get_params(self):
        self._initial()
        self.opt = self.parser.parse_args()
        params = vars(self.opt)
        if params.get("auto_delay_dim"):
            params["delay_dim_method"] = "twonn_scan"
        if params["cfg"] is None:
            params["cfg"] = os.path.join(
                os.path.dirname(params["saved_dict"]), "config.ini"
            )
        return params


def _is_indicate_observation(observation_process: Optional[str]) -> bool:
    """Return True for 'only_x_indicate' or any '<base>_indicate' form."""
    if observation_process is None:
        return False
    if observation_process == "only_x_indicate":
        return True
    if isinstance(observation_process, str) and observation_process.endswith(
        "_indicate"
    ):
        return True
    return False


def _force_indicate_mask_tf(mode_selector):
    """Force pure TF on all interleaved mask dims (odd indices)."""
    mode_selector = mode_selector.clone()
    mode_selector[:, :, 1::2] = 0.0
    return mode_selector


def aligned_short_sequence_viz_inputs(batch_data, mode_selector, missing_mask):
    """Short-sequence viz inputs with the time and batch axes left intact.

    ``batch_data`` and ``mode_selector`` are ``(time, batch, channel)``.
    ``missing_mask`` uses that same layout, or is None. An older call
    sliced ``[:, 1:, :]`` on the data (dropping batch item 0) and
    ``[1:, :, :]`` on the mask (dropping time step 0), so the mask no
    longer lined up with the series.
    """
    if batch_data.shape[0] != mode_selector.shape[0] or (
        batch_data.shape[1] != mode_selector.shape[1]
    ):
        raise ValueError(
            "Short-sequence data and mode selector must share time and "
            f"batch axes; got {tuple(batch_data.shape)} and "
            f"{tuple(mode_selector.shape)}."
        )
    if missing_mask is not None and (
        missing_mask.shape[0] != batch_data.shape[0]
        or missing_mask.shape[1] != batch_data.shape[1]
    ):
        raise ValueError(
            "Short-sequence missing mask must share time and batch axes "
            f"with the data; got {tuple(missing_mask.shape)} and "
            f"{tuple(batch_data.shape)}."
        )
    return batch_data, mode_selector, missing_mask


def plot_eval_short_sequence(
    batch_data,
    dvae,
    mode_selector,
    missing_mask,
    save_path,
    *,
    explain,
    is_segmented_1d,
    hide_mask_output,
):
    """Short eval figure. Data, selector, and mask keep the same axes.

    The time and batch axes are not sliced. ``aligned_short_sequence_viz_inputs``
    is what this call passes through, so a later edit that drops a time
    step from one array and a batch item from another fails the caller.
    """
    viz_batch, viz_selector, viz_mask = aligned_short_sequence_viz_inputs(
        batch_data, mode_selector, missing_mask
    )
    visualize_teacherforcing_2_autonomous(
        viz_batch,
        dvae,
        auto_mode_selector=viz_selector,
        save_path=save_path,
        explain=explain,
        inference_mode=True,
        missing_mask=viz_mask,
        is_segmented_1d=is_segmented_1d,
        hide_mask_output=hide_mask_output,
    )


def _quiet_window_counts(dataset, length):
    """``(stored seq_len, per-subject counts)`` after a length update.

    The cutter may store a shorter ``seq_len`` than ``length`` and still
    return windows. ``ValueError`` and the same kind of failure (no
    intra-stay window) count as zero windows. The stored length reported
    on that failure stays the request, so the scan still tries a shorter
    length instead of treating the error as a cutter cap.
    """
    length = int(length)
    before = getattr(dataset, "seq_len", None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            dataset.update_sequence_length(length)
    except (ValueError, IndexError, RuntimeError):
        # Zero windows. If the cutter stored a shorter seq_len and then
        # raised, report that length so the same cap is not probed again.
        # An exception that leaves seq_len alone reports the request.
        after = getattr(dataset, "seq_len", before)
        if after is not None and after != before:
            try:
                return int(after), {}
            except (TypeError, ValueError):
                return length, {}
        return length, {}
    stored = getattr(dataset, "seq_len", length)
    try:
        stored = int(stored)
    except (TypeError, ValueError):
        stored = length
    return stored, subject_window_counts(dataset)


def metrics_shrink_allowed(params) -> bool:
    """An explicit block or metrics length does not shrink the block.

    ``auto_eval_block_len`` set and positive, or ``metrics_seq_len`` set
    at all, keeps the requested block. The cutter's stored seq_len is
    still recorded.
    """
    if not params:
        return True
    raw_block = params.get("auto_eval_block_len")
    block_explicit = raw_block is not None and int(raw_block) > 0
    metrics_explicit = params.get("metrics_seq_len") is not None
    return not (block_explicit or metrics_explicit)


def fit_metrics_window(dataset, requested, params, *, floor: int = METRICS_WINDOW_FLOOR):
    """Probe ``dataset`` and choose the metrics window.

    The probe is ``_quiet_window_counts``: stored seq_len plus per-subject
    counts. The downward scan starts at the longest group span. Explicit
    CLI lengths disable shrinking.
    """
    allow = metrics_shrink_allowed(params)
    if int(requested) < int(floor):
        allow = False
    return choose_metrics_window_length(
        requested,
        lambda length: _quiet_window_counts(dataset, length),
        floor=floor,
        allow_shrink=allow,
        max_length=dataset_max_window_length(dataset),
    )


def load_eval_weights(model, path):
    """Load a final state dict or a checkpoint by content, not by name.

    A dict that contains ``model_state_dict`` loads that entry. Any other
    dict is a raw state dict. Anything that cannot be loaded exits.
    ``*_final_epoch*.pt`` is a raw state dict. ``*_checkpoint.pt`` and
    ``*_latest.pt`` carry ``model_state_dict``.
    """
    try:
        try:
            loaded = torch.load(path, weights_only=False, map_location="cpu")
        except TypeError:
            loaded = torch.load(path, map_location="cpu")
    except Exception as exc:
        print(f"[Eval] ERROR: could not read model weights from {path}: {exc}")
        raise SystemExit(1) from exc
    state = None
    if isinstance(loaded, dict) and isinstance(loaded.get("model_state_dict"), dict):
        state = loaded["model_state_dict"]
    elif isinstance(loaded, dict):
        state = loaded
    if state is None:
        print(
            "[Eval] ERROR: could not read model weights from "
            f"{path}. Expected a state dict or a checkpoint with "
            "'model_state_dict'."
        )
        raise SystemExit(1)
    try:
        model.load_state_dict(state)
    except (RuntimeError, ValueError) as exc:
        print(f"[Eval] ERROR: could not load model weights from {path}: {exc}")
        raise SystemExit(1) from exc


def _missing_mask_from_indicate(batch_data):
    """Build missing_mask (True=missing) from interleaved indicate mask dims.

    batch_data: (seq, batch, x_dim) with layout [x0, m0, x1, m1, ...].
    Returns (seq, batch, n_signal) float mask.
    """
    is_observed = batch_data[:, :, 1::2]
    return (is_observed < 0.5).float()


def visualize_training_mode_short_sequence(
    dataset_name,
    dataset_config,
    device,
    dvae,
    save_fig_dir,
    seq_len=1000,
):
    """
    Visualize a short sequence with training-mode missingness applied (half-half TF/auto).
    This shows what the model sees during training, with proper NaN overlay on mode selector.

    Args:
    - dataset_name: Name of the dataset
    - dataset_config: DatasetConfig object for building the dataloader
    - device: Device to use
    - dvae: The trained model
    - save_fig_dir: Directory to save visualizations
    - seq_len: Sequence length to use
    """
    try:
        # Build training dataloader with same config but split="train"
        train_dataloader_result = build_dataloader(
            dataset_name, dataset_config, split="train", eval_mode=False
        )
        if isinstance(train_dataloader_result, tuple):
            train_dataloader = train_dataloader_result[0]
        else:
            train_dataloader = train_dataloader_result

        # Update sequence length to the short eval length
        train_dataloader.dataset.update_sequence_length(seq_len)

        # Get first batch
        batch_data = next(iter(train_dataloader))
        batch_data = batch_data.to(device)
        batch_data = batch_data.permute(1, 0, 2)  # (seq_len, batch_size, x_dim)
        seq_len_short, batch_size_short, x_dim_short = batch_data.shape

        # Extract missing mask for training batch (for visualization only)
        missing_mask_short = None
        observation_process = getattr(dataset_config, "observation_process", None)

        if _is_indicate_observation(observation_process) and batch_data.size(2) >= 2:
            # Interleaved [x,m,...]: odd dims are is_observed (1=obs, 0=missing)
            missing_mask_short = _missing_mask_from_indicate(batch_data)

        elif hasattr(train_dataloader.dataset, "missing_mask"):
            # Fallback: extract from dataset.missing_mask
            batch_start_idx = (
                train_dataloader.dataset.data_idx[0]
                if len(train_dataloader.dataset.data_idx) > 0
                else 0
            )
            batch_end_idx = min(
                batch_start_idx + seq_len_short,
                len(train_dataloader.dataset.missing_mask),
            )
            missing_mask_slice = train_dataloader.dataset.missing_mask[
                batch_start_idx:batch_end_idx
            ]

            # Ensure (seq_len, batch_size, 1) shape
            if isinstance(missing_mask_slice, np.ndarray):
                missing_mask_short = torch.from_numpy(missing_mask_slice).float()
            else:
                missing_mask_short = missing_mask_slice.float()

            if missing_mask_short.ndim == 1:
                missing_mask_short = missing_mask_short.unsqueeze(1).expand(
                    -1, batch_size_short, -1
                )  # (seq_len, batch_size, 1)
            elif missing_mask_short.ndim == 2:
                missing_mask_short = missing_mask_short.unsqueeze(
                    -1
                )  # (seq_len, batch_size, 1)

        # === Create base mode selector (half-half TF/auto) ===
        base_mode_selector = create_autonomous_mode_selector(
            seq_len_short,
            mode="half_half",
            batch_size=batch_size_short,
            x_dim=x_dim_short,
            device=device,
        )

        # === Overlay NaN positions with autonomous mode (just like learning_algo.py) ===
        model_mode_selector = torch.where(
            batch_data.isnan().detach(),
            torch.tensor(1.0, device=device),
            base_mode_selector,
        )

        # === Force pure TF on mask dimension if observation_process is an indicate variant ===
        if _is_indicate_observation(observation_process):
            model_mode_selector = _force_indicate_mask_tf(model_mode_selector)

        # Generate reconstruction
        batch_data_tensor = batch_data.clone().detach().to(device)
        recon_short = (
            dvae(
                batch_data_tensor,
                mode_selector=model_mode_selector,
                inference_mode=True,
            )
            .detach()
            .cpu()
            .numpy()
        )

        # Visualize with training missingness (just first sample for clarity)
        visualize_teacherforcing_2_autonomous(
            batch_data[:, :1, :],
            dvae,
            auto_mode_selector=model_mode_selector[:, :1, :],
            save_path=save_fig_dir,
            explain="training_mode_short_with_missingness",
            inference_mode=True,
            missing_mask=(
                missing_mask_short[:, :1, :] if missing_mask_short is not None else None
            ),
            hide_mask_output=_is_indicate_observation(observation_process),
        )

        print("[Eval] Training mode short visualization completed")

    except Exception as e:
        print(f"[Eval] [Warning] Could not visualize training mode short sequence: {e}")


def compute_missing_stats(dataset_name, dataset_config):
    """
    Compute missing-value statistics for the x signal for train and test datasets
    and return them so they can be stored in evaluation_summary.yaml.
    """
    try:
        stats = {}

        def summarize_missing_x(dataset):
            missing_mask = getattr(dataset, "missing_mask", None)
            if missing_mask is None:
                return 0, 0

            mask_arr = np.asarray(missing_mask)
            if mask_arr.ndim == 0:
                return int(mask_arr), 1

            if mask_arr.ndim == 1:
                missing_count = int(np.sum(mask_arr))
                total_x = int(mask_arr.shape[0])
                return missing_count, total_x

            x_mask = mask_arr[:, 0]
            missing_count = int(np.sum(x_mask))
            total_x = int(x_mask.shape[0])
            return missing_count, total_x

        # TRAIN
        train_res = build_dataloader(
            dataset_name, dataset_config, split="train", eval_mode=False
        )
        if isinstance(train_res, tuple):
            train_dataloader = train_res[0]
        else:
            train_dataloader = train_res
        train_dataset = train_dataloader.dataset

        missing_x_train, total_x_train = summarize_missing_x(train_dataset)

        stats["train"] = {
            "missing_count": int(missing_x_train),
            "total_x": int(total_x_train),
            "missing_percentage": float(missing_x_train) / max(1, total_x_train),
        }

        # TEST
        test_res = build_dataloader(
            dataset_name, dataset_config, split="test", eval_mode=True
        )
        if isinstance(test_res, tuple):
            test_dataloader = test_res[0]
        else:
            test_dataloader = test_res
        test_dataset = test_dataloader.dataset

        missing_x_test, total_x_test = summarize_missing_x(test_dataset)

        stats["test"] = {
            "missing_count": int(missing_x_test),
            "total_x": int(total_x_test),
            "missing_percentage": float(missing_x_test) / max(1, total_x_test),
        }

        print("[Eval] Computed missing-value stats")
        return stats

    except Exception as e:
        print(f"[Eval] Warning: could not compute missing stats: {e}")
        return None


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)

    params = Options().get_params()
    params["job_id"] = "eval_" + str(uuid.uuid4())[:8]  # Add a unique job_id for

    # Load device-specific paths
    device_config = load_device_paths(os.path.join("config", "device_paths.yaml"))
    params["device_config"] = device_config

    device = "cpu"
    learning_algo = LearningAlgorithm(params=params)
    learning_algo.build_model(device=device)
    dvae = learning_algo.model.to(device)
    dvae.device = device
    load_eval_weights(dvae, params["saved_dict"])

    dvae.eval()
    cfg = learning_algo.cfg
    print("[Eval] Total params: {:,}".format(dvae.parameter_count()))

    # Convert config to dict for YAML
    config_dict = {section: dict(cfg[section]) for section in cfg.sections()}

    config_mask_label = cfg.get("DataFrame", "mask_label", fallback=None)
    eval_mask_label, eval_output_suffix = resolve_mask_label_override(
        config_mask_label,
        params.get("mask_label"),
        params.get("eval_output_suffix"),
    )
    if params.get("mask_label"):
        print(
            f"[Eval] mask_label override={eval_mask_label!r} "
            f"config={config_mask_label!r} suffix={eval_output_suffix!r}"
        )

    # Create DatasetConfig for evaluation
    dataset_config = DatasetConfig(
        data_dir=learning_algo.data_dir,
        x_dim=cfg.getint("Network", "x_dim"),
        batch_size=cfg.getint("DataFrame", "batch_size"),
        shuffle=cfg.getboolean("DataFrame", "shuffle"),
        num_workers=cfg.getint("DataFrame", "num_workers"),
        sample_rate=cfg.getint("DataFrame", "sample_rate"),
        skip_rate=cfg.getint("DataFrame", "skip_rate"),
        val_indices=cfg.getfloat("DataFrame", "val_indices"),
        observation_process=cfg.get("DataFrame", "observation_process"),
        overlap=cfg.getboolean("DataFrame", "overlap"),
        with_nan=cfg.getboolean("DataFrame", "with_nan", fallback=False),
        seq_len=None,
        # Same short-range cutoff the training loader used. Window length
        # stays unset until apply_eval_seq_len.
        segment_min_len=training_initial_sequence_len(cfg),
        device=device,
        dataset_label=cfg.get("DataFrame", "dataset_label", fallback=None),
        mask_label=eval_mask_label,
        data_root=optional_config_str(cfg, "DataFrame", "data_root"),
        corpus=optional_config_str(cfg, "DataFrame", "corpus"),
        crop_start_sec=optional_config_float(cfg, "DataFrame", "crop_start_sec"),
        crop_end_sec=optional_config_float(cfg, "DataFrame", "crop_end_sec"),
        segments=optional_config_str(cfg, "DataFrame", "segments"),
        max_fill_gap_sec=optional_config_float(cfg, "DataFrame", "max_fill_gap_sec"),
        filled_nan_log_sec=optional_config_float(
            cfg, "DataFrame", "filled_nan_log_sec"
        ),
        **windowing_from_config(cfg),
        block_mask_file=optional_config_str(cfg, "DataFrame", "block_mask_file"),
        block_mask_mode=optional_config_str(cfg, "DataFrame", "block_mask_mode"),
        filter_bank=optional_config_str(cfg, "DataFrame", "filter_bank"),
        filter_min_run_sec=optional_config_float(
            cfg, "DataFrame", "filter_min_run_sec"
        ),
        **coarse_dataframe_kwargs(cfg),
    )

    # Build the test dataloader once
    test_dataloader = build_dataloader(
        learning_algo.dataset_name, dataset_config, split="test", eval_mode=True
    )

    overlap = cfg["DataFrame"].getboolean("overlap")

    # Timescales: MT mixing alphas, or PLRNN/shPLRNN diagonal A. Vanilla
    # RNN/LSTM return None. Do not gate on optimize_alphas (False is not None).
    alphas_per_unit = maybe_alphas_per_unit(dvae)

    ############################################################################
    # Path to the directory where the model and loss_model.pckl are saved.
    # A cross-variant mask label writes under eval_mask_<suffix>/ so the
    # in-domain summary and figures stay put. Training loss is still read
    # from the weights directory.
    weights_dir = os.path.dirname(params["saved_dict"])
    save_dir = eval_output_dir(weights_dir, eval_output_suffix)
    if save_dir != weights_dir:
        os.makedirs(save_dir, exist_ok=True)
        print(f"[Eval] Cross-variant outputs: {save_dir}")
    loss_file = os.path.join(weights_dir, "loss_model.pckl")

    # Initialize metrics
    metrics: dict[str, Any] = {"params": params}
    metrics["total_params"] = int(dvae.parameter_count())
    recorded_alphas = alphas_to_metric_list(alphas_per_unit)
    if recorded_alphas is not None:
        metrics["alphas_per_unit"] = recorded_alphas
    # Add config to metrics
    metrics["config"] = config_dict
    # Stamp weight provenance for eval harness (final vs checkpoint)
    metrics["weights_source"] = params.get("weights_source")
    metrics["weights_path"] = params.get("saved_dict")
    if params.get("mask_label"):
        metrics["mask_label_override"] = eval_mask_label
        metrics["mask_label_config"] = config_mask_label
        metrics["eval_output_suffix"] = eval_output_suffix
    print(
        f"[Eval] WEIGHTS_SOURCE={metrics['weights_source']} "
        f"weights_path={metrics['weights_path']}"
    )

    # Check if the loss_model.pckl file exists
    loaded_data = None
    if os.path.isfile(loss_file):
        print(f"[Eval] Loading loss data from {loss_file}")
        with open(loss_file, "rb") as f:
            # Load the data
            loaded_data = pickle.load(f)

    else:
        print(f"[Eval][Warning] No loss data file found at {loss_file}")

    ############################################################################

    with torch.no_grad():

        # Visualize results
        save_fig_dir = os.path.join(save_dir, "post_training_figs")
        if not os.path.exists(save_fig_dir):
            os.makedirs(save_fig_dir)

        # Enforce paper-ready plotting style for all evaluation visualizations
        try:
            get_plot_config(paper_ready=True)
        except Exception:
            pass

        no_viz = bool(params.get("no_viz", False))
        metrics["no_viz"] = no_viz
        if no_viz:
            print(
                "[Eval] --no-viz: skipping qualitative short/long/3d and all "
                "figure/GIF writing; scalar metrics only"
            )
            sys.stdout.flush()
            missingness_stats = compute_missing_stats(
                dataset_name=learning_algo.dataset_name,
                dataset_config=dataset_config,
            )
            if missingness_stats is not None:
                metrics["missingness_statistics"] = missingness_stats
                train_s = missingness_stats.get("train", {})
                test_s = missingness_stats.get("test", {})
                metrics["missingness_train_count"] = int(train_s.get("missing_count", 0))
                metrics["missingness_train_total_x"] = int(train_s.get("total_x", 0))
                metrics["missingness_train_pct"] = float(
                    train_s.get("missing_percentage", 0.0)
                )
                metrics["missingness_test_count"] = int(test_s.get("missing_count", 0))
                metrics["missingness_test_total_x"] = int(test_s.get("total_x", 0))
                metrics["missingness_test_pct"] = float(
                    test_s.get("missing_percentage", 0.0)
                )

        if not no_viz:
            ############################################################################
            # For shorter sequence
            ############################################################################
            if learning_algo.dataset_name == "Lorenz63":
                requested_seq_len = 1000
            else:
                requested_seq_len = min(1000, len(test_dataloader.dataset.seq))
            # Cap to one subject/stay. Pooled len(seq) can be longer than any window.
            new_seq_len = apply_eval_seq_len(
                test_dataloader.dataset, requested_seq_len
            )
            print(f"[Eval] New sequence length: {new_seq_len}")
            # set random seed
            torch.manual_seed(42)
            batch_data_long = None
            half_point_long = None
            if new_seq_len < 1:
                print(
                    "[Eval] Skipping short-sequence figures: "
                    "no window fits inside one subject"
                )
                test_dataloader.dataset.data_idx = []
            # Prepare the long sequence data
            for i, batch_data_long in enumerate(test_dataloader):
                # batch_data_long = next(iter(test_dataloader))  # Single batch for demonstration
                batch_data_long = batch_data_long.to(device)
                # (batch_size, seq_len, x_dim) -> (seq_len, batch_size, x_dim)
                batch_data_long = batch_data_long.permute(1, 0, 2)
                seq_len_long, batch_size_long, _ = batch_data_long.shape
                half_point_long = seq_len_long // 2

                # Extract missing mask for this batch
                missing_mask_long = None
                observation_process = getattr(dataset_config, "observation_process", None)

                if (
                    _is_indicate_observation(observation_process)
                    and batch_data_long.size(2) >= 2
                ):
                    # Interleaved indicate: per-signal missing from odd mask dims
                    missing_mask_long = _missing_mask_from_indicate(batch_data_long)

                elif hasattr(test_dataloader.dataset, "missing_mask"):
                    # Fallback for other observation processes
                    batch_start_idx = (
                        test_dataloader.dataset.data_idx[i]
                        if i < len(test_dataloader.dataset.data_idx)
                        else 0
                    )
                    batch_end_idx = min(
                        batch_start_idx + seq_len_long,
                        len(test_dataloader.dataset.missing_mask),
                    )
                    missing_mask_slice = test_dataloader.dataset.missing_mask[
                        batch_start_idx:batch_end_idx
                    ]

                    # Convert to tensor and expand to batch size
                    if isinstance(missing_mask_slice, np.ndarray):
                        missing_mask_long = (
                            torch.from_numpy(missing_mask_slice)
                            .float()
                            .unsqueeze(1)
                            .expand(-1, batch_size_long, -1)
                        )
                    else:
                        missing_mask_long = missing_mask_slice.unsqueeze(1).expand(
                            -1, batch_size_long, -1
                        )

                # Plot the spectral analysis
                autonomous_mode_selector_long = create_autonomous_mode_selector(
                    seq_len_long,
                    mode="half_half",
                    batch_size=batch_size_long,
                    x_dim=dataset_config.x_dim,
                )
                # === MASKING BASELINE: Force pure teacher-forcing on mask dimension during evaluation ===
                # For observation_process == "only_x_indicate", the mask channel must always be 100% TF
                # to keep evaluation consistent with training behavior.
                if _is_indicate_observation(
                    getattr(dataset_config, "observation_process", None)
                ):
                    autonomous_mode_selector_long = _force_indicate_mask_tf(
                        autonomous_mode_selector_long
                    )
                # ====================================================================================
                # turn input into tensor and send to GPU if needed
                batch_data_long_tensor = batch_data_long.clone().detach().to(device)
                recon_data_long = (
                    dvae(
                        batch_data_long_tensor,
                        mode_selector=autonomous_mode_selector_long,
                        inference_mode=True,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )

                if test_dataloader.dataset.is_segmented_1d:
                    x_data_long = batch_data_long[:, 0, :].reshape(-1)
                    recon_x_data_long = recon_data_long[:, 0, :].reshape(-1)
                else:
                    x_data_long = batch_data_long[:, 0, 0]
                    recon_x_data_long = recon_data_long[:, 0, 0]

                # Plot the reconstruction vs true sequence. Unsliced axes.
                plot_eval_short_sequence(
                    batch_data_long,
                    dvae,
                    autonomous_mode_selector_long,
                    missing_mask_long,
                    save_fig_dir,
                    explain="final_short_inference_mode_half_half_short",
                    is_segmented_1d=test_dataloader.dataset.is_segmented_1d,
                    hide_mask_output=_is_indicate_observation(
                        getattr(dataset_config, "observation_process", None)
                    ),
                )

            # Visualize training mode short sequence with missingness
            print("[Eval] Visualizing training mode short sequence with missingness...")
            visualize_training_mode_short_sequence(
                dataset_name=learning_algo.dataset_name,
                dataset_config=dataset_config,
                device=device,
                dvae=dvae,
                save_fig_dir=save_fig_dir,
                seq_len=new_seq_len,
            )

            # Compute missing-value statistics (train & test)
            missingness_stats = compute_missing_stats(
                dataset_name=learning_algo.dataset_name,
                dataset_config=dataset_config,
            )
            if missingness_stats is not None:
                metrics["missingness_statistics"] = missingness_stats
                # Flattened summary keys for easy ingestion
                train_s = missingness_stats.get("train", {})
                test_s = missingness_stats.get("test", {})
                metrics["missingness_train_count"] = int(train_s.get("missing_count", 0))
                metrics["missingness_train_total_x"] = int(train_s.get("total_x", 0))
                metrics["missingness_train_pct"] = float(
                    train_s.get("missing_percentage", 0.0)
                )
                metrics["missingness_test_count"] = int(test_s.get("missing_count", 0))
                metrics["missingness_test_total_x"] = int(test_s.get("total_x", 0))
                metrics["missingness_test_pct"] = float(
                    test_s.get("missing_percentage", 0.0)
                )

            # visualize the hidden states
            if batch_data_long is None:
                print(
                    "[Eval] Skipping hidden/x evolution figures: "
                    "short-sequence window set is empty"
                )
            else:
                visualize_variable_evolution(
                    dvae.h,
                    batch_data=batch_data_long,
                    save_dir=save_fig_dir,
                    variable_name=f"hidden",
                    alphas=alphas_per_unit,
                    add_lines_lst=[half_point_long],
                    is_segmented_1d=test_dataloader.dataset.is_segmented_1d,
                )

                # visualize the x_features
                visualize_variable_evolution(
                    dvae.feature_x,
                    batch_data=batch_data_long,
                    save_dir=save_fig_dir,
                    variable_name=f"x_features",
                    add_lines_lst=[half_point_long],
                    is_segmented_1d=test_dataloader.dataset.is_segmented_1d,
                )

            ############################################################################
            # For longer sequence
            ############################################################################

            new_seq_len = apply_eval_seq_len(
                test_dataloader.dataset,
                min(20000, len(test_dataloader.dataset.seq)),
            )
            print(f"[Eval] Long-sequence eval: seq_len={new_seq_len}")
            if new_seq_len < 1:
                print(
                    "[Eval] Skipping long-sequence figures: "
                    "no window fits inside one subject"
                )
                test_dataloader.dataset.data_idx = []
            n_long_windows = len(test_dataloader.dataset.data_idx)
            print(
                f"[Eval] Test set has {n_long_windows} window(s) at seq_len={new_seq_len} "
                f"(qualitative figures use window 0 only)"
            )
            sys.stdout.flush()
            # Prepare the long sequence data
            for i, batch_data_long in enumerate(test_dataloader):
                # batch_data_long = next(iter(test_dataloader))  # Single batch for demonstration
                batch_data_long = batch_data_long.to(device)
                # (batch_size, seq_len, x_dim) -> (seq_len, batch_size, x_dim)
                batch_data_long = batch_data_long.permute(1, 0, 2)
                seq_len_long, batch_size_long, _ = batch_data_long.shape
                half_point_long = seq_len_long // 2
                start_frame = (
                    test_dataloader.dataset.data_idx[i]
                    if i < len(test_dataloader.dataset.data_idx)
                    else 0
                )
                print(
                    f"[Eval] Qualitative visualizations: window 0 "
                    f"(start_frame={start_frame}, seq_len={seq_len_long})"
                )
                sys.stdout.flush()

                # Extract missing mask for this batch
                missing_mask_long = None
                observation_process = getattr(dataset_config, "observation_process", None)

                if (
                    _is_indicate_observation(observation_process)
                    and batch_data_long.size(2) >= 2
                ):
                    # Interleaved indicate: per-signal missing from odd mask dims
                    missing_mask_long = _missing_mask_from_indicate(batch_data_long)

                elif hasattr(test_dataloader.dataset, "missing_mask"):
                    # Fallback for other observation processes
                    batch_start_idx = start_frame
                    batch_end_idx = min(
                        batch_start_idx + seq_len_long,
                        len(test_dataloader.dataset.missing_mask),
                    )
                    missing_mask_slice = test_dataloader.dataset.missing_mask[
                        batch_start_idx:batch_end_idx
                    ]

                    # Convert to tensor and expand to batch size
                    if isinstance(missing_mask_slice, np.ndarray):
                        missing_mask_long = (
                            torch.from_numpy(missing_mask_slice)
                            .float()
                            .unsqueeze(1)
                            .expand(-1, batch_size_long, -1)
                        )
                    else:
                        missing_mask_long = missing_mask_slice.unsqueeze(1).expand(
                            -1, batch_size_long, -1
                        )

                # Plot the spectral analysis
                autonomous_mode_selector_long = create_autonomous_mode_selector(
                    seq_len_long,
                    # mode="half_half",
                    mode="even_bursts",
                    autonomous_ratio=0.1,
                    batch_size=batch_size_long,
                    x_dim=dataset_config.x_dim,
                )
                # === MASKING BASELINE: Force pure teacher-forcing on mask dimension during evaluation ===
                # For observation_process == "only_x_indicate", the mask channel must always be 100% TF
                # to keep evaluation consistent with training behavior.
                if _is_indicate_observation(
                    getattr(dataset_config, "observation_process", None)
                ):
                    autonomous_mode_selector_long = _force_indicate_mask_tf(
                        autonomous_mode_selector_long
                    )
                # ====================================================================================
                # turn input into tensor and send to GPU if needed
                batch_data_long_tensor = batch_data_long.clone().detach().to(device)
                recon_data_long = (
                    dvae(
                        batch_data_long_tensor,
                        mode_selector=autonomous_mode_selector_long,
                        inference_mode=True,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )

                if test_dataloader.dataset.is_segmented_1d:
                    x_data_long = batch_data_long[:, 0, :].reshape(-1)
                    recon_x_data_long = recon_data_long[:, 0, :].reshape(-1)
                else:
                    x_data_long = batch_data_long[:, 0, 0]
                    recon_x_data_long = recon_data_long[:, 0, 0]

                visualize_teacherforcing_2_autonomous(
                    batch_data_long,
                    dvae,
                    auto_mode_selector=autonomous_mode_selector_long,
                    save_path=save_fig_dir,
                    explain="final_long_inference_mode_even_burst",
                    inference_mode=True,
                    missing_mask=missing_mask_long,
                    is_segmented_1d=test_dataloader.dataset.is_segmented_1d,
                    hide_mask_output=_is_indicate_observation(
                        getattr(dataset_config, "observation_process", None)
                    ),
                )
                # Also visualize a half-half TF/Auto schedule on the same long sequence
                autonomous_mode_selector_half = create_autonomous_mode_selector(
                    seq_len_long,
                    mode="half_half",
                    batch_size=batch_size_long,
                    x_dim=dataset_config.x_dim,
                )
                if _is_indicate_observation(
                    getattr(dataset_config, "observation_process", None)
                ):
                    autonomous_mode_selector_half = _force_indicate_mask_tf(
                        autonomous_mode_selector_half
                    )
                visualize_teacherforcing_2_autonomous(
                    batch_data_long,
                    dvae,
                    auto_mode_selector=autonomous_mode_selector_half,
                    save_path=save_fig_dir,
                    explain="final_long_inference_mode_half_half",
                    inference_mode=True,
                    missing_mask=missing_mask_long,
                    is_segmented_1d=test_dataloader.dataset.is_segmented_1d,
                    hide_mask_output=_is_indicate_observation(
                        getattr(dataset_config, "observation_process", None)
                    ),
                )
                visualize_teacherforcing_2_autonomous(
                    batch_data_long,
                    dvae,
                    auto_mode_selector=autonomous_mode_selector_long,
                    save_path=save_fig_dir,
                    explain="final_long_generative_mode",
                    inference_mode=False,
                    missing_mask=missing_mask_long,
                    is_segmented_1d=test_dataloader.dataset.is_segmented_1d,
                    hide_mask_output=_is_indicate_observation(
                        getattr(dataset_config, "observation_process", None)
                    ),
                )

                # Hidden-state 3D embedding uses warmed half-half pass (batch 0 only)
                _, half_mode_selector = run_forward_with_mode(
                    dvae,
                    batch_data_long,
                    mode="half_half",
                    observation_process=observation_process,
                )
                teacher_forced_mask = ~half_mode_selector[:, 0, 0].bool()
                autonomous_mask = half_mode_selector[:, 0, 0].bool()
                teacherforced_states = dvae.h[teacher_forced_mask, 0, :]
                autonomous_states = dvae.h[autonomous_mask, 0, :]
                embedding_states_list = [teacherforced_states, autonomous_states]
                embedding_states_conditions = ["teacher-forced", "autonomous"]
                embedding_states_colors = ["Greens", "Reds"]

                if params.get("save_3d", True):
                    hidden_3d_gif_dir = os.path.join(save_fig_dir, "3d_hidden_gifs")
                    if not os.path.exists(hidden_3d_gif_dir):
                        os.makedirs(hidden_3d_gif_dir)
                    vis_embedding_space_params = [
                        {
                            "states_list": embedding_states_list,
                            "save_dir": hidden_3d_gif_dir,
                            "variable_name": f"hidden",
                            "condition_names": embedding_states_conditions,
                            "base_colors": embedding_states_colors,
                            "technique": "kernel_pca",
                        },
                        {
                            "states_list": embedding_states_list,
                            "save_dir": hidden_3d_gif_dir,
                            "variable_name": f"hidden",
                            "condition_names": embedding_states_conditions,
                            "base_colors": embedding_states_colors,
                            "technique": "ica",
                        },
                        {
                            "states_list": embedding_states_list,
                            "save_dir": hidden_3d_gif_dir,
                            "variable_name": f"hidden",
                            "condition_names": embedding_states_conditions,
                            "base_colors": embedding_states_colors,
                            "technique": "tsne",
                        },
                    ]
                    print("[Eval] [CHECKPOINT] Starting parallel visualizations...")
                    sys.stdout.flush()
                    run_parallel_visualizations(
                        visualize_embedding_space, vis_embedding_space_params
                    )
                    print("[Eval] [CHECKPOINT] Parallel visualizations completed")
                    sys.stdout.flush()
                else:
                    print("[Eval] Skipping 3D visualizations (save_3d=False)")
                    sys.stdout.flush()

                break  # Visualizations only on first long-sequence batch

            ############################################################################
        # Quantitative metrics (multi-batch, modular mode selectors)
        ############################################################################
        auto_eval_mode = params.get("auto_eval_mode", "half_half")
        auto_eval_flip_point = params.get("auto_eval_flip_point")
        # None is the CLI default (1000). An explicit block length or an
        # explicit --metrics-seq-len disables auto-fit and keeps the old
        # no_windows skip when that length does not fit.
        raw_block = params.get("auto_eval_block_len")
        block_explicit = raw_block is not None and int(raw_block) > 0
        auto_eval_block_len = int(raw_block) if block_explicit else 1000
        allow_metrics_shrink = metrics_shrink_allowed(params)
        auto_eval_ratio = params.get("auto_eval_ratio", 0.1)
        max_eval_batches = params.get("max_eval_batches", 20)
        skip_metrics_viz_after_batch_0 = params.get(
            "skip_metrics_viz_after_batch_0", True
        )
        observation_process = getattr(dataset_config, "observation_process", None)

        # Metrics window length depends on how free-run is driven (not the
        # qualitative long-seq length above). half_half: one TF block + one Auto
        # block of length block_len each -> T=2*block_len, many batches.
        # One subject or stay, not the pooled concatenation.
        data_len = dataset_max_window_length(test_dataloader.dataset)
        metrics_seq_len_override = params.get("metrics_seq_len")
        if metrics_seq_len_override is not None:
            metrics_seq_len = int(metrics_seq_len_override)
        elif auto_eval_mode in ("half_half", "flip_at_index"):
            # TF warm-up of block_len, then free-run of block_len (Composer path).
            metrics_seq_len = 2 * auto_eval_block_len
            if auto_eval_mode == "flip_at_index" and auto_eval_flip_point is not None:
                # Keep enough room for flip + at least one block of free-run.
                metrics_seq_len = max(
                    metrics_seq_len, int(auto_eval_flip_point) + auto_eval_block_len
                )
        elif auto_eval_mode == "alternating_blocks":
            # Several fixed TF/Auto cycles on one stream (paper-style multi-block).
            metrics_seq_len = min(max(10 * auto_eval_block_len, 2 * auto_eval_block_len), data_len)
        else:
            # even_bursts / all_1 / stress tests: keep a long window.
            metrics_seq_len = min(20000, data_len)

        if data_len < 1:
            metrics_seq_len = 0
        elif data_len < 2:
            metrics_seq_len = int(data_len)
        else:
            metrics_seq_len = max(2, min(int(metrics_seq_len), data_len))
        metrics_seq_len_before = int(metrics_seq_len)
        block_before = int(auto_eval_block_len)
        window_fit_shrunk = False
        windows_per_subject = {}
        # batch_size=1 so each dataloader step is one independent window
        # (training batch_size would pack many windows into one "batch" and
        # max_eval_batches would not match multi-start half_half trials).
        metrics_dataset_config = replace(
            dataset_config, batch_size=1, shuffle=False, num_workers=0
        )
        metrics_dataloader = build_dataloader(
            learning_algo.dataset_name,
            metrics_dataset_config,
            split="test",
            eval_mode=True,
        )
        if metrics_seq_len < 1:
            print(
                "[Eval] Skipping quantitative metrics: "
                "no window fits inside one subject"
            )
            metrics["metrics_skip_reason"] = "no_windows"
            n_test_windows = 0
        else:
            # Probes call the real window cutter. A capped cutter reports
            # the stored seq_len. The scan starts at the group span, and
            # a length the cutter rejects counts as zero windows.
            choice = fit_metrics_window(
                metrics_dataloader.dataset,
                metrics_seq_len,
                params,
            )
            if choice["length"] is None:
                print(
                    "[Eval] Skipping quantitative metrics: "
                    "window set is empty after the subject cap"
                    + (
                        ""
                        if allow_metrics_shrink
                        else " (explicit metrics length; not auto-fit)"
                    )
                )
                metrics["metrics_skip_reason"] = "no_windows"
                metrics_seq_len = 0
                windows_per_subject = subject_window_counts(
                    metrics_dataloader.dataset
                )
            else:
                metrics_dataloader.dataset.update_sequence_length(choice["length"])
                metrics_seq_len = int(metrics_dataloader.dataset.seq_len)
                windows_per_subject = subject_window_counts(
                    metrics_dataloader.dataset
                )
                # A cutter that stored a shorter seq_len is a shrink when
                # auto-fit is on. The block is half of that stored length.
                # An explicit length records the stored seq_len and keeps
                # the requested block.
                window_fit_shrunk = bool(choice["shrunk"])
                if window_fit_shrunk:
                    auto_eval_block_len = block_len_after_autofit(
                        metrics_seq_len, block_before, shrunk=True
                    )
                    print(
                        "[Eval] Auto-fit metrics window: requested "
                        f"{metrics_seq_len_before}, using stored "
                        f"seq_len={metrics_seq_len} "
                        f"(block_len={auto_eval_block_len}, "
                        f"{choice['subjects_covered']}/{choice['n_subjects']} "
                        "subjects with at least one window)."
                    )
                elif int(metrics_seq_len) != int(metrics_seq_len_before):
                    print(
                        "[Eval] Metrics seq_len stored as "
                        f"{metrics_seq_len} (requested {metrics_seq_len_before}). "
                        "Block length unchanged."
                    )
                if len(metrics_dataloader.dataset.data_idx) == 0:
                    print(
                        "[Eval] Skipping quantitative metrics: "
                        "window set is empty after the subject cap"
                    )
                    metrics["metrics_skip_reason"] = "no_windows"
                    metrics_seq_len = 0
        new_seq_len = metrics_seq_len
        print(
            f"[Eval] Metrics seq_len={metrics_seq_len} "
            f"(mode={auto_eval_mode}, block_len={auto_eval_block_len}, batch_size=1)"
        )
        if metrics_seq_len < 1:
            metrics_dataloader.dataset.data_idx = []

        n_test_windows = len(metrics_dataloader.dataset.data_idx)
        n_eval_windows = min(n_test_windows, max_eval_batches)
        # Written even when no batch is scored, so a skipped run still
        # records the window decision. A later merge may replace
        # n_eval_batches with the number of batches that actually scored.
        metrics["metrics_seq_len"] = int(new_seq_len)
        metrics["auto_eval_block_len"] = int(auto_eval_block_len)
        metrics["n_eval_batches"] = int(n_eval_windows)
        metrics["metrics_autofit"] = bool(window_fit_shrunk)
        metrics["metrics_seq_len_before_autofit"] = int(metrics_seq_len_before)
        metrics["auto_eval_block_len_before_autofit"] = int(block_before)
        metrics["metrics_windows_per_subject"] = {
            str(key): int(value) for key, value in windows_per_subject.items()
        }
        batch_metric_dicts = []
        batch_visual_records = []
        mse_results_list = []
        geom_results_list = []
        spectrum_results_list = []
        metrics_save_fig_dir = os.path.join(save_fig_dir, "metrics_batches")

        delay_choice = resolve_delay_embedding(
            learning_algo.dataset_name,
            method=params.get("delay_dim_method", "fixed"),
            run_dir=save_dir,
            time_delay_override=params.get("time_delay"),
            delay_dims_override=params.get("delay_dims"),
            m_max=int(params.get("twonn_m_max") or 10),
            cache_path=params.get("gt_delay_cache"),
            force_rescan=bool(params.get("force_gt_delay_rescan", False)),
            fingerprint=make_gt_fingerprint(
                dataset_name=learning_algo.dataset_name,
                seq_len=int(new_seq_len),
                n_windows=int(n_eval_windows),
                auto_eval_mode=auto_eval_mode,
                observation_process=observation_process,
                auto_eval_block_len=auto_eval_block_len,
                auto_eval_ratio=auto_eval_ratio,
                auto_eval_flip_point=auto_eval_flip_point,
            ),
            gt_segments_loader=lambda: collect_gt_auto_segments(
                metrics_dataloader,
                dataset=metrics_dataloader.dataset,
                dataset_name=learning_algo.dataset_name,
                observation_process=observation_process or "",
                auto_mode=auto_eval_mode,
                max_windows=n_eval_windows,
                block_len=auto_eval_block_len,
                autonomous_ratio=auto_eval_ratio,
                flip_point=auto_eval_flip_point,
                device=device,
            ),
        )
        metrics.update(delay_choice_summary_fields(delay_choice))
        print(
            f"[Eval] Delay embed method={delay_choice.method} "
            f"tau={delay_choice.time_delay} m={delay_choice.delay_dims} "
            f"source={delay_choice.source} "
            f"by_channel={delay_choice.delay_dims_by_channel or '{}'}"
        )
        delay_benchmark_kwargs = delay_choice.as_benchmark_kwargs()
        free_run_settings = resolve_free_run_metric_settings(cfg)
        compute_emd_rosenstein = resolve_compute_emd_rosenstein(
            params.get("compute_emd_rosenstein"), cfg
        )
        free_run_book = {}
        if compute_emd_rosenstein:
            print(
                "[Eval] EMD (per-dim W1, sliced Wasserstein) and "
                "Rosenstein LLE: on"
            )
        else:
            print(
                "[Eval] EMD and Rosenstein LLE: disabled "
                "(compute_emd_rosenstein=false)"
            )

        print(
            f"[Eval] Quantitative metrics: up to {n_eval_windows} window(s) "
            f"(test_set={n_test_windows}, max_eval_batches={max_eval_batches}, "
            f"seq_len={new_seq_len})"
        )
        extra_mode_info = ""
        if auto_eval_mode == "alternating_blocks":
            extra_mode_info = f" (block_len={auto_eval_block_len})"
        elif auto_eval_mode == "even_bursts":
            extra_mode_info = f" (ratio={auto_eval_ratio})"
        elif auto_eval_flip_point is not None:
            extra_mode_info = f" (flip_point={auto_eval_flip_point})"
        print(
            f"[Eval] Forward passes per window: TF=all_0, Auto={auto_eval_mode}"
            f"{extra_mode_info}"
        )
        if no_viz:
            print("[Eval] Metric figures: disabled (--no-viz)")
        elif skip_metrics_viz_after_batch_0:
            print(
                "[Eval] Metric figures: window 0 only "
                "(set --skip-metrics-viz-after-batch-0 false to save all windows)"
            )
        else:
            print("[Eval] Metric figures: enabled for every evaluated window")
        sys.stdout.flush()

        for i, batch_data_long in enumerate(metrics_dataloader):
            if i >= max_eval_batches:
                break

            batch_data_long = batch_data_long.to(device).permute(1, 0, 2)
            seq_len_long = batch_data_long.shape[0]
            start_frame = (
                metrics_dataloader.dataset.data_idx[i]
                if i < len(metrics_dataloader.dataset.data_idx)
                else 0
            )
            flip_point = get_flip_point_for_mode(
                seq_len_long,
                auto_eval_mode,
                flip_point=auto_eval_flip_point,
                block_len=auto_eval_block_len,
            )
            save_metric_figures = (not no_viz) and (
                (i == 0) or (not skip_metrics_viz_after_batch_0)
            )

            print(
                f"[Eval] Evaluating window {i + 1}/{n_eval_windows} "
                f"(start_frame={start_frame}, seq_len={seq_len_long}, "
                f"flip_point={flip_point}, metric_figures="
                f"{'yes' if save_metric_figures else 'no'})"
            )
            sys.stdout.flush()

            recon_tf, _ = run_forward_with_mode(
                dvae,
                batch_data_long,
                mode="all_0",
                observation_process=observation_process,
            )
            # Snapshot before the free-run pass overwrites dvae.h.
            hidden_tf = snapshot_hidden_state(dvae)
            recon_auto_warmed, mode_selector_auto = run_forward_with_mode(
                dvae,
                batch_data_long,
                mode=auto_eval_mode,
                observation_process=observation_process,
                flip_point=auto_eval_flip_point,
                block_len=auto_eval_block_len,
                autonomous_ratio=auto_eval_ratio,
            )
            hidden_auto = snapshot_hidden_state(dvae)

            channel_benchmarks = get_channel_benchmarks(
                batch_data_long=batch_data_long,
                recon_tf=recon_tf.detach().cpu().numpy(),
                recon_auto_warmed=recon_auto_warmed.detach().cpu().numpy(),
                flip_point=flip_point,
                dataset=metrics_dataloader.dataset,
                batch_idx=i,
                observation_process=observation_process or "",
                dataset_name=learning_algo.dataset_name,
                auto_mode=auto_eval_mode,
                mode_selector=mode_selector_auto,
                block_len=auto_eval_block_len,
                autonomous_ratio=auto_eval_ratio,
                hidden_tf=hidden_tf,
                hidden_auto=hidden_auto,
                **delay_benchmark_kwargs,
            )
            print(
                f"[Eval] Auto free-run steps={channel_benchmarks.get('n_auto_steps')} "
                f"blocks={channel_benchmarks.get('n_auto_blocks')} "
                f"ranges={channel_benchmarks.get('auto_block_ranges')}"
            )

            batch_fig_dir = os.path.join(metrics_save_fig_dir, f"batch_{i}")
            if save_metric_figures:
                os.makedirs(batch_fig_dir, exist_ok=True)

                # Series plot of the *same* schedule/window that feeds geometry delay
                # embeds (TF=green, Auto=red). Filename encodes mode + length.
                drive_explain = (
                    f"metrics_drive_batch{i}"
                    f"_mode_{auto_eval_mode}"
                    f"_T{seq_len_long}"
                )
                if auto_eval_mode == "alternating_blocks":
                    drive_explain += f"_block{auto_eval_block_len}"
                elif auto_eval_mode == "even_bursts":
                    drive_explain += f"_ratio{auto_eval_ratio}"
                elif auto_eval_flip_point is not None:
                    drive_explain += f"_flip{auto_eval_flip_point}"

                # Sidecar so the schedule is readable without parsing the filename
                schedule_meta = {
                    "batch_idx": i,
                    "start_frame": start_frame,
                    "seq_len": seq_len_long,
                    "auto_eval_mode": auto_eval_mode,
                    "auto_eval_block_len": auto_eval_block_len,
                    "auto_eval_ratio": auto_eval_ratio,
                    "auto_eval_flip_point": auto_eval_flip_point,
                    "flip_point_summary": flip_point,
                    "n_auto_steps": channel_benchmarks.get("n_auto_steps"),
                    "n_auto_blocks": channel_benchmarks.get("n_auto_blocks"),
                    "auto_block_ranges": channel_benchmarks.get("auto_block_ranges"),
                    "note": (
                        "vis_pred_true_series_metrics_drive_*.png shows the forward "
                        "pass whose Auto segments are mask-gathered for delay-embed / "
                        "spectrum / MSE auto metrics in this batch folder."
                    ),
                }
                schedule_path = os.path.join(
                    batch_fig_dir, f"metrics_drive_schedule_batch{i}.yaml"
                )
                with open(schedule_path, "w") as sf:
                    yaml.dump(schedule_meta, sf, default_flow_style=False)
                print(f"[Eval] Wrote metrics drive schedule: {schedule_path}")

                # missing mask for shading (optional)
                missing_mask_metrics = None
                if hasattr(metrics_dataloader.dataset, "missing_mask"):
                    try:
                        mm = metrics_dataloader.dataset.get_missing_mask(i)
                        mm = np.asarray(mm)
                        if mm.ndim == 1:
                            missing_mask_metrics = (
                                torch.from_numpy(mm[:seq_len_long].astype(np.float32))
                                .view(seq_len_long, 1, 1)
                                .expand(-1, 1, batch_data_long.shape[2])
                            )
                        elif mm.ndim == 2:
                            missing_mask_metrics = (
                                torch.from_numpy(mm[:seq_len_long].astype(np.float32))
                                .unsqueeze(1)
                            )
                    except Exception as exc:
                        print(f"[Eval] metrics missing_mask skip: {exc}")

                visualize_teacherforcing_2_autonomous(
                    batch_data_long,
                    dvae,
                    auto_mode_selector=mode_selector_auto,
                    save_path=batch_fig_dir,
                    explain=drive_explain,
                    inference_mode=True,
                    missing_mask=missing_mask_metrics,
                    is_segmented_1d=getattr(
                        metrics_dataloader.dataset, "is_segmented_1d", False
                    ),
                    hide_mask_output=_is_indicate_observation(observation_process),
                )
                print(
                    f"[Eval] Metrics-drive series plot saved under {batch_fig_dir} "
                    f"(explain={drive_explain})"
                )

            spectrum_results = run_spectrum_analysis(
                test_dataloader=test_dataloader,
                recon_data_long=None,
                save_fig_dir=batch_fig_dir if save_metric_figures else None,
                i=i,
                autonomous_mode_selector_long=None,
                dataset_name=learning_algo.dataset_name,
                model_name=learning_algo.model_name,
                cfg=cfg,
                dvae_model=dvae,
                batch_data_long=batch_data_long,
                channel_benchmarks=channel_benchmarks,
                save_figures=save_metric_figures,
            )
            if save_metric_figures and i == 0:
                try:
                    alpha_paths = save_alpha_vs_spectrum_figures(
                        loaded_data=loaded_data,
                        model_name=learning_algo.model_name,
                        channel_benchmarks=channel_benchmarks,
                        dataset=metrics_dataloader.dataset,
                        save_dir=save_fig_dir,
                        visualize_alpha_history_and_spectrums=(
                            visualize_alpha_history_and_spectrums
                        ),
                        dataset_name=learning_algo.dataset_name,
                    )
                    for alpha_path in alpha_paths:
                        print(f"[Eval] Alpha vs spectrum figure: {alpha_path}")
                except Exception as exc:
                    print(f"[Eval] alpha-vs-spectrum figure skipped: {exc}")
            mse_results = run_mse_analysis(
                test_dataloader=test_dataloader,
                recon_data_long=None,
                save_fig_dir=batch_fig_dir if save_metric_figures else None,
                i=i,
                autonomous_mode_selector_long=None,
                dataset_name=learning_algo.dataset_name,
                batch_data_long=batch_data_long,
                channel_benchmarks=channel_benchmarks,
                save_figures=save_metric_figures,
            )
            try:
                geom_results = run_geometry_analysis(
                    test_dataloader=test_dataloader,
                    recon_data_long=None,
                    save_fig_dir=batch_fig_dir if save_metric_figures else None,
                    i=i,
                    autonomous_mode_selector_long=None,
                    dataset_name=learning_algo.dataset_name,
                    batch_data_long=batch_data_long,
                    channel_benchmarks=channel_benchmarks,
                    save_figures=save_metric_figures,
                )
            except Exception as geom_exc:
                print(
                    f"[Eval][Geometry] run_geometry_analysis failed "
                    f"(batch={i}): {geom_exc}; continuing with empty geom metrics"
                )
                geom_results = {
                    "per_channel": {},
                    "kld_tf_mean": float("nan"),
                    "kld_auto_mean": float("nan"),
                    "kld_tf": float("nan"),
                    "kld_auto": float("nan"),
                    "kld_scores": [],
                    "signal_keys": [],
                    "tf_keys": [],
                    "auto_keys": [],
                }
                geom_results.update(
                    hidden_joint_id_from_benchmarks(channel_benchmarks)
                )

            batch_scalars = flatten_analysis_to_batch_metrics(
                mse_results, geom_results, spectrum_results
            )
            if compute_emd_rosenstein:
                try:
                    free_scalars, free_run_book = free_run_window_metrics(
                        channel_benchmarks, free_run_settings
                    )
                    batch_scalars.update(free_scalars)
                except Exception as free_exc:
                    print(
                        f"[Eval] EMD / Rosenstein LLE skipped (batch={i}): {free_exc}"
                    )
            batch_metric_dicts.append(batch_scalars)
            mse_results_list.append(mse_results)
            geom_results_list.append(geom_results)
            spectrum_results_list.append(spectrum_results)

            # Store for batch_all visuals (all windows, not only batch_0 figures)
            recon_mixed_np = recon_auto_warmed.detach().cpu().numpy()
            if recon_mixed_np.ndim == 3:
                recon_mixed_1d = recon_mixed_np[:, 0, 0]
            else:
                recon_mixed_1d = recon_mixed_np.reshape(-1)
            mode_1d = mode_selector_to_1d(mode_selector_auto)
            rec = collect_batch_visual_record(
                channel_benchmarks=channel_benchmarks,
                recon_mixed_full=recon_mixed_1d,
                mode_selector_1d=mode_1d,
                batch_idx=i,
                start_frame=int(start_frame) if start_frame is not None else i,
            )
            if rec is not None:
                batch_visual_records.append(rec)

        if batch_metric_dicts:
            merged = merge_batch_metric_dicts(batch_metric_dicts)
            metrics["eval_schema_version"] = 2
            metrics["auto_eval_mode"] = auto_eval_mode
            metrics["auto_eval_block_len"] = auto_eval_block_len
            metrics["auto_eval_ratio"] = auto_eval_ratio
            metrics["metrics_seq_len"] = new_seq_len
            metrics.update(merged)
            # Keep the frozen delay choice ahead of any per-batch scalar with the same name.
            metrics.update(delay_choice_summary_fields(delay_choice))
            # Caps and Rosenstein embedding choices are not window means.
            metrics.update(free_run_book)
            # The merge above replaces n_eval_batches with the scored
            # count, which is what a finished run should report. The
            # window decision is not a per-batch mean, so put it back
            # in case a batch scalar reused one of these names.
            metrics["metrics_seq_len"] = int(new_seq_len)
            metrics["auto_eval_block_len"] = int(auto_eval_block_len)
            metrics["metrics_autofit"] = bool(window_fit_shrunk)
            metrics["metrics_seq_len_before_autofit"] = int(metrics_seq_len_before)
            metrics["auto_eval_block_len_before_autofit"] = int(block_before)
            metrics["metrics_windows_per_subject"] = {
                str(key): int(value) for key, value in windows_per_subject.items()
            }

            metrics["mse_tf"] = merged.get("mse_tf", merged.get("mse_tf_mean"))
            metrics["mse_auto"] = merged.get("mse_auto", merged.get("mse_auto_mean"))
            # Per-window mean KLD kept for debugging; primary kld_* overwritten by stitched below
            metrics["kld_tf_mean_across_windows"] = merged.get(
                "kld_tf", merged.get("kld_tf_mean")
            )
            metrics["kld_auto_mean_across_windows"] = merged.get(
                "kld_auto", merged.get("kld_auto_mean")
            )
            metrics["spectrum_error_tf"] = merged.get(
                "spectrum_error_tf", merged.get("spectrum_error_tf_mean")
            )
            metrics["spectrum_error_auto"] = merged.get(
                "spectrum_error_auto", merged.get("spectrum_error_auto_mean")
            )
            metrics["spectrum_error_gt"] = 0.0
            metrics["spectrum_distance"] = {
                "tf": metrics["spectrum_error_tf"],
                "auto": metrics["spectrum_error_auto"],
                "gt": 0.0,
            }

            n_scored = merged.get("n_eval_batches", len(batch_metric_dicts))
            print(
                f"[Eval] Aggregated metrics over {n_scored} window(s) "
                f"(mean ± std across windows in YAML)"
            )
            print(f"[Eval] MSE Teacher-forced (mean): {metrics['mse_tf']:.6f}")
            print(f"[Eval] MSE Autonomous (mean): {metrics['mse_auto']:.6f}")

            # --- batch_all: stitched visuals across all scored windows ---
            batch_all_dir = os.path.join(metrics_save_fig_dir, "batch_all")
            if no_viz:
                print(
                    "[Eval] --no-viz: skipping batch_all figure renders "
                    f"({len(batch_visual_records)} windows collected for scalars)"
                )
                sys.stdout.flush()
            else:
                print(
                    f"[Eval] Rendering batch_all visuals ({len(batch_visual_records)} windows) "
                    f"-> {batch_all_dir}"
                )
                sys.stdout.flush()
                render_batch_all_visuals(
                    batch_visual_records,
                    save_dir=batch_all_dir,
                    gap=1,
                    explain_suffix=f"mode_{auto_eval_mode}_n{len(batch_visual_records)}",
                )

            # Stitched-cloud KLD (bar height) + per-window median/IQR (spread)
            kld_metrics = compute_stitched_kld_metrics(
                batch_visual_records, geom_results_list=geom_results_list
            )
            # Primary keys for aggregation: stitched geometry KLD
            metrics["kld_tf"] = kld_metrics.get("kld_tf_stitched")
            metrics["kld_auto"] = kld_metrics.get("kld_auto_stitched")
            metrics["kld_tf_stitched"] = kld_metrics.get("kld_tf_stitched")
            metrics["kld_auto_stitched"] = kld_metrics.get("kld_auto_stitched")
            metrics["kld_tf_median"] = kld_metrics.get("kld_tf_median")
            metrics["kld_auto_median"] = kld_metrics.get("kld_auto_median")
            metrics["kld_tf_iqr"] = kld_metrics.get("kld_tf_iqr")
            metrics["kld_auto_iqr"] = kld_metrics.get("kld_auto_iqr")
            metrics["kld_tf_q25"] = kld_metrics.get("kld_tf_q25")
            metrics["kld_tf_q75"] = kld_metrics.get("kld_tf_q75")
            metrics["kld_auto_q25"] = kld_metrics.get("kld_auto_q25")
            metrics["kld_auto_q75"] = kld_metrics.get("kld_auto_q75")
            metrics["kld_tf_std_across_windows"] = kld_metrics.get(
                "kld_tf_std_across_windows"
            )
            metrics["kld_auto_std_across_windows"] = kld_metrics.get(
                "kld_auto_std_across_windows"
            )
            # Histogram KL on the same pooled clouds as the GMM stitched values.
            metrics["kld_tf_binned"] = float(
                kld_metrics.get("kld_tf_binned", float("nan"))
            )
            metrics["kld_auto_binned"] = float(
                kld_metrics.get("kld_auto_binned", float("nan"))
            )
            metrics["kld_estimator"] = kld_metrics.get("kld_estimator", KLD_ESTIMATOR)
            # Nested block for aggregators / future analysis
            metrics["kld_geometry"] = {
                "stitched_tf": kld_metrics.get("kld_tf_stitched"),
                "stitched_auto": kld_metrics.get("kld_auto_stitched"),
                "per_window_tf": kld_metrics.get("kld_tf_per_window"),
                "per_window_auto": kld_metrics.get("kld_auto_per_window"),
                "note": kld_metrics.get("kld_metric_note"),
            }
            print(
                f"[Eval] KL stitched (batch_all geometry): "
                f"TF={metrics['kld_tf']:.4f}  Auto={metrics['kld_auto']:.4f}"
            )
            print(
                f"[Eval] KL stitched binned: "
                f"TF={metrics['kld_tf_binned']:.4f}  "
                f"Auto={metrics['kld_auto_binned']:.4f}  "
                f"estimator={metrics['kld_estimator']}"
            )
            if "id_pr_hidden_joint_tf" in metrics or "id_pr_hidden_joint_auto" in metrics:
                metrics["id_hidden_joint_gt_note"] = ID_HIDDEN_JOINT_GT_NOTE
                print(
                    "[Eval] Hidden joint ID (GT omitted: no ground-truth latent) "
                    f"PR TF={metrics.get('id_pr_hidden_joint_tf')} "
                    f"Auto={metrics.get('id_pr_hidden_joint_auto')}  "
                    f"TwoNN TF={metrics.get('id_twonn_hidden_joint_tf')} "
                    f"Auto={metrics.get('id_twonn_hidden_joint_auto')}"
                )
            if "id_twonn_gt" in metrics:
                print(
                    "[Eval] ID TwoNN (channel mean) "
                    f"GT={metrics.get('id_twonn_gt')} "
                    f"TF={metrics.get('id_twonn_tf')} "
                    f"Auto={metrics.get('id_twonn_auto')}  "
                    "PR "
                    f"GT={metrics.get('id_pr_gt')} "
                    f"TF={metrics.get('id_pr_tf')} "
                    f"Auto={metrics.get('id_pr_auto')}"
                )
            if "emd_w1_auto" in metrics or "lle_rosenstein_auto" in metrics:
                print(
                    "[Eval] EMD W1 "
                    f"TF={metrics.get('emd_w1_tf')} "
                    f"Auto={metrics.get('emd_w1_auto')}  "
                    "sliced "
                    f"TF={metrics.get('emd_sliced_tf')} "
                    f"Auto={metrics.get('emd_sliced_auto')}  "
                    "exact "
                    f"TF={metrics.get('emd_exact_tf')} "
                    f"Auto={metrics.get('emd_exact_auto')}"
                )
                print(
                    "[Eval] Rosenstein LLE "
                    f"GT={metrics.get('lle_rosenstein_gt')} "
                    f"Auto={metrics.get('lle_rosenstein_auto')} "
                    f"diff={metrics.get('lle_rosenstein_diff')} "
                    f"(m={metrics.get('lle_rosenstein_embed_dim')}, "
                    f"tau={metrics.get('lle_rosenstein_tau')}, "
                    f"theiler={metrics.get('lle_rosenstein_theiler')})"
                )
            print(
                f"[Eval] KL per-window median [IQR]: "
                f"TF={metrics['kld_tf_median']:.4f} "
                f"[{metrics['kld_tf_q25']:.4f}, {metrics['kld_tf_q75']:.4f}]  "
                f"Auto={metrics['kld_auto_median']:.4f} "
                f"[{metrics['kld_auto_q25']:.4f}, {metrics['kld_auto_q75']:.4f}]"
            )

            # Physical multi-channel baselines (Lorenz y/z; XHRO ch1–ch3 vs target)
            # Old paper bars: refs | GT(0) | TF | Auto
            reference_errors = None
            if (
                hasattr(metrics_dataloader.dataset, "get_full_xyz")
                and batch_visual_records
            ):
                try:
                    auto_len = len(batch_visual_records[0]["gt_auto"])
                    td = int(batch_visual_records[0].get("time_delay", 10))
                    dd = int(batch_visual_records[0].get("delay_dims", 3))
                    full_len = len(batch_visual_records[0]["gt_full"])
                    flip = full_len // 2 if auto_eval_mode == "half_half" else None
                    if (
                        auto_eval_mode == "flip_at_index"
                        and auto_eval_flip_point is not None
                    ):
                        flip = int(auto_eval_flip_point)
                    batch_ids = [r["batch_idx"] for r in batch_visual_records]
                    primary_key = batch_visual_records[0].get("key")
                    reference_errors = compute_reference_channel_errors(
                        metrics_dataloader.dataset,
                        batch_indices=batch_ids,
                        auto_seg_len=auto_len,
                        dataset_name=learning_algo.dataset_name,
                        observation_process=observation_process,
                        primary_key=primary_key,
                        time_delay=td,
                        delay_dims=dd,
                        dt=float(channel_benchmarks.get("dt", 0.01)),
                        flip_point=flip,
                    )
                    if reference_errors:
                        print(
                            f"[Eval] Multi-channel reference bars "
                            f"({learning_algo.dataset_name}): {reference_errors}"
                        )
                    else:
                        print(
                            f"[Eval] Multi-channel reference bars "
                            f"({learning_algo.dataset_name}): empty (skipped)"
                        )
                except Exception as exc:
                    print(f"[Eval] batch_all reference channels skipped: {exc}")
                    reference_errors = None

            if not no_viz:
                render_summary_error_bars(
                    mse_results_list,
                    geom_results_list,
                    spectrum_results_list,
                    save_dir=batch_all_dir,
                    reference_errors=reference_errors,
                    kld_metrics=kld_metrics,
                )

            log_file = os.path.join(save_dir, "evaluation_log.txt")
            with open(log_file, "w") as f:
                f.write(f"KL Teacher-forced (stitched): {metrics['kld_tf']:.4f}\n")
                f.write(f"KL Autonomous (stitched): {metrics['kld_auto']:.4f}\n")
                f.write(
                    f"KL Teacher-forced (stitched, binned): "
                    f"{metrics['kld_tf_binned']:.4f}\n"
                )
                f.write(
                    f"KL Autonomous (stitched, binned): "
                    f"{metrics['kld_auto_binned']:.4f}\n"
                )
                f.write(f"KL estimator: {metrics['kld_estimator']}\n")
                f.write(
                    f"KL TF median/IQR: {metrics['kld_tf_median']:.4f} "
                    f"[{metrics['kld_tf_q25']:.4f}, {metrics['kld_tf_q75']:.4f}]\n"
                )
                f.write(
                    f"KL Auto median/IQR: {metrics['kld_auto_median']:.4f} "
                    f"[{metrics['kld_auto_q25']:.4f}, {metrics['kld_auto_q75']:.4f}]\n"
                )
                f.write(f"MSE Teacher-forced: {metrics['mse_tf']:.6f}\n")
                f.write(f"MSE Autonomous: {metrics['mse_auto']:.6f}\n")
                f.write(f"Auto eval mode: {auto_eval_mode}\n")
                f.write(f"Auto eval block_len: {auto_eval_block_len}\n")
                f.write(f"Auto eval ratio: {auto_eval_ratio}\n")
                f.write(f"Eval batches: {len(batch_metric_dicts)}\n")

        ##############################################################################
        # ============================================================
        # 2. Local drift statistics (NEW - short controlled segments)
        # ============================================================
        # This section validates the implicit regularizer theory by measuring
        # how quickly the autonomous trajectory drifts from the teacher-forced (TF)
        # trajectory in the *early phase* (20-40 steps) after a fork point.
        #
        # Intuition:
        #   - Small drift + negative cross-term → Auto is self-correcting (good).
        #   - Large drift or positive cross-term → Auto amplifies errors (bad).
        #   - We compute ΔMSE = ||d||^2 + 2*(d^T e), which directly measures
        #     the change in MSE when switching from TF to Auto.
        #
        print("[Eval] Starting local drift statistics computation...")
        sys.stdout.flush()
        new_seq_len_short = apply_eval_seq_len(test_dataloader.dataset, 60)
        if new_seq_len_short < 2:
            print(
                "[Eval] Skipping local drift: no window of at least 2 steps "
                "fits inside one subject"
            )
            test_dataloader.dataset.data_idx = []
            drift_flip_point = 0
        else:
            # 30 on a 60-step window. Shorter subjects fork at the midpoint.
            drift_flip_point = min(30, new_seq_len_short // 2)
        n_drift_windows = len(test_dataloader.dataset.data_idx)
        print(
            f"[Eval] Local drift: seq_len={new_seq_len_short}, "
            f"flip_point={drift_flip_point}, {n_drift_windows} window(s)"
        )
        sys.stdout.flush()

        drift_stats_list = []
        drift_per_step_d_norm_list = []
        drift_per_step_cross_list = []
        drift_per_step_delta_mse_list = []

        for batch_idx, batch_data in enumerate(test_dataloader):
            drift_start = (
                test_dataloader.dataset.data_idx[batch_idx]
                if batch_idx < len(test_dataloader.dataset.data_idx)
                else 0
            )
            print(
                f"[Eval] Local drift window {batch_idx + 1}/{n_drift_windows} "
                f"(start_frame={drift_start}, seq_len={new_seq_len_short})"
            )
            sys.stdout.flush()
            batch_data = batch_data.to(device).permute(
                1, 0, 2
            )  # (seq_len, batch_size, x_dim)

            # Choose where to flip from TF to Auto.
            # 60-step windows keep the historical fork at step 30.
            flip_point = drift_flip_point
            auto_len = new_seq_len_short - flip_point

            # Compute drift statistics for this batch
            stats = compute_local_drift_statistics(
                dvae=dvae,
                batch_data=batch_data,
                flip_point=flip_point,
                auto_len=auto_len,
                device=device,
                observation_process=getattr(
                    dataset_config, "observation_process", None
                ),
            )
            print(f"[Eval] [CHECKPOINT] Drift batch {batch_idx} computed")
            sys.stdout.flush()

            drift_stats_list.append(stats)
            # Average per-step values across samples so each batch contributes
            # a (auto_len,) vector. This avoids shape mismatches when the
            # last batch has a smaller batch_size.
            drift_per_step_d_norm_list.append(np.mean(stats["per_step_d_norm"], axis=1))
            drift_per_step_cross_list.append(np.mean(stats["per_step_cross"], axis=1))
            drift_per_step_delta_mse_list.append(
                np.mean(stats["per_step_delta_mse"], axis=1)
            )

            # Limit to first 50 batches for computational efficiency
            if batch_idx >= 49:
                break

        print("[Eval] [CHECKPOINT] Local drift statistics computation completed")
        sys.stdout.flush()

        if not drift_stats_list:
            metrics["local_drift_skip_reason"] = "no_windows"
            print("[Eval] Local drift skipped: window set is empty")
        else:
            # Each stat in drift_stats_list is a dict with 'd_norm', 'cross_term', 'delta_mse'
            all_d_norm = np.array([s["d_norm"] for s in drift_stats_list])
            all_cross = np.array([s["cross_term"] for s in drift_stats_list])
            all_delta_mse = np.array([s["delta_mse"] for s in drift_stats_list])

            # Compute mean and std across batches
            metrics["local_drift_avg_d_norm"] = float(np.mean(all_d_norm))
            metrics["local_drift_avg_d_norm_std"] = float(np.std(all_d_norm))
            metrics["local_drift_avg_cross_term"] = float(np.mean(all_cross))
            metrics["local_drift_avg_cross_term_std"] = float(np.std(all_cross))
            metrics["local_drift_avg_delta_mse"] = float(np.mean(all_delta_mse))
            metrics["local_drift_avg_delta_mse_std"] = float(np.std(all_delta_mse))

            print(
                f"[Eval] Local Drift - Mean ||d||²: {metrics['local_drift_avg_d_norm']:.6f}"
            )
            print(
                f"[Eval] Local Drift - Mean d^T e: {metrics['local_drift_avg_cross_term']:.6f}"
            )
            print(
                f"[Eval] Local Drift - Mean ΔMSE: {metrics['local_drift_avg_delta_mse']:.6f}"
            )

            # Optionally save per-step drift growth for visualization
            # Stack all per-step arrays: (n_batches, auto_len)
            all_per_step_d_norm = np.stack(drift_per_step_d_norm_list, axis=0)
            all_per_step_cross = np.stack(drift_per_step_cross_list, axis=0)
            all_per_step_delta_mse = np.stack(drift_per_step_delta_mse_list, axis=0)

            # Compute mean and std across batches at each step
            mean_d_norm_over_time = np.mean(all_per_step_d_norm, axis=0)  # (auto_len,)
            std_d_norm_over_time = np.std(all_per_step_d_norm, axis=0)
            mean_cross_over_time = np.mean(all_per_step_cross, axis=0)
            std_cross_over_time = np.std(all_per_step_cross, axis=0)
            mean_delta_mse_over_time = np.mean(all_per_step_delta_mse, axis=0)

            # Store time series for later visualization/analysis
            metrics["local_drift_per_step_d_norm_mean"] = mean_d_norm_over_time.tolist()
            metrics["local_drift_per_step_d_norm_std"] = std_d_norm_over_time.tolist()
            metrics["local_drift_per_step_cross_mean"] = mean_cross_over_time.tolist()
            metrics["local_drift_per_step_cross_std"] = std_cross_over_time.tolist()
            metrics["local_drift_per_step_delta_mse_mean"] = (
                mean_delta_mse_over_time.tolist()
            )
            metrics["local_drift_flip_point"] = int(flip_point)
            metrics["local_drift_auto_len"] = int(auto_len)
            metrics["local_drift_n_batches"] = len(drift_stats_list)

            print(f"[Eval] Local Drift computed from {len(drift_stats_list)} batches")

    # Wait for parallel visualizations to complete (optional - can be removed if not needed)
    # The YAML is already saved above, so we can exit early if desired

    # Optional Jacobian opnorm + Benettin spectrum. Off unless
    # --compute-lyapunov / [Evaluation] compute_lyapunov, so the default
    # summary stays identical. The free-run is autonomous: observation
    # input is 0 (no decoder feedback). TF warmup only picks z0.
    lyap_settings = resolve_lyapunov_settings(params, cfg)
    if lyap_settings["enabled"]:
        print(
            "[Eval] Computing autonomous Jacobian + Benettin Lyapunov "
            "spectrum (external observation = 0; TF warmup discarded)..."
        )
        sys.stdout.flush()
        lyap_batch = None
        if int(lyap_settings["n_warmup"]) > 0:
            try:
                lyap_batch = next(iter(test_dataloader)).to(device)
                if lyap_batch.ndim == 3:
                    # Dataloader layout is (batch, seq, x); the latent
                    # warmup expects (seq, batch, x).
                    lyap_batch = lyap_batch.permute(1, 0, 2)
                else:
                    print(
                        "[Eval] Warning: Lyapunov warmup batch has shape "
                        f"{tuple(lyap_batch.shape)}; starting from z=0"
                    )
                    lyap_batch = None
            except Exception as exc:
                print(
                    "[Eval] Warning: Lyapunov warmup batch unavailable "
                    f"({exc}); starting from z=0"
                )
                lyap_batch = None
        attach_lyapunov_metrics(
            metrics,
            dvae,
            batch_data=lyap_batch,
            enabled=True,
            n_steps=lyap_settings["n_steps"],
            n_transient=lyap_settings["n_transient"],
            n_warmup=lyap_settings["n_warmup"],
            k=lyap_settings["k"],
        )
        if "lyap_max" in metrics:
            print(
                "[Eval] Lyapunov max: "
                f"{metrics['lyap_max']:.6f} | "
                f"jac opnorm mean/max: "
                f"{metrics['jac_opnorm_mean']:.6f}/"
                f"{metrics['jac_opnorm_max']:.6f} | "
                f"rho max: {metrics['jac_rho_max']:.6f} | "
                f"map: {metrics.get('lyap_map')}"
            )
        elif "lyapunov_skip_reason" in metrics:
            print(
                "[Eval] Warning: Lyapunov/Jacobian skipped: "
                f"{metrics['lyapunov_skip_reason']}"
            )
        sys.stdout.flush()

    print("[Eval] [CHECKPOINT] Saving final evaluation summary YAML...")
    sys.stdout.flush()
    # Save the metrics as YAML (human-readable JSON-like format)
    metrics_file = os.path.join(save_dir, "evaluation_summary.yaml")
    with open(metrics_file, "w") as f:
        yaml.dump(metrics, f, default_flow_style=False)
    print(f"[Eval] Metrics saved to: {metrics_file}")
    print("[Eval] [CHECKPOINT] Evaluation completed successfully!")
    sys.stdout.flush()

    # Save the metrics as YAML (human-readable JSON-like format)
    metrics_file = os.path.join(save_dir, "evaluation_summary.yaml")
    with open(metrics_file, "w") as f:
        yaml.dump(metrics, f, default_flow_style=False)
    print(f"[Eval] Metrics saved to: {metrics_file}")

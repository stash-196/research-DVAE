#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Base class for RNNs.
"""

from torch import nn
import torch
from collections import OrderedDict
from dvae.utils.model_mode_selector import prepare_mode_selector
from dvae.model.base_model import BaseModel
from dvae.model.hidden_block import install_hidden_block, masked_vanilla_step
from dvae.model.plrnn import PLRNN, shPLRNN, shPLRNN_wo_A
from dvae.recurrent_init import apply_recurrent_init, recurrent_init_from_config
from collections import deque


def normalize_feedback_alignment(value, default="aligned"):
    """Normalize a feedback_alignment value.

    Blank or missing uses ``default``. For BaseRNN models the default is
    ``aligned`` (current-step read-out). Pass ``default='delayed'`` to keep
    the historical one-step delay. Explicit ``delayed`` or ``aligned`` always
    win. Anything else is an error.
    """
    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    if text == "delayed":
        return "delayed"
    if text == "aligned":
        return "aligned"
    raise ValueError(
        "Invalid feedback_alignment {!r}. "
        "Expected blank, 'delayed', or 'aligned'.".format(value)
    )


def parse_feedback_alignment(cfg, default="aligned"):
    """Read ``[Network] feedback_alignment``. Missing or blank uses ``default``.

    RNN, MT_RNN, and other BaseRNN models default to ``aligned``. Pass
    ``default='delayed'`` for models without an aligned path.
    """
    if cfg is None:
        return default
    raw = cfg.get("Network", "feedback_alignment", fallback="")
    return normalize_feedback_alignment(raw, default=default)


def reject_aligned_feedback(cfg):
    """VRNN and MT_VRNN have no aligned path.

    Missing or blank stays delayed so existing INIs keep working.
    An explicit ``aligned`` raises ``NotImplementedError``.
    """
    alignment = parse_feedback_alignment(cfg, default="delayed")
    if alignment == "aligned":
        raise NotImplementedError(
            "feedback_alignment='aligned' is not implemented for VRNN and "
            "MT_VRNN. Leave it blank or set 'delayed'."
        )


class BaseRNN(BaseModel):
    def __init__(
        self,
        x_dim,
        activation,
        dense_x,
        dense_h_x,
        dim_rnn,
        num_rnn,
        type_rnn,
        dropout_p,
        device,
        cfg,
        feedback_alignment=None,
    ):
        super().__init__(x_dim, activation, dropout_p, device, cfg)
        self.dense_x = dense_x
        self.dense_h_x = dense_h_x
        self.dim_rnn = dim_rnn
        self.num_rnn = num_rnn
        self.type_rnn = type_rnn
        # shPLRNN hidden width L (typically L >= M = dim_rnn). Unused for other cells.
        raw_hidden_sh = cfg.get("Network", "hidden_sh_size", fallback="")
        self.hidden_sh_size = (
            int(raw_hidden_sh) if str(raw_hidden_sh).strip() else self.dim_rnn
        )

        self.noise_std_factor = cfg.getfloat(
            "Training", "noise_std_factor", fallback=0.1
        )
        self.noise_window_size = cfg.getint(
            "Training", "noise_window_size", fallback=100
        )

        self.noise_target = self.cfg.get("Training", "noise_target", fallback="both")

        self.impute_with_which = cfg.get("Training", "impute_strategy", fallback="auto")

        self.var_decay = cfg.getfloat("Training", "var_decay", fallback=0.9)

        # None means "read the config". Builders pass the parsed value.
        if feedback_alignment is None:
            self.feedback_alignment = parse_feedback_alignment(cfg)
        else:
            self.feedback_alignment = normalize_feedback_alignment(
                feedback_alignment
            )

        self.build()

    def build(self):
        self.feature_extractor_x, _ = self._build_sequential_layers(
            self.dense_x, self.x_dim
        )
        self.mlp_h_x, last_dim = self._build_sequential_layers(
            self.dense_h_x, self.dim_rnn
        )
        self.gen_out = nn.Linear(last_dim, self.y_dim)
        self.rnn = self._build_recurrence()
        self.hidden_block = None
        install_hidden_block(self)

    def _build_recurrence(self):
        input_dim = self.dense_x[-1] if self.dense_x else self.x_dim
        if self.type_rnn == "LSTM":
            cell = nn.LSTM(input_dim, self.dim_rnn, self.num_rnn)
        elif self.type_rnn == "RNN":
            cell = nn.RNN(input_dim, self.dim_rnn, self.num_rnn)
        elif self.type_rnn == "PLRNN":
            cell = PLRNN(input_dim, self.dim_rnn, self.num_rnn)
        elif self.type_rnn == "shPLRNN":
            cell = shPLRNN(
                input_dim, self.dim_rnn, self.hidden_sh_size, self.num_rnn
            )
        else:
            raise ValueError(f"Unsupported RNN type!: {self.type_rnn}")
        # Default draws nothing. Orthogonal runs before install_hidden_block
        # so a block mask can put the hard zeros back. shPLRNN orthogonalizes
        # W1 and W2 (the hidden-to-hidden factors), not diagonal A.
        apply_recurrent_init(
            cell, self.type_rnn, recurrent_init_from_config(self.cfg)
        )
        return cell

    def alphas_per_unit(self):
        """Per-unit timescales when the cell has them (diagonal A on PLRNN/shPLRNN).

        Vanilla RNN/LSTM have no A; return None so eval/viz skip rather than
        inventing placeholders. MT_RNN overrides this with mixing alphas.
        """
        cell = getattr(self, "rnn", None)
        getter = getattr(cell, "alphas_per_unit", None)
        if callable(getter):
            return getter()
        return None

    def generation_x(self, h_t):
        dec_output = self.mlp_h_x(h_t)
        # Empty dense_h_x leaves gen_out reading the hidden state. Cross
        # terms are 0 in the stored weight and multiplied by decoder_mask
        # on every step, so an optimizer step cannot refill them.
        decoder_mask = getattr(self, "decoder_mask", None)
        if decoder_mask is not None:
            return torch.nn.functional.linear(
                dec_output, self.gen_out.weight * decoder_mask, self.gen_out.bias
            )
        y_t = self.gen_out(dec_output)
        return y_t

    def recurrence(self, feature_xt, h_t, c_t=None):
        # feature_xt: (1, batch_size, input_size)
        block_mask = getattr(self, "block_hh_mask", None)
        if block_mask is not None and self.type_rnn in ("RNN", "LSTM"):
            return masked_vanilla_step(
                self.rnn, self.type_rnn, feature_xt, h_t, c_t, block_mask
            )
        if self.type_rnn == "LSTM":
            _, (h_tp1, c_tp1) = self.rnn(feature_xt, (h_t, c_t))
            return h_tp1, c_tp1
        elif self.type_rnn in ["RNN", "PLRNN", "shPLRNN"]:
            _, h_tp1 = self.rnn(feature_xt, h_t)
            return h_tp1, None
        else:
            raise ValueError("Unsupported RNN type for recurrence!")

    def _update_running_stats(self, stat_input, running_mean_t, running_var_t):
        diff = stat_input - running_mean_t
        running_mean_t = running_mean_t + self.var_decay * diff
        running_var_t = (1 - self.var_decay) * (
            running_var_t + self.var_decay * diff.pow(2)
        )
        local_std = torch.sqrt(running_var_t + 1e-6)
        return running_mean_t, running_var_t, local_std

    def forward(
        self,
        x,
        initialize_states=True,
        mode_selector=None,
        noise_selector=None,
        inference_mode=False,
        logger=None,
        from_instance=None,
    ):
        seq_len, batch_size, _ = x.shape

        # Initialize or retrieve states
        if initialize_states:
            y = torch.zeros((seq_len, batch_size, self.y_dim), device=self.device)
            h = torch.zeros((seq_len, batch_size, self.dim_rnn), device=self.device)
            h_t = torch.zeros(
                self.num_rnn, batch_size, self.dim_rnn, device=self.device
            )
            if self.type_rnn == "LSTM":
                c_t = torch.zeros(
                    self.num_rnn, batch_size, self.dim_rnn, device=self.device
                )
            feature_x = torch.zeros(
                (seq_len, batch_size, self.dense_x[-1] if self.dense_x else self.x_dim),
                device=self.device,
            )
            running_mean_vals = torch.zeros_like(x, device=self.device)
            running_var_vals = torch.ones_like(x, device=self.device)
            noise_vals = torch.zeros_like(x, device=self.device)

        else:
            y = self.y
            h = self.h
            h_t = self.h_t
            if self.type_rnn == "LSTM":
                c_t = self.c_t
            feature_x = self.feature_x

        # Prepare mode selector
        mode_selector = self.prepare_mode_selector(
            mode_selector, seq_len, batch_size, self.x_dim, self.device
        )

        # Prepare noise selector
        noise_selector = self.prepare_mode_selector(
            noise_selector, seq_len, batch_size, self.x_dim, self.device
        )

        # Init running stats for EMA noise
        running_mean_t = torch.zeros(
            batch_size, self.x_dim, device=self.device
        )  # Shape: (B, D)
        running_var_t = torch.ones(
            batch_size, self.x_dim, device=self.device
        )  # Shape: (B, D)
        local_std = torch.sqrt(running_var_t + 1e-6)  # Initial local_std
        # Pre-generate standard Gaussian noise for speed (B, T, D) -> (T, B, D)
        # We scale this by the calculated std inside the loop
        base_noise = torch.randn(seq_len, batch_size, self.x_dim, device=self.device)

        for t in range(seq_len):
            input_t = x[t, :, :]  # Shape: (batch_size, x_dim)
            mode_selector_t = mode_selector[t, :, :]  # Shape: (batch_size, x_dim)
            noise_selector_t = noise_selector[t, :, :]

            # aligned: y[t] is the read-out of h before input t is consumed,
            # and that same tensor is what imputation and the mix use.
            # delayed (default) leaves this assignment to the line below the
            # mix, so step t still sees the previous iteration's y (y[t-1]).
            if self.feedback_alignment == "aligned":
                y_t = self.generation_x(h_t[-1])

            noise_t = base_noise[t] * local_std * self.noise_std_factor

            if self.impute_with_which == "auto":
                fill_value = y_t if t > 0 else torch.zeros_like(input_t)
            elif self.impute_with_which == "noise":
                fill_value = noise_t

            # Impute NaNs with fill_value (either previous output or noise)
            imputed_input_t = self.impute_inputs_nans_with_output(
                input_t, fill_value, t
            )

            # Update running stats for EMA noise based on imputed input
            running_mean_t, running_var_t, local_std = self._update_running_stats(
                imputed_input_t, running_mean_t, running_var_t
            )

            # 3. Hierarchical Mixing
            # Stage 1: Signal Mix (GT vs Model)
            # Mix inputs based on mode_selector and extract features
            mixed_input_t = self.mix_inputs_with_outputs(
                imputed_input_t,
                y_t if t > 0 else torch.zeros_like(input_t),
                mode_selector_t,
                t,
            )
            # Stage 2: Uncertainty Mix (Signal vs Noise)
            # Note: We pass 'noise_t' as the "output" argument to mix it in
            final_input_t = self.mix_inputs_with_outputs(
                mixed_input_t, noise_t, noise_selector_t, t
            )

            feature_xt = self.feature_extractor_x(final_input_t)
            # Proceed with model-specific methods
            h_t_last = h_t[-1]  # Shape: (batch_size, dim_rnn)
            if self.feedback_alignment != "aligned":
                y_t = self.generation_x(h_t_last)  # Expects h_t_last: (batch_size, dim_rnn)
            y[t, :, :] = y_t
            h[t, :, :] = h_t_last
            feature_x[t, :, :] = feature_xt

            noise_vals[t, :, :] = noise_t
            running_mean_vals[t, :, :] = running_mean_t
            running_var_vals[t, :, :] = running_var_t

            # Recurrence
            if self.type_rnn == "LSTM":
                h_t, c_t = self.recurrence(feature_xt.unsqueeze(0), h_t, c_t)
            elif self.type_rnn in ["RNN", "PLRNN", "shPLRNN"]:
                h_t, _ = self.recurrence(feature_xt.unsqueeze(0), h_t)
            else:
                raise ValueError("Unsupported RNN type for recurrence!")

        # Save states
        self.y = y
        self.h = h
        self.feature_x = feature_x
        self.h_t = h_t
        if self.type_rnn == "LSTM":
            self.c_t = c_t

        self.auto_selector = mode_selector
        self.noise_selector = noise_selector
        self.noise_vals = noise_vals
        self.running_mean_vals = running_mean_vals
        self.running_var_vals = running_var_vals

        return y

    def get_info(self):
        info = []
        info.append("feedback_alignment: {}".format(self.feedback_alignment))
        info.append("----- Feature extractor -----")
        for layer in self.feature_extractor_x:
            info.append(str(layer))
        info.append("----- Generation x -----")
        for layer in self.mlp_h_x:
            info.append(str(layer))
        info.append(str(self.gen_out))
        info.append("----- Recurrence -----")
        info.append(str(self.rnn))
        return info

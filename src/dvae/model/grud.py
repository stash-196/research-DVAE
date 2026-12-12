#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GRU-D for multivariate series with missing values.

Che, Purushotham, Cho, Sontag, Liu, "Recurrent Neural Networks for
Multivariate Time Series with Missing Values", Scientific Reports 2018
(arXiv:1606.01865). One step, one variable d:

    m_t^d = 1 if x_t^d is observed, else 0
    delta_0^d = 0
    delta_t^d = (s_t - s_{t-1}) + delta_{t-1}^d    if t > 0 and m_{t-1}^d == 0
                (s_t - s_{t-1})                     if t > 0 and m_{t-1}^d == 1
    gamma_x = exp(-max(0, W_gx * delta + b_gx))    W_gx diagonal (a vector)
    gamma_h = exp(-max(0, W_gh delta + b_gh))      W_gh full (D -> H)
    x_hat^d = m x^d + (1 - m) (gamma_x x_last^d + (1 - gamma_x) x_mean^d)
    h <- gamma_h odot h                            before the gates
    z = sigmoid(W_z x_hat + U_z h + V_z m + b_z)
    r = sigmoid(W_r x_hat + U_r h + V_r m + b_r)
    h_tilde = tanh(W x_hat + U (r odot h) + V m + b)
    h = (1 - z) odot h + z odot h_tilde

The pipeline has no timestamp tensor. Series are regularly sampled, so
``s_t - s_{t-1}`` is ``grud_delta_unit`` (default 1.0): one dataset step.
Decay weights can absorb a global rescaling of that unit only partly,
because of the bias and the hinge, so leave the default unless delta
should be measured in a different unit.

``x_mean`` is the empirical mean of each variable over observed training
entries only. It is a buffer, not a parameter. Datasets in this repo are
already z-scored; GRU-D does not z-score again. Before a variable's first
real observation, ``x_last`` is undefined. It is initialized to ``x_mean``,
so the imputation formula returns ``x_mean`` until a real value arrives.

The authors' Keras reference (github.com/PeterChe1990/GRU-D,
``nn_utils/grud_layers.py``) feeds ``(1 - m)`` into the gates and, on
mean-centered inputs, decays toward 0. ``V(1-m)+b`` matches ``Vm+b'`` up
to a bias shift, and decay toward 0 is the paper's decay toward ``x_mean``
when that mean is 0. This module follows the paper: the mask itself, and
decay toward the empirical mean.

Readout matches ``BaseRNN`` (``mlp_h_x`` from ``dense_h_x``, then
``gen_out`` to ``y_dim``) and the aligned convention: ``y[t]`` is the
readout of ``h`` before input ``t`` is consumed, including ``y[0]`` from
the zero initial state. ``feedback_alignment='delayed'`` is rejected.
Blank or ``aligned`` is accepted. ``impute_strategy`` is ignored.

GRU-D never feeds its own predictions back. That is the contrast with
opportunistic teacher forcing. A ``mode_selector`` entry of 1 (autonomous
/ model-output step) is treated as missing: ``m = 0``, the data value is
not written into ``x_last``, and ``delta`` keeps growing so ``x_hat``
decays toward ``x_mean``. Fractional selectors (strictly between 0 and 1)
still use an observed value; there is no mix with ``y``. The readout is
still produced, so autonomous-generation eval gets predictions.
``noise_selector`` is ignored. Zero ``noise_vals``, ``running_mean_vals``
and ``running_var_vals`` are stored for callers that read them.

``W_gx`` and ``W_gh`` are initialized to a small positive constant
(``0.01``) and the decay biases to 0. Zero init sits on the kink of
``max(0, ·)``, whose PyTorch subgradient is 0, so the decay weights would
receive no gradient until some other update moved them. Gate matrices use
the default ``Linear`` init. One bias per gate (on the input map); ``U``
and ``V`` have none.

``grud_recurrent_dropout`` (default 0) draws one Bernoulli mask on ``h``
per forward, reused at every step, and only in ``train()``. The mask
multiplies ``h`` inside the gates. The convex combination keeps the
undropped decayed state so a dropped unit is not shrunk again every step.
"""

import math
import warnings

import torch
from torch import nn
import torch.nn.functional as F

from dvae.model.base_model import BaseModel
from dvae.model.base_rnn import parse_feedback_alignment


# Small enough that gamma stays away from 0 at delta ~= 1, large enough
# that relu(W * delta) is strictly positive when delta > 0.
_DECAY_INIT = 0.01


def grud_deltas(mask, delta_unit=1.0, prev_delta=None, prev_mask=None):
    """Time since the last observation. ``mask`` is ``(T, B, D)``, 1 = observed.

    The first row is 0 when ``prev_delta`` is omitted (start of a sequence).
    Passing the previous step's delta and mask continues the recurrence,
    which is the ``initialize_states=False`` path. ``delta_unit`` is
    ``s_t - s_{t-1}``.
    """
    if mask.dim() != 3:
        raise ValueError(
            "mask must have shape (T, B, D), got {}".format(tuple(mask.shape))
        )
    steps, batch, dim = mask.shape
    delta = mask.new_zeros(steps, batch, dim)
    continuing = prev_delta is not None
    if continuing:
        if prev_mask is None:
            raise ValueError("prev_mask is required when prev_delta is set")
        carry = prev_delta.detach().to(dtype=mask.dtype, device=mask.device)
        prev_m = prev_mask.detach().to(dtype=mask.dtype, device=mask.device)
        if carry.shape != (batch, dim) or prev_m.shape != (batch, dim):
            raise ValueError(
                "prev_delta/prev_mask must be ({}, {}), got {} and {}".format(
                    batch, dim, tuple(carry.shape), tuple(prev_m.shape)
                )
            )
    else:
        carry = mask.new_zeros(batch, dim)
        prev_m = mask.new_ones(batch, dim)
    step = torch.tensor(float(delta_unit), dtype=mask.dtype, device=mask.device)
    for t in range(steps):
        if t == 0 and not continuing:
            current = mask.new_zeros(batch, dim)
        else:
            # Observed last step: interval only. Still missing: interval + carry.
            current = torch.where(prev_m > 0.5, step.expand_as(carry), carry + step)
        delta[t] = current
        carry = current
        prev_m = mask[t]
    return delta


def _loader_batch_tensor(batch):
    """Training batches are tensors shaped ``(batch, time, dim)``."""
    if isinstance(batch, (list, tuple)):
        batch = batch[0]
    if not torch.is_tensor(batch):
        batch = torch.as_tensor(batch)
    if batch.dim() < 2:
        raise ValueError(
            "GRUD mean expects batches (batch, time, dim), got shape {}".format(
                tuple(batch.shape)
            )
        )
    return batch.detach()


def compute_observed_mean(loader, logger=None):
    """Per-variable mean of observed (non-NaN) entries in ``loader``.

    The loader is the training loader: batches are ``(batch, time, dim)``,
    the same objects the training loop moves to the device before permuting
    to ``(time, batch, dim)``. Validation and test must not be passed in.
    A variable with no observed entry is 0 and a warning is logged.
    """
    total = None
    count = None
    for batch in loader:
        values = _loader_batch_tensor(batch).to(dtype=torch.float64, device="cpu")
        flat = values.reshape(-1, values.shape[-1])
        observed = ~torch.isnan(flat)
        filled = torch.where(observed, flat, torch.zeros_like(flat))
        batch_sum = filled.sum(dim=0)
        batch_count = observed.to(dtype=torch.float64).sum(dim=0)
        if total is None:
            total = batch_sum
            count = batch_count
        else:
            total = total + batch_sum
            count = count + batch_count
    if total is None:
        raise ValueError("GRUD empirical mean: training loader yielded no batches")
    mean = torch.zeros_like(total)
    missing = count <= 0
    present = ~missing
    mean[present] = total[present] / count[present]
    if bool(missing.any()):
        indices = missing.nonzero(as_tuple=False).reshape(-1).tolist()
        message = (
            "GRUD empirical mean: no observed training entries for "
            "variable index(es) {}; using 0.".format(indices)
        )
        if logger is not None and hasattr(logger, "warning"):
            logger.warning(message)
        else:
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    return mean.to(dtype=torch.float32)


def build_GRUD(cfg, device="cpu"):
    x_dim = cfg.getint("Network", "x_dim")
    activation = cfg.get("Network", "activation", fallback="relu")
    dropout_p = cfg.getfloat("Network", "dropout_p", fallback=0.0)
    dense_raw = cfg.get("Network", "dense_h_x", fallback="")
    dense_h_x = [] if str(dense_raw).strip() == "" else [
        int(part) for part in str(dense_raw).split(",") if str(part).strip() != ""
    ]
    dim_rnn = cfg.getint("Network", "dim_rnn")
    beta = cfg.getfloat("Training", "beta", fallback=1.0)
    delta_unit = cfg.getfloat("Network", "grud_delta_unit", fallback=1.0)
    recurrent_dropout = cfg.getfloat(
        "Network", "grud_recurrent_dropout", fallback=0.0
    )
    model = GRUD(
        x_dim=x_dim,
        activation=activation,
        dense_h_x=dense_h_x,
        dim_rnn=dim_rnn,
        dropout_p=dropout_p,
        beta=beta,
        delta_unit=delta_unit,
        recurrent_dropout=recurrent_dropout,
        device=device,
        cfg=cfg,
    ).to(device)
    return model


class GRUD(BaseModel):
    """Paper GRU-D cell plus a BaseRNN-style readout. See the module docstring."""

    def __init__(
        self,
        x_dim,
        activation,
        dense_h_x,
        dim_rnn,
        cfg,
        dropout_p=0.0,
        beta=1.0,
        delta_unit=1.0,
        recurrent_dropout=0.0,
        device="cpu",
    ):
        super().__init__(x_dim, activation, dropout_p, device, cfg)
        alignment = parse_feedback_alignment(cfg, default="aligned")
        if alignment == "delayed":
            raise NotImplementedError(
                "GRU-D is always aligned: y[t] reads h before input t is "
                "consumed. feedback_alignment='delayed' is not implemented. "
                "Leave it blank or set 'aligned'."
            )
        self.feedback_alignment = alignment
        self.dense_h_x = list(dense_h_x)
        self.dim_rnn = int(dim_rnn)
        self.beta = float(beta)
        delta_unit = float(delta_unit)
        if not math.isfinite(delta_unit) or delta_unit < 0.0:
            raise ValueError(
                "grud_delta_unit must be a finite value >= 0, got {}".format(
                    delta_unit
                )
            )
        recurrent_dropout = float(recurrent_dropout)
        if not math.isfinite(recurrent_dropout) or not (
            0.0 <= recurrent_dropout < 1.0
        ):
            raise ValueError(
                "grud_recurrent_dropout must be in [0, 1), got {}".format(
                    recurrent_dropout
                )
            )
        self.delta_unit = delta_unit
        self.grud_recurrent_dropout = recurrent_dropout
        # No per-unit timescale and no hidden-block split. Eval skips both.
        self.hidden_block = None
        self.register_buffer("x_mean", torch.zeros(self.x_dim))
        self.register_buffer("x_mean_set", torch.tensor(False))
        self.h_t = None
        self.x_last = None
        self.delta_t = None
        self.m_t = None
        self.build()

    def build(self):
        self.mlp_h_x, last_dim = self._build_sequential_layers(
            self.dense_h_x, self.dim_rnn
        )
        self.gen_out = nn.Linear(last_dim, self.y_dim)
        hidden = self.dim_rnn
        inputs = self.x_dim
        # One bias per gate, on the input map, matching the paper's b_*.
        self.W_z = nn.Linear(inputs, hidden)
        self.U_z = nn.Linear(hidden, hidden, bias=False)
        self.V_z = nn.Linear(inputs, hidden, bias=False)
        self.W_r = nn.Linear(inputs, hidden)
        self.U_r = nn.Linear(hidden, hidden, bias=False)
        self.V_r = nn.Linear(inputs, hidden, bias=False)
        self.W_h = nn.Linear(inputs, hidden)
        self.U_h = nn.Linear(hidden, hidden, bias=False)
        self.V_h = nn.Linear(inputs, hidden, bias=False)
        self.W_gx = nn.Parameter(torch.full((inputs,), _DECAY_INIT))
        self.b_gx = nn.Parameter(torch.zeros(inputs))
        self.W_gh = nn.Parameter(torch.full((hidden, inputs), _DECAY_INIT))
        self.b_gh = nn.Parameter(torch.zeros(hidden))

    def base_parameters(self):
        """Every trainable parameter. GRU-D has no separate sigma group."""
        return (param for param in self.parameters())

    def alphas_per_unit(self):
        """GRU-D's decay depends on delta. There is no fixed per-unit alpha."""
        return None

    def set_empirical_mean(self, x_mean):
        """Copy a finite per-variable mean into the ``x_mean`` buffer."""
        values = torch.as_tensor(
            x_mean, dtype=self.x_mean.dtype, device=self.x_mean.device
        ).reshape(-1)
        if values.numel() != self.x_dim:
            raise ValueError(
                "x_mean length {} != x_dim {}".format(values.numel(), self.x_dim)
            )
        if not torch.isfinite(values).all():
            raise ValueError(
                "x_mean must be finite; a variable with no observations should be 0"
            )
        self.x_mean.copy_(values)
        self.x_mean_set.fill_(True)

    def generation_x(self, h_t):
        """Readout of one hidden state. ``h_t`` is ``(batch, hidden)``."""
        dec_output = self.mlp_h_x(h_t)
        decoder_mask = getattr(self, "decoder_mask", None)
        if decoder_mask is not None:
            return F.linear(
                dec_output, self.gen_out.weight * decoder_mask, self.gen_out.bias
            )
        return self.gen_out(dec_output)

    def gamma_x(self, delta):
        """Input decay. ``delta`` is ``(batch, x_dim)``; result is ``(batch, x_dim)``."""
        raw = delta * self.W_gx + self.b_gx
        return torch.exp(-F.relu(raw))

    def gamma_h(self, delta):
        """Hidden decay. ``delta`` is ``(batch, x_dim)``; result is ``(batch, hidden)``."""
        raw = F.linear(delta, self.W_gh, self.b_gh)
        return torch.exp(-F.relu(raw))

    def _gru_step(self, x_hat, mask, h, drop_mask):
        # ``h`` is already decayed. Dropout hits the gate inputs only.
        h_in = h if drop_mask is None else h * drop_mask
        update = torch.sigmoid(self.W_z(x_hat) + self.U_z(h_in) + self.V_z(mask))
        reset = torch.sigmoid(self.W_r(x_hat) + self.U_r(h_in) + self.V_r(mask))
        candidate = torch.tanh(
            self.W_h(x_hat) + self.U_h(reset * h_in) + self.V_h(mask)
        )
        return (1.0 - update) * h + update * candidate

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
        del inference_mode, logger, from_instance
        if x.dim() != 3:
            raise ValueError(
                "x must have shape (T, B, D), got {}".format(tuple(x.shape))
            )
        seq_len, batch_size, x_dim = x.shape
        if x_dim != self.x_dim:
            raise ValueError(
                "x last dim {} != model x_dim {}".format(x_dim, self.x_dim)
            )
        device = x.device
        dtype = x.dtype
        mode_selector = self.prepare_mode_selector(
            mode_selector, seq_len, batch_size, self.x_dim, device
        ).to(dtype=dtype)
        # Accepted and stored. Not applied: GRU-D does not mix noise into x.
        noise_selector = self.prepare_mode_selector(
            noise_selector, seq_len, batch_size, self.x_dim, device
        ).to(dtype=dtype)

        # NaN * 0 is NaN, so a missing entry never enters the arithmetic.
        # mode_selector >= 1 means "do not use the data". y is not fed back.
        observed = ~torch.isnan(x)
        autonomous = mode_selector >= 1
        # Same rule as BaseModel.mix_inputs_with_outputs: the first step of a
        # call always uses the data, so feed-rate statistics match the RNN.
        autonomous[0] = False
        mask = (observed & ~autonomous).to(dtype=dtype)

        mean = self.x_mean.to(device=device, dtype=dtype).view(1, -1)
        if initialize_states or self.h_t is None:
            if not initialize_states:
                raise RuntimeError(
                    "initialize_states=False but GRUD has no stored state"
                )
            h = torch.zeros(batch_size, self.dim_rnn, device=device, dtype=dtype)
            # Falls back to x_mean until the first real observation.
            x_last = mean.expand(batch_size, -1).clone()
            delta = grud_deltas(mask, self.delta_unit)
        else:
            if self.h_t.shape[1] != batch_size or self.h_t.shape[-1] != self.dim_rnn:
                raise RuntimeError(
                    "initialize_states=False stored state {} does not match "
                    "batch {} hidden {}".format(
                        tuple(self.h_t.shape), batch_size, self.dim_rnn
                    )
                )
            h = self.h_t[-1].to(device=device, dtype=dtype)
            x_last = self.x_last.to(device=device, dtype=dtype)
            delta = grud_deltas(
                mask,
                self.delta_unit,
                prev_delta=self.delta_t,
                prev_mask=self.m_t,
            )

        drop_mask = None
        if self.training and self.grud_recurrent_dropout > 0.0:
            keep = torch.bernoulli(
                torch.full(
                    (batch_size, self.dim_rnn),
                    1.0 - self.grud_recurrent_dropout,
                    device=device,
                    dtype=dtype,
                )
            )
            drop_mask = keep / (1.0 - self.grud_recurrent_dropout)

        y_steps = []
        h_steps = []
        xhat_steps = []
        for t in range(seq_len):
            # Aligned: predict x[t] from h that has not yet seen x[t].
            y_steps.append(self.generation_x(h))
            h_steps.append(h)

            m_t = mask[t]
            x_t = x[t]
            x_obs = torch.where(m_t.bool(), x_t, torch.zeros_like(x_t))
            gamma_x = self.gamma_x(delta[t])
            imputed = gamma_x * x_last + (1.0 - gamma_x) * mean
            x_hat = m_t * x_obs + (1.0 - m_t) * imputed
            # x_last stays the last real observation, never the imputation.
            x_last = torch.where(m_t.bool(), x_obs, x_last)
            xhat_steps.append(x_hat)

            h = self.gamma_h(delta[t]) * h
            h = self._gru_step(x_hat, m_t, h, drop_mask)

        y = torch.stack(y_steps, dim=0)
        self.y = y
        self.h = torch.stack(h_steps, dim=0)
        # Decay-imputed input. Eval plots this as the feature trajectory.
        self.feature_x = torch.stack(xhat_steps, dim=0)
        self.delta = delta.detach()
        # Post-update state, shaped like BaseRNN's single-layer h_t.
        self.h_t = h.detach().unsqueeze(0)
        self.x_last = x_last.detach()
        self.delta_t = delta[-1].detach()
        self.m_t = mask[-1].detach()
        self.auto_selector = mode_selector
        self.noise_selector = noise_selector
        self.noise_vals = torch.zeros(
            seq_len, batch_size, self.x_dim, device=device, dtype=dtype
        )
        self.running_mean_vals = torch.zeros_like(self.noise_vals)
        self.running_var_vals = torch.zeros_like(self.noise_vals)
        return y

    def get_info(self):
        info = [
            "feedback_alignment: {}".format(self.feedback_alignment),
            "grud_delta_unit: {} (one sample step when 1)".format(self.delta_unit),
            "grud_recurrent_dropout: {}".format(self.grud_recurrent_dropout),
            "x_mean_set: {}".format(bool(self.x_mean_set.item())),
            "x_mean: {}".format(
                [float(value) for value in self.x_mean.detach().cpu().reshape(-1)]
            ),
            "impute_strategy: ignored (decay toward x_last / x_mean)",
            "noise_selector: ignored",
            "----- Generation x -----",
        ]
        for layer in self.mlp_h_x:
            info.append(str(layer))
        info.append(str(self.gen_out))
        info.append("----- GRU-D decay (diagonal W_gx, full W_gh) -----")
        info.append("W_gx: {}".format(tuple(self.W_gx.shape)))
        info.append("W_gh: {}".format(tuple(self.W_gh.shape)))
        info.append("----- GRU-D gates (mask m enters z, r, and candidate) -----")
        for name in (
            "W_z",
            "U_z",
            "V_z",
            "W_r",
            "U_r",
            "V_r",
            "W_h",
            "U_h",
            "V_h",
        ):
            info.append("{}: {}".format(name, getattr(self, name)))
        return info

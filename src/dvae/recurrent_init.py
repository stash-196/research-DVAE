"""Orthogonal init of hidden-to-hidden weights. Off draws no extra RNG.

``recurrent_init`` blank or ``default`` does not call
``torch.nn.init.orthogonal_``. ``orthogonal`` re-inits only the recurrent
matrices, after the cell's own init and before a hidden-block mask zeros
its hard zeros.

shPLRNN recurrence is ``A * h + W1 @ ReLU(W2 @ h + b2)``. ``W1``
(latent <- shallow, shape ``dz x dh``) and ``W2`` (shallow <- latent,
``dh x dz``) are that map. Diagonal ``A`` is a per-unit leak, not a
hidden-to-hidden matrix, and ``linear_C`` is the input map. Neither is
touched. PLRNN uses the off-diagonal ``W``. RNN and LSTM use ``weight_hh``
only, not ``weight_ih``.
"""

from __future__ import annotations

import torch

_OFF = {"", "none", "null", "off", "default"}


def recurrent_init_from_config(cfg) -> str:
    """``default`` or ``orthogonal``. Missing and blank are ``default``."""
    if cfg is None or not cfg.has_option("Network", "recurrent_init"):
        # Also accept the key under Training. Network is the documented home.
        if cfg is None or not cfg.has_option("Training", "recurrent_init"):
            return "default"
        raw = cfg.get("Training", "recurrent_init", fallback="default")
    else:
        raw = cfg.get("Network", "recurrent_init", fallback="default")
    text = "" if raw is None else str(raw).strip().lower()
    if text in _OFF:
        return "default"
    if text == "orthogonal":
        return "orthogonal"
    raise ValueError(
        "recurrent_init must be default or orthogonal, got {raw!r}.".format(raw=raw)
    )


def _orthogonal(param) -> None:
    torch.nn.init.orthogonal_(param)


def orthogonalize_recurrent(cell, type_rnn: str) -> None:
    """In-place ``orthogonal_`` on the recurrent matrices of ``cell``."""
    kind = str(type_rnn)
    if kind == "shPLRNN":
        # W1 and W2 are the hidden-to-hidden factors. A stays a diagonal leak.
        _orthogonal(cell.W1)
        _orthogonal(cell.W2)
        return
    if kind == "PLRNN":
        _orthogonal(cell.W)
        return
    if kind in ("RNN", "LSTM"):
        found = False
        for name, param in cell.named_parameters():
            if name.startswith("weight_hh"):
                _orthogonal(param)
                found = True
        if not found:
            raise ValueError(
                f"{kind} cell has no weight_hh parameter to orthogonalize."
            )
        return
    raise ValueError(
        "recurrent_init=orthogonal supports RNN, LSTM, PLRNN, and shPLRNN, "
        f"got {kind!r}."
    )


def apply_recurrent_init(cell, type_rnn: str, mode: str) -> None:
    """No-op unless ``mode`` is ``orthogonal`` (no RNG draw otherwise)."""
    if mode is None or str(mode).strip().lower() in _OFF:
        return
    if str(mode).strip().lower() != "orthogonal":
        raise ValueError(
            "recurrent_init must be default or orthogonal, got {mode!r}.".format(
                mode=mode
            )
        )
    orthogonalize_recurrent(cell, type_rnn)

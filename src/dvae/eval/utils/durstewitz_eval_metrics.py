import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.mixture import GaussianMixture
from scipy.stats import entropy
import torch
from torch.nn.functional import mse_loss

from dvae.eval.utils.delay_embedding import compute_delay_embedding


def power_spectrum_error(PS_hat, PS, filter_std=3, return_unreduced=False):
    PS_normalized = normalize_and_smooth_power_spectrum(PS, filter_std)
    PS_hat_normalized = normalize_and_smooth_power_spectrum(PS_hat, filter_std)
    hd = hellinger_distance(PS_normalized, PS_hat_normalized)
    return (np.mean(hd), hd) if return_unreduced else np.mean(hd)


def normalize_and_smooth_power_spectrum(PS, filter_std):
    PS_smoothed = gaussian_filter1d(PS, sigma=filter_std, axis=-1)  # Per freq
    return PS_smoothed / np.sum(PS_smoothed, axis=-1, keepdims=True) + 1e-10


def hellinger_distance(p, q):
    # The 1e-10 floor in normalize_and_smooth_power_spectrum can push the
    # Bhattacharyya sum just above 1 for near-identical spectra; clip so the
    # distance is 0 there instead of NaN.
    return np.sqrt(np.maximum(1 - np.sum(np.sqrt(p * q), axis=1), 0.0))


def n_step_prediction_error(model, X, n, mode_selector=None):
    T = X.shape[0]
    if mode_selector is None:
        mode_selector = torch.zeros_like(X)  # Full TF
    recon = model(X, mode_selector=mode_selector)  # Initial recon
    # Autonomous forecast for last n steps
    auto_selector = torch.ones(n, *X.shape[1:], device=X.device)
    forecast = model(recon[-n:], mode_selector=auto_selector, initialize_states=False)
    pe = mse_loss(forecast, X[-n:])  # Or MASE: divide by naive diff
    return pe.item()


# evaluation_summary.yaml marker for the GMM Monte Carlo estimator.
# Samples are drawn from the true GMM; both fits and that draw use seed 0.
KLD_ESTIMATOR = "gmm_mc_from_p_seed0"


def state_space_kl(
    true_traj,
    gen_traj,
    bins_per_dim=30,
    use_gmm=False,
    n_components=10,
    embed_if_1d=True,
    tau=1,
    embed_dim=3,
    handle_nan="remove",
    *,
    n_mc=10000,
    seed=0,
):
    """KL(p || q) between two trajectory clouds (D_stsp).

    Two estimators, on the same arrays (1D inputs are delay-embedded when
    ``embed_if_1d`` is set; already-embedded clouds are left as given; NaN
    handling is unchanged):

    * ``use_gmm=False`` (default): histogram KL. ``histogramdd`` with
      ``bins_per_dim`` bins per axis, bin edges spanning both clouds
      (union of their ranges per axis), Laplace smoothing, then
      ``scipy.stats.entropy`` on the flattened probabilities. This branch
      does not use ``n_mc`` or ``seed``.

    * ``use_gmm=True``: Gaussian-mixture KL. Each cloud is fit with
      ``GaussianMixture(n_components, random_state=seed)``. The Monte Carlo
      estimate is the mean of ``log p(x) - log q(x)`` for ``x ~ p``, where
      ``p`` is the GMM fit to the true cloud. Samples come from
      ``gmm_true.sample(n_mc)`` (component drawn from p's weights, then
      Gaussian noise with that component's covariance), not from N(0, I).
      ``n_mc`` defaults to 10000. ``seed`` (default 0) is passed as
      ``random_state`` for both fits and is set again on the true GMM
      before sampling, so the draw does not touch the global NumPy RNG.
      Identical trajectories give identical fits (same ``random_state``)
      and the same densities, so this estimate is 0.
    """
    # Handle NaNs in inputs if not pre-embedded
    if np.any(np.isnan(true_traj)) or np.any(np.isnan(gen_traj)):
        true_traj = (
            np.nan_to_num(true_traj, nan=0.0) if handle_nan == "zero" else true_traj
        )
        gen_traj = (
            np.nan_to_num(gen_traj, nan=0.0) if handle_nan == "zero" else gen_traj
        )

    # Embed if 1D
    if embed_if_1d and true_traj.ndim == 1:
        print("[Eval] Embedding 1D trajectories for KL computation.")
        true_traj = compute_delay_embedding(
            true_traj, delay=tau, dimensions=embed_dim, handle_nan=handle_nan
        )
        gen_traj = compute_delay_embedding(
            gen_traj, delay=tau, dimensions=embed_dim, handle_nan=handle_nan
        )

    if use_gmm:  # GMM KL(p || q), Monte Carlo under the true-data GMM
        gmm_true = GaussianMixture(
            n_components=n_components, random_state=seed
        ).fit(true_traj)
        gmm_gen = GaussianMixture(
            n_components=n_components, random_state=seed
        ).fit(gen_traj)
        gmm_true.random_state = seed
        samples, _ = gmm_true.sample(int(n_mc))
        log_p_true = gmm_true.score_samples(samples)
        log_p_gen = gmm_gen.score_samples(samples)
        kl = np.mean(log_p_true - log_p_gen)
    else:  # Binned KL (from klx.py histogramdd + Laplace)
        # Bin box covers both clouds. Edges from the true cloud alone drop
        # generated points outside that box, which made the KL NaN when no
        # generated point landed inside it and biased it low on partial misses.
        t_arr = np.asarray(true_traj, dtype=np.float64)
        g_arr = np.asarray(gen_traj, dtype=np.float64)
        if t_arr.ndim == 1:
            t_arr = t_arr[:, None]
        if g_arr.ndim == 1:
            g_arr = g_arr[:, None]
        lo = np.minimum(t_arr.min(axis=0), g_arr.min(axis=0))
        hi = np.maximum(t_arr.max(axis=0), g_arr.max(axis=0))
        flat = hi <= lo
        lo = np.where(flat, lo - 0.5, lo)
        hi = np.where(flat, hi + 0.5, hi)
        edges = [
            np.linspace(lo[d], hi[d], int(bins_per_dim) + 1)
            for d in range(t_arr.shape[1])
        ]
        hist_true, edges = np.histogramdd(t_arr, bins=edges)
        hist_gen, _ = np.histogramdd(g_arr, bins=edges)
        p_true = laplace_smoothing(
            hist_true / hist_true.sum() + 1e-10
        )  # Align with klx alpha=1e-5
        p_gen = laplace_smoothing(hist_gen / hist_gen.sum() + 1e-10)
        kl = entropy(
            p_true.flatten(), p_gen.flatten()
        )  # SciPy entropy = KL(p_true || p_gen)

    return kl


def laplace_smoothing(hist, alpha=1e-5):
    return (hist + alpha) / (hist.sum() + alpha * np.prod(hist.shape))

"""Shared matplotlib style and IRT plot helpers for the notebooks."""

from __future__ import annotations

from typing import Literal

import arviz as az
import matplotlib.pyplot as plt
import numpy as np

#: Categorical palette (max six colors, no plain tab10, no red-green pair).
PALETTE = ["#3b6ea5", "#c66a2c", "#4b8a5a", "#7b5aa6", "#b3473f", "#6b6b6b"]

#: Default ability grid for curve plots.
THETA_GRID = np.linspace(-4.0, 4.0, 161)


def apply_style() -> None:
    """Apply the shared plot style (call once at the top of a notebook)."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.color": "#dddddd",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 110,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
        }
    )


def _stacked(idata: az.InferenceData, var: str) -> np.ndarray:
    """Posterior draws of ``var`` with a leading sample axis."""
    values = idata.posterior[var].stack(sample=("chain", "draw"))
    return values.transpose("sample", ...).to_numpy()


def icc_draws(
    idata: az.InferenceData,
    model: Literal["1pl", "2pl"],
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """P(correct | theta) per posterior draw, shape (samples, items, grid)."""
    grid = THETA_GRID if grid is None else grid
    b = _stacked(idata, "b")  # (S, I)
    if model == "2pl":
        a = _stacked(idata, "a")
    elif model == "1pl":
        a = np.ones_like(b)
    else:
        raise ValueError(f"unknown model {model!r}")
    logits = a[:, :, None] * (grid[None, None, :] - b[:, :, None])
    return 1.0 / (1.0 + np.exp(-logits))


def binned_proportions(
    theta_hat: np.ndarray, responses: np.ndarray, n_bins: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Observed per-item proportion correct in quantile bins of theta_hat.

    Returns:
        Tuple ``(bin_centers, props)`` where ``bin_centers`` has shape
        (n_bins,) (mean theta_hat per bin) and ``props`` has shape
        (n_bins, n_items).
    """
    edges = np.quantile(theta_hat, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    labels = np.clip(np.searchsorted(edges, theta_hat, side="right") - 1, 0, n_bins - 1)
    centers = np.array([theta_hat[labels == k].mean() for k in range(n_bins)])
    props = np.stack([responses[labels == k].mean(axis=0) for k in range(n_bins)])
    return centers, props


def plot_icc_grid(
    idata: az.InferenceData,
    responses: np.ndarray,
    model: Literal["1pl", "2pl"],
    compare_idata: az.InferenceData | None = None,
    ncols: int = 3,
) -> plt.Figure:
    """Grid of item characteristic curves with binned observed proportions.

    Args:
        idata: Posterior of the primary model (named by ``model``).
        responses: Observed 0/1 matrix (n_persons, n_items).
        model: Which model ``idata`` comes from; the comparison posterior, if
            given, is assumed to be the other one.
        compare_idata: Optional posterior of the other model, drawn as a
            second curve on every panel.
        ncols: Number of panel columns.

    Returns:
        The figure (one panel per item).
    """
    responses = np.asarray(responses)
    n_items = responses.shape[1]
    labels = {"1pl": "Rasch (1PL)", "2pl": "2PL"}
    other = "2pl" if model == "1pl" else "1pl"
    curves = icc_draws(idata, model)
    curves_mean = curves.mean(axis=0)
    compare_mean = None
    if compare_idata is not None:
        compare_mean = icc_draws(compare_idata, other).mean(axis=0)
    theta_hat = idata.posterior["theta"].mean(("chain", "draw")).to_numpy()
    centers, props = binned_proportions(theta_hat, responses)
    nrows = int(np.ceil(n_items / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.4 * ncols, 2.9 * nrows), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes).ravel()
    for i in range(n_items):
        ax = axes[i]
        ax.plot(THETA_GRID, curves_mean[i], color=PALETTE[0], label=labels[model])
        low, high = np.quantile(curves[:, i, :], [0.25, 0.75], axis=0)
        ax.fill_between(THETA_GRID, low, high, color=PALETTE[0], alpha=0.25, linewidth=0)
        if compare_mean is not None:
            ax.plot(
                THETA_GRID,
                compare_mean[i],
                color=PALETTE[1],
                linestyle="--",
                label=labels[other],
            )
        ax.plot(
            centers,
            props[:, i],
            "o",
            color="#333333",
            markersize=5,
            label="observed (theta bins)",
        )
        ax.set_title(f"item {i + 1}")
        ax.set_ylim(-0.03, 1.03)
    for ax in axes[n_items:]:
        ax.set_visible(False)
    for ax in axes[:n_items]:
        ax.set_xlabel("ability theta")
    for k in range(0, n_items, ncols):
        axes[k].set_ylabel("P(correct)")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower right", frameon=False)
    fig.tight_layout()
    return fig


def information_curves(
    idata: az.InferenceData,
    model: Literal["2pl", "grm"],
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Item information curves at the posterior mean parameters.

    For the 2PL the item information is a^2 P (1 - P); for the GRM it is
    Samejima's sum over categories of (dP_k/dtheta)^2 / P_k.

    Returns:
        Tuple ``(grid, info)`` with ``info`` of shape (n_items, len(grid)).
    """
    grid = THETA_GRID if grid is None else grid
    a = idata.posterior["a"].mean(("chain", "draw")).to_numpy()
    if model == "2pl":
        b = idata.posterior["b"].mean(("chain", "draw")).to_numpy()
        p = 1.0 / (1.0 + np.exp(-a[:, None] * (grid[None, :] - b[:, None])))
        return grid, a[:, None] ** 2 * p * (1.0 - p)
    if model != "grm":
        raise ValueError(f"unknown model {model!r}")
    kappa = idata.posterior["cutpoints"].mean(("chain", "draw")).to_numpy()  # (I, K-1)
    n_items = a.size
    info = np.zeros((n_items, grid.size))
    for i in range(n_items):
        cum = 1.0 / (1.0 + np.exp(-a[i] * (grid[None, :] - kappa[i][:, None])))  # (K-1, G)
        upper = np.vstack([np.ones_like(grid), cum])  # P(y >= k), k = 0..K-1
        lower = np.vstack([cum, np.zeros_like(grid)])
        probs = upper - lower  # (K, G)
        dcum = a[i] * cum * (1.0 - cum)
        dupper = np.vstack([np.zeros_like(grid), dcum])
        dlower = np.vstack([dcum, np.zeros_like(grid)])
        dprobs = dupper - dlower
        info[i] = np.sum(dprobs**2 / np.clip(probs, 1e-12, None), axis=0)
    return grid, info


def plot_item_information(
    idata: az.InferenceData,
    model: Literal["2pl", "grm"],
) -> plt.Figure:
    """Item information curves with the test information curve on top."""
    grid, info = information_curves(idata, model)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in range(info.shape[0]):
        ax.plot(
            grid,
            info[i],
            color=PALETTE[i % len(PALETTE)],
            linewidth=1.2,
            alpha=0.8,
            label=f"item {i + 1}",
        )
    ax.plot(grid, info.sum(axis=0), color="#222222", linewidth=2.5, label="test information")
    ax.set_xlabel("ability theta")
    ax.set_ylabel("Fisher information")
    ax.set_title("Test information concentrates where the item thresholds sit")
    ax.legend(ncols=2, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_category_curves(idata: az.InferenceData, item: int) -> plt.Figure:
    """GRM category response curves for one item (0-based index).

    Curves are computed per posterior draw and averaged, so they carry the
    posterior uncertainty of ``a`` and the thresholds.
    """
    a = _stacked(idata, "a")[:, item]  # (S,)
    kappa = _stacked(idata, "cutpoints")[:, item, :]  # (S, K-1)
    eta = a[:, None, None] * (THETA_GRID[None, None, :] - kappa[:, :, None])
    cum = 1.0 / (1.0 + np.exp(-eta))  # (S, K-1, G)
    ones = np.ones_like(cum[:, :1, :])
    zeros = np.zeros_like(cum[:, :1, :])
    probs = np.concatenate([ones, cum], axis=1) - np.concatenate([cum, zeros], axis=1)
    mean_probs = probs.mean(axis=0)  # (K, G)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k in range(mean_probs.shape[0]):
        ax.plot(
            THETA_GRID,
            mean_probs[k],
            color=PALETTE[k % len(PALETTE)],
            label=f"category {k + 1}",
        )
    ax.set_xlabel("ability theta")
    ax.set_ylabel("P(response = k)")
    ax.set_title(f"Category response curves, item {item + 1}")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig

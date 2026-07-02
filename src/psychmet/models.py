"""PyMC model builders for IRT and ordinal regression.

All models fix the location and scale of the latent trait through the prior
theta ~ Normal(0, 1); positivity of the discriminations (LogNormal prior)
removes the reflection indeterminacy, and the ordered probit fixes its two
extreme thresholds. Variable names are shared across the package: ``theta``,
``a``, ``b``, ``cutpoints``, ``mu``, ``sigma``.
"""

from __future__ import annotations

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.transforms import ordered


def _item_coords(n_items: int) -> list[str]:
    return [f"item{i}" for i in range(1, n_items + 1)]


def build_1pl(responses: np.ndarray) -> pm.Model:
    """Rasch (1PL) model: P(y=1) = logit^-1(theta_p - b_i).

    Args:
        responses: Binary array of shape (n_persons, n_items).

    Returns:
        An unsampled PyMC model with coords ``person`` and ``item`` and free
        variables ``theta`` (abilities) and ``b`` (difficulties).
    """
    responses = np.asarray(responses)
    n_persons, n_items = responses.shape
    coords = {"person": np.arange(n_persons), "item": _item_coords(n_items)}
    with pm.Model(coords=coords) as model:
        theta = pm.Normal("theta", 0.0, 1.0, dims="person")
        b = pm.Normal("b", 0.0, 2.5, dims="item")
        pm.Bernoulli(
            "y",
            logit_p=theta[:, None] - b[None, :],
            observed=responses,
            dims=("person", "item"),
        )
    return model


def build_2pl(responses: np.ndarray) -> pm.Model:
    """2PL model: P(y=1) = logit^-1(a_i (theta_p - b_i)).

    The LogNormal prior on ``a`` keeps discriminations positive, which removes
    the reflection (sign-flip) indeterminacy.

    Args:
        responses: Binary array of shape (n_persons, n_items).

    Returns:
        An unsampled PyMC model with free variables ``theta``, ``a``, ``b``.
    """
    responses = np.asarray(responses)
    n_persons, n_items = responses.shape
    coords = {"person": np.arange(n_persons), "item": _item_coords(n_items)}
    with pm.Model(coords=coords) as model:
        theta = pm.Normal("theta", 0.0, 1.0, dims="person")
        a = pm.LogNormal("a", 0.0, 0.5, dims="item")
        b = pm.Normal("b", 0.0, 2.5, dims="item")
        pm.Bernoulli(
            "y",
            logit_p=a[None, :] * (theta[:, None] - b[None, :]),
            observed=responses,
            dims=("person", "item"),
        )
    return model


def build_grm(responses: np.ndarray, n_cats: int) -> pm.Model:
    """Graded response model for ordered categories 0..n_cats-1.

    Cumulative logits P(y >= k) = logit^-1(a_i (theta_p - kappa_ik)) with
    ordered item thresholds ``cutpoints``; category probabilities are the
    differences of adjacent cumulative probabilities (non-negative by the
    ordering, so no clipping is applied).

    Args:
        responses: Integer array of shape (n_persons, n_items) with values in
            0..n_cats-1.
        n_cats: Number of ordered categories.

    Returns:
        An unsampled PyMC model with free variables ``theta``, ``a``,
        ``cutpoints`` (dims ``item`` x ``cutpoint``).
    """
    responses = np.asarray(responses)
    if responses.min() < 0 or responses.max() > n_cats - 1:
        raise ValueError("responses must be coded 0..n_cats-1")
    n_persons, n_items = responses.shape
    coords = {
        "person": np.arange(n_persons),
        "item": _item_coords(n_items),
        "cutpoint": np.arange(1, n_cats),
    }
    init = np.tile(np.linspace(-1.5, 1.5, n_cats - 1), (n_items, 1))
    with pm.Model(coords=coords) as model:
        theta = pm.Normal("theta", 0.0, 1.0, dims="person")
        a = pm.LogNormal("a", 0.0, 0.5, dims="item")
        cutpoints = pm.Normal(
            "cutpoints",
            0.0,
            2.5,
            dims=("item", "cutpoint"),
            transform=ordered,
            initval=init,
        )
        # (person, item, threshold): P(y >= k) for k = 1..K-1.
        eta = a[None, :, None] * (theta[:, None, None] - cutpoints[None, :, :])
        cum = pm.math.sigmoid(eta)
        probs = pt.concatenate(
            [1.0 - cum[..., :1], cum[..., :-1] - cum[..., 1:], cum[..., -1:]],
            axis=-1,
        )
        pm.Categorical("y", p=probs, observed=responses, dims=("person", "item"))
    return model


def build_ordered_probit(
    y: np.ndarray,
    group_idx: np.ndarray,
    n_cats: int,
    equal_sigma: bool = False,
) -> pm.Model:
    """Cumulative ordered probit with per-group latent mean and SD.

    Follows the Liddell & Kruschke (2018) parameterization: the two extreme
    thresholds are fixed (1.5 and n_cats - 0.5, matching the 1..n_cats score
    ticks) so that ``mu`` and ``sigma`` are free for every group; the interior
    thresholds are estimated with an ordered transform.

    Args:
        y: Integer scores 1..n_cats, shape (n_obs,).
        group_idx: Integer group index 0..n_groups-1, shape (n_obs,).
        n_cats: Number of ordered categories (must be >= 3).
        equal_sigma: If True, share a single sigma across groups (sensitivity
            analysis); otherwise each group gets its own sigma.

    Returns:
        An unsampled PyMC model with free variables ``mu``, ``sigma`` and the
        interior thresholds; ``cutpoints`` is the full threshold vector.
    """
    y = np.asarray(y)
    group_idx = np.asarray(group_idx)
    if y.shape != group_idx.shape:
        raise ValueError("y and group_idx must have the same shape")
    if n_cats < 3:
        raise ValueError("n_cats must be at least 3")
    if y.min() < 1 or y.max() > n_cats:
        raise ValueError("y must be coded 1..n_cats")
    n_groups = int(group_idx.max()) + 1
    k_lo, k_hi = 1.5, n_cats - 0.5
    coords = {"group": np.arange(n_groups), "obs": np.arange(y.size)}
    with pm.Model(coords=coords) as model:
        mu = pm.Normal("mu", (n_cats + 1) / 2, n_cats, dims="group")
        if equal_sigma:
            sigma_scalar = pm.HalfNormal("sigma", n_cats)
            sigma = pt.full((n_groups,), sigma_scalar)
        else:
            sigma = pm.HalfNormal("sigma", n_cats, dims="group")
        if n_cats > 3:
            # The ordered transform only orders the interior cutpoints among
            # themselves; a draw could still leave the fixed endpoints and
            # make the concatenated vector unordered, giving negative category
            # probabilities. Place the interior cutpoints as cumulative
            # Dirichlet fractions of the (k_lo, k_hi) interval instead, which
            # keeps k_lo < interior_1 < ... < k_hi by construction.
            gap = pm.Dirichlet("kappa_gap", a=np.ones(n_cats - 2))
            interior = pm.Deterministic(
                "kappa_interior",
                k_lo + (k_hi - k_lo) * pt.cumsum(gap)[:-1],
            )
            cutpoints = pm.Deterministic(
                "cutpoints",
                pt.concatenate([pt.as_tensor([k_lo]), interior, pt.as_tensor([k_hi])]),
            )
        else:
            cutpoints = pm.Deterministic("cutpoints", pt.as_tensor([k_lo, k_hi]))
        z = (cutpoints[None, :] - mu[group_idx][:, None]) / sigma[group_idx][:, None]
        cum = pm.math.invprobit(z)  # (obs, K-1): P(y <= k)
        probs = pt.concatenate(
            [cum[:, :1], cum[:, 1:] - cum[:, :-1], 1.0 - cum[:, -1:]],
            axis=-1,
        )
        pm.Categorical("y", p=probs, observed=y - 1, dims="obs")
    return model


def sample_settings(target_accept: float = 0.9, seed: int = 0) -> dict:
    """NUTS settings shared by the notebooks; reduced under ``CI=true``."""
    import os

    ci = bool(os.environ.get("CI"))
    return {
        "draws": 500 if ci else 2000,
        "tune": 500 if ci else 1000,
        "chains": 2 if ci else 4,
        "target_accept": target_accept,
        "random_seed": seed,
        "progressbar": False,
    }

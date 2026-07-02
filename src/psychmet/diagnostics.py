"""Convergence checks and posterior predictive statistics."""

from __future__ import annotations

import warnings
from typing import Literal

import arviz as az
import numpy as np
import pandas as pd


class ConvergenceWarning(UserWarning):
    """Raised (as a warning) when MCMC diagnostics exceed their thresholds."""


def check_convergence(
    idata: az.InferenceData,
    rhat_max: float = 1.01,
    ess_min: int = 400,
) -> pd.DataFrame:
    """Summarize R-hat, effective sample size and divergences.

    Emits a :class:`ConvergenceWarning` when any parameter exceeds the
    thresholds or when divergences occurred, and marks the offending rows;
    no exception is raised so notebooks can display the table either way.

    Args:
        idata: Posterior InferenceData (with ``sample_stats`` if available).
        rhat_max: Maximum acceptable split R-hat.
        ess_min: Minimum acceptable bulk effective sample size.

    Returns:
        One row per parameter with columns ``mean``, ``sd``, ``r_hat``,
        ``ess_bulk``, ``ess_tail`` and ``flag`` ("" or "FAIL"); the total
        divergence count is stored in ``df.attrs["divergences"]``.
    """
    with warnings.catch_warnings():
        # Deterministic constants (for example the fixed extreme thresholds of
        # the ordered probit) have zero variance, so R-hat and ESS are NaN and
        # numpy emits RuntimeWarnings whose text embeds local paths; the NaN
        # rows stay visible in the table, the warnings are noise.
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = az.summary(idata, kind="all", round_to="none")
    table = summary[["mean", "sd", "r_hat", "ess_bulk", "ess_tail"]].copy()
    bad = (table["r_hat"] > rhat_max) | (table["ess_bulk"] < ess_min)
    table["flag"] = np.where(bad, "FAIL", "")
    divergences = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        divergences = int(idata.sample_stats["diverging"].sum())
    table.attrs["divergences"] = divergences
    problems = []
    if bad.any():
        worst = table.loc[bad, "r_hat"].max()
        problems.append(
            f"{int(bad.sum())} parameter(s) exceed thresholds "
            f"(max R-hat {worst:.4f}, R-hat limit {rhat_max}, bulk-ESS floor {ess_min})"
        )
    if divergences > 0:
        problems.append(f"{divergences} divergent transition(s)")
    if problems:
        warnings.warn("; ".join(problems), ConvergenceWarning, stacklevel=2)
    return table


def ppc_item_stat(
    idata: az.InferenceData,
    responses: np.ndarray,
    stat: Literal["prop_correct", "category_props"],
) -> pd.DataFrame:
    """Posterior predictive distribution of an item-level statistic.

    Args:
        idata: InferenceData containing a ``posterior_predictive`` group with
            variable ``y`` shaped like the observed responses.
        responses: Observed responses in the model's coding: a
            (n_persons, n_items) 0/1 matrix for ``prop_correct`` or a 1-D
            vector of 0-based categories for ``category_props``.
        stat: ``prop_correct`` gives per-item proportion correct;
            ``category_props`` gives the proportion of each category.

    Returns:
        One row per item (or category) with columns ``observed``,
        ``ppc_mean``, ``ppc_low``, ``ppc_high`` (94% interval) and
        ``q_observed``, the fraction of predictive draws at or below the
        observed value (values near 0 or 1 signal misfit).
    """
    if "posterior_predictive" not in idata.groups():
        raise ValueError(
            "idata has no posterior_predictive group; run pm.sample_posterior_predictive first"
        )
    draws = idata.posterior_predictive["y"].stack(sample=("chain", "draw"))
    responses = np.asarray(responses)
    if stat == "prop_correct":
        if responses.ndim != 2:
            raise ValueError("prop_correct expects a (n_persons, n_items) matrix")
        sim = draws.mean(dim=draws.dims[0])  # mean over persons -> (item, sample)
        sim_values = sim.transpose(..., "sample").to_numpy()
        observed = responses.mean(axis=0)
        index = [f"item{i}" for i in range(1, responses.shape[1] + 1)]
    elif stat == "category_props":
        if responses.ndim != 1:
            raise ValueError("category_props expects a 1-D vector")
        n_cats = int(max(int(draws.max()), int(responses.max()))) + 1
        arr = draws.transpose(..., "sample").to_numpy()
        arr = arr.reshape(-1, arr.shape[-1])  # (obs, sample)
        sim_values = np.stack([(arr == k).mean(axis=0) for k in range(n_cats)])
        observed = np.array([(responses == k).mean() for k in range(n_cats)])
        index = [f"cat{k}" for k in range(n_cats)]
    else:
        raise ValueError(f"unknown stat {stat!r}")
    table = pd.DataFrame(
        {
            "observed": observed,
            "ppc_mean": sim_values.mean(axis=1),
            "ppc_low": np.quantile(sim_values, 0.03, axis=1),
            "ppc_high": np.quantile(sim_values, 0.97, axis=1),
            "q_observed": (sim_values <= observed[:, None]).mean(axis=1),
        },
        index=index,
    )
    return table

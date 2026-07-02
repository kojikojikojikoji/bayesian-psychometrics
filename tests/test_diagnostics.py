"""Unit tests for psychmet.diagnostics (TC-5 and ppc_item_stat)."""

from __future__ import annotations

import warnings

import arviz as az
import numpy as np
import pytest

from psychmet.diagnostics import ConvergenceWarning, check_convergence, ppc_item_stat


def _idata_with_rhat_problem() -> az.InferenceData:
    rng = np.random.default_rng(0)
    good = rng.normal(0.0, 1.0, size=(2, 200))
    bad = np.stack([rng.normal(0.0, 1.0, 200), rng.normal(5.0, 1.0, 200)])
    return az.from_dict(posterior={"good": good, "bad": bad})


def test_check_convergence_flags_bad_rhat():
    idata = _idata_with_rhat_problem()
    with pytest.warns(ConvergenceWarning):
        table = check_convergence(idata)
    assert table.loc["bad", "flag"] == "FAIL"
    assert table.loc["bad", "r_hat"] > 1.05
    assert set(table.columns) == {"mean", "sd", "r_hat", "ess_bulk", "ess_tail", "flag"}


def test_check_convergence_clean_posterior_is_silent():
    rng = np.random.default_rng(1)
    idata = az.from_dict(posterior={"x": rng.normal(size=(4, 500))})
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        table = check_convergence(idata)
    assert (table["flag"] == "").all()
    assert table.attrs["divergences"] == 0


def test_check_convergence_counts_divergences():
    rng = np.random.default_rng(2)
    diverging = np.zeros((4, 500), dtype=bool)
    diverging[0, :3] = True
    idata = az.from_dict(
        posterior={"x": rng.normal(size=(4, 500))},
        sample_stats={"diverging": diverging},
    )
    with pytest.warns(ConvergenceWarning, match="3 divergent"):
        table = check_convergence(idata)
    assert table.attrs["divergences"] == 3


def test_ppc_item_stat_prop_correct():
    rng = np.random.default_rng(3)
    responses = rng.binomial(1, 0.7, size=(50, 4))
    ppc = rng.binomial(1, 0.7, size=(2, 100, 50, 4))
    idata = az.from_dict(posterior_predictive={"y": ppc})
    table = ppc_item_stat(idata, responses, stat="prop_correct")
    assert list(table.index) == ["item1", "item2", "item3", "item4"]
    assert np.allclose(table["observed"], responses.mean(axis=0))
    assert (table["ppc_low"] <= table["ppc_high"]).all()
    assert table["q_observed"].between(0, 1).all()


def test_ppc_item_stat_category_props():
    rng = np.random.default_rng(4)
    responses = rng.integers(0, 5, size=120)
    ppc = rng.integers(0, 5, size=(2, 100, 120))
    idata = az.from_dict(posterior_predictive={"y": ppc})
    table = ppc_item_stat(idata, responses, stat="category_props")
    assert list(table.index) == [f"cat{k}" for k in range(5)]
    assert np.allclose(table["observed"].sum(), 1.0)
    assert np.allclose(table["ppc_mean"].sum(), 1.0, atol=1e-6)


def test_ppc_item_stat_requires_ppc_group():
    idata = az.from_dict(posterior={"x": np.zeros((2, 10))})
    with pytest.raises(ValueError, match="posterior_predictive"):
        ppc_item_stat(idata, np.zeros((5, 2)), stat="prop_correct")

"""Smoke tests for psychmet.plotting (TC-6)."""

from __future__ import annotations

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pytest

from psychmet.plotting import (
    apply_style,
    binned_proportions,
    information_curves,
    plot_category_curves,
    plot_icc_grid,
    plot_item_information,
)

N_PERSONS, N_ITEMS, N_CATS = 40, 5, 5


@pytest.fixture(autouse=True)
def _style_and_close():
    apply_style()
    yield
    plt.close("all")


def _fake_idata(model: str) -> az.InferenceData:
    rng = np.random.default_rng(0)
    posterior = {
        "theta": rng.normal(size=(2, 50, N_PERSONS)),
        "a": rng.lognormal(0.0, 0.2, size=(2, 50, N_ITEMS)),
        "b": rng.normal(size=(2, 50, N_ITEMS)),
    }
    if model == "grm":
        base = np.linspace(-1.5, 1.5, N_CATS - 1)
        jitter = rng.normal(0.0, 0.05, size=(2, 50, N_ITEMS, N_CATS - 1))
        posterior["cutpoints"] = np.sort(base + jitter, axis=-1)
    return az.from_dict(posterior=posterior)


def test_apply_style_sets_rcparams():
    assert plt.rcParams["axes.grid"] is True
    assert plt.rcParams["font.size"] >= 11


def test_binned_proportions_shapes():
    rng = np.random.default_rng(1)
    theta_hat = rng.normal(size=N_PERSONS)
    responses = rng.binomial(1, 0.6, size=(N_PERSONS, N_ITEMS))
    centers, props = binned_proportions(theta_hat, responses, n_bins=5)
    assert centers.shape == (5,)
    assert props.shape == (5, N_ITEMS)
    assert np.all((props >= 0) & (props <= 1))


def test_plot_icc_grid_returns_labeled_figure():
    rng = np.random.default_rng(2)
    responses = rng.binomial(1, 0.6, size=(N_PERSONS, N_ITEMS))
    fig = plot_icc_grid(_fake_idata("1pl"), responses, model="1pl")
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(axes) >= N_ITEMS
    assert any(ax.get_xlabel() for ax in axes)
    assert any(ax.get_ylabel() for ax in axes)


def test_plot_icc_grid_with_comparison():
    rng = np.random.default_rng(3)
    responses = rng.binomial(1, 0.6, size=(N_PERSONS, N_ITEMS))
    fig = plot_icc_grid(
        _fake_idata("2pl"), responses, model="2pl", compare_idata=_fake_idata("1pl")
    )
    assert len(fig.axes) >= N_ITEMS


@pytest.mark.parametrize("model", ["2pl", "grm"])
def test_information_curves_positive(model):
    grid, info = information_curves(_fake_idata(model), model=model)
    assert info.shape == (N_ITEMS, grid.size)
    assert (info >= 0).all()


@pytest.mark.parametrize("model", ["2pl", "grm"])
def test_plot_item_information_labeled(model):
    fig = plot_item_information(_fake_idata(model), model=model)
    ax = fig.axes[0]
    assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()


def test_plot_category_curves_labeled():
    fig = plot_category_curves(_fake_idata("grm"), item=0)
    ax = fig.axes[0]
    assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    assert len(ax.lines) == N_CATS

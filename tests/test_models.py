"""Unit tests for psychmet.models (TC-4): builders compile and logp is finite."""

from __future__ import annotations

import numpy as np
import pymc as pm
import pytest

from psychmet.data import simulate_irt, simulate_likert_reversal
from psychmet.models import build_1pl, build_2pl, build_grm, build_ordered_probit


def _finite_logp(model: pm.Model) -> float:
    logp = model.compile_logp()(model.initial_point())
    assert np.isfinite(logp)
    return float(logp)


def test_build_1pl_structure():
    sim = simulate_irt("1pl", n_persons=20, n_items=3, seed=0)
    model = build_1pl(sim.responses)
    assert set(model.coords) >= {"person", "item"}
    names = {rv.name for rv in model.free_RVs}
    assert names == {"theta", "b"}
    _finite_logp(model)


def test_build_2pl_structure():
    sim = simulate_irt("2pl", n_persons=20, n_items=3, seed=1)
    model = build_2pl(sim.responses)
    names = {rv.name for rv in model.free_RVs}
    assert names == {"theta", "a", "b"}
    _finite_logp(model)


def test_build_grm_structure():
    sim = simulate_irt("grm", n_persons=20, n_items=3, n_cats=5, seed=2)
    model = build_grm(sim.responses, n_cats=5)
    names = {rv.name for rv in model.free_RVs}
    assert names == {"theta", "a", "cutpoints"}
    assert list(model.coords["cutpoint"]) == [1, 2, 3, 4]
    _finite_logp(model)


def test_build_grm_rejects_bad_coding():
    responses = np.ones((5, 2), dtype=int) * 5  # 5 is out of range for K=5
    with pytest.raises(ValueError, match="0..n_cats-1"):
        build_grm(responses, n_cats=5)


def test_build_ordered_probit_structure():
    df, _ = simulate_likert_reversal(n_per_group=15, seed=4)
    y = df["y"].to_numpy()
    group_idx = (df["group"] == "B").to_numpy().astype(int)
    model = build_ordered_probit(y, group_idx, n_cats=5)
    names = {rv.name for rv in model.free_RVs}
    # Interior cutpoints are deterministic Dirichlet fractions of the fixed
    # endpoint interval, so the free RV is the gap vector.
    assert names == {"mu", "sigma", "kappa_gap"}
    assert "cutpoints" in [v.name for v in model.deterministics]
    _finite_logp(model)
    # The extreme thresholds are fixed at 1.5 and K - 0.5. (The ordered
    # transform constrains the posterior geometry, not prior draws, so only
    # the fixed endpoints are checked here.)
    cutpoints = pm.draw(model["cutpoints"], random_seed=1)
    assert cutpoints[0] == pytest.approx(1.5)
    assert cutpoints[-1] == pytest.approx(4.5)


def test_build_ordered_probit_equal_sigma():
    df, _ = simulate_likert_reversal(n_per_group=15, seed=5)
    y = df["y"].to_numpy()
    group_idx = (df["group"] == "B").to_numpy().astype(int)
    model = build_ordered_probit(y, group_idx, n_cats=5, equal_sigma=True)
    sigma = model["sigma"]
    assert sigma.ndim == 0  # single shared scale
    _finite_logp(model)


def test_build_ordered_probit_validates_input():
    y = np.array([0, 1, 2])  # 0 is out of range: scores are 1..n_cats
    with pytest.raises(ValueError, match="1..n_cats"):
        build_ordered_probit(y, np.zeros(3, dtype=int), n_cats=5)

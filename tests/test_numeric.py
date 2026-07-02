"""Numerical validation against known results (TC-9 to TC-12).

These tests run MCMC and take several minutes; they are excluded from a
plain ``pytest`` run and selected with ``pytest -m numeric``. Settings match
the CI notebook settings (draws=500, tune=500, chains=2).
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pymc as pm
import pytest
from scipy.stats import pearsonr, spearmanr, ttest_ind

from psychmet.data import load_lsat, simulate_irt, simulate_likert_reversal
from psychmet.models import build_1pl, build_2pl, build_grm, build_ordered_probit

pytestmark = pytest.mark.numeric

SETTINGS = dict(draws=500, tune=500, chains=2, target_accept=0.9, progressbar=False)


def _sample(model: pm.Model, seed: int, **overrides) -> az.InferenceData:
    settings = {**SETTINGS, **overrides}
    with model:
        return pm.sample(random_seed=seed, **settings)


def test_tc9_2pl_matches_ltm_signs_and_order():
    """LSAT 2PL: signs and difficulty order agree with the published ltm fit.

    Reference (Rizopoulos 2006, ltm, ``ltm(LSAT ~ z1)``): difficulties are
    all negative, ordered item3 > item2 > item4 > item5 > item1 (hardest
    first), discriminations all positive. Point estimates differ (MLE vs
    Bayesian posterior mean), so only signs and order are compared.
    """
    responses = load_lsat().to_numpy()
    idata = _sample(build_2pl(responses), seed=20260702)
    b = idata.posterior["b"].mean(("chain", "draw")).to_numpy()
    a = idata.posterior["a"].mean(("chain", "draw")).to_numpy()
    assert (b < 0).all(), f"expected all difficulties negative, got {b}"
    # Hardest to easiest: item3, item2, item4, item5, item1 (0-based below).
    assert list(np.argsort(-b)) == [2, 1, 3, 4, 0], f"difficulty order off: {b}"
    assert (a > 0).all(), f"expected all discriminations positive, got {a}"


def test_tc10_1pl_recovers_truth():
    """1PL truth recovery on simulated data.

    The requirement sheet proposed corr(theta_true, theta_hat) >= 0.85, but
    ten Rasch items cannot measure theta that well for any seed: the Fisher
    information of ten a=1 items caps the EAP posterior variance near 0.3,
    which caps the correlation near sqrt(0.7) = 0.83 (a quadrature scan over
    16 seeds gave 0.77-0.83). The bound used here is 0.80, which sits below
    the ceiling but far above what a broken model produces; the difficulty
    RMSE and HDI-coverage criteria are unchanged.
    """
    sim = simulate_irt("1pl", n_persons=500, n_items=10, seed=20260703)
    idata = _sample(build_1pl(sim.responses), seed=20260703)
    theta_hat = idata.posterior["theta"].mean(("chain", "draw")).to_numpy()
    corr = pearsonr(sim.theta, theta_hat).statistic
    assert corr >= 0.80, f"theta correlation {corr:.3f} below 0.80"
    b_hat = idata.posterior["b"].mean(("chain", "draw")).to_numpy()
    rmse = float(np.sqrt(np.mean((b_hat - sim.b) ** 2)))
    assert rmse <= 0.3, f"difficulty RMSE {rmse:.3f} above 0.3"
    hdi = az.hdi(idata, var_names=["b"], hdi_prob=0.94)["b"].to_numpy()
    covered = int(((hdi[:, 0] <= sim.b) & (sim.b <= hdi[:, 1])).sum())
    assert covered >= 8, f"94% HDI covers only {covered}/10 true difficulties"


def test_tc11_grm_recovers_truth():
    sim = simulate_irt("grm", n_persons=500, n_items=10, n_cats=5, seed=20260700)
    idata = _sample(build_grm(sim.responses, n_cats=5), seed=20260700)
    theta_hat = idata.posterior["theta"].mean(("chain", "draw")).to_numpy()
    corr = pearsonr(sim.theta, theta_hat).statistic
    assert corr >= 0.85, f"theta correlation {corr:.3f} below 0.85"
    a_hat = idata.posterior["a"].mean(("chain", "draw")).to_numpy()
    rank_corr = spearmanr(sim.a, a_hat).statistic
    assert rank_corr >= 0.8, f"discrimination rank correlation {rank_corr:.3f} below 0.8"
    kappa_hat = idata.posterior["cutpoints"].mean(("chain", "draw")).to_numpy()
    rmse = float(np.sqrt(np.mean((kappa_hat - sim.cutpoints) ** 2)))
    assert rmse <= 0.4, f"threshold RMSE {rmse:.3f} above 0.4"


def test_tc12_sign_reversal():
    """The observed means and the t-test get the sign wrong; the model does not."""
    df, truth = simulate_likert_reversal(n_per_group=300, seed=20260705)
    scores_a = df.loc[df["group"] == "A", "y"].to_numpy()
    scores_b = df.loc[df["group"] == "B", "y"].to_numpy()
    assert truth["mu_a"] < truth["mu_b"]  # the latent truth orders A < B
    # (a) Sample means order A > B (wrong sign).
    assert scores_a.mean() > scores_b.mean()
    # (b) Welch's t-test points the same wrong way.
    welch = ttest_ind(scores_a, scores_b, equal_var=False)
    assert welch.statistic > 0
    # (c) The ordered probit recovers the true sign with high probability.
    group_idx = (df["group"] == "B").to_numpy().astype(int)
    model = build_ordered_probit(df["y"].to_numpy(), group_idx, n_cats=5)
    idata = _sample(model, seed=20260705)
    mu = idata.posterior["mu"]
    p_b_gt_a = float((mu.sel(group=1) > mu.sel(group=0)).mean())
    assert p_b_gt_a >= 0.95, f"P(mu_B > mu_A | data) = {p_b_gt_a:.3f} below 0.95"

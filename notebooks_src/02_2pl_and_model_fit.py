# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The 2PL model and model fit: does the LSAT data want item discriminations?
#
# 日本語要約: 1PL の「全項目の識別力が等しい」仮定を緩めた 2PL モデルを LSAT データに
# 当て、LogNormal 事前分布で反転の不定性を潰す方法を説明する。推定した難易度の符号と
# 大小関係が R の ltm パッケージの公表値と一致することを確認し、事後予測チェックで
# 項目適合を見たうえで、WAIC/LOO により 1PL と比較する。LOO の差は標準誤差より
# 小さく、「差が小さいときは単純なモデルを選ぶ」という判断を実演する。

# %% [markdown]
# **What this notebook shows**
#
# - The 2PL likelihood and why a positivity constraint (LogNormal prior on the
#   discrimination) removes the reflection indeterminacy.
# - Fits of both the Rasch and the 2PL model to the LSAT data, with full
#   convergence diagnostics.
# - A sign-and-order check against the published `ltm` estimates
#   (Rizopoulos 2006).
# - Posterior predictive checks of per-item proportions correct.
# - A LOO comparison whose honest reading is: the extra parameters buy
#   nothing here.

# %%
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm

from psychmet.data import REPO_ROOT, load_lsat
from psychmet.diagnostics import check_convergence, ppc_item_stat
from psychmet.models import build_1pl, build_2pl, sample_settings
from psychmet.plotting import PALETTE, apply_style, plot_icc_grid

apply_style()
SEED = 20260712
settings = sample_settings(seed=SEED)
print(f"sampler settings: {settings}")

# %%
lsat = load_lsat()
responses = lsat.to_numpy()
lsat.mean().round(3)

# %% [markdown]
# ## 1. From 1PL to 2PL
#
# The Rasch model forces every item to discriminate equally: one unit of
# ability buys the same change in log-odds on every item. The 2PL adds a
# per-item slope $a_i$:
#
# $$P(y_{pi} = 1) = \mathrm{logit}^{-1}\bigl(a_i(\theta_p - b_i)\bigr).$$
#
# The slope introduces a new indeterminacy on top of location and scale:
# flipping the sign of every $a_i$ and every $\theta_p$ leaves the likelihood
# unchanged (a test that measures "ability" is indistinguishable from one
# that measures "inability" with reversed items). The fix used here is a
# positivity constraint through the prior
#
# $$a_i \sim \mathrm{LogNormal}(0, 0.5),$$
#
# which keeps every discrimination positive and so picks one of the two
# mirror-image solutions. Location and scale are fixed as in notebook 01 by
# $\theta_p \sim \mathrm{Normal}(0,1)$; difficulties keep their
# $\mathrm{Normal}(0, 2.5)$ prior.

# %%
model_1pl = build_1pl(responses)
model_2pl = build_2pl(responses)
with model_1pl:
    idata_1pl = pm.sample(**settings, idata_kwargs={"log_likelihood": True})
with model_2pl:
    idata_2pl = pm.sample(**settings, idata_kwargs={"log_likelihood": True})

# %%
convergence_1pl = check_convergence(idata_1pl)
convergence_2pl = check_convergence(idata_2pl)
print(
    f"1PL divergences: {convergence_1pl.attrs['divergences']}, "
    f"2PL divergences: {convergence_2pl.attrs['divergences']}"
)
convergence_2pl.sort_values("r_hat", ascending=False).head(8)

# %%
for table in (convergence_1pl, convergence_2pl):
    assert (table["flag"] == "").all(), "convergence thresholds violated"
    assert table.attrs["divergences"] == 0, "divergent transitions occurred"
print("both fits pass R-hat < 1.01 and bulk ESS > 400, no divergences")

# %% [markdown]
# ## 2. Item characteristic curves: 2PL against Rasch
#
# The grid below is the headline figure of this repository. Each panel shows
# one item: the 2PL posterior mean curve (solid, with a 50% band), the Rasch
# curve (dashed), and the observed proportion correct within quintile bins of
# the estimated ability. The two models disagree mainly in slope, and both
# pass through the binned observations.

# %%
# F2-1: ICC grid (the README figure).
fig = plot_icc_grid(idata_2pl, responses, model="2pl", compare_idata=idata_1pl)
fig.suptitle(
    "The 2PL curves differ from Rasch mainly in slope, "
    "and both track the binned observed proportions",
    y=1.02,
)
fig.savefig(REPO_ROOT / "assets" / "icc_grid.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## 3. Checking against the published `ltm` estimates
#
# Rizopoulos (2006) fits the same data with marginal maximum likelihood
# (`ltm(LSAT ~ z1)`) and reports difficulties of about
# (-3.36, -1.37, -0.28, -1.87, -3.12) and discriminations of about
# (0.83, 0.72, 0.89, 0.69, 0.66). Point estimates are not comparable
# one-to-one (MLE versus Bayesian posterior mean under a shrinkage prior), so
# the check below compares what is comparable: every difficulty is negative,
# their order matches (item 3 hardest, then 2, 4, 5, and item 1 easiest), and
# every discrimination is positive.

# %%
a_mean = idata_2pl.posterior["a"].mean(("chain", "draw")).to_numpy()
b_mean = idata_2pl.posterior["b"].mean(("chain", "draw")).to_numpy()
print("posterior mean a:", a_mean.round(2))
print("posterior mean b:", b_mean.round(2))
assert (b_mean < 0).all(), "expected all difficulties negative, as in ltm"
assert list(np.argsort(-b_mean)) == [2, 1, 3, 4, 0], "difficulty order differs from ltm"
assert (a_mean > 0).all(), "expected all discriminations positive, as in ltm"
print("sign and order agree with the published ltm fit")

# %%
# F2-2: forest plot of the discriminations.
axes = az.plot_forest(
    idata_2pl, var_names=["a"], hdi_prob=0.94, combined=True, figsize=(7, 3)
)
axes[0].axvline(1.0, color="#999999", linewidth=1, linestyle=":")
axes[0].set_xlabel("discrimination a")
axes[0].set_title("All five discrimination intervals overlap: the slopes are weakly identified")
plt.tight_layout()

# %% [markdown]
# ## 4. Posterior predictive check: per-item proportion correct
#
# For each item, the histogram shows the proportion correct in data simulated
# from the 2PL posterior; the vertical line is the observed value. An observed
# value in the far tail of its predictive distribution would signal item
# misfit. Here every observed proportion sits comfortably inside its
# predictive distribution.

# %%
with model_2pl:
    idata_2pl.extend(pm.sample_posterior_predictive(idata_2pl, random_seed=SEED))
ppc_table = ppc_item_stat(idata_2pl, responses, stat="prop_correct")
ppc_table.round(3)

# %%
# F2-3: posterior predictive histograms per item.
ppc_props = (
    idata_2pl.posterior_predictive["y"]
    .mean("person")
    .stack(sample=("chain", "draw"))
    .to_numpy()
)  # (item, sample)
observed_props = responses.mean(axis=0)
fig, axes = plt.subplots(1, 5, figsize=(14, 2.8), sharey=True)
for i, ax in enumerate(axes):
    ax.hist(ppc_props[i], bins=30, color=PALETTE[0], alpha=0.8)
    ax.axvline(observed_props[i], color=PALETTE[1], linewidth=2)
    ax.set_title(f"item {i + 1}")
    ax.set_xlabel("prop. correct")
axes[0].set_ylabel("predictive draws")
fig.suptitle("Observed proportions (orange) sit inside their posterior predictive distributions")
fig.tight_layout()

# %%
assert ppc_table["q_observed"].between(0.03, 0.97).all(), "posterior predictive misfit"
print("every observed proportion sits inside the central 94% of its predictive distribution")

# %% [markdown]
# ## 5. Model comparison: LOO
#
# Pointwise expected log predictive density, estimated by Pareto-smoothed
# importance sampling LOO. The question is not "which number is bigger" but
# "is the difference larger than its uncertainty".

# %%
comparison = az.compare({"Rasch (1PL)": idata_1pl, "2PL": idata_2pl}, ic="loo")
comparison.round(2)

# %%
# F2-4: LOO comparison plot.
ax = az.plot_compare(comparison, figsize=(7, 2.5))
ax.set_title("The LOO difference between 1PL and 2PL is smaller than its standard error")
plt.tight_layout()

# %%
elpd_diff = float(comparison["elpd_diff"].iloc[1])
diff_se = float(comparison["dse"].iloc[1])
print(f"elpd difference: {elpd_diff:.2f}, SE of the difference: {diff_se:.2f}")
assert abs(elpd_diff) < diff_se, "expected the LOO difference to be within one SE"

# %% [markdown]
# ## 6. Conclusion
#
# The 2PL fits the LSAT data no better than the Rasch model in any practical
# sense: the LOO difference is smaller than its standard error. With five easy
# items answered by a single cohort, the discrimination parameters are weakly
# identified, and the simpler model is the honest choice.

# %% [markdown]
# ## Limitations
#
# - Five easy items give little leverage on discriminations; the wide,
#   overlapping intervals in F2-2 are a property of this data, not of the 2PL
#   in general. Longer or more heterogeneous tests routinely do reward the
#   2PL.
# - LOO here treats each person-item response as one observation; leaving out
#   whole examinees would ask a different (harder) prediction question.
# - No guessing parameter (3PL) was considered; with multiple-choice items a
#   floor above zero is plausible but not estimable from five items.
#
# ## References
#
# - Bock, R. D. & Lieberman, M. (1970). Fitting a response model for n
#   dichotomously scored items. Psychometrika, 35(2), 179-197.
# - Rizopoulos, D. (2006). ltm: An R package for latent variable modeling and
#   item response theory analyses. Journal of Statistical Software, 17(5).
# - Vehtari, A., Gelman, A. & Gabry, J. (2017). Practical Bayesian model
#   evaluation using leave-one-out cross-validation and WAIC. Statistics and
#   Computing, 27, 1413-1432.

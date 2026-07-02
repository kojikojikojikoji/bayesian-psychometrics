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
# # IRT basics: the Rasch (1PL) model in PyMC, on the classic LSAT data
#
# 日本語要約: Bock & Lieberman (1970) の頻度表から再構成した LSAT 5 項目・1,000 人の
# 二値データに、Rasch (1PL) モデルを PyMC で当てる。正答率の比較が受検者集団に
# 依存する問題を確認したうえで、IRT 特有の識別性の不定性（位置・尺度）を
# θ ~ N(0,1) の事前分布で固定する方式を数式で説明し、項目特性曲線と難易度の
# 事後分布を得る。能力推定値は素点合計の単調関数であり、モデルの価値は順位づけ
# ではなく「項目の難易度尺度」と「一人ひとりの較正された不確実性」にあることを示す。

# %% [markdown]
# **What this notebook shows**
#
# - The LSAT data (1,000 examinees, 5 binary items), reconstructed from the
#   frequency table published in Bock & Lieberman (1970) rather than extracted
#   from a GPL-licensed R package.
# - Why per-item proportions correct are not difficulties: they depend on who
#   took the test.
# - The Rasch (1PL) likelihood, its location and scale indeterminacy, and two
#   ways to pin it down; this repository fixes theta ~ Normal(0, 1).
# - A PyMC fit with full convergence diagnostics (R-hat, ESS, divergences).
# - Item characteristic curves, a difficulty forest plot, and the exact
#   monotone relationship between the ability estimate and the raw sum score.

# %%
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm

from psychmet.data import load_lsat
from psychmet.diagnostics import check_convergence
from psychmet.models import build_1pl, sample_settings
from psychmet.plotting import PALETTE, THETA_GRID, apply_style, icc_draws

apply_style()
SEED = 20260711
settings = sample_settings(seed=SEED)
print(f"sampler settings: {settings}")

# %% [markdown]
# ## 1. Data: five items, one thousand examinees
#
# The five items come from section 6 of the Law School Admission Test, as
# analyzed by Bock & Lieberman (1970). The paper publishes the frequency of
# each of the 32 possible response patterns; `psychmet.data` expands that
# table into a 1,000 x 5 response matrix (1 = correct). The reconstruction is
# committed as `data/sample/lsat.csv`, so this notebook needs no download.

# %%
lsat = load_lsat()
responses = lsat.to_numpy()
prop_correct = lsat.mean()
lsat.head()

# %%
# F1-1: proportion correct per item.
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(prop_correct.index[::-1], prop_correct.to_numpy()[::-1], color=PALETTE[0])
for i, value in enumerate(prop_correct.to_numpy()[::-1]):
    ax.text(value + 0.01, i, f"{value:.2f}", va="center")
ax.set_xlim(0, 1.05)
ax.set_xlabel("proportion correct")
ax.set_title("All five LSAT items are answered correctly by 55-92% of examinees")
fig.tight_layout()

# %% [markdown]
# ## 2. Why proportions correct are not difficulties
#
# The proportion correct of an item mixes two things: how hard the item is and
# how able the people who answered it are. Give the same five items to a
# stronger cohort and every proportion rises; the items did not get easier.
# Item response theory separates the two by modeling the probability of a
# correct answer as a function of a person parameter (ability
# $\theta_p$) and an item parameter (difficulty $b_i$) on a shared scale.

# %% [markdown]
# ## 3. The Rasch model and its identification problem
#
# The Rasch (one-parameter logistic, 1PL) model is
#
# $$P(y_{pi} = 1) = \mathrm{logit}^{-1}(\theta_p - b_i).$$
#
# The likelihood only depends on differences $\theta_p - b_i$, so it is
# invariant under two transformations:
#
# - **Location**: adding a constant $c$ to every $\theta_p$ and every $b_i$
#   changes nothing.
# - **Scale**: in the 2PL extension (notebook 02), multiplying all abilities
#   and difficulties by $s$ while dividing all discriminations by $s$ changes
#   nothing either.
#
# Two standard ways to remove the indeterminacy:
#
# 1. **Fix the ability distribution**: $\theta_p \sim \mathrm{Normal}(0, 1)$.
#    The prior anchors both the origin and the unit of the scale.
# 2. **Constrain the item parameters**: $\sum_i b_i = 0$ (and fix one
#    discrimination or their product in the 2PL), leaving the ability
#    distribution free.
#
# This repository uses option 1 everywhere. It is simpler to implement, it
# makes every model in this series identical in structure, and the posterior
# of $b_i$ can be read directly as a difficulty on the logit scale of a
# standard-normal population: $b_i$ is the ability at which the odds of a
# correct answer are even. The reflection indeterminacy (flipping the sign of
# all abilities and discriminations) does not arise in the 1PL because the
# slope is fixed at +1; notebook 02 handles it for the 2PL. Priors:
#
# $$\theta_p \sim \mathrm{Normal}(0, 1), \qquad b_i \sim \mathrm{Normal}(0, 2.5).$$

# %%
model = build_1pl(responses)
model

# %%
with model:
    idata = pm.sample(**settings)

# %% [markdown]
# ## 4. Convergence diagnostics
#
# Nothing downstream is worth reading unless the sampler converged. The check
# below requires R-hat < 1.01 and bulk ESS > 400 for every parameter, and
# zero divergent transitions. `theta` has 1,000 entries, so the table shows
# the worst offenders first.

# %%
convergence = check_convergence(idata)
print(f"divergences: {convergence.attrs['divergences']}")
convergence.sort_values("r_hat", ascending=False).head(10)

# %%
assert (convergence["flag"] == "").all(), "convergence thresholds violated"
assert convergence.attrs["divergences"] == 0, "divergent transitions occurred"
print("all parameters pass R-hat < 1.01 and bulk ESS > 400, no divergences")

# %% [markdown]
# ## 5. Item characteristic curves
#
# The item characteristic curve (ICC) of item $i$ is
# $P(y = 1 \mid \theta) = \mathrm{logit}^{-1}(\theta - b_i)$: the probability
# of a correct answer as a function of ability. Under the Rasch model all five
# curves are parallel shifts of the same S-shape; only their location
# (the difficulty) differs. Bands are 50% posterior intervals.

# %%
# F1-2: all five ICCs on one axes.
curves = icc_draws(idata, "1pl")
curve_mean = curves.mean(axis=0)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for i in range(curves.shape[1]):
    color = PALETTE[i % len(PALETTE)]
    low, high = np.quantile(curves[:, i, :], [0.25, 0.75], axis=0)
    ax.fill_between(THETA_GRID, low, high, color=color, alpha=0.2, linewidth=0)
    ax.plot(THETA_GRID, curve_mean[i], color=color, label=f"item {i + 1}")
ax.set_xlabel("ability theta")
ax.set_ylabel("P(correct)")
ax.set_title("Five parallel Rasch curves: the items differ only in difficulty")
ax.legend(frameon=False)
fig.tight_layout()

# %% [markdown]
# ## 6. Difficulty estimates
#
# All five posterior means are negative: for a standard-normal population
# every item is on the easy side (the even-odds ability sits below the
# population mean). Item 3 is the hardest, item 1 the easiest.

# %%
# F1-3: forest plot of the difficulties.
axes = az.plot_forest(idata, var_names=["b"], hdi_prob=0.94, combined=True, figsize=(7, 3))
axes[0].axvline(0.0, color="#999999", linewidth=1, linestyle=":")
axes[0].set_xlabel("difficulty b (logit scale)")
axes[0].set_title("Every LSAT item is easy for this population: all difficulties are negative")
plt.tight_layout()

# %%
b_mean = idata.posterior["b"].mean(("chain", "draw")).to_numpy()
b_summary = az.summary(idata, var_names=["b"], hdi_prob=0.94, round_to=2)
assert (b_mean < 0).all(), "expected all difficulties negative"
assert b_mean.argmax() == 2, "expected item 3 to be the hardest"
assert b_mean.argmin() == 0, "expected item 1 to be the easiest"
b_summary

# %% [markdown]
# ## 7. What the ability estimate adds over the sum score
#
# Under the Rasch model the raw sum score is a sufficient statistic for
# ability: two examinees with the same number of correct answers get the same
# ability posterior, no matter which items they got right. The scatter below
# confirms it. The model therefore does not change anyone's rank; what it adds
# is a difficulty scale for the items and a calibrated uncertainty for each
# examinee (the error bars, widest at the extreme scores).

# %%
# F1-4: ability estimate against the raw sum score.
theta_mean = idata.posterior["theta"].mean(("chain", "draw")).to_numpy()
theta_sd = idata.posterior["theta"].std(("chain", "draw")).to_numpy()
sum_score = responses.sum(axis=1)
jitter = np.random.default_rng(SEED).uniform(-0.12, 0.12, size=sum_score.size)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.errorbar(
    sum_score + jitter,
    theta_mean,
    yerr=theta_sd,
    fmt="o",
    markersize=3,
    color=PALETTE[0],
    ecolor="#bbccdd",
    elinewidth=0.7,
    alpha=0.6,
)
ax.set_xlabel("raw sum score (number of correct answers)")
ax.set_ylabel("posterior mean ability theta")
ax.set_title("The Rasch ability estimate is a monotone function of the raw sum score")
fig.tight_layout()

# %%
means_by_score = [theta_mean[sum_score == s].mean() for s in np.unique(sum_score)]
assert np.all(np.diff(means_by_score) > 0), "ability must increase with the sum score"
{int(s): round(m, 2) for s, m in zip(np.unique(sum_score), means_by_score, strict=True)}

# %% [markdown]
# ## 8. Conclusion
#
# All five LSAT items are easy for this sample: every posterior mean
# difficulty is negative on the logit scale, with item 3 the hardest and
# item 1 the easiest. Under the Rasch model the ability estimate is a monotone
# function of the raw sum score, so for pure ranking the model adds nothing;
# what it adds is a difficulty scale for items and calibrated uncertainty for
# each examinee.

# %% [markdown]
# ## Limitations
#
# - Five items measure ability coarsely: only six distinct sum scores exist,
#   and the posterior SD of theta is large (about 0.7) for everyone.
# - The Rasch assumption of equal discrimination is imposed, not tested here;
#   notebook 02 relaxes it and checks whether the data care.
# - The reconstruction gives the exact published pattern frequencies, but any
#   information beyond the five items (timing, demographics) is unavailable.
# - Difficulties are relative to this 1970 examinee population; the anchoring
#   through theta ~ Normal(0, 1) makes that dependence explicit rather than
#   removing it.
#
# ## References
#
# - Bock, R. D. & Lieberman, M. (1970). Fitting a response model for n
#   dichotomously scored items. Psychometrika, 35(2), 179-197.
# - Fischer, G. H. & Molenaar, I. W. (1995). Rasch Models: Foundations,
#   Recent Developments, and Applications. Springer.
# - Fox, J.-P. (2010). Bayesian Item Response Modeling. Springer.

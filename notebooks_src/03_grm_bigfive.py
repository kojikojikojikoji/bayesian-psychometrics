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
# # The graded response model: ten extraversion items, five answer options
#
# 日本語要約: 5 件法の性格項目を二値化せずに扱う段階反応モデル（GRM）を、IPIP
# Big-Five の外向性 10 項目（1,000 人に無作為抽出）に当てる。カテゴリ反応曲線と
# 項目・テスト情報曲線から「測定精度は θ の位置によって変わる」ことを示し、
# 周辺信頼性を 1 つの数値として算出する。GRM の能力推定値は単純合計とほぼ完全に
# 相関する一方、極端な回答者では事後不確実性が約 5 割増しになることを正直に示す。

# %% [markdown]
# **What this notebook shows**
#
# - The graded response model (GRM): per-item discriminations plus ordered
#   thresholds, fitted to ten 5-point extraversion items.
# - Category response curves for the most and least discriminating items.
# - Item and test information curves, and what they say about where on the
#   trait scale the questionnaire measures well.
# - A single marginal reliability number, and why it hides the growth of
#   uncertainty at the extremes.
# - The near-perfect rank agreement between GRM ability estimates and simple
#   sum scores.

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
from scipy.stats import pearsonr

from psychmet.data import REPO_ROOT, load_bigfive, simulate_irt
from psychmet.diagnostics import check_convergence
from psychmet.models import build_grm, sample_settings
from psychmet.plotting import (
    PALETTE,
    apply_style,
    information_curves,
    plot_category_curves,
    plot_item_information,
)

apply_style()
SEED = 20260713
CI = bool(os.environ.get("CI"))
# 1,000 respondents keep the local run under a few minutes; the full 19k
# sample would take far longer without changing any conclusion below.
N_SAMPLE = 300 if CI else 1000
settings = sample_settings(seed=SEED)
print(f"sampler settings: {settings}, respondents: {N_SAMPLE}")

# %% [markdown]
# ## 1. Data: IPIP Big-Five, extraversion scale
#
# The Open-Source Psychometrics Project distributes about 19,700 responses to
# the 50-item IPIP Big-Five markers. This notebook uses the ten extraversion
# items (E1-E10; five answer options from 1 = disagree to 5 = agree).
# Reverse-worded items (E2, E4, E6, E8, E10, for example "I don't talk a
# lot") are recoded as 6 - x by the loader, so a high value always means more
# extraverted. The data page states no explicit license, so the raw file is
# never committed to this repository; the cell below downloads it on first
# run and falls back to clearly labeled synthetic data if the download fails.

# %%
ITEMS = [f"E{i}" for i in range(1, 11)]
synthetic = False
try:
    bigfive = load_bigfive(subscale="E", n_sample=N_SAMPLE, seed=20260701)
except FileNotFoundError:
    print("BIG5 raw data not found; running the download script.")
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import download_data

    download_data.main()
    try:
        bigfive = load_bigfive(subscale="E", n_sample=N_SAMPLE, seed=20260701)
    except FileNotFoundError:
        print("Download failed; using SYNTHETIC data (results below are illustrative only).")
        synthetic = True
        sim = simulate_irt("grm", n_persons=N_SAMPLE, n_items=10, n_cats=5, seed=20260701)
        import pandas as pd

        bigfive = pd.DataFrame(sim.responses + 1, columns=ITEMS)
        bigfive["engnat"] = 1
        bigfive["gender"] = 0
print(f"synthetic fallback: {synthetic}")
responses = bigfive[ITEMS].to_numpy() - 1  # GRM expects categories 0..4
bigfive[ITEMS].describe().loc[["mean", "std"]].round(2)

# %% [markdown]
# ## 2. Model
#
# The graded response model (Samejima 1969) keeps the 2PL structure but
# replaces the single difficulty with $K - 1 = 4$ ordered thresholds per item:
#
# $$P(y_{pi} \ge k) = \mathrm{logit}^{-1}\bigl(a_i(\theta_p - \kappa_{ik})\bigr),
# \qquad k = 1, \dots, K-1,$$
#
# and the probability of category $k$ is the difference of adjacent cumulative
# probabilities. Identification is exactly as in the binary notebooks:
# $\theta_p \sim \mathrm{Normal}(0,1)$ fixes location and scale,
# $a_i \sim \mathrm{LogNormal}(0, 0.5)$ fixes the reflection. The thresholds
# get a $\mathrm{Normal}(0, 2.5)$ prior with an ordered transform, started at
# equally spaced values.

# %%
model = build_grm(responses, n_cats=5)
with model:
    idata = pm.sample(**settings)

# %%
convergence = check_convergence(idata)
print(f"divergences: {convergence.attrs['divergences']}")
convergence.sort_values("r_hat", ascending=False).head(8)

# %%
assert (convergence["flag"] == "").all(), "convergence thresholds violated"
assert convergence.attrs["divergences"] == 0, "divergent transitions occurred"
print("all parameters pass R-hat < 1.01 and bulk ESS > 400, no divergences")

# %% [markdown]
# ## 3. Category response curves
#
# For one item, the GRM implies a curve per answer option: the probability of
# choosing that option as a function of theta. Discriminating items produce
# sharp, well-separated humps; weak items produce flat, overlapping ones. The
# two panels show the extremes of this data set.

# %%
a_mean = idata.posterior["a"].mean(("chain", "draw")).to_numpy()
strongest = int(a_mean.argmax())
weakest = int(a_mean.argmin())
print(
    f"most discriminating: {ITEMS[strongest]} (a = {a_mean[strongest]:.2f}), "
    f"least discriminating: {ITEMS[weakest]} (a = {a_mean[weakest]:.2f})"
)

# %%
# F3-1: category response curves for the strongest and weakest item.
fig = plot_category_curves(idata, item=strongest)
fig.axes[0].set_title(
    f"{ITEMS[strongest]} (a = {a_mean[strongest]:.1f}): sharp, well-separated categories"
)

# %%
fig = plot_category_curves(idata, item=weakest)
fig.axes[0].set_title(
    f"{ITEMS[weakest]} (a = {a_mean[weakest]:.1f}): flat curves, weak measurement"
)

# %% [markdown]
# ## 4. Item and test information
#
# Fisher information says how much a response narrows the ability posterior
# at each point of the scale. Items measure best near their thresholds; the
# test as a whole (black curve) concentrates its precision in the middle of
# the scale.

# %%
# F3-2: item information curves plus the test information curve.
fig = plot_item_information(idata, model="grm")
fig.axes[0].set_title("Ten items measure unevenly: information peaks mid-scale")

# %% [markdown]
# ## 5. Precision depends on where you are: test information and posterior SD
#
# The per-person posterior SD of theta is the empirical mirror image of the
# test information curve: where information is high the posterior is narrow.
# The single marginal reliability number summarizes the average of this
# picture and hides its shape.

# %%
theta_mean = idata.posterior["theta"].mean(("chain", "draw")).to_numpy()
theta_sd = idata.posterior["theta"].std(("chain", "draw")).to_numpy()
grid, info = information_curves(idata, model="grm")

# F3-3: test information (left axis) and per-person posterior SD (right axis).
fig, ax_info = plt.subplots(figsize=(8, 4.5))
ax_info.plot(grid, info.sum(axis=0), color="#222222", linewidth=2.5)
ax_info.set_xlabel("ability theta")
ax_info.set_ylabel("test information", color="#222222")
ax_sd = ax_info.twinx()
ax_sd.plot(theta_mean, theta_sd, "o", color=PALETTE[1], markersize=3, alpha=0.5)
ax_sd.set_ylabel("posterior SD of theta (one dot per respondent)", color=PALETTE[1])
ax_sd.grid(False)
ax_info.set_title("Measurement error grows by about half for respondents beyond |theta| = 2")
fig.tight_layout()

# %%
center = theta_sd[np.abs(theta_mean) < 0.5]
extreme = theta_sd[np.abs(theta_mean) > 2.0]
ratio = extreme.mean() / center.mean() if extreme.size else np.nan
print(
    f"mean posterior SD near the center: {center.mean():.3f}, "
    f"beyond |theta| = 2: {extreme.mean():.3f} (ratio {ratio:.2f}, n = {extreme.size})"
)

# %%
# Marginal reliability: variance of the point estimates over the variance of
# the point estimates plus the average posterior variance.
marginal_reliability = theta_mean.var() / (theta_mean.var() + (theta_sd**2).mean())
print(f"marginal reliability: {marginal_reliability:.2f}")

# %% [markdown]
# ## 6. GRM scores against simple sum scores
#
# As in the Rasch notebook, the model barely changes anyone's rank: the GRM
# ability estimate and the plain sum of the ten item scores are almost
# perfectly correlated. The honest selling point of the GRM is not a better
# ranking; it is the item-level diagnostics above and a per-person
# uncertainty that widens where the test stops measuring.

# %%
# F3-4: GRM ability estimate against the sum score.
sum_score = bigfive[ITEMS].sum(axis=1).to_numpy()
r_sum = pearsonr(sum_score, theta_mean).statistic
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(sum_score, theta_mean, "o", markersize=3, alpha=0.4, color=PALETTE[0])
ax.set_xlabel("sum of the ten item scores (10-50)")
ax.set_ylabel("posterior mean theta")
ax.set_title(f"GRM scores and sum scores rank people almost identically (r = {r_sum:.3f})")
fig.tight_layout()
print(f"correlation between theta estimates and sum scores: {r_sum:.4f}")

# %% [markdown]
# ## 7. Conclusion
#
# Ten extraversion items measure the trait unevenly: test information peaks
# near the middle of the scale and falls off for extreme respondents, so the
# single marginal reliability figure (0.91 in this run) hides a rise of about
# 50% in posterior uncertainty at the extremes. The GRM ability estimates
# correlate above 0.98 with simple sum scores here; the model earns its keep
# through item-level diagnostics and honest per-person uncertainty, not
# through a different ranking.

# %% [markdown]
# ## Limitations
#
# - The GRM here assumes a single latent dimension; extraversion facets
#   (sociability, assertiveness) are collapsed into one theta.
# - Reverse-keyed items were recoded using the published scoring key; a wrong
#   key would silently distort the scale.
# - Respondents are self-selected visitors of an online personality test, so
#   the theta ~ Normal(0, 1) population is "people who take online tests",
#   not any general population. No substantive claims about extraversion are
#   made from this sample.
# - 1,000 respondents were subsampled for run time; the item parameters are
#   stable at this size but would tighten with the full data.
#
# ## References
#
# - Samejima, F. (1969). Estimation of latent ability using a response
#   pattern of graded scores. Psychometrika Monograph Supplement, 34.
# - Goldberg, L. R. (1992). The development of markers for the Big-Five
#   factor structure. Psychological Assessment, 4(1), 26-42.
# - Open-Source Psychometrics Project. Raw data from online personality
#   tests, openpsychometrics.org/_rawdata/.

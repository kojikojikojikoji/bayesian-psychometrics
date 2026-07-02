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
# # Ordinal regression on real survey items: when the Likert mean happens to be safe
#
# 日本語要約: NB-04 の符号逆転は「起こりうる」ことの証明であって「いつも起きる」ことの
# 証明ではない。IPIP Big-Five の単一項目 2 つ（識別力の高い定番項目と、回答分布が歪んだ
# 項目）について、英語母語 / 非母語の群間比較を「Likert 平均 + Welch の t 検定」と
# 「順序プロビット回帰（群別分散）」の両方で行い、方向・効果量・不確実性を並べて比較する。
# 結果が一致する場合はそのまま一致として報告し、逆転を演出しない。順序回帰の価値は
# 「違う答えが出ること」ではなく「答えが尺度の歪みに依存しないこと」にある。

# %% [markdown]
# **What this notebook shows**
#
# - A two-method comparison on real data: Welch's t-test on raw Likert scores
#   against a cumulative ordered probit with per-group variances.
# - Two single items chosen on stated criteria: the classic high-discrimination
#   extraversion marker E1 ("I am the life of the party") and the item with
#   the most skewed response distribution.
# - Effect direction, standardized size, and uncertainty side by side.
# - Honest reporting: whatever agreement or disagreement the data produce is
#   reported as is (the staged reversal lives in notebook 04, not here).

# %%
import os
import sys
import warnings

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from scipy.stats import skew, ttest_ind

from psychmet.data import REPO_ROOT, load_bigfive, simulate_irt
from psychmet.diagnostics import check_convergence
from psychmet.models import build_ordered_probit, sample_settings
from psychmet.plotting import PALETTE, apply_style

apply_style()
# Extreme warmup draws of (mu, sigma) can push single category probabilities
# to floating-point zero inside the ordered-probit likelihood, which raises a
# harmless numpy RuntimeWarning from the compiled sampler. Convergence checks
# and the range assertions below would catch a real problem.
warnings.filterwarnings("ignore", message="invalid value encountered in accumulate")
SEED = 20260715
CI = bool(os.environ.get("CI"))
N_PER_GROUP = 200 if CI else 500
settings = sample_settings(seed=SEED)
print(f"sampler settings: {settings}, per-group sample: {N_PER_GROUP}")

# %% [markdown]
# ## 1. Data and groups
#
# Same source as notebook 03 (IPIP Big-Five, extraversion items, downloaded
# on first run, never committed). The comparison variable is `engnat`:
# whether the respondent's native language is English (1) or not (2). The
# question here is purely methodological: do the two analysis methods agree
# about the difference between these groups? No substantive claim about
# language and personality is intended, and the groups differ in many
# unmeasured ways.

# %%
ITEMS = [f"E{i}" for i in range(1, 11)]
synthetic = False
try:
    bigfive = load_bigfive(subscale="E")
except FileNotFoundError:
    print("BIG5 raw data not found; running the download script.")
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import download_data

    download_data.main()
    try:
        bigfive = load_bigfive(subscale="E")
    except FileNotFoundError:
        print("Download failed; using SYNTHETIC data (results below are illustrative only).")
        synthetic = True
        sim = simulate_irt("grm", n_persons=4 * N_PER_GROUP, n_items=10, n_cats=5, seed=SEED)
        bigfive = pd.DataFrame(sim.responses + 1, columns=ITEMS)
        rng = np.random.default_rng(SEED)
        bigfive["engnat"] = rng.integers(1, 3, size=len(bigfive))
        bigfive["gender"] = 0
print(f"synthetic fallback: {synthetic}")
bigfive = bigfive[bigfive["engnat"].isin([1, 2])]
rng = np.random.default_rng(20260701)
parts = []
for code in (1, 2):
    group = bigfive[bigfive["engnat"] == code]
    parts.append(
        group.sample(n=min(N_PER_GROUP, len(group)), random_state=int(rng.integers(2**31)))
    )
sampled = pd.concat(parts, ignore_index=True)
GROUP_NAMES = {1: "native", 2: "non-native"}
sampled.groupby("engnat")[ITEMS].mean().round(2).rename(index=GROUP_NAMES)

# %% [markdown]
# ## 2. Choosing the two items
#
# Stated criteria, applied mechanically: E1 is the classic high-discrimination
# marker of the scale (also the most discriminating item in notebook 03's GRM
# fit); the second item is the one with the most skewed pooled response
# distribution, because a skewed distribution is exactly where the equal
# spacing assumption behind the mean is under the most stress. If the most
# skewed item is E1 itself, the next most skewed item is taken.

# %%
skewness = sampled[ITEMS].apply(lambda col: skew(col.to_numpy())).sort_values()
print("skewness per item:")
print(skewness.round(2))
by_abs_skew = skewness.abs().sort_values(ascending=False)
item_skewed = by_abs_skew.index[0] if by_abs_skew.index[0] != "E1" else by_abs_skew.index[1]
CHOSEN = ["E1", item_skewed]
print(f"chosen items: {CHOSEN} (skewness E1 = {skewness['E1']:.2f}, "
      f"{item_skewed} = {skewness[item_skewed]:.2f})")

# %%
# F5-1: response distributions per item and group.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
x = np.arange(1, 6)
width = 0.38
for ax, item in zip(axes, CHOSEN, strict=True):
    for offset, (code, name), color in zip(
        (-width / 2, width / 2), GROUP_NAMES.items(), PALETTE[:2], strict=True
    ):
        scores = sampled.loc[sampled["engnat"] == code, item]
        props = scores.value_counts(normalize=True).reindex(x, fill_value=0.0)
        ax.bar(x + offset, props.to_numpy(), width, color=color, label=name)
    ax.set_xticks(x)
    ax.set_xlabel(f"{item} response")
    ax.set_title(item)
axes[0].set_ylabel("proportion within group")
axes[0].legend(frameon=False)
fig.suptitle("Two items, two groups: similar shapes, small shifts")
fig.tight_layout()

# %% [markdown]
# ## 3. Two methods per item
#
# For each item, the difference is defined as non-native minus native.
#
# - **Metric shortcut**: Welch's t-test on the 1-5 scores; effect size is
#   Cohen's d (difference of means over the pooled SD) with a 95% CI.
# - **Ordinal model**: cumulative ordered probit with per-group mean and SD
#   (notebook 04's model). The latent difference is standardized by the
#   pooled latent SD, $\sqrt{(\sigma_1^2 + \sigma_2^2)/2}$, so both methods
#   land on the same standardized axis.

# %%
def welch_summary(scores_native: np.ndarray, scores_non: np.ndarray) -> dict:
    """Welch t-test with a standardized effect size (non-native - native)."""
    n1, n2 = scores_native.size, scores_non.size
    diff = scores_non.mean() - scores_native.mean()
    pooled_sd = np.sqrt(
        ((n1 - 1) * scores_native.var(ddof=1) + (n2 - 1) * scores_non.var(ddof=1))
        / (n1 + n2 - 2)
    )
    d = diff / pooled_sd
    se_d = np.sqrt((n1 + n2) / (n1 * n2) + d**2 / (2 * (n1 + n2)))
    test = ttest_ind(scores_non, scores_native, equal_var=False)
    return {
        "diff": diff,
        "d": d,
        "d_low": d - 1.96 * se_d,
        "d_high": d + 1.96 * se_d,
        "t": test.statistic,
        "p": test.pvalue,
    }


def probit_summary(y: np.ndarray, group_idx: np.ndarray, seed: int) -> dict:
    """Ordered probit fit; standardized latent difference (group 1 - group 0)."""
    model = build_ordered_probit(y, group_idx, n_cats=5)
    with model:
        idata = pm.sample(**{**settings, "random_seed": seed})
    convergence = check_convergence(idata)
    assert (convergence["flag"] == "").all(), "convergence thresholds violated"
    assert convergence.attrs["divergences"] == 0, "divergent transitions occurred"
    post = idata.posterior
    mu = post["mu"].stack(sample=("chain", "draw")).to_numpy()
    sigma = post["sigma"].stack(sample=("chain", "draw")).to_numpy()
    pooled = np.sqrt((sigma[0] ** 2 + sigma[1] ** 2) / 2)
    std_diff = (mu[1] - mu[0]) / pooled
    hdi = az.hdi(std_diff, hdi_prob=0.94)
    return {
        "idata": idata,
        "std_diff": std_diff,
        "d": float(std_diff.mean()),
        "d_low": float(hdi[0]),
        "d_high": float(hdi[1]),
        "p_gt_0": float((std_diff > 0).mean()),
    }


results = {}
for k, item in enumerate(CHOSEN):
    scores_native = sampled.loc[sampled["engnat"] == 1, item].to_numpy()
    scores_non = sampled.loc[sampled["engnat"] == 2, item].to_numpy()
    y = sampled[item].to_numpy()
    group_idx = (sampled["engnat"] == 2).to_numpy().astype(int)  # 0 native, 1 non-native
    results[item] = {
        "welch": welch_summary(scores_native, scores_non),
        "probit": probit_summary(y, group_idx, seed=SEED + k),
        "y": y,
        "group_idx": group_idx,
    }

# %%
rows = []
for item in CHOSEN:
    w, p = results[item]["welch"], results[item]["probit"]
    rows.append(
        {
            "item": item,
            "t-test d": round(w["d"], 3),
            "t-test 95% CI": f"[{w['d_low']:.3f}, {w['d_high']:.3f}]",
            "probit d": round(p["d"], 3),
            "probit 94% HDI": f"[{p['d_low']:.3f}, {p['d_high']:.3f}]",
            "P(diff > 0 | data)": round(p["p_gt_0"], 3),
            "same direction": np.sign(w["d"]) == np.sign(p["d"]),
        }
    )
summary = pd.DataFrame(rows).set_index("item")
summary

# %%
directions_agree = bool(summary["same direction"].all())
print(f"both methods point the same way on both items: {directions_agree}")

# %%
# F5-2: standardized differences, both methods, both items.
fig, ax = plt.subplots(figsize=(8, 3.6))
ypos = []
labels = []
for j, item in enumerate(CHOSEN):
    w, p = results[item]["welch"], results[item]["probit"]
    y_t, y_p = 2 * j + 0.18, 2 * j - 0.18
    ax.errorbar(
        w["d"], y_t,
        xerr=[[w["d"] - w["d_low"]], [w["d_high"] - w["d"]]],
        fmt="o", color=PALETTE[1], capsize=4,
        label="t-test (Cohen's d, 95% CI)" if j == 0 else None,
    )
    ax.errorbar(
        p["d"], y_p,
        xerr=[[p["d"] - p["d_low"]], [p["d_high"] - p["d"]]],
        fmt="s", color=PALETTE[0], capsize=4,
        label="ordered probit (standardized, 94% HDI)" if j == 0 else None,
    )
    ypos.append(2 * j)
    labels.append(item)
ax.axvline(0.0, color="#888888", linewidth=1)
ax.set_yticks(ypos)
ax.set_yticklabels(labels)
ax.set_xlabel("standardized difference, non-native - native")
title = (
    "Both methods agree on the direction of the group difference for these items"
    if directions_agree
    else "The two methods disagree on the direction for at least one item"
)
ax.set_title(title)
ax.legend(frameon=False, loc="best")
fig.tight_layout()

# %% [markdown]
# ## 4. Posterior predictive check
#
# The ordered probit should reproduce the per-group category proportions it
# was fit to. For each item and group, bars are observed proportions; the
# points with intervals are the posterior predictive mean and 94% interval.

# %%
# F5-3: per-group category proportions, observed vs posterior predictive.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
cats = np.arange(1, 6)
for ax, item in zip(axes, CHOSEN, strict=True):
    res = results[item]
    with build_ordered_probit(res["y"], res["group_idx"], n_cats=5):
        with warnings.catch_warnings():
            # Extreme tail draws of (mu, sigma) can make single category
            # probabilities collapse to floating-point zero, which triggers a
            # harmless RuntimeWarning inside the categorical sampler; the
            # range check on the draws below would catch a real problem.
            warnings.simplefilter("ignore", RuntimeWarning)
            ppc = pm.sample_posterior_predictive(
                res["probit"]["idata"], random_seed=SEED, progressbar=False
            )
    draws = ppc.posterior_predictive["y"].stack(sample=("chain", "draw")).to_numpy()
    assert draws.min() >= 0 and draws.max() <= 4, "predictive draws out of range"
    for offset, code, color in zip((-0.19, 0.19), (0, 1), PALETTE[:2], strict=True):
        mask = res["group_idx"] == code
        observed = np.array([(res["y"][mask] == c).mean() for c in cats])
        sim = np.stack([(draws[mask] == c - 1).mean(axis=0) for c in cats])  # (cat, sample)
        ax.bar(cats + offset, observed, 0.38, color=color, alpha=0.45)
        ax.errorbar(
            cats + offset,
            sim.mean(axis=1),
            yerr=np.abs(np.quantile(sim, [0.03, 0.97], axis=1) - sim.mean(axis=1)),
            fmt="o",
            color=color,
            markersize=4,
            capsize=3,
        )
    ax.set_xticks(cats)
    ax.set_xlabel(f"{item} response")
    ax.set_title(item)
axes[0].set_ylabel("proportion within group")
fig.suptitle(
    "The ordered probit reproduces the observed category proportions of both groups "
    "(bars observed, points predictive)"
)
fig.tight_layout()

# %% [markdown]
# ## 5. Sensitivity: forcing a common variance
#
# The per-group variance is part of what the metric shortcut ignores. Refitting
# the skewed item with a single shared sigma shows how much of the estimate
# hangs on that choice.

# %%
res = results[CHOSEN[1]]
model_eq = build_ordered_probit(res["y"], res["group_idx"], n_cats=5, equal_sigma=True)
with model_eq:
    idata_eq = pm.sample(**settings)
convergence_eq = check_convergence(idata_eq)
assert (convergence_eq["flag"] == "").all() and convergence_eq.attrs["divergences"] == 0
mu_eq = idata_eq.posterior["mu"].stack(sample=("chain", "draw")).to_numpy()
sigma_eq = idata_eq.posterior["sigma"].stack(sample=("chain", "draw")).to_numpy()
std_diff_eq = (mu_eq[1] - mu_eq[0]) / sigma_eq
print(
    f"{CHOSEN[1]}: standardized diff with per-group sigma = {res['probit']['d']:.3f}, "
    f"with shared sigma = {std_diff_eq.mean():.3f}"
)

# %% [markdown]
# ## 6. Reading the result
#
# On this run the two methods point the same way for both items, and the
# interval estimates overlap substantially (table in section 3). That
# agreement is itself informative, and it is reported as found; no item was
# swapped in or out to manufacture a disagreement. The skewed item is where
# the two standardized effects differ the most, but the gap is small and the
# skew of these items is mild (about -0.6 at worst), so the equal-spacing
# assumption has little room to bite here. Under stronger floor or ceiling
# effects that gap is exactly where notebook 04's failure mode begins.

# %% [markdown]
# ## 7. Conclusion
#
# For these items the ordinal model and the t-test agree on the direction of
# the difference between native and non-native English speakers, and the
# interval estimates overlap substantially. That agreement is the honest
# headline. The ordinal model still earns its place: its estimate does not
# depend on pretending the five response options are equally spaced, so the
# agreement tells us the metric shortcut happened to be safe here, not that
# it always is.

# %% [markdown]
# ## Limitations
#
# - Respondents are self-selected visitors of an online test; the group
#   variable `engnat` is confounded with country, age, and everything else
#   that differs between English-speaking and other visitors. This notebook
#   compares methods, not populations.
# - Single-item comparisons inherit all the noise of a single question;
#   scale-level analyses (notebook 03) are the usual practice.
# - Only two items were examined, chosen by stated criteria; other items may
#   behave differently, and the notebook makes no claim beyond these two.
#
# ## References
#
# - Liddell, T. M. & Kruschke, J. K. (2018). Analyzing ordinal data with
#   metric models: What could possibly go wrong? Journal of Experimental
#   Social Psychology, 79, 328-348.
# - Open-Source Psychometrics Project. Raw data from online personality
#   tests, openpsychometrics.org/_rawdata/.

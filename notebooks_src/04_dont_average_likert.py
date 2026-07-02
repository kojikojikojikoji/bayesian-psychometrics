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
# # Don't average Likert scores: a worked example where the t-test gets the sign wrong
#
# 日本語要約: 「1〜5 の数字だから平均してよい」という前提は、順序カテゴリを距離データと
# して扱う暗黙のモデルである。Liddell & Kruschke (2018) の議論に沿って、潜在正規変数 +
# 閾値という生成モデルから「潜在平均は A < B なのに観測スコアの標本平均は A > B」となる
# 合成データを作り、t 検定が符号を確信を持って誤る一方、累積順序プロビット回帰は正しい
# 符号を回復することを示す。逆転は分散不均一 × 床効果（閾値の非対称）で生じる。

# %% [markdown]
# **What this notebook shows**
#
# - The hidden assumption behind averaging Likert scores: equal spacing of the
#   response options.
# - A latent-normal-plus-thresholds generative model, drawn explicitly.
# - Synthetic data where the group with the *lower* latent mean has the
#   *higher* observed mean score (variance heterogeneity times a floor
#   effect).
# - Welch's t-test on the scores confidently reporting the wrong sign.
# - A cumulative ordered probit model (extreme thresholds fixed at the score
#   ticks, following Liddell & Kruschke 2018) recovering the true sign.

# %%
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
from scipy.stats import norm, ttest_ind

from psychmet.data import expected_score, simulate_likert_reversal
from psychmet.diagnostics import check_convergence
from psychmet.models import build_ordered_probit, sample_settings
from psychmet.plotting import PALETTE, apply_style

apply_style()
SEED = 20260714
settings = sample_settings(seed=SEED)
print(f"sampler settings: {settings}")

# %% [markdown]
# ## 1. The implicit model behind "just average the scores"
#
# A response scale 1-5 invites the arithmetic mean, and the mean invites the
# t-test. But computing a mean treats the categories as points on a ruler:
# it assumes the distance from "disagree" (2) to "neutral" (3) equals the
# distance from "neutral" (3) to "agree" (4), and that the scale cannot
# saturate. Liddell & Kruschke (2018) surveyed published analyses and showed
# that treating ordinal data as metric can inflate error rates, distort
# effect sizes, and even reverse the sign of a group difference. This
# notebook constructs such a reversal and then fits the model that respects
# the ordinal scale.
#
# The generative story is the standard latent-variable one: each response is
# a continuous latent score $z \sim \mathrm{Normal}(\mu_g, \sigma_g)$ that
# the response format chops into $K = 5$ ordered categories at shared
# thresholds $\kappa_1 < \dots < \kappa_4$:
#
# $$y = k \iff \kappa_{k-1} < z \le \kappa_k, \qquad
# \kappa_0 = -\infty, \; \kappa_5 = +\infty.$$

# %%
df, truth = simulate_likert_reversal(n_per_group=300, seed=SEED)
truth

# %% [markdown]
# The truth used here (baked into `simulate_likert_reversal`): group A has the
# lower latent mean but the much larger latent SD, and both means sit near the
# floor of the scale. Group B's narrow distribution lands almost entirely in
# categories 1-3, while group A's wide distribution constantly escapes the
# floor upward into categories 4 and 5 (it cannot escape downward: the scale
# ends). That asymmetry pushes A's observed mean above B's.

# %%
# F4-1: the generative model, drawn.
kappa = np.asarray(truth["cutpoints"], dtype=float)
z_grid = np.linspace(-6, 9, 400)
fig, (ax_lat, ax_obs) = plt.subplots(
    2, 1, figsize=(8, 6), gridspec_kw={"height_ratios": [1.4, 1]}
)
for group, mu, sigma, color in (
    ("A", truth["mu_a"], truth["sigma_a"], PALETTE[0]),
    ("B", truth["mu_b"], truth["sigma_b"], PALETTE[1]),
):
    ax_lat.plot(
        z_grid,
        norm.pdf(z_grid, mu, sigma),
        color=color,
        label=f"group {group}: latent Normal({mu}, {sigma})",
    )
    ax_lat.axvline(mu, color=color, linestyle=":", linewidth=1)
for k in kappa:
    ax_lat.axvline(k, color="#888888", linewidth=1)
ax_lat.set_xlim(z_grid[0], z_grid[-1])
ax_lat.set_ylabel("latent density")
ax_lat.set_title("Latent truth: mean of A is below mean of B; thresholds sit near the floor of A")
ax_lat.legend(frameon=False)
counts = df.groupby(["group", "y"]).size().unstack(fill_value=0)
x = np.arange(1, 6)
width = 0.38
ax_obs.bar(x - width / 2, counts.loc["A"], width, color=PALETTE[0], label="group A")
ax_obs.bar(x + width / 2, counts.loc["B"], width, color=PALETTE[1], label="group B")
ax_obs.set_xticks(x)
ax_obs.set_xlabel("observed category")
ax_obs.set_ylabel("count")
ax_obs.set_title("Observed categories after cutting the latent scores at the thresholds")
ax_obs.legend(frameon=False)
fig.tight_layout()

# %% [markdown]
# ## 2. The observed means reverse the latent order
#
# The expected observed scores can be computed exactly from the truth, and
# the sample reproduces them: A scores higher than B on the observed scale
# even though its latent mean is lower.

# %%
exp_a = expected_score(truth["mu_a"], truth["sigma_a"], kappa)
exp_b = expected_score(truth["mu_b"], truth["sigma_b"], kappa)
scores_a = df.loc[df["group"] == "A", "y"].to_numpy()
scores_b = df.loc[df["group"] == "B", "y"].to_numpy()
print(f"latent means:            A = {truth['mu_a']:.2f} < B = {truth['mu_b']:.2f}")
print(f"expected observed means: A = {exp_a:.2f} > B = {exp_b:.2f}")
print(f"sample observed means:   A = {scores_a.mean():.2f}, B = {scores_b.mean():.2f}")
assert scores_a.mean() > scores_b.mean(), "the observed sample means should reverse"

# %%
# F4-2: observed score distributions with the sample means marked.
props = counts.div(counts.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - width / 2, props.loc["A"], width, color=PALETTE[0], label="group A")
ax.bar(x + width / 2, props.loc["B"], width, color=PALETTE[1], label="group B")
ax.axvline(scores_a.mean(), color=PALETTE[0], linestyle="--", linewidth=2)
ax.axvline(scores_b.mean(), color=PALETTE[1], linestyle="--", linewidth=2)
ax.set_xticks(x)
ax.set_xlabel("observed category")
ax.set_ylabel("proportion within group")
ax.set_title("Group A has the higher observed mean score even though its latent mean is lower")
ax.legend(frameon=False)
fig.tight_layout()

# %% [markdown]
# ## 3. The t-test answers the wrong question, confidently
#
# Welch's t-test on the observed scores compares exactly the quantities that
# the response format distorted: the category means. It reports A above B
# with a small p-value. Nothing is wrong with the test; what is wrong is the
# implicit claim that the category labels are distances.

# %%
welch = ttest_ind(scores_a, scores_b, equal_var=False)
mean_diff = scores_a.mean() - scores_b.mean()
se_diff = np.sqrt(scores_a.var(ddof=1) / scores_a.size + scores_b.var(ddof=1) / scores_b.size)
ci_low, ci_high = mean_diff - 1.96 * se_diff, mean_diff + 1.96 * se_diff
print(
    f"Welch t-test (A - B): diff = {mean_diff:.3f}, 95% CI [{ci_low:.3f}, {ci_high:.3f}], "
    f"t = {welch.statistic:.2f}, p = {welch.pvalue:.4f}"
)
assert welch.statistic > 0, "the t-test should point the wrong way on this data"

# %% [markdown]
# ## 4. The ordered probit respects the scale
#
# The cumulative ordered probit fits the generative model itself: per-group
# latent mean and SD, shared ordered thresholds. Identification follows
# Liddell & Kruschke (2018): the two extreme thresholds are fixed at 1.5 and
# 4.5 (the midpoints of the outer score ticks), which anchors the latent
# scale to the response scale and leaves $\mu_g$ and $\sigma_g$ free for
# every group:
#
# $$\mu_g \sim \mathrm{Normal}(3, 5), \quad \sigma_g \sim \mathrm{HalfNormal}(5),
# \quad \kappa_2, \kappa_3 \sim \mathrm{Normal}(3, 5) \; \text{(ordered)}.$$

# %%
group_idx = (df["group"] == "B").to_numpy().astype(int)  # 0 = A, 1 = B
model = build_ordered_probit(df["y"].to_numpy(), group_idx, n_cats=5)
with model:
    idata = pm.sample(**settings)

# %%
convergence = check_convergence(idata)
print(f"divergences: {convergence.attrs['divergences']}")
convergence

# %%
assert (convergence["flag"] == "").all(), "convergence thresholds violated"
assert convergence.attrs["divergences"] == 0, "divergent transitions occurred"
print("all parameters pass R-hat < 1.01 and bulk ESS > 400, no divergences")

# %%
mu = idata.posterior["mu"]
latent_diff = (mu.sel(group=1) - mu.sel(group=0)).stack(sample=("chain", "draw")).to_numpy()
p_b_gt_a = float((latent_diff > 0).mean())
hdi = az.hdi(latent_diff, hdi_prob=0.94)
true_diff = truth["mu_b"] - truth["mu_a"]
print(
    f"posterior mean of mu_B - mu_A: {latent_diff.mean():.2f} "
    f"(94% HDI [{hdi[0]:.2f}, {hdi[1]:.2f}]), true value {true_diff:.2f}"
)
print(f"P(mu_B > mu_A | data) = {p_b_gt_a:.3f}")
assert p_b_gt_a >= 0.95, "the ordered probit should recover the true sign"

# %%
# F4-3: the model's answer and the t-test's answer on one axis.
# Both are differences B - A: the probit difference lives on the latent scale,
# which the fixed thresholds anchor to the same 1-5 score ticks the t-test
# uses, so the two are directly comparable here.
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(
    latent_diff,
    bins=60,
    density=True,
    color=PALETTE[0],
    alpha=0.85,
    label="ordered probit: posterior of mu_B - mu_A",
)
ax.axvline(true_diff, color=PALETTE[2], linewidth=2, label=f"true latent difference ({true_diff:.1f})")
ax.axvline(0.0, color="#888888", linewidth=1)
t_y = ax.get_ylim()[1] * 0.5
ax.errorbar(
    -mean_diff,
    t_y,
    xerr=[[1.96 * se_diff], [1.96 * se_diff]],
    fmt="o",
    color=PALETTE[1],
    capsize=4,
    label="t-test: mean score difference B - A (95% CI)",
)
ax.set_xlabel("difference B - A")
ax.set_ylabel("posterior density")
ax.set_title(
    "The ordered-probit model recovers the true sign of the group difference; "
    "the t-test on scores does not"
)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()

# %% [markdown]
# ## 5. When does the reversal happen?
#
# The reversal is not a universal disease of Likert means; it needs two
# ingredients at once.
#
# 1. **Variance heterogeneity**: the groups differ in latent spread, not just
#    location. With equal spreads, coarsening compresses both groups the same
#    way and the observed means keep the latent order.
# 2. **Threshold asymmetry relative to the groups** (a floor or ceiling
#    effect): the group means sit close to one end of the scale, so the wide
#    group leaks probability mass past the far thresholds in one direction
#    only. If the narrow group sits exactly at the midpoint of symmetric
#    thresholds, its observed mean equals the scale midpoint and no reversal
#    can occur, however large the other group's variance grows.
#
# Both ingredients are ordinary in survey data: agreement scales saturate,
# and groups routinely differ in response variability. When only one is
# present the mean usually keeps the right sign but distorts the effect size;
# notebook 05 shows that milder, more common regime on real data.

# %% [markdown]
# ## 6. Conclusion
#
# When two groups share ordinal response categories but differ in latent
# variance, the observed mean scores can rank the groups in the opposite
# order to the latent means that generated them. On this simulated data the
# t-test confidently reports the wrong sign, while the ordered-probit model
# recovers the truth. The fix is not a larger sample; it is a model that
# respects the ordinal scale.

# %% [markdown]
# ## Limitations
#
# - The reversal is constructed, not typical: it requires variance
#   heterogeneity combined with a floor effect, as engineered here. Averaging
#   Likert scores does not always reverse conclusions; it merely offers no
#   guarantee. Real-data behavior is examined in notebook 05.
# - The ordered probit assumes the latent-normal generative model. It wins
#   here partly because the data were generated from it; with latent
#   distributions far from normal, its estimates would inherit that
#   misspecification (the ordinal likelihood itself remains valid).
# - A larger sample makes the t-test more confidently wrong, not less: the
#   bias is in the estimand, not the noise.
#
# ## References
#
# - Liddell, T. M. & Kruschke, J. K. (2018). Analyzing ordinal data with
#   metric models: What could possibly go wrong? Journal of Experimental
#   Social Psychology, 79, 328-348.
# - Buerkner, P.-C. & Vuorre, M. (2019). Ordinal regression models in
#   psychology: A tutorial. Advances in Methods and Practices in
#   Psychological Science, 2(1), 77-101.

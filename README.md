# bayesian-psychometrics

Documentation in Japanese: [README.ja.md](./README.ja.md)

Bayesian psychometrics with PyMC: item response theory (Rasch, 2PL, graded response) on classic test data, plus ordinal regression notebooks showing when averaging Likert scores reverses your conclusion.

![Item characteristic curves for the five LSAT items, Rasch vs 2PL](assets/icc_grid.png)

Two habits dominate the analysis of test and survey data: summing item scores into a total, and averaging Likert responses as if the categories were distances. These notebooks fit the models that make the hidden assumptions explicit. The IRT half estimates person abilities and item difficulties jointly, with the identification constraints spelled out (theta fixed to Normal(0, 1), positive discriminations via a LogNormal prior, fixed extreme thresholds in the ordinal models); the ordinal half reproduces the Liddell & Kruschke (2018) result that a t-test on Likert means can report the wrong sign, and then checks how the same comparison behaves on real survey items. Every posterior passes R-hat, ESS and divergence checks before it is interpreted.

## Notebooks

| # | Notebook | What it does |
|---|---|---|
| 01 | [Rasch on the LSAT](notebooks/01_rasch_lsat.ipynb) | Fits the 1PL model to 1,000 examinees and 5 items reconstructed from the Bock & Lieberman (1970) frequency table; explains the location/scale indeterminacy and shows the ability estimate is a monotone function of the raw sum score |
| 02 | [2PL and model fit](notebooks/02_2pl_and_model_fit.ipynb) | Adds discriminations, checks signs and difficulty order against the published `ltm` estimates, runs posterior predictive checks, and finds the LOO difference to 1PL (3.3) smaller than its SE (4.4), so the simpler model wins |
| 03 | [Graded response model](notebooks/03_grm_bigfive.ipynb) | Fits the GRM to ten 5-point extraversion items (IPIP Big-Five, 1,000 respondents); marginal reliability is 0.91, but posterior uncertainty grows by about half beyond \|theta\| = 2, and the ability estimates correlate 0.99 with plain sum scores |
| 04 | [Don't average Likert scores](notebooks/04_dont_average_likert.ipynb) | Constructs data where the group with the lower latent mean gets the higher observed mean; Welch's t-test reports the wrong sign (t = 3.8, p = 0.0001) while the ordered probit recovers the truth (P = 0.98) |
| 05 | [Ordinal regression on real items](notebooks/05_ordinal_regression_real_data.ipynb) | Runs the t-test and the ordered probit side by side on two real survey items (native vs non-native English speakers); both methods agree here, and the notebook explains why that agreement is the honest headline |

## Quickstart

Python 3.11.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
jupyter lab
```

Notebooks 01, 02 and 04 run without any download: the reconstructed LSAT sample is committed and notebook 04 simulates its own data. Notebooks 03 and 05 look for the downloaded IPIP data, trigger the download script themselves when it is absent, and fall back to clearly labeled synthetic data if the download fails.

A `.env` file is optional; `DATA_DIR` defaults to `./data` (see `.env.example`).

Unit tests and the MCMC validation suite:

```
pytest            # fast unit tests
pytest -m numeric # truth-recovery and sign-reversal checks (runs MCMC)
```

## Data and licenses

| Dataset | Source | License | Committed here |
|---|---|---|---|
| LSAT (5 items, 1,000 examinees) | Reconstructed from the response-pattern frequency table in Bock & Lieberman (1970), Psychometrika 35(2) | published research data; see note below | `data/sample/lsat.csv` |
| IPIP Big-Five ("BIG5") | Open-Source Psychometrics Project, openpsychometrics.org/_rawdata/ | no explicit license text; see note below | nothing; download script only |
| Likert reversal data | `psychmet.data.simulate_likert_reversal` | MIT (generated at run time) | generation code only |

Notes:

- LSAT: the same data ships with the GPL-licensed R package `ltm`; to avoid extracting from a GPL package, the response matrix here is expanded directly from the frequency table printed in the original paper. The file header and this README state the source; no rights over the data are claimed, and the assessment that a published frequency table carries thin copyright is an editorial judgment, not legal advice. `ltm` is cited only as the source of the reference estimates checked in notebook 02.
- IPIP Big-Five: the data page states that respondents consented to research use and that the data is anonymous, but carries no explicit license text (the DbCL label found on third-party mirrors was added by the uploaders). The raw data is therefore never committed to this repository and is fetched by `scripts/download_data.py` at use time.

## Scope and limitations

- Unidimensional, single-group IRT only: no multidimensional models, no differential item functioning, no 3PL guessing parameter, no equating, no adaptive testing.
- The Big-Five sample is self-selected online test takers; the notebooks compare methods on this data and make no substantive claims about personality or group differences.
- Ordinal regression covers two-group comparisons with group-specific variances; regression with covariates and hierarchical extensions are out of scope.

## References

- Bock, R. D. & Lieberman, M. (1970). Fitting a response model for n dichotomously scored items. Psychometrika, 35(2), 179-197.
- Liddell, T. M. & Kruschke, J. K. (2018). Analyzing ordinal data with metric models: What could possibly go wrong? Journal of Experimental Social Psychology, 79, 328-348.
- Rizopoulos, D. (2006). ltm: An R package for latent variable modeling and item response theory analyses. Journal of Statistical Software, 17(5).
- Open-Source Psychometrics Project, openpsychometrics.org.

## License

MIT for all code in this repository. Data terms are described above.

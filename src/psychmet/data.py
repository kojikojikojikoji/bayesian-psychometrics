"""Data loading, reconstruction and simulation for the notebooks.

The LSAT data is reconstructed from the response-pattern frequency table
published in Bock & Lieberman (1970, Psychometrika 35, 179-197, Section 6);
no data is extracted from GPL-licensed R packages. The IPIP Big-Five data is
downloaded (never committed) by ``scripts/download_data.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Response-pattern frequencies for the five LSAT section 6 items as published
#: in Bock & Lieberman (1970), Table 1. Keys are patterns item1..item5
#: (1 = correct), values are examinee counts; they sum to 1000 and reproduce
#: the published item proportions (0.92, 0.71, 0.55, 0.76, 0.87).
LSAT_PATTERN_FREQUENCIES: dict[str, int] = {
    "00000": 3,
    "00001": 6,
    "00010": 2,
    "00011": 11,
    "00100": 1,
    "00101": 1,
    "00110": 3,
    "00111": 4,
    "01000": 1,
    "01001": 8,
    "01010": 0,
    "01011": 16,
    "01100": 0,
    "01101": 3,
    "01110": 2,
    "01111": 15,
    "10000": 10,
    "10001": 29,
    "10010": 14,
    "10011": 81,
    "10100": 3,
    "10101": 28,
    "10110": 15,
    "10111": 80,
    "11000": 16,
    "11001": 56,
    "11010": 21,
    "11011": 173,
    "11100": 11,
    "11101": 61,
    "11110": 28,
    "11111": 298,
}

#: Reverse-keyed items of the IPIP 50-item Big-Five markers, per the codebook
#: shipped inside BIG5.zip (items scored ``6 - x`` before analysis).
REVERSED_ITEMS: dict[str, tuple[int, ...]] = {
    "E": (2, 4, 6, 8, 10),
    "N": (2, 4),
    "A": (1, 3, 5, 7),
    "C": (2, 4, 6, 8),
    "O": (2, 4, 6),
}


@dataclass
class IrtSim:
    """Simulated IRT data with the generating truth.

    Attributes:
        responses: Integer array of shape (n_persons, n_items). Binary 0/1 for
            "1pl"/"2pl", categories 0..n_cats-1 for "grm".
        theta: True abilities, shape (n_persons,).
        a: True discriminations, shape (n_items,). All ones for "1pl".
        b: True difficulties, shape (n_items,). ``None`` for "grm".
        cutpoints: True item thresholds, shape (n_items, n_cats - 1).
            ``None`` for "1pl"/"2pl".
    """

    responses: np.ndarray
    theta: np.ndarray
    a: np.ndarray
    b: np.ndarray | None
    cutpoints: np.ndarray | None


def _resolve_data_dir(data_dir: Path | None) -> Path:
    """Resolve the data directory: argument > $DATA_DIR (.env) > ./data."""
    if data_dir is not None:
        return Path(data_dir)
    load_dotenv(REPO_ROOT / ".env")
    configured = os.environ.get("DATA_DIR", "./data")
    path = Path(configured)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def reconstruct_lsat() -> pd.DataFrame:
    """Expand the Bock & Lieberman (1970) frequency table into a 0/1 matrix.

    Returns:
        DataFrame of shape (1000, 5) with int8 columns ``item1``..``item5``.
        Row order is deterministic (patterns in lexicographic order); rows are
        exchangeable, so the order carries no information.
    """
    rows = []
    for pattern, count in LSAT_PATTERN_FREQUENCIES.items():
        row = [int(ch) for ch in pattern]
        rows.extend([row] * count)
    columns = [f"item{i}" for i in range(1, 6)]
    return pd.DataFrame(rows, columns=columns, dtype=np.int8)


def load_lsat(data_dir: Path | None = None) -> pd.DataFrame:
    """Load the reconstructed LSAT data from ``data/sample/lsat.csv``.

    Args:
        data_dir: Data directory; defaults to $DATA_DIR or ``./data``.

    Returns:
        DataFrame of shape (1000, 5), int8 values in {0, 1}, columns
        ``item1``..``item5``.
    """
    path = _resolve_data_dir(data_dir) / "sample" / "lsat.csv"
    if not path.exists():
        # The sample is committed with the repository; regenerating keeps the
        # loader usable when DATA_DIR points somewhere else.
        df = reconstruct_lsat()
    else:
        df = pd.read_csv(path, comment="#").astype(np.int8)
    assert df.shape == (1000, 5), f"expected (1000, 5), got {df.shape}"
    assert list(df.columns) == [f"item{i}" for i in range(1, 6)]
    values = df.to_numpy()
    assert set(np.unique(values)) <= {0, 1}, "LSAT responses must be 0/1"
    return df


def load_bigfive(
    data_dir: Path | None = None,
    subscale: str = "E",
    n_sample: int | None = None,
    seed: int = 20260701,
) -> pd.DataFrame:
    """Load one Big-Five subscale from the downloaded IPIP data.

    Args:
        data_dir: Data directory; the raw file is expected at
            ``<data_dir>/raw/BIG5/data.csv``.
        subscale: One of "E", "N", "A", "C", "O"; selects the ten items of
            that scale.
        n_sample: If given, draw a reproducible random subsample of this size
            (used to keep MCMC run times reasonable).
        seed: Seed for the subsample draw.

    Returns:
        DataFrame with the ten item columns (1..5, reverse-keyed items already
        recoded as ``6 - x``) plus ``engnat`` and ``gender``. Rows where any
        of the ten items is 0 (no answer) are dropped.

    Raises:
        FileNotFoundError: When the raw file is absent, with the download
            command in the message.
    """
    if subscale not in REVERSED_ITEMS:
        raise ValueError(f"unknown subscale {subscale!r}; expected one of E, N, A, C, O")
    path = _resolve_data_dir(data_dir) / "raw" / "BIG5" / "data.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the IPIP Big-Five data first:\n"
            "    python scripts/download_data.py\n"
            "The data is not redistributed with this repository."
        )
    raw = pd.read_csv(path, sep="\t")
    items = [f"{subscale}{i}" for i in range(1, 11)]
    missing = [c for c in items + ["engnat", "gender"] if c not in raw.columns]
    if missing:
        raise ValueError(f"columns missing from {path}: {missing}")
    df = raw[items + ["engnat", "gender"]].copy()
    answered = (df[items] != 0).all(axis=1)
    df = df.loc[answered]
    for i in REVERSED_ITEMS[subscale]:
        col = f"{subscale}{i}"
        df[col] = 6 - df[col]
    if n_sample is not None:
        df = df.sample(n=n_sample, random_state=seed)
    return df.reset_index(drop=True).astype(int)


def simulate_irt(
    model: Literal["1pl", "2pl", "grm"],
    n_persons: int,
    n_items: int,
    n_cats: int = 5,
    seed: int = 0,
) -> IrtSim:
    """Simulate responses from an IRT model with known truth.

    The generating process matches the estimation models in
    :mod:`psychmet.models`: theta ~ Normal(0, 1) and, for "2pl"/"grm",
    a ~ LogNormal(0, 0.5). Difficulties are drawn from Normal(0, 1) (narrower
    than the Normal(0, 2.5) estimation prior) so that simulated items stay
    informative; GRM thresholds are equally spaced with Normal(0, 0.25)
    jitter, sorted per item.

    Args:
        model: Which response model generates the data.
        n_persons: Number of simulated examinees.
        n_items: Number of items.
        n_cats: Number of ordered categories (GRM only).
        seed: Seed for the generator; identical seeds give identical output.

    Returns:
        An :class:`IrtSim` with responses and the generating truth.
    """
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 1.0, size=n_persons)
    a = np.ones(n_items) if model == "1pl" else rng.lognormal(0.0, 0.5, size=n_items)
    if model in ("1pl", "2pl"):
        b = rng.normal(0.0, 1.0, size=n_items)
        logits = a[None, :] * (theta[:, None] - b[None, :])
        p = 1.0 / (1.0 + np.exp(-logits))
        responses = rng.binomial(1, p).astype(np.int8)
        return IrtSim(responses=responses, theta=theta, a=a, b=b, cutpoints=None)
    if model != "grm":
        raise ValueError(f"unknown model {model!r}")
    base = np.linspace(-1.5, 1.5, n_cats - 1)
    cutpoints = np.sort(base[None, :] + rng.normal(0.0, 0.25, size=(n_items, n_cats - 1)), axis=1)
    # P(y >= k) for k = 1..K-1, then category probabilities by differencing.
    eta = a[None, :, None] * (theta[:, None, None] - cutpoints[None, :, :])
    cum = 1.0 / (1.0 + np.exp(-eta))
    upper = np.concatenate([np.ones_like(cum[..., :1]), cum], axis=-1)
    lower = np.concatenate([cum, np.zeros_like(cum[..., :1])], axis=-1)
    probs = upper - lower
    flat = probs.reshape(-1, n_cats)
    draws = np.array([rng.choice(n_cats, p=row / row.sum()) for row in flat])
    responses = draws.reshape(n_persons, n_items).astype(np.int8)
    return IrtSim(responses=responses, theta=theta, a=a, b=None, cutpoints=cutpoints)


#: Default truth for :func:`simulate_likert_reversal`. The requirement sheet
#: started from mu_A=2.6, sigma_A=2.5 vs mu_B=3.0, sigma_B=0.6, but with the
#: symmetric thresholds [1.5, 2.5, 3.5, 4.5] that setting cannot reverse the
#: observed means (group B sits exactly at the threshold midpoint, so its
#: expected score is exactly 3 and group A approaches 3 from below as
#: sigma_A grows). Following the sheet's instruction to re-bake the truth
#: until the reversal holds, both means were moved toward the response floor,
#: which creates the asymmetry Liddell & Kruschke (2018) describe: the
#: high-variance group escapes the floor upward and gets the higher observed
#: mean despite the lower latent mean.
REVERSAL_TRUTH: dict[str, float | list[float]] = {
    "mu_a": 1.2,
    "sigma_a": 3.0,
    "mu_b": 1.9,
    "sigma_b": 0.6,
    "cutpoints": [1.5, 2.5, 3.5, 4.5],
}


def expected_score(mu: float, sigma: float, cutpoints: list[float] | np.ndarray) -> float:
    """Expected observed score for Normal(mu, sigma) cut at the thresholds."""
    from scipy.stats import norm

    kappa = np.asarray(cutpoints, dtype=float)
    n_cats = kappa.size + 1
    cum = norm.cdf((kappa - mu) / sigma)
    probs = np.diff(np.concatenate([[0.0], cum, [1.0]]))
    return float(np.sum(np.arange(1, n_cats + 1) * probs))


def simulate_likert_reversal(n_per_group: int = 300, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Simulate two-group Likert data whose observed means reverse the truth.

    Latent scores are Normal(mu_g, sigma_g) and are cut into five ordered
    categories at the shared thresholds in :data:`REVERSAL_TRUTH`. With the
    default truth the latent mean of group A is below group B, but the
    expected observed score of group A is above group B (floor effect times
    variance heterogeneity).

    Args:
        n_per_group: Sample size per group.
        seed: Seed for the generator; identical seeds give identical output.

    Returns:
        A tuple ``(df, truth)`` where ``df`` has columns ``group`` ("A"/"B")
        and ``y`` (integer scores 1..5) and ``truth`` is the generating
        parameter dictionary.
    """
    rng = np.random.default_rng(seed)
    truth = dict(REVERSAL_TRUTH)
    kappa = np.asarray(truth["cutpoints"], dtype=float)
    frames = []
    for group, mu, sigma in (
        ("A", truth["mu_a"], truth["sigma_a"]),
        ("B", truth["mu_b"], truth["sigma_b"]),
    ):
        latent = rng.normal(mu, sigma, size=n_per_group)
        y = 1 + np.searchsorted(kappa, latent)
        frames.append(pd.DataFrame({"group": group, "y": y.astype(int)}))
    df = pd.concat(frames, ignore_index=True)
    return df, truth

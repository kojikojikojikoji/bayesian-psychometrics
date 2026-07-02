"""Unit tests for psychmet.data (TC-1, TC-2, TC-3 and the reversal truth)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from psychmet.data import (
    LSAT_PATTERN_FREQUENCIES,
    REVERSAL_TRUTH,
    expected_score,
    load_bigfive,
    load_lsat,
    reconstruct_lsat,
    simulate_irt,
    simulate_likert_reversal,
)

BOCK_LIEBERMAN_PROPORTIONS = (0.92, 0.71, 0.55, 0.76, 0.87)


def test_lsat_shape_and_values():
    df = load_lsat()
    assert df.shape == (1000, 5)
    assert list(df.columns) == ["item1", "item2", "item3", "item4", "item5"]
    assert set(np.unique(df.to_numpy())) <= {0, 1}


def test_lsat_matches_published_proportions():
    df = load_lsat()
    means = df.mean().to_numpy()
    assert np.allclose(means, BOCK_LIEBERMAN_PROPORTIONS, atol=0.005)


def test_lsat_frequency_table_totals_1000():
    assert sum(LSAT_PATTERN_FREQUENCIES.values()) == 1000


def test_committed_csv_matches_reconstruction():
    # Guards the committed sample file against silent edits.
    assert load_lsat().equals(reconstruct_lsat().astype(np.int8))


def _write_dummy_big5(tmp_path, rows):
    columns = [f"E{i}" for i in range(1, 11)] + ["engnat", "gender"]
    df = pd.DataFrame(rows, columns=columns)
    target = tmp_path / "raw" / "BIG5"
    target.mkdir(parents=True)
    df.to_csv(target / "data.csv", sep="\t", index=False)


def test_load_bigfive_drops_and_reverses(tmp_path):
    rows = [
        [5, 1, 5, 1, 5, 1, 5, 1, 5, 1, 1, 1],  # kept; reversed items recode to 5
        [3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 2, 2],  # dropped: item E6 unanswered
        [2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 1],  # kept; reversed items recode to 2
    ]
    _write_dummy_big5(tmp_path, rows)
    df = load_bigfive(data_dir=tmp_path)
    assert len(df) == 2
    # Reverse-keyed E items (E2, E4, E6, E8, E10) become 6 - x.
    assert df.loc[0, ["E1", "E2", "E3", "E4"]].tolist() == [5, 5, 5, 5]
    assert df.loc[1, ["E1", "E2", "E3", "E4"]].tolist() == [2, 2, 2, 2]
    assert list(df.columns) == [f"E{i}" for i in range(1, 11)] + ["engnat", "gender"]


def test_load_bigfive_subsample_reproducible(tmp_path):
    rng = np.random.default_rng(1)
    rows = np.column_stack([rng.integers(1, 6, size=(50, 10)), rng.integers(1, 3, size=(50, 2))])
    _write_dummy_big5(tmp_path, rows.tolist())
    first = load_bigfive(data_dir=tmp_path, n_sample=10, seed=7)
    second = load_bigfive(data_dir=tmp_path, n_sample=10, seed=7)
    assert first.equals(second)
    assert len(first) == 10


def test_load_bigfive_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"python scripts/download_data\.py"):
        load_bigfive(data_dir=tmp_path / "nowhere")


@pytest.mark.parametrize("model", ["1pl", "2pl", "grm"])
def test_simulate_irt_reproducible(model):
    first = simulate_irt(model, n_persons=30, n_items=4, n_cats=5, seed=11)
    second = simulate_irt(model, n_persons=30, n_items=4, n_cats=5, seed=11)
    assert np.array_equal(first.responses, second.responses)
    assert np.array_equal(first.theta, second.theta)
    assert first.responses.shape == (30, 4)
    if model == "grm":
        assert first.responses.min() >= 0 and first.responses.max() <= 4
        assert first.cutpoints.shape == (4, 4)
        assert (np.diff(first.cutpoints, axis=1) > 0).all()
        assert first.b is None
    else:
        assert set(np.unique(first.responses)) <= {0, 1}
        assert first.b.shape == (4,)
        assert first.cutpoints is None
    if model == "1pl":
        assert np.allclose(first.a, 1.0)
    else:
        assert (first.a > 0).all()


def test_simulate_likert_reversal_reproducible():
    df1, truth1 = simulate_likert_reversal(n_per_group=40, seed=3)
    df2, truth2 = simulate_likert_reversal(n_per_group=40, seed=3)
    assert df1.equals(df2)
    assert truth1 == truth2
    assert len(df1) == 80
    assert sorted(df1["group"].unique()) == ["A", "B"]
    assert df1["y"].between(1, 5).all()


def test_reversal_truth_reverses_expected_scores():
    # The latent means order A < B while the expected observed scores order
    # A > B; this is the analytic core of TC-12.
    kappa = REVERSAL_TRUTH["cutpoints"]
    assert REVERSAL_TRUTH["mu_a"] < REVERSAL_TRUTH["mu_b"]
    score_a = expected_score(REVERSAL_TRUTH["mu_a"], REVERSAL_TRUTH["sigma_a"], kappa)
    score_b = expected_score(REVERSAL_TRUTH["mu_b"], REVERSAL_TRUTH["sigma_b"], kappa)
    assert score_a > score_b + 0.1

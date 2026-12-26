import numpy as np
from numpy.testing import assert_allclose
from scipy import stats

from src import round3_heads as rh
from src import signflip_calibration as sc


def test_weighted_cr0_matches_frozen_estimator_for_unequal_blocks() -> None:
    rng = np.random.default_rng(21)
    counts = np.array([1, 3, 2, 1])
    sums = rng.normal(size=(4, 3))
    weights = rng.choice([-1.5, -1.0, 0.7, 1.0, 1.5], size=(20, 4))
    expected, _, _ = rh.cr0_studentized(sums, counts, int(counts.sum()), weights)
    assert_allclose(sc.weighted_t(sums, counts, weights), expected, atol=1e-12)


def test_pairs_t_resamples_cluster_counts_and_recenters_ratio() -> None:
    sums = np.array([[4.0, -1], [8.0, 2], [-0.5, 5], [7, 6]])
    counts = np.array([2, 3, 1, 1])
    choice = np.array([[0, 0, 3, 1], [1, 2, 2, 3]])
    frequencies = np.stack([np.bincount(row, minlength=4) for row in choice])
    observed = sums.sum(axis=0) / counts.sum()
    expected = []
    for chosen in choice:
        _, mean, se = rh.cr0_studentized(sums[chosen], counts[chosen], int(counts[chosen].sum()))
        expected.append(((mean - observed) / se)[0])
    assert_allclose(sc.pairs_t(sums, counts, frequencies), expected, atol=1e-12)


def test_cr2_reduces_to_one_sample_t_for_equal_block_sizes() -> None:
    means = np.array([[2.0, 1], [2.1, -1], [1.7, 0], [3.1, 2], [-1.0, 0.2]])
    actual, df = sc.cr2_holm(3 * means, np.full(means.shape[0], 3))
    assert_allclose(df, means.shape[0] - 1)
    marginal = np.asarray(stats.ttest_1samp(means, 0).pvalue, dtype=float)
    expected = np.asarray(rh.holm([float(p) for p in marginal]), dtype=float)
    assert_allclose(actual, expected)


def test_sign_count_handles_skew_zero_ties_and_holm() -> None:
    # These heads have positive mean, negative mean, and all ties respectively.
    sums = np.array([[10, 0, 0]] + [[0.5, 1, 0]] * 7 + [[-0.25, -20, 0]])
    expected = [stats.binomtest(8, 9).pvalue, stats.binomtest(7, 8).pvalue, 1]
    assert_allclose(sc.sign_balance_holm(sums), rh.holm(expected))


def test_method_outputs_are_finite_with_constant_zero_head() -> None:
    sums = np.zeros((8, 2))
    signs = np.random.default_rng(5).choice([-1, 1], size=(31, 8))
    p, effects = sc.method_pvalues(sums, np.ones(8), signs, np.random.default_rng(6), np.random.default_rng(7))
    assert_allclose(effects, [0, 0])
    assert len(p) == 6
    for adjusted in p.values():
        assert_allclose(adjusted, [1, 1])

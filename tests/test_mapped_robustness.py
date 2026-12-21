import json
import sys
from fractions import Fraction
from itertools import combinations, product
from statistics import mean, median

import numpy as np
import pytest

from src.mapped_robustness import analyze

ESTIMATORS = {
    "case_mean": lambda groups: mean(v for g in groups for v in g),
    "equal_cluster_mean": lambda groups: mean(mean(g) for g in groups),
    "median_cluster_mean": lambda groups: median(mean(g) for g in groups),
}


def _flatten(groups):
    return [v for g in groups for v in g], [i for i, g in enumerate(groups) for _ in g]


def _brute_minimum(groups, statistic):
    observed = statistic(groups)
    for k in range(1, len(groups) if observed else 1):
        for removed in combinations(range(len(groups)), k):
            if observed * statistic([g for i, g in enumerate(groups) if i not in removed]) <= 0:
                return k
    return None


@pytest.mark.parametrize("sizes", [(1, 1), (1, 1, 1, 1), (1, 2, 4), (4, 1, 2, 1), (1, 1, 2, 1, 4)])
def test_minimum_removal_and_leave_one_out_match_exhaustive_search(sizes):
    # Power-of-two sizes keep every cluster mean exact, so brute-force ties are exact too.
    for totals in product((-4, -1, 0, 1, 4), repeat=len(sizes)):
        groups = [[float(total)] + [0.0] * (size - 1) for total, size in zip(totals, sizes)]
        report = analyze(*_flatten(groups), repetitions=1)
        for name, statistic in ESTIMATORS.items():
            result = report["estimators"][name]
            omitted = [statistic(groups[:i] + groups[i + 1:]) for i in range(len(groups))]
            assert result["estimate"] == pytest.approx(statistic(groups), abs=1e-14)
            assert result["leave_one_cluster_out_min"] == pytest.approx(min(omitted), abs=1e-14)
            assert result["leave_one_cluster_out_max"] == pytest.approx(max(omitted), abs=1e-14)
            assert result["minimum_clusters_to_erase_sign"] == _brute_minimum(groups, statistic)
            removed = result["sign_erasing_clusters"]
            if removed is not None:
                rest = [g for i, g in enumerate(groups) if i not in removed]
                assert len(removed) == result["minimum_clusters_to_erase_sign"] < len(groups)
                assert result["sign"] * statistic(rest) <= 0


def test_unequal_sizes_separate_the_estimators():
    result = analyze([-1, -1, -1, -1, 2, 3], ["a"] * 4 + ["b", "c"], repetitions=20)["estimators"]
    assert result["case_mean"]["estimate"] == pytest.approx(1 / 6)
    assert result["equal_cluster_mean"]["estimate"] == pytest.approx(4 / 3)
    assert result["median_cluster_mean"]["estimate"] == 2
    assert result["case_mean"]["sign_erasing_clusters"] == ["c"]
    assert result["equal_cluster_mean"]["sign_erasing_clusters"] == ["c", "b"]


def test_ties_zero_and_unerasable_signs():
    tied = analyze([1, 1, 1, -2], [3, 1, 2, 0], repetitions=20)["estimators"]["case_mean"]
    assert tied["sign_erasing_clusters"] == [1]  # Remaining total is exactly zero.
    zero = analyze([1, -1], [0, 1], repetitions=20)["estimators"]["case_mean"]
    assert (zero["sign"], zero["minimum_clusters_to_erase_sign"], zero["sign_flip_p"]) == (0, None, 1.0)
    unanimous = analyze([-1, -2, -3], [0, 1, 2], repetitions=20)["estimators"]
    assert all(r["sign"] == -1 and r["sign_erasing_clusters"] is None for r in unanimous.values())


def test_smallest_label_breaks_ties_between_equal_contributions_only():
    result = analyze([2, 3, -4], [0, 1, 2], repetitions=20)["estimators"]["case_mean"]
    assert result["sign_erasing_clusters"] == [1]  # Removing 0 also works, but 1 contributes more.
    result = analyze([3, 3, -4], [1, 0, 2], repetitions=20)["estimators"]["case_mean"]
    assert result["sign_erasing_clusters"] == [0]


def test_sign_flip_resolves_differences_below_a_relative_tolerance():
    report = analyze([0.5, 2**-44], [0, 1], seed=20261221, repetitions=64)
    assert [r["sign_flip_p"] for r in report["estimators"].values()] == [35 / 65] * 3


@pytest.mark.parametrize("groups", [
    [[0.5], [2**-55]], [[0.5], [2**-55], [-0.5], [0.5]], [[0.1], [0.2], [-0.3], [0.1 + 0.2]],
    [[0.1, 0.2], [0.3], [0.1, 0.1, 0.1], [2**-60], [-0.3]], [[1e308, 1e308], [5e-324], [-1e308]],
    [[5e-324], [1e-323], [-5e-324]], [[0.0], [0.0]],
])
def test_ambiguous_statistics_match_exact_rational_oracle(groups):
    seed, repetitions = 7, 200
    exact = [[Fraction(v) for v in g] for g in groups]
    rng = np.random.default_rng(seed)
    rng.integers(len(groups), size=(repetitions, len(groups)))  # Bootstrap draws come first.
    signs = rng.choice([-1, 1], size=(repetitions, len(groups))).tolist()
    report = analyze(*_flatten(groups), seed=seed, repetitions=repetitions)
    for name, statistic in ESTIMATORS.items():
        result = report["estimators"][name]
        observed = statistic(exact)
        extreme = sum(abs(statistic([[s * v for v in g] for s, g in zip(row, exact)])) >= abs(observed)
                      for row in signs)
        omitted = [statistic(exact[:i] + exact[i + 1:]) for i in range(len(exact))]
        assert result["estimate"] == float(observed)
        assert result["sign_flip_p"] == (1 + extreme) / (repetitions + 1)
        assert result["leave_one_cluster_out_min"] == float(min(omitted))
        assert result["leave_one_cluster_out_max"] == float(max(omitted))


def test_leave_one_out_keeps_small_exact_residuals():
    result = analyze([0.5, 2**-55, -0.5, 0.5], range(4), repetitions=20)["estimators"]["case_mean"]
    assert result["leave_one_cluster_out_min"] == 2**-55 / 3


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("value", [1e308, -1e308, sys.float_info.max, 5e-324])
@pytest.mark.parametrize("labels", [[0, 1], [0, 0, 1], [0, 1, 2], list(range(7))])
def test_extreme_constant_values_have_exact_limits(value, labels):
    report = analyze([value] * len(labels), labels, repetitions=50)
    for result in report["estimators"].values():
        for key in ("estimate", "bootstrap_ci_low", "bootstrap_ci_high",
                    "leave_one_cluster_out_min", "leave_one_cluster_out_max"):
            assert result[key] == value


@pytest.mark.filterwarnings("error")
def test_cluster_sum_overflow_is_avoided():
    report = analyze([1e308, 1e308, 0.0], [0, 0, 1], repetitions=1000)
    json.dumps(report, allow_nan=False)
    for result in report["estimators"].values():
        assert (result["bootstrap_ci_low"], result["bootstrap_ci_high"]) == (0.0, 1e308)
    assert report["estimators"]["case_mean"]["estimate"] == float(Fraction(1e308) * 2 / 3)


@pytest.mark.parametrize("exponent", [-900, 900])
def test_resampling_is_equivariant_to_power_of_two_scaling(exponent):
    values, clusters = [0.3, -0.2, 0.7, 0.1, 0.25], [5, 2, 5, 9, 1]
    base = analyze(values, clusters, repetitions=500)["estimators"]
    scaled = analyze(np.ldexp(values, exponent), clusters, repetitions=500)["estimators"]
    for name, result in base.items():
        for key, value in result.items():
            expected = np.ldexp(value, exponent) if isinstance(value, float) and key != "sign_flip_p" else value
            assert scaled[name][key] == expected


def test_resampling_matches_exhaustive_distributions():
    groups = [[1.0, 3.0], [-1.0], [4.0], [2.0, 2.0, 5.0], [0.5]]
    report = analyze(*_flatten(groups), repetitions=40000)
    for name, statistic in ESTIMATORS.items():
        result = report["estimators"][name]
        flips = [statistic([[s * v for v in g] for s, g in zip(signs, groups)])
                 for signs in product((-1, 1), repeat=len(groups))]
        exact_p = np.mean(np.abs(flips) >= abs(statistic(groups)) - 1e-12)
        assert result["sign_flip_p"] == pytest.approx(exact_p, abs=0.015)
        draws = np.array([statistic(draw) for draw in product(groups, repeat=len(groups))])
        # Check coverage at the reported limits; allow discrete atoms and Monte Carlo error.
        for limit, level in ((result["bootstrap_ci_low"], 0.025), (result["bootstrap_ci_high"], 0.975)):
            assert np.mean(draws < limit - 1e-12) <= level + 0.005
            assert np.mean(draws <= limit + 1e-12) >= level - 0.005


def test_report_is_seeded_order_invariant_and_json_compatible():
    values, clusters = np.array([0.3, -0.2, 0.7, 0.1]), np.array([5, 2, 5, 9])
    report = analyze(values, clusters)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert (report["cases"], report["clusters"], report["seed"], report["repetitions"]) == (4, 3, 20261221, 10000)
    assert analyze(values[::-1], clusters[::-1]) == report
    assert analyze(values, clusters, seed=1) != report


@pytest.mark.parametrize("values,clusters,repetitions", [
    ([], [], 10), ([1, 2], [0, 0], 10), ([1, 2], [0], 10), ([[1, 2]], [0], 10),
    ([1, np.nan], [0, 1], 10), ([1, np.inf], [0, 1], 10), ([1, 2], [0, None], 10),
    ([1, 2], [0, np.nan], 10), ([1, 2], [0, "0"], 10), ([1, 2], [0, 1], 0),
])
def test_invalid_inputs(values, clusters, repetitions):
    with pytest.raises(ValueError):
        analyze(values, clusters, repetitions=repetitions)

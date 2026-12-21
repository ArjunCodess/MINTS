"""Retrospective cluster-influence diagnostics for the mapped contrast.

These are descriptive stress tests of already observed cases. They are not
corrected p-values, replication, or evidence outside the selected cases.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import lcm
from statistics import median
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray


class EstimatorRobustness(TypedDict):
    estimate: float
    sign: int
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    sign_flip_p: float
    leave_one_cluster_out_min: float
    leave_one_cluster_out_max: float
    minimum_clusters_to_erase_sign: int | None
    sign_erasing_clusters: list[int] | list[str] | None


class RobustnessReport(TypedDict):
    cases: int
    clusters: int
    largest_cluster_cases: int
    seed: int
    repetitions: int
    confidence_level: float
    scope: str
    estimators: dict[str, EstimatorRobustness]


def _estimates(sums: NDArray[np.float64], sizes: NDArray[np.int64]) -> NDArray[np.float64]:
    """Case mean, equal-cluster mean and median cluster mean over the last axis."""
    means = sums / sizes
    return np.stack([sums.sum(axis=-1) / sizes.sum(axis=-1), means.mean(axis=-1), np.median(means, axis=-1)])


def _exact_statistics(rows: NDArray[Any], use_median: bool) -> NDArray[Any]:
    """Total, or twice the median, of each row of Python integers, without rounding."""
    if not use_median:
        return rows.sum(axis=-1)
    ordered = np.sort(rows, axis=-1)
    count = rows.shape[-1]
    return ordered[..., (count - 1) // 2] + ordered[..., count // 2]


def _exact_leave_one_out(contributions: list[Fraction], weights: list[int], use_median: bool) -> list[Fraction]:
    """Exact statistic after omitting each cluster in turn."""
    if not use_median:
        total, weight = sum(contributions, Fraction()), sum(weights)
        return [(total - c) / (weight - w) for c, w in zip(contributions, weights, strict=True)]
    ordered = sorted(contributions)
    left = len(ordered) - 1
    # Ranks at or beyond the omitted rank shift up by one.
    return [
        sum((ordered[r + (r >= omitted)] for r in ((left - 1) // 2, left // 2)), Fraction()) / 2
        for omitted in range(len(ordered))
    ]


def analyze(
    values: Sequence[float] | NDArray[Any],
    clusters: Sequence[int] | Sequence[str] | NDArray[Any],
    *,
    seed: int = 20261221,
    repetitions: int = 10000,
) -> RobustnessReport:
    """Compare three location estimates under whole-cluster perturbations.

    The bootstrap resamples whole clusters and reports 95% percentile limits.
    Sign flips act on whole clusters. Their add-one Monte Carlo p-value is
    two-sided and assumes independent clusters whose effects are jointly
    symmetric about zero, which these data cannot establish.

    Estimates and leave-one-out limits are computed exactly from the supplied
    binary64 values and rounded once. Resampling uses binary64 after a common
    power-of-two rescaling that prevents overflow, so bootstrap limits carry
    rounding error relative to the largest cluster mean. Sign-flip comparisons
    within the binary64 error bound are decided in exact arithmetic.

    The minimum removal is exact for the supplied binary64 values. Orient every
    cluster contribution (its sum for the case mean, its mean otherwise) by the
    observed sign. Among all removals of k clusters, dropping the k largest
    contributions minimizes the remaining total and every remaining order
    statistic, hence also the median. Thus some k-cluster removal erases the
    sign if and only if the sorted k-prefix does, and the first successful
    prefix is minimal. The case-mean denominator stays positive and cannot alter
    the sign. Reaching exactly zero counts as erased. The result is None when
    the estimate is already zero or no removal leaving a cluster erases the sign.
    Clusters are removed in descending order of oriented contribution; the
    smallest label breaks ties between equal contributions only. Other equally
    small sets, possibly with smaller labels, can also erase the sign.
    """
    x = np.asarray(values, dtype=np.float64)
    labels = np.asarray(clusters, dtype=object).tolist()
    if x.ndim != 1 or len(labels) != len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite one-dimensional values aligned with clusters")
    if not (
        all(isinstance(label, (int, np.integer)) for label in labels)
        or all(isinstance(label, str) for label in labels)
    ):
        raise ValueError("Cluster labels must be all integers or all strings")
    if repetitions < 1:
        raise ValueError("Expected positive repetitions")

    groups: dict[Any, list[Fraction]] = {}
    for label, value in zip(labels, x.tolist(), strict=True):
        groups.setdefault(label if isinstance(label, str) else int(label), []).append(Fraction(value))
    names = sorted(groups)
    count = len(names)
    if count < 2:
        raise ValueError("At least two clusters are required")

    exact_sums = [sum(groups[name], Fraction()) for name in names]
    exact_means = [total / len(groups[name]) for name, total in zip(names, exact_sums, strict=True)]
    weights = [len(groups[name]) for name in names]
    sizes = np.array(weights, dtype=np.int64)
    # Scaling by 2**shift keeps count * max(|sum|) below 2**1023, so no resampled total overflows.
    largest = max(map(abs, exact_sums))
    exponent = largest.numerator.bit_length() - largest.denominator.bit_length()
    shift = 1022 - count.bit_length() - exponent
    scale = Fraction(2) ** shift
    sums = np.array([float(total * scale) for total in exact_sums])
    means = [float(value * scale) for value in exact_means]

    rng = np.random.default_rng(seed)
    drawn = rng.integers(count, size=(repetitions, count))
    limits = np.quantile(_estimates(sums[drawn], sizes[drawn]), [0.025, 0.975], axis=1)
    # Every estimate lies between the extreme cluster means; clipping stops rounding from leaving that range.
    low, high = np.ldexp(np.clip(limits, min(means), max(means)), -shift)
    signs = rng.choice([-1.0, 1.0], size=(repetitions, count))
    excess = np.abs(_estimates(sums * signs, sizes)) - np.abs(_estimates(sums, sizes))[:, None]
    # Bounds the rounding error of both statistics: each averages terms no larger than the largest cluster mean.
    margin = (count + 8) * np.finfo(np.float64).eps * max(map(abs, means))

    estimators: dict[str, EstimatorRobustness] = {}
    for i, (key, contributions, estimate) in enumerate((
        ("case_mean", exact_sums, sum(exact_sums, Fraction()) / len(x)),
        ("equal_cluster_mean", exact_means, sum(exact_means, Fraction()) / count),
        ("median_cluster_mean", exact_means, median(exact_means)),
    )):
        use_median = key == "median_cluster_mean"
        sign = (estimate > 0) - (estimate < 0)
        order = sorted(range(count), key=lambda j: -sign * contributions[j])
        minimum = None
        for k in range(1, count if sign else 1):
            remaining = [contributions[j] for j in order[k:]]
            statistic = median(remaining) if use_median else sum(remaining, Fraction())
            if sign * statistic <= 0:
                minimum = k
                break
        omitted = _exact_leave_one_out(contributions, weights if key == "case_mean" else [1] * count, use_median)
        ambiguous = np.abs(excess[i]) <= margin
        exceedances = int((excess[i] > margin).sum())
        if ambiguous.any():
            common = lcm(*(c.denominator for c in contributions))
            integers = np.array([int(c * common) for c in contributions], dtype=object)
            flipped = _exact_statistics(signs[ambiguous].astype(np.int64).astype(object) * integers, use_median)
            exceedances += int((np.abs(flipped) >= abs(_exact_statistics(integers, use_median))).sum())
        estimators[key] = {
            "estimate": float(estimate),
            "sign": sign,
            "bootstrap_ci_low": float(low[i]),
            "bootstrap_ci_high": float(high[i]),
            "sign_flip_p": (1 + exceedances) / (repetitions + 1),
            "leave_one_cluster_out_min": float(min(omitted)),
            "leave_one_cluster_out_max": float(max(omitted)),
            "minimum_clusters_to_erase_sign": minimum,
            "sign_erasing_clusters": None if minimum is None else [names[j] for j in order[:minimum]],
        }
    return {
        "cases": len(x),
        "clusters": count,
        "largest_cluster_cases": int(sizes.max()),
        "seed": seed,
        "repetitions": repetitions,
        "confidence_level": 0.95,
        "scope": "retrospective descriptive stress test of observed cases; sign-flip p-values assume "
        "independent sign-symmetric clusters and are not corrected for multiplicity or selection",
        "estimators": estimators,
    }

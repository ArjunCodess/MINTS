"""Finite-population sensitivity for a hypothetical extension of paired JS scores."""

from collections.abc import Iterable
from fractions import Fraction
from math import log
from typing import TypedDict

JS_LIMIT = log(2)


class SensitivityPoint(TypedDict):
    missing_mean_limit: float
    lower: float
    upper: float


class SelectionBounds(TypedDict):
    hypothetical_extension: bool
    total: int
    observed: int
    missing: int
    coverage: float
    observed_mean: float
    lower: float
    upper: float
    tipping_missing_mean: float | None
    tipping_feasible: bool | None
    sensitivity: list[SensitivityPoint]


def analyze(values: Iterable[float], total: int) -> SelectionBounds:
    """Bound the equally weighted mean across screened scenarios, in nats.

    For the mapped archive, use one implementation-valid `contrast` per scenario
    from `results/mapped_variant/case_scores.csv`. Use `summary.json["selected"]`
    for total and verify it against membership.csv and eligibility.csv. The
    source archive and genomic proxy clusters count different populations or units.
    Scenarios without the required motif, matched sham or common queries may
    have no defined endpoint under the frozen protocol.

    Each JS lies in [0, log(2)], so the paired difference is in
    [-log(2), log(2)]. For a missing-mean limit L, add or subtract missing * L
    from the observed sum, then divide by total. Both endpoints are attainable
    under the range assumption by setting every missing contrast to the
    corresponding limit. The sensitivity grid spans L = 0 to log(2) in tenths
    of log(2). The tipping mean solves for a population mean of zero and may
    lie outside the allowed range. With full coverage both tipping fields are
    None and the interval is a point.
    """
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        raise ValueError("total must be a positive integer")

    contrasts = []
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not -JS_LIMIT <= value <= JS_LIMIT
        ):
            raise ValueError("each contrast must be a number in [-log(2), log(2)]")
        contrasts.append(value)

    observed = len(contrasts)
    if not 1 <= observed <= total:
        raise ValueError("the observed count must be between one and total")

    missing = total - observed
    coverage = observed / total
    # Keep the supplied floats exact until cancellation with the missing total.
    observed_sum = sum((Fraction(value) for value in contrasts), Fraction())
    full_radius = missing * Fraction(JS_LIMIT)
    tipping_mean = float(-observed_sum / missing) if missing else None
    tipping_feasible = abs(observed_sum) <= full_radius if missing else None
    sensitivity: list[SensitivityPoint] = []
    for step in range(11):
        limit = JS_LIMIT * (step / 10)
        radius = missing * Fraction(limit)
        sensitivity.append(
            {
                "missing_mean_limit": limit,
                "lower": float((observed_sum - radius) / total),
                "upper": float((observed_sum + radius) / total),
            }
        )

    return {
        "hypothetical_extension": missing > 0,
        "total": total,
        "observed": observed,
        "missing": missing,
        "coverage": coverage,
        "observed_mean": float(observed_sum / observed),
        "lower": sensitivity[-1]["lower"],
        "upper": sensitivity[-1]["upper"],
        "tipping_missing_mean": tipping_mean,
        "tipping_feasible": tipping_feasible,
        "sensitivity": sensitivity,
    }

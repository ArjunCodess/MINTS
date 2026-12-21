"""Verify the hypothetical selection bounds against explicit completions."""

import csv
import json
from math import log
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

import pytest

from src.selection_bounds import JS_LIMIT, analyze

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "mapped_variant"


def test_sharp_bounds_and_sensitivity_curve() -> None:
    limit = log(2)
    observed = [-limit, limit, -0.2]
    result = analyze(iter(observed), 5)

    assert result["hypothetical_extension"] is True
    assert result["coverage"] == 3 / 5
    assert result["lower"] == pytest.approx(fmean(observed + [-limit] * 2))
    assert result["upper"] == pytest.approx(fmean(observed + [limit] * 2))
    assert result["tipping_missing_mean"] == pytest.approx(0.1)
    assert result["tipping_feasible"] is True
    assert fmean(observed + [0.1] * 2) == 0

    assert [
        point["missing_mean_limit"] for point in result["sensitivity"]
    ] == pytest.approx([limit * step / 10 for step in range(11)])
    for point in result["sensitivity"]:
        cap = point["missing_mean_limit"]
        assert point["lower"] == pytest.approx(fmean(observed + [-cap] * 2))
        assert point["upper"] == pytest.approx(fmean(observed + [cap] * 2))
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("sign", [-1, 1])
def test_tipping_feasibility_at_and_beyond_the_range(sign: int) -> None:
    extreme = sign * log(2)
    boundary = analyze([extreme], 2)
    assert boundary["tipping_missing_mean"] == -extreme
    assert boundary["tipping_feasible"] is True

    beyond = analyze([extreme, extreme], 3)
    assert beyond["tipping_missing_mean"] == -2 * extreme
    assert beyond["tipping_feasible"] is False


@pytest.mark.parametrize(("sign", "endpoint"), [(-1, "upper"), (1, "lower")])
def test_zero_is_attainable_with_one_missing_contrast(
    sign: int, endpoint: Literal["lower", "upper"]
) -> None:
    result = analyze([sign * JS_LIMIT] + [0.0] * 10, 12)

    assert result["tipping_missing_mean"] == -sign * JS_LIMIT
    assert result["tipping_feasible"] is True
    assert result[endpoint] == result["sensitivity"][-1][endpoint] == 0.0


@pytest.mark.parametrize(("sign", "endpoint"), [(-1, "upper"), (1, "lower")])
def test_tiny_residual_excludes_zero_at_the_range_limit(
    sign: int, endpoint: Literal["lower", "upper"]
) -> None:
    residual = 2**-56
    result = analyze([sign * JS_LIMIT, sign * residual], 3)

    assert result["tipping_feasible"] is False
    assert result[endpoint] == result["sensitivity"][-1][endpoint] == sign * residual / 3


@pytest.mark.parametrize(("sign", "endpoint"), [(-1, "upper"), (1, "lower")])
def test_tiny_residual_survives_at_an_interior_sensitivity_point(
    sign: int, endpoint: Literal["lower", "upper"]
) -> None:
    residual = 2**-56
    result = analyze([sign * JS_LIMIT, sign * residual], 4)
    midpoint = result["sensitivity"][5]

    assert midpoint["missing_mean_limit"] == JS_LIMIT / 2
    assert midpoint[endpoint] == sign * residual / 4


def test_full_coverage() -> None:
    result = analyze([-0.2, 0.6], 2)

    assert result["hypothetical_extension"] is False
    assert result["coverage"] == 1
    assert result["missing"] == 0
    assert result["lower"] == result["upper"] == result["observed_mean"]
    assert result["tipping_missing_mean"] is None
    assert result["tipping_feasible"] is None
    for point in result["sensitivity"]:
        assert point["lower"] == point["upper"] == result["observed_mean"]


@pytest.mark.parametrize(
    ("values", "total", "message"),
    [
        ([0.0], 0, "positive integer"),
        ([0.0], -1, "positive integer"),
        ([0.0], 1.0, "positive integer"),
        ([0.0], True, "positive integer"),
        ([], 1, "observed count"),
        ([0.0, 0.0], 1, "observed count"),
        ([float("nan")], 1, "each contrast"),
        ([float("inf")], 1, "each contrast"),
        ([-float("inf")], 1, "each contrast"),
        ([0.7], 1, "each contrast"),
        ([-0.7], 1, "each contrast"),
        ([False], 1, "each contrast"),
        (["0.1"], 1, "each contrast"),
    ],
)
def test_invalid_inputs(values: Any, total: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        analyze(values, total)


def test_archived_screened_scenarios() -> None:
    with (ARCHIVE / "membership.csv").open(encoding="utf-8", newline="") as handle:
        membership = list(csv.DictReader(handle))
    with (ARCHIVE / "eligibility.csv").open(encoding="utf-8", newline="") as handle:
        eligibility = list(csv.DictReader(handle))
    with (ARCHIVE / "case_scores.csv").open(encoding="utf-8", newline="") as handle:
        cases = list(csv.DictReader(handle))
    summary = json.loads((ARCHIVE / "summary.json").read_text(encoding="utf-8"))

    members = [row["variant_id"] for row in membership]
    assert len(members) == len(set(members)) == summary["selected"] == 12_288
    assert [row["variant_id"] for row in eligibility] == members
    matched = {
        row["variant_id"] for row in eligibility if row["matched_control"] == "True"
    }
    assert {row["variant_id"] for row in cases} == matched
    assert len(cases) == len(matched) == summary["implementation_valid"] == 61

    values = []
    for row in cases:
        assert row["implementation_valid"] == "True"
        contrast = float(row["contrast"])
        assert contrast == pytest.approx(
            float(row["variant_divergence"]) - float(row["sham_divergence"]), abs=1e-14
        )
        values.append(contrast)

    result = analyze(values, len(members))
    assert result["hypothetical_extension"] is True
    assert result["observed"] == len(cases)
    assert result["missing"] == 12_227
    assert result["coverage"] == 61 / 12_288
    assert result["observed_mean"] == fmean(values)
    assert result["observed_mean"] < 0
    assert result["lower"] == pytest.approx(fmean(values + [-log(2)] * 12_227))
    assert result["upper"] == pytest.approx(fmean(values + [log(2)] * 12_227))
    tipping_mean = result["tipping_missing_mean"]
    assert tipping_mean is not None and tipping_mean > 0
    assert result["tipping_feasible"] is True
    assert fmean(values + [tipping_mean] * 12_227) == pytest.approx(0, abs=1e-15)

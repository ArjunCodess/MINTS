"""Check the synthetic benchmark with tiny fixtures and independent references.

The fixtures use their own layouts, effects and seeds. Nothing here runs a
planned profile of the frozen Round 2 grid.
"""

import json
from dataclasses import FrozenInstanceError, replace
from math import inf, nan, sqrt
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, cast

import numpy as np
import pytest
from scipy.stats import binomtest, t, ttest_1samp

from src import round2_benchmark as benchmark
from src.round2_benchmark import (
    BenchmarkDesign,
    Calibration,
    DrawOrder,
    Effect,
    Layout,
    Method,
    ProfileCounts,
    Profiles,
    Regime,
    Rng,
    SizeCount,
    StreamIds,
    run_benchmark,
)

DESIGN_PATH = Path(__file__).resolve().parents[1] / "paper" / "round2" / "design.json"
SIZES = (1, 1, 2, 3)
NORMAL = Regime(
    id=0,
    name="independent",
    rho=0.0,
    cluster_effect="normal",
    residual_effect="normal",
    shock_sd=0.0,
    stress=False,
)
SKEWED = replace(
    NORMAL,
    id=1,
    name="skewed",
    rho=0.36,
    cluster_effect="centered_exponential",
    stress=True,
)
SHOCKED = replace(NORMAL, id=2, name="shocked", rho=0.64, shock_sd=0.25, stress=True)
TINY = BenchmarkDesign(
    layouts=(
        Layout(
            id=0,
            name="archive",
            stress=False,
            size_counts=(
                SizeCount(size=1, count=2),
                SizeCount(size=3, count=1),
                SizeCount(size=2, count=1),
            ),
        ),
        Layout(
            id=1,
            name="equal",
            stress=True,
            size_counts=(SizeCount(size=2, count=5),),
        ),
    ),
    regimes=(NORMAL, SKEWED, SHOCKED),
    effects=(Effect(id=0, delta=0.0), Effect(id=1, delta=-1.5)),
    cell_order=("layout_id", "regime_id", "effect_id"),
    alpha=0.2,
    interval_level=0.8,
    monte_carlo_interval="wilson",
    monte_carlo_level=0.9,
    methods=benchmark.METHODS,
    profiles=Profiles(
        full=ProfileCounts(
            replicates_per_cell=6, bootstrap_draws=11, sign_flip_draws=9
        ),
        smoke=ProfileCounts(
            replicates_per_cell=2, bootstrap_draws=5, sign_flip_draws=7
        ),
    ),
    rng=Rng(
        library="numpy",
        bit_generator="PCG64",
        base_seed=77,
        seed_sequence_order=(
            "base_seed",
            "layout_id",
            "regime_id",
            "effect_id",
            "replicate_index",
            "stream_id",
        ),
        stream_ids=StreamIds(simulation=0, bootstrap=1, sign_flip=2),
        index_origin=0,
        draw_batch_rows=4,
        draw_order=DrawOrder(simulation=(), bootstrap="", sign_flip=""),
    ),
    calibration=Calibration(
        profile="full",
        layout_id=1,
        regime_id=0,
        effect_id=0,
        method="cluster_t",
        rejection_rate_inclusive=(0.0, 1.0),
        coverage_inclusive=(0.0, 1.0),
    ),
    profile="full",
)


class ScriptedGenerator:
    """Return prepared draws and record each request."""

    def __init__(self, *draws: Any) -> None:
        self.draws = list(draws)
        self.calls: list[tuple[Any, ...]] = []

    def _next(self, *call: Any) -> Any:
        self.calls.append(call)
        return self.draws.pop(0)

    def standard_normal(self, size: int | None = None) -> Any:
        return self._next("normal", size)

    def standard_exponential(self, size: int) -> Any:
        return self._next("exponential", size)

    def integers(
        self, low: int, high: int, *, size: Any, dtype: Any, endpoint: bool
    ) -> Any:
        assert dtype is np.int64 and endpoint is False
        return self._next("integers", low, high, size)


def scripted(*draws: Any) -> tuple[ScriptedGenerator, np.random.Generator]:
    generator = ScriptedGenerator(*draws)
    return generator, cast(np.random.Generator, generator)


def row_key(row: Any) -> tuple[int, int, int, str]:
    return row["layout_id"], row["regime_id"], row["effect_id"], row["method"]


def test_hand_checked_differences_and_draw_order() -> None:
    effects = np.array([2.0, 0.5])
    residuals = np.array([1.0, -1.0, 0.0])
    levels = np.array([4.0, 5.0, 6.0])

    script, generator = scripted(effects, residuals, levels)
    actual = benchmark._paired_differences([1, 2], SKEWED, 0.5, generator)
    # 0.5 + 0.6 * [1, -0.5, -0.5] + 0.8 * [1, -1, 0]
    assert actual == pytest.approx([1.9, -0.6, 0.2])
    assert script.calls == [("exponential", 2), ("normal", 3), ("normal", 3)]

    script, generator = scripted(effects, residuals, levels, -2.0)
    actual = benchmark._paired_differences([1, 2], SHOCKED, 0.5, generator)
    # 0.5 + 0.8 * [2, 0.5, 0.5] + 0.6 * [1, -1, 0] - 0.25 * 2
    assert actual == pytest.approx([2.2, -0.2, 0.4])
    assert script.calls == [
        ("normal", 2),
        ("normal", 3),
        ("normal", 3),
        ("normal", None),
    ]

    # The cluster effect is still drawn when rho removes it.
    script, generator = scripted(effects, residuals, levels)
    actual = benchmark._paired_differences([1, 2], NORMAL, 0.0, generator)
    assert actual == pytest.approx([1.0, -1.0, 0.0])
    assert script.calls == [("normal", 2), ("normal", 3), ("normal", 3)]


def test_methods_receive_the_component_difference() -> None:
    # At this level the components absorb the difference, unlike D itself.
    _, generator = scripted(np.zeros(2), np.ones(2), np.full(2, 2.0**60))
    actual = benchmark._paired_differences([1, 1], NORMAL, 0.0, generator)
    assert actual.tolist() == [0, 0]


def test_hand_checked_cluster_means() -> None:
    differences = np.array([[4.0, 1.0, 3.0, 0.0, 3.0, 6.0]])
    assert benchmark._cluster_means(differences, [1, 2, 3]).tolist() == [[4, 2, 3]]


def test_hand_checked_bootstrap_batches_and_linear_quantiles() -> None:
    means = np.array([0.0, 4.0])
    script, generator = scripted(
        np.array([[0, 0], [1, 1]]), np.array([[0, 1], [0, 0]]), np.array([[1, 1]])
    )
    interval = benchmark._bootstrap_interval(means, generator, 5, 2, 0.2)
    # Sorted resampled means are 0, 0, 2, 4, 4; quantile positions are 0.4 and 3.6.
    assert interval == pytest.approx((0, 4))
    assert script.calls == [("integers", 0, 2, (rows, 2)) for rows in (2, 2, 1)]

    _, generator = scripted(np.array([[0, 0], [0, 1], [1, 1]]))
    # Sorted means are 0, 2, 4; quantile positions are 0.5 and 1.5.
    assert benchmark._bootstrap_interval(means, generator, 3, 64, 0.5) == pytest.approx(
        (1, 3)
    )


def test_hand_checked_sign_flip_with_inclusive_ties() -> None:
    patterns = np.array([[(i >> j) & 1 for j in range(3)] for i in range(8)])
    # |+-1 +-2 +-3| reaches the observed 6 only for the two uniform patterns.
    script, generator = scripted(patterns[:5], patterns[5:])
    p_value = benchmark._sign_flip_p_value(np.array([1.0, 2.0, 3.0]), generator, 8, 5)
    assert p_value == 3 / 9
    assert script.calls == [("integers", 0, 2, (5, 3)), ("integers", 0, 2, (3, 3))]

    # With observed |1 + 2 - 3| = 0, every draw is at least as extreme.
    _, generator = scripted(patterns)
    assert (
        benchmark._sign_flip_p_value(np.array([1.0, 2.0, -3.0]), generator, 8, 8) == 1
    )


@pytest.mark.parametrize(
    ("last_mean", "expected_p_value"),
    [(0.1, 1.0), (np.nextafter(0.1, 0.0), 1.0), (np.nextafter(0.1, 1.0), 0.5)],
)
def test_sign_flip_compares_cancelling_pairs_exactly(
    last_mean: float, expected_p_value: float
) -> None:
    means = np.array([-0.1, 1.0, 0.2, last_mean])
    _, generator = scripted(np.array([[0, 1, 1, 0]]))
    assert benchmark._sign_flip_p_value(means, generator, 1, 1) == expected_p_value


@pytest.mark.parametrize("clusters", [2, 7, 20, 60, 137])
def test_identity_and_reversal_tie_exactly(clusters: int) -> None:
    source = np.random.default_rng(5)
    bits = np.repeat([[0], [1]], clusters, axis=1)
    for _ in range(50):
        _, generator = scripted(bits)
        means = source.normal(0.1, 1, clusters)
        assert benchmark._sign_flip_p_value(means, generator, 2, 2) == 1


@pytest.mark.parametrize("shape", [(40, 2), (40, 7), (40, 61)])
def test_student_t_matches_scipy(shape: tuple[int, int]) -> None:
    values = np.random.default_rng(11).normal(0.3, 1, shape)
    actual = benchmark._student_t(values, 0.1)
    expected = ttest_1samp(values, 0, axis=1)
    interval = expected.confidence_interval(0.9)

    assert actual.estimates == pytest.approx(values.mean(axis=1))
    assert actual.rejected.tolist() == (expected.pvalue <= 0.1).tolist()
    assert 0 < actual.rejected.sum() < shape[0]
    assert actual.interval is not None
    assert actual.interval[0] == pytest.approx(interval.low)
    assert actual.interval[1] == pytest.approx(interval.high)


def test_student_t_hand_check_and_zero_standard_error() -> None:
    values = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    result = benchmark._student_t(values, 0.05)
    # Two degrees of freedom: critical value 4.302653, standard error 1/sqrt(3).
    # The first statistic is 2 * sqrt(3) = 3.46, so it does not reject.
    half_width = 4.302652729911275 / sqrt(3)
    assert result.interval is not None
    assert result.interval[0] == pytest.approx([2 - half_width, 0, 2])
    assert result.interval[1] == pytest.approx([2 + half_width, 0, 2])
    assert result.rejected.tolist() == [False, False, True]


def test_student_t_uses_exact_constant_for_estimate_and_interval() -> None:
    result = benchmark._student_t(np.full((1, 60), 0.1), 0.05)
    assert result.estimates.tolist() == [0.1]
    assert result.interval is not None
    assert result.interval[0].tolist() == [0.1]
    assert result.interval[1].tolist() == [0.1]
    assert result.rejected.tolist() == [True]


def test_student_t_is_calibrated_for_independent_normals() -> None:
    differences = np.random.default_rng(404).normal(size=(20_000, 24))
    result = benchmark._student_t(benchmark._cluster_means(differences, [3] * 8), 0.05)
    assert result.interval is not None
    covered = (result.interval[0] <= 0) & (0 <= result.interval[1])
    # Six binomial standard errors around the exact level.
    assert result.rejected.mean() == pytest.approx(0.05, abs=0.0093)
    assert covered.mean() == pytest.approx(0.95, abs=0.0093)


@pytest.mark.parametrize("denominator", [1, 12, 2000])
@pytest.mark.parametrize("level", [0.8, 0.95])
def test_wilson_matches_scipy(denominator: int, level: float) -> None:
    for successes in {0, denominator // 3, denominator}:
        low, high = benchmark._wilson(successes, denominator, level)
        expected = binomtest(successes, denominator).proportion_ci(level, "wilson")
        assert (low, high) == pytest.approx((expected.low, expected.high), abs=1e-14)
        assert 0 <= low <= successes / denominator <= high <= 1


def reference_stream(cell: tuple[int, int, int], replicate: int, stream: int) -> Any:
    seed = np.random.SeedSequence([77, *cell, replicate, stream])
    return np.random.Generator(np.random.PCG64(seed))


def reference_batches(
    generator: np.random.Generator, high: int, draws: int, clusters: int
) -> list[list[int]]:
    rows: list[list[int]] = []
    while len(rows) < draws:
        size = (min(4, draws - len(rows)), clusters)
        rows += generator.integers(0, high, size=size, dtype=np.int64).tolist()
    return rows


def reference_t(
    values: list[float], delta: float, alpha: float
) -> tuple[float, bool, bool, float]:
    estimate = fmean(values)
    error = stdev(values) / sqrt(len(values))
    critical = float(t.isf(alpha / 2, len(values) - 1))
    return (
        estimate,
        abs(estimate) >= critical * error,
        abs(estimate - delta) <= critical * error,
        2 * critical * error,
    )


def reference_cell(
    cell: tuple[int, int, int], sizes: list[int]
) -> dict[str, list[tuple[float, bool, bool | None, float | None]]]:
    """Scalar re-derivation of (estimate, rejected, covered, width) per replicate."""
    regime = TINY.regimes[cell[1]]
    delta = TINY.effects[cell[2]].delta
    clusters = len(sizes)
    results: dict[str, list[Any]] = {method.id: [] for method in TINY.methods}
    for replicate in range(6):
        rng = reference_stream(cell, replicate, 0)
        if regime.cluster_effect == "normal":
            u = rng.standard_normal(clusters).tolist()
        else:
            u = [value - 1 for value in rng.standard_exponential(clusters).tolist()]
        e = rng.standard_normal(sum(sizes)).tolist()
        rng.standard_normal(sum(sizes))
        shock = regime.shock_sd * rng.standard_normal() if regime.shock_sd else 0.0
        residuals = iter(e)
        groups = [
            [
                delta
                + sqrt(regime.rho) * u[g]
                + sqrt(1 - regime.rho) * next(residuals)
                + shock
                for _ in range(size)
            ]
            for g, size in enumerate(sizes)
        ]
        means = [fmean(group) for group in groups]
        estimate = fmean(means)

        rows = reference_batches(
            reference_stream(cell, replicate, 1), clusters, 11, clusters
        )
        resampled = sorted(fmean(means[g] for g in row) for row in rows)
        # With 11 draws and alpha 0.2, the quantiles are order statistics 1 and 9.
        low, high = resampled[1], resampled[9]
        results["cluster_percentile_bootstrap"].append(
            (estimate, not low <= 0 <= high, low <= delta <= high, high - low)
        )

        rows = reference_batches(reference_stream(cell, replicate, 2), 2, 9, clusters)
        extreme = sum(
            abs(fmean((2 * bit - 1) * mean for bit, mean in zip(row, means)))
            >= abs(estimate) - 1e-12
            for row in rows
        )
        results["cluster_sign_flip"].append(
            (estimate, (1 + extreme) / 10 <= 0.2, None, None)
        )
        results["cluster_t"].append(reference_t(means, delta, 0.2))
        cases = [value for group in groups for value in group]
        results["paired_case_t"].append(reference_t(cases, delta, 0.2))
    return results


def test_grid_matches_scalar_reference() -> None:
    result = run_benchmark(SIZES, TINY)
    rows = iter(result["rows"])
    for layout_id, sizes in enumerate(([1, 1, 2, 3], [2] * 5)):
        for regime_id in range(3):
            for effect_id, delta in enumerate((0.0, -1.5)):
                cell = (layout_id, regime_id, effect_id)
                for method, expected in reference_cell(cell, sizes).items():
                    row = next(rows)
                    estimates, rejected, covered, widths = zip(*expected)
                    errors = [estimate - delta for estimate in estimates]
                    assert row_key(row) == (*cell, method)
                    assert row["mean_estimate"] == pytest.approx(fmean(estimates))
                    assert row["bias"] == pytest.approx(fmean(errors))
                    assert row["rmse"] == pytest.approx(
                        sqrt(fmean(error**2 for error in errors))
                    )
                    assert row["rejection"]["successes"] == sum(rejected)
                    if method == "cluster_sign_flip":
                        assert row["coverage"] is None
                        assert row["mean_interval_width"] is None
                        continue
                    assert row["coverage"] is not None
                    assert row["coverage"]["successes"] == sum(covered)
                    assert row["mean_interval_width"] == pytest.approx(fmean(widths))
    assert next(rows, None) is None


def test_result_metadata_and_consistent_counts() -> None:
    result = run_benchmark(SIZES, TINY)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["layouts"] == [
        {"id": 0, "name": "archive", "stress": False, "sizes": [1, 1, 2, 3]},
        {"id": 1, "name": "equal", "stress": True, "sizes": [2] * 5},
    ]
    draws = {
        "cluster_percentile_bootstrap": (11, 0),
        "cluster_sign_flip": (0, 9),
        "cluster_t": (0, 0),
        "paired_case_t": (0, 0),
    }
    for row in result["rows"]:
        assert row["regime"]["stress"] is (row["regime_id"] > 0)
        assert row["replicates"] == 6
        assert (row["bootstrap_draws"], row["sign_flip_draws"]) == draws[row["method"]]
        null = row["target"] == 0
        assert row["rejection_kind"] == ("type_i_error" if null else "power")
        for rate in (row["rejection"], row["coverage"]):
            if rate is not None:
                assert type(rate["successes"]) is int and rate["denominator"] == 6
                assert rate["rate"] == rate["successes"] / 6
                assert rate["mc_interval"][0] <= rate["rate"] <= rate["mc_interval"][1]
        # At delta = 0 an interval excludes zero exactly when it misses the target.
        if null and row["coverage"] is not None:
            total = row["coverage"]["successes"] + row["rejection"]["successes"]
            assert total == 6


def test_reproducible_and_invariant_to_size_order() -> None:
    expected = run_benchmark(SIZES, TINY)
    assert run_benchmark(SIZES, TINY) == expected
    assert run_benchmark([3, 1, 2, 1], TINY) == expected
    reseeded = replace(TINY, rng=replace(TINY.rng, base_seed=78))
    assert run_benchmark(SIZES, reseeded)["rows"] != expected["rows"]


@pytest.mark.parametrize(
    ("rejection", "coverage", "status"),
    [
        ((0.0, 1.0), (0.0, 1.0), "pass"),
        ((1.1, 1.2), (0.0, 1.0), "fail"),
        ((0.0, 1.0), (1.1, 1.2), "fail"),
        ((1.1, 1.2), (1.1, 1.2), "fail"),
    ],
)
def test_calibration_failure_is_reported_without_dropping_rows(
    rejection: tuple[float, float], coverage: tuple[float, float], status: str
) -> None:
    calibration = replace(
        TINY.calibration,
        rejection_rate_inclusive=rejection,
        coverage_inclusive=coverage,
    )
    result = run_benchmark(SIZES, replace(TINY, calibration=calibration))
    assert result["diagnostics"]["normal_t_calibration"] == {
        "status": status,
        "rejection_pass": rejection == (0.0, 1.0),
        "coverage_pass": coverage == (0.0, 1.0),
    }
    assert result["rows"] == run_benchmark(SIZES, TINY)["rows"]


def test_calibration_bounds_are_inclusive() -> None:
    rows = run_benchmark(SIZES, TINY)["rows"]
    row = next(row for row in rows if row_key(row) == (1, 0, 0, "cluster_t"))
    assert row["coverage"] is not None
    rejection, coverage = row["rejection"]["rate"], row["coverage"]["rate"]
    calibration = replace(
        TINY.calibration,
        rejection_rate_inclusive=(rejection, rejection),
        coverage_inclusive=(coverage, coverage),
    )
    result = run_benchmark(SIZES, replace(TINY, calibration=calibration))
    assert result["diagnostics"]["normal_t_calibration"]["status"] == "pass"


def test_smoke_profile_uses_its_counts_and_skips_calibration() -> None:
    result = run_benchmark(SIZES, replace(TINY, profile="smoke"))
    assert result["profile"] == "smoke"
    assert len(result["rows"]) == 2 * 3 * 2 * 4
    assert {row["replicates"] for row in result["rows"]} == {2}
    assert {row["bootstrap_draws"] for row in result["rows"]} == {0, 5}
    assert {row["sign_flip_draws"] for row in result["rows"]} == {0, 7}
    assert result["diagnostics"]["normal_t_calibration"] == {
        "status": "not_run",
        "rejection_pass": None,
        "coverage_pass": None,
    }


@pytest.mark.parametrize(
    "sizes", [(), (1, 1, 2), (1, 1, 2, 4), (1, 1, 2, 3.0), (True, 1, 2, 3)]
)
def test_rejects_sizes_that_disagree_with_the_archive_layout(sizes: Any) -> None:
    with pytest.raises(ValueError, match="cluster sizes"):
        run_benchmark(sizes, TINY)


@pytest.mark.parametrize(
    "changes",
    [
        {"profile": "other"},
        {"methods": benchmark.METHODS[::-1]},
        {"cell_order": ("regime_id", "layout_id", "effect_id")},
        {"monte_carlo_interval": "wald"},
        {"monte_carlo_level": 1.0},
        {"interval_level": 0.95},
        {"alpha": 0.0, "interval_level": 1.0},
        {"rng": replace(TINY.rng, bit_generator="MT19937")},
        {"rng": replace(TINY.rng, index_origin=1)},
        {"rng": replace(TINY.rng, draw_batch_rows=0)},
        {"rng": replace(TINY.rng, base_seed=-1)},
        {"rng": replace(TINY.rng, seed_sequence_order=("base_seed",))},
        {
            "rng": replace(
                TINY.rng, stream_ids=StreamIds(simulation=0, bootstrap=1, sign_flip=1)
            )
        },
        {"layouts": TINY.layouts[::-1]},
        {"layouts": (replace(TINY.layouts[0], name="other"),)},
        {
            "layouts": (
                TINY.layouts[0],
                replace(TINY.layouts[1], size_counts=(SizeCount(size=3, count=1),)),
            )
        },
        {"regimes": (replace(NORMAL, rho=1.1),)},
        {"regimes": (replace(NORMAL, rho=nan),)},
        {"regimes": (replace(NORMAL, shock_sd=-0.1),)},
        {"regimes": (replace(NORMAL, cluster_effect=cast(Any, "uniform")),)},
        {"effects": (Effect(id=0, delta=inf),)},
        {"effects": ()},
        {"calibration": replace(TINY.calibration, method="cluster_sign_flip")},
        {"calibration": replace(TINY.calibration, effect_id=2)},
    ],
)
def test_rejects_unsupported_protocols(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        run_benchmark(SIZES, replace(TINY, **changes))


def test_inputs_are_frozen_and_keyword_only() -> None:
    with pytest.raises(FrozenInstanceError):
        cast(Any, TINY).alpha = 0.1
    with pytest.raises(TypeError):
        cast(Any, SizeCount)(1, 2)


def frozen_design(fields: dict[str, Any], profile: Any) -> BenchmarkDesign:
    """Construct the frozen design as the report adapter is specified to do."""
    rng, calibration = fields["rng"], fields["calibration"]
    order = rng["draw_order"]
    converted: dict[str, Any] = fields | {
        "layouts": tuple(
            Layout(
                **layout
                | {"size_counts": tuple(SizeCount(**c) for c in layout["size_counts"])}
            )
            for layout in fields["layouts"]
        ),
        "regimes": tuple(Regime(**regime) for regime in fields["regimes"]),
        "effects": tuple(Effect(**effect) for effect in fields["effects"]),
        "cell_order": tuple(fields["cell_order"]),
        "methods": tuple(Method(**method) for method in fields["methods"]),
        "profiles": Profiles(
            **{key: ProfileCounts(**value) for key, value in fields["profiles"].items()}
        ),
        "rng": Rng(
            **rng
            | {
                "seed_sequence_order": tuple(rng["seed_sequence_order"]),
                "stream_ids": StreamIds(**rng["stream_ids"]),
                "draw_order": DrawOrder(
                    **order | {"simulation": tuple(order["simulation"])}
                ),
            }
        ),
        "calibration": Calibration(
            **calibration
            | {
                key: tuple(calibration[key])
                for key in ("rejection_rate_inclusive", "coverage_inclusive")
            }
        ),
    }
    return BenchmarkDesign(**converted, profile=profile)


@pytest.mark.parametrize("profile", ["full", "smoke"])
def test_tracked_design_constructs_and_defines_the_result_shape(
    monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    contract = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
    design = frozen_design(contract["benchmark"], profile)
    layouts = benchmark._validate([2] + [1] * 59, design)
    assert layouts == [[1] * 59 + [2], [3] * 20]

    # Constant differences and tiny counts check the shape without simulating
    # any cell of the planned grid.
    monkeypatch.setattr(
        benchmark,
        "_paired_differences",
        lambda sizes, regime, delta, generator: np.full(sum(sizes), 1.0),
    )
    tiny = ProfileCounts(replicates_per_cell=2, bootstrap_draws=3, sign_flip_draws=3)
    result = run_benchmark(
        [2] + [1] * 59, replace(design, profiles=Profiles(full=tiny, smoke=tiny))
    )

    keys = contract["benchmark_result"]
    assert list(result) == keys["top_level_keys"]
    assert all(list(layout) == keys["layout_keys"] for layout in result["layouts"])
    assert [row_key(row) for row in result["rows"]] == [
        (layout, regime, effect, method["id"])
        for layout in range(2)
        for regime in range(4)
        for effect in range(5)
        for method in contract["benchmark"]["methods"]
    ]
    for row in result["rows"]:
        assert list(row) == keys["row_keys"]
        assert list(row["rejection"]) == keys["rate_keys"]
        assert row["regime"] == contract["benchmark"]["regimes"][row["regime_id"]]
        assert (
            row["target"] == contract["benchmark"]["effects"][row["effect_id"]]["delta"]
        )
        assert (row["coverage"] is None) == (row["method"] == "cluster_sign_flip")
    assert list(result["diagnostics"]) == keys["diagnostic_keys"]
    diagnostic = result["diagnostics"]["normal_t_calibration"]
    assert list(diagnostic) == keys["calibration_keys"]
    assert diagnostic["status"] == ("fail" if profile == "full" else "not_run")

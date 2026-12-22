"""Synthetic calibration of the clustered paired-difference procedures.

Every value is simulated in standardized units. The only archive-derived input
is the multiset of cluster sizes. The frozen contract is the `benchmark` and
`benchmark_result` sections of `paper/round2/design.json`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose, isfinite, sqrt
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri, stdtr, stdtrit

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Profile = Literal["full", "smoke"]


@dataclass(frozen=True, kw_only=True)
class SizeCount:
    size: int
    count: int


@dataclass(frozen=True, kw_only=True)
class Layout:
    id: int
    name: str
    stress: bool
    size_counts: tuple[SizeCount, ...]


@dataclass(frozen=True, kw_only=True)
class Regime:
    id: int
    name: str
    rho: float
    cluster_effect: Literal["normal", "centered_exponential"]
    residual_effect: Literal["normal"]
    shock_sd: float
    stress: bool


@dataclass(frozen=True, kw_only=True)
class Effect:
    id: int
    delta: float


@dataclass(frozen=True, kw_only=True)
class Method:
    id: str
    estimate: str
    interval: str | None
    rejection: str


@dataclass(frozen=True, kw_only=True)
class ProfileCounts:
    replicates_per_cell: int
    bootstrap_draws: int
    sign_flip_draws: int


@dataclass(frozen=True, kw_only=True)
class Profiles:
    full: ProfileCounts
    smoke: ProfileCounts


@dataclass(frozen=True, kw_only=True)
class StreamIds:
    simulation: int
    bootstrap: int
    sign_flip: int


@dataclass(frozen=True, kw_only=True)
class DrawOrder:
    simulation: tuple[str, ...]
    bootstrap: str
    sign_flip: str


@dataclass(frozen=True, kw_only=True)
class Rng:
    library: str
    bit_generator: str
    base_seed: int
    seed_sequence_order: tuple[str, ...]
    stream_ids: StreamIds
    index_origin: int
    draw_batch_rows: int
    draw_order: DrawOrder


@dataclass(frozen=True, kw_only=True)
class Calibration:
    profile: Profile
    layout_id: int
    regime_id: int
    effect_id: int
    method: str
    rejection_rate_inclusive: tuple[float, float]
    coverage_inclusive: tuple[float, float]


@dataclass(frozen=True, kw_only=True)
class BenchmarkDesign:
    layouts: tuple[Layout, ...]
    regimes: tuple[Regime, ...]
    effects: tuple[Effect, ...]
    cell_order: tuple[str, ...]
    alpha: float
    interval_level: float
    monte_carlo_interval: str
    monte_carlo_level: float
    methods: tuple[Method, ...]
    profiles: Profiles
    rng: Rng
    calibration: Calibration
    profile: Profile


class LayoutRow(TypedDict):
    id: int
    name: str
    stress: bool
    sizes: list[int]


class RegimeRow(TypedDict):
    id: int
    name: str
    rho: float
    cluster_effect: str
    residual_effect: str
    shock_sd: float
    stress: bool


class Rate(TypedDict):
    successes: int
    denominator: int
    rate: float
    mc_interval: list[float]


class BenchmarkRow(TypedDict):
    layout_id: int
    regime_id: int
    effect_id: int
    regime: RegimeRow
    method: str
    target: float
    rejection_kind: Literal["type_i_error", "power"]
    replicates: int
    bootstrap_draws: int
    sign_flip_draws: int
    mean_estimate: float
    bias: float
    rmse: float
    mean_interval_width: float | None
    coverage: Rate | None
    rejection: Rate


class CalibrationResult(TypedDict):
    status: Literal["pass", "fail", "not_run"]
    rejection_pass: bool | None
    coverage_pass: bool | None


class Diagnostics(TypedDict):
    normal_t_calibration: CalibrationResult


class BenchmarkResult(TypedDict):
    profile: Profile
    layouts: list[LayoutRow]
    rows: list[BenchmarkRow]
    diagnostics: Diagnostics


@dataclass(frozen=True, kw_only=True)
class _Outcome:
    """Per-replicate results of one method in one cell."""

    estimates: FloatArray
    rejected: BoolArray
    interval: tuple[FloatArray, FloatArray] | None
    bootstrap_draws: int = 0
    sign_flip_draws: int = 0


ARCHIVE_LAYOUT = "archive"
CELL_ORDER = ("layout_id", "regime_id", "effect_id")
SEED_ORDER = ("base_seed", *CELL_ORDER, "replicate_index", "stream_id")
METHODS = (
    Method(
        id="cluster_percentile_bootstrap",
        estimate="equal_cluster_mean",
        interval="linear_percentile",
        rejection="interval_excludes_zero",
    ),
    Method(
        id="cluster_sign_flip",
        estimate="equal_cluster_mean",
        interval=None,
        rejection="two_sided_add_one_inclusive_sign_flip",
    ),
    Method(
        id="cluster_t",
        estimate="equal_cluster_mean",
        interval="student_t",
        rejection="two_sided_student_t",
    ),
    Method(
        id="paired_case_t",
        estimate="case_mean",
        interval="student_t",
        rejection="two_sided_student_t",
    ),
)


def run_benchmark(
    cluster_sizes: Sequence[int], design: BenchmarkDesign
) -> BenchmarkResult:
    """Run every declared cell and method for `design.profile`.

    `cluster_sizes` is the archive multiset in any order and must equal the
    archive layout's declared counts. A failed calibration check is reported in
    `diagnostics` and never raises or removes rows. Raises ValueError for sizes
    that disagree with the design or for a protocol this module does not
    implement.
    """
    layout_sizes = _validate(cluster_sizes, design)
    rows: list[BenchmarkRow] = []
    for layout, sizes in zip(design.layouts, layout_sizes, strict=True):
        for regime in design.regimes:
            for effect in design.effects:
                rows.extend(_run_cell(design, layout, sizes, regime, effect))

    return {
        "profile": design.profile,
        "layouts": [
            {
                "id": layout.id,
                "name": layout.name,
                "stress": layout.stress,
                "sizes": sizes,
            }
            for layout, sizes in zip(design.layouts, layout_sizes, strict=True)
        ],
        "rows": rows,
        "diagnostics": {"normal_t_calibration": _calibration(design, rows)},
    }


def _validate(cluster_sizes: Sequence[int], design: BenchmarkDesign) -> list[list[int]]:
    """Return ascending sizes per layout after checking the protocol."""
    if design.profile not in ("full", "smoke"):
        raise ValueError("profile must be 'full' or 'smoke'")
    if design.methods != METHODS:
        raise ValueError("methods must match the implemented procedures in order")
    if design.cell_order != CELL_ORDER or design.monte_carlo_interval != "wilson":
        raise ValueError("unsupported cell order or Monte Carlo interval")

    rng = design.rng
    if (rng.library, rng.bit_generator, rng.index_origin) != ("numpy", "PCG64", 0):
        raise ValueError("streams require NumPy PCG64 and zero-based indices")
    if rng.seed_sequence_order != SEED_ORDER:
        raise ValueError("unsupported seed sequence order")
    streams = (
        rng.stream_ids.simulation,
        rng.stream_ids.bootstrap,
        rng.stream_ids.sign_flip,
    )
    if min(rng.base_seed, *streams) < 0 or len(set(streams)) != len(streams):
        raise ValueError("seeds must be nonnegative and stream IDs distinct")

    counts = _profile_counts(design)
    if (
        min(
            rng.draw_batch_rows,
            counts.replicates_per_cell,
            counts.bootstrap_draws,
            counts.sign_flip_draws,
        )
        < 1
    ):
        raise ValueError("replicate, draw and batch counts must be positive")
    if not 0 < design.alpha < 1 or not 0 < design.monte_carlo_level < 1:
        raise ValueError("alpha and the Monte Carlo level must lie in (0, 1)")
    if not isclose(design.interval_level, 1 - design.alpha):
        raise ValueError("interval_level must equal 1 - alpha")

    for entries in (design.layouts, design.regimes, design.effects):
        if not entries or [entry.id for entry in entries] != list(range(len(entries))):
            raise ValueError("IDs must be zero-based and follow declared order")
    for regime in design.regimes:
        if not 0 <= regime.rho <= 1:
            raise ValueError("rho must lie in [0, 1]")
        if not isfinite(regime.shock_sd) or regime.shock_sd < 0:
            raise ValueError("shock_sd must be finite and nonnegative")
        if (
            regime.cluster_effect not in ("normal", "centered_exponential")
            or regime.residual_effect != "normal"
        ):
            raise ValueError("unsupported effect distribution")
    if not all(isfinite(effect.delta) for effect in design.effects):
        raise ValueError("effects must be finite")
    check = design.calibration
    if (
        check.layout_id not in range(len(design.layouts))
        or check.regime_id not in range(len(design.regimes))
        or check.effect_id not in range(len(design.effects))
        or not any(m.id == check.method and m.interval for m in design.methods)
    ):
        raise ValueError("calibration must name a declared cell and interval method")

    if any(type(size) is not int for size in cluster_sizes):
        raise ValueError("cluster sizes must be integers")
    layout_sizes = [
        sorted(
            size_count.size
            for size_count in layout.size_counts
            for _ in range(size_count.count)
        )
        for layout in design.layouts
    ]
    if any(len(sizes) < 2 or sizes[0] < 1 for sizes in layout_sizes):
        raise ValueError("each layout needs at least two nonempty clusters")
    archive = [
        sizes
        for layout, sizes in zip(design.layouts, layout_sizes, strict=True)
        if layout.name == ARCHIVE_LAYOUT
    ]
    if len(archive) != 1 or sorted(cluster_sizes) != archive[0]:
        raise ValueError("cluster sizes disagree with the declared archive layout")
    return layout_sizes


def _profile_counts(design: BenchmarkDesign) -> ProfileCounts:
    return design.profiles.full if design.profile == "full" else design.profiles.smoke


def _run_cell(
    design: BenchmarkDesign,
    layout: Layout,
    sizes: list[int],
    regime: Regime,
    effect: Effect,
) -> list[BenchmarkRow]:
    counts = _profile_counts(design)
    streams = design.rng.stream_ids
    batch_rows = design.rng.draw_batch_rows

    def generator(replicate: int, stream_id: int) -> np.random.Generator:
        entropy = [
            design.rng.base_seed,
            layout.id,
            regime.id,
            effect.id,
            replicate,
            stream_id,
        ]
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))

    replicates = counts.replicates_per_cell
    differences = np.empty((replicates, sum(sizes)))
    for replicate in range(replicates):
        differences[replicate] = _paired_differences(
            sizes, regime, effect.delta, generator(replicate, streams.simulation)
        )
    cluster_means = _cluster_means(differences, sizes)
    estimates = cluster_means.mean(axis=1)

    low, high, p_values = np.empty((3, replicates))
    for replicate, means in enumerate(cluster_means):
        low[replicate], high[replicate] = _bootstrap_interval(
            means,
            generator(replicate, streams.bootstrap),
            counts.bootstrap_draws,
            batch_rows,
            design.alpha,
        )
        p_values[replicate] = _sign_flip_p_value(
            means,
            generator(replicate, streams.sign_flip),
            counts.sign_flip_draws,
            batch_rows,
        )

    outcomes = (
        _Outcome(
            estimates=estimates,
            rejected=(low > 0) | (high < 0),
            interval=(low, high),
            bootstrap_draws=counts.bootstrap_draws,
        ),
        _Outcome(
            estimates=estimates,
            rejected=p_values <= design.alpha,
            interval=None,
            sign_flip_draws=counts.sign_flip_draws,
        ),
        _student_t(cluster_means, design.alpha),
        _student_t(differences, design.alpha),
    )
    return [
        _summarize(design, layout, regime, effect, method, outcome)
        for method, outcome in zip(design.methods, outcomes, strict=True)
    ]


def _paired_differences(
    sizes: Sequence[int],
    regime: Regime,
    delta: float,
    generator: np.random.Generator,
) -> FloatArray:
    """Simulate X - Y in contiguous case order, drawing U, E, L, then any shock."""
    clusters = len(sizes)
    cases = sum(sizes)
    if regime.cluster_effect == "centered_exponential":
        cluster_effect = generator.standard_exponential(clusters) - 1
    else:
        cluster_effect = generator.standard_normal(clusters)
    residual = generator.standard_normal(cases)
    level = generator.standard_normal(cases)

    difference = (
        delta
        + sqrt(regime.rho) * np.repeat(cluster_effect, sizes)
        + sqrt(1 - regime.rho) * residual
    )
    if regime.shock_sd > 0:
        difference = difference + regime.shock_sd * generator.standard_normal()
    x = level + difference / 2
    y = level - difference / 2
    return x - y


def _cluster_means(differences: FloatArray, sizes: Sequence[int]) -> FloatArray:
    size_array = np.asarray(sizes, dtype=np.int64)
    starts = np.cumsum(size_array) - size_array
    means: FloatArray = np.add.reduceat(differences, starts, axis=1) / size_array
    return means


def _bootstrap_interval(
    means: FloatArray,
    generator: np.random.Generator,
    draws: int,
    batch_rows: int,
    alpha: float,
) -> tuple[float, float]:
    clusters = means.size
    resampled = np.empty(draws)
    for start in range(0, draws, batch_rows):
        stop = min(start + batch_rows, draws)
        indices = generator.integers(
            0, clusters, size=(stop - start, clusters), dtype=np.int64, endpoint=False
        )
        resampled[start:stop] = means[indices].mean(axis=1)
    low, high = np.quantile(resampled, (alpha / 2, 1 - alpha / 2), method="linear")
    return float(low), float(high)


def _sign_flip_p_value(
    means: FloatArray, generator: np.random.Generator, draws: int, batch_rows: int
) -> float:
    clusters = means.size
    observed = np.abs(means.sum())
    # Each sum has at most clusters - 1 rounding steps and an absolute sum
    # of terms bounded by clusters * max(abs(means)). Allow for both sums.
    roundoff = 4 * clusters**2 * np.finfo(np.float64).eps * np.max(np.abs(means))
    exact_terms: list[int] | None = None
    exact_observed = 0
    extreme = 0
    for start in range(0, draws, batch_rows):
        rows = min(batch_rows, draws - start)
        bits = generator.integers(
            0, 2, size=(rows, clusters), dtype=np.int64, endpoint=False
        )
        flipped = np.abs(np.where(bits == 1, means, -means).sum(axis=1))
        gap = flipped - observed
        definite = np.isfinite(gap) & (np.abs(gap) > roundoff)
        extreme += int(np.count_nonzero(definite & (gap > 0)))

        ambiguous_rows = np.flatnonzero(~definite)
        if not ambiguous_rows.size:
            continue
        candidates = bits[ambiguous_rows]
        # Uniform signs preserve the absolute sum exactly.
        mixed = np.any(candidates != candidates[:, :1], axis=1)
        mixed_count = int(np.count_nonzero(mixed))
        extreme += len(candidates) - mixed_count
        if mixed_count:
            if exact_terms is None:
                # Binary floats share a power-of-two denominator, so scaled
                # integer sums distinguish exact ties from rounded ties.
                ratios = [float(mean).as_integer_ratio() for mean in means]
                denominator = max(divisor for _, divisor in ratios)
                exact_terms = [
                    value * (denominator // divisor) for value, divisor in ratios
                ]
                exact_observed = abs(sum(exact_terms))
            for row in candidates[mixed].tolist():
                exact_flipped = sum(
                    term if bit else -term
                    for term, bit in zip(exact_terms, row, strict=True)
                )
                extreme += abs(exact_flipped) >= exact_observed
    return (1 + extreme) / (1 + draws)


def _student_t(values: FloatArray, alpha: float) -> _Outcome:
    """One-sample two-sided t test and interval for each row."""
    count = values.shape[1]
    estimates = values.mean(axis=1)
    standard_error = values.std(axis=1, ddof=1) / sqrt(count)
    constant = np.all(values == values[:, :1], axis=1)
    estimates[constant] = values[constant, 0]
    standard_error[constant] = 0
    half_width = stdtrit(count - 1, 1 - alpha / 2) * standard_error

    degenerate = standard_error == 0
    statistic = np.abs(estimates) / np.where(degenerate, 1, standard_error)
    p_values = np.where(
        degenerate,
        np.where(estimates == 0, 1.0, 0.0),
        2 * stdtr(count - 1, -statistic),
    )
    return _Outcome(
        estimates=estimates,
        rejected=p_values <= alpha,
        interval=(estimates - half_width, estimates + half_width),
    )


def _summarize(
    design: BenchmarkDesign,
    layout: Layout,
    regime: Regime,
    effect: Effect,
    method: Method,
    outcome: _Outcome,
) -> BenchmarkRow:
    delta = effect.delta
    errors = outcome.estimates - delta
    width: float | None = None
    coverage: Rate | None = None
    if outcome.interval is not None:
        low, high = outcome.interval
        width = float((high - low).mean())
        coverage = _rate((low <= delta) & (delta <= high), design.monte_carlo_level)

    return {
        "layout_id": layout.id,
        "regime_id": regime.id,
        "effect_id": effect.id,
        "regime": {
            "id": regime.id,
            "name": regime.name,
            "rho": regime.rho,
            "cluster_effect": regime.cluster_effect,
            "residual_effect": regime.residual_effect,
            "shock_sd": regime.shock_sd,
            "stress": regime.stress,
        },
        "method": method.id,
        "target": delta,
        "rejection_kind": "type_i_error" if delta == 0 else "power",
        "replicates": outcome.estimates.size,
        "bootstrap_draws": outcome.bootstrap_draws,
        "sign_flip_draws": outcome.sign_flip_draws,
        "mean_estimate": float(outcome.estimates.mean()),
        "bias": float(errors.mean()),
        "rmse": sqrt(float((errors**2).mean())),
        "mean_interval_width": width,
        "coverage": coverage,
        "rejection": _rate(outcome.rejected, design.monte_carlo_level),
    }


def _rate(hits: BoolArray, level: float) -> Rate:
    successes = int(np.count_nonzero(hits))
    return {
        "successes": successes,
        "denominator": hits.size,
        "rate": successes / hits.size,
        "mc_interval": _wilson(successes, hits.size, level),
    }


def _wilson(successes: int, denominator: int, level: float) -> list[float]:
    z = float(ndtri((1 + level) / 2))
    rate = successes / denominator
    scale = 1 + z**2 / denominator
    center = (rate + z**2 / (2 * denominator)) / scale
    half_width = (
        z * sqrt(rate * (1 - rate) / denominator + z**2 / (4 * denominator**2)) / scale
    )
    # The bounds are exactly 0 and 1 at the extremes; avoid rounding residue.
    low = 0.0 if successes == 0 else center - half_width
    high = 1.0 if successes == denominator else center + half_width
    return [low, high]


def _calibration(
    design: BenchmarkDesign, rows: list[BenchmarkRow]
) -> CalibrationResult:
    check = design.calibration
    if design.profile != check.profile:
        return {"status": "not_run", "rejection_pass": None, "coverage_pass": None}

    cell = (check.layout_id, check.regime_id, check.effect_id, check.method)
    row = next(
        row
        for row in rows
        if (row["layout_id"], row["regime_id"], row["effect_id"], row["method"]) == cell
    )
    coverage = row["coverage"]
    assert coverage is not None  # _validate requires an interval method
    rejection_pass = _within(row["rejection"], check.rejection_rate_inclusive)
    coverage_pass = _within(coverage, check.coverage_inclusive)
    return {
        "status": "pass" if rejection_pass and coverage_pass else "fail",
        "rejection_pass": rejection_pass,
        "coverage_pass": coverage_pass,
    }


def _within(rate: Rate, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= rate["rate"] <= bounds[1]

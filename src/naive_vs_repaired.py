"""Paired inference and calibration for the archived X1 audit."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from math import log, sqrt
from typing import Any

import numpy as np
from scipy.special import stdtr, stdtrit

from src import round3_heads as heads

Row = dict[str, Any]


@dataclass(frozen=True)
class Layout:
    index: np.ndarray
    sizes: np.ndarray
    row_weighted: bool

    @classmethod
    def from_codes(cls, codes: np.ndarray, row_weighted: bool) -> "Layout":
        index, sizes, _ = heads.block_layout(codes)
        return cls(index, sizes, row_weighted)

    def sums(self, values: np.ndarray) -> np.ndarray:
        return heads.block_sums(values, self.index, len(self.sizes)).T

    def units(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sums = self.sums(values)
        if self.row_weighted:
            return sums, self.sizes
        return sums / self.sizes, np.ones_like(self.sizes)


def describe_layout(values: np.ndarray, layout: Layout) -> Row:
    sizes = layout.sizes
    n, groups = values.size, sizes.size
    sums = layout.sums(values)
    means = sums / sizes
    within_df = n - groups
    ms_between = np.sum(sizes * (means - values.mean()) ** 2) / (groups - 1)
    ms_within = np.sum((values - means[layout.index]) ** 2) / within_df
    m0 = (n - (sizes @ sizes) / n) / (groups - 1)
    raw_icc = (ms_between - ms_within) / (ms_between + (m0 - 1) * ms_within)
    icc = float(np.clip(raw_icc, 0, 1))
    kish = float(n**2 / (sizes @ sizes))
    row_deff = 1 + icc * (n / kish - 1)
    repaired_ess = (
        n / row_deff if layout.row_weighted
        else float(groups**2 / np.sum(icc + (1 - icc) / sizes))
    )
    return {
        "rows": n, "groups": groups, "size_histogram": dict(sorted(Counter(sizes.tolist()).items())),
        "within_df": within_df, "marginal_sd": float(values.std(ddof=1)),
        "raw_icc": float(raw_icc), "icc": icc, "row_weighted_kish_clusters": kish,
        "repaired_kish_clusters": kish if layout.row_weighted else groups,
        "row_weighted_design_effect": row_deff, "row_weighted_ess": n / row_deff,
        "repaired_ess": repaired_ess, "repaired_design_effect": n / repaired_ess,
    }


def rng(design: Row, arm: str, layout: str, purpose: str) -> np.random.Generator:
    streams = design["streams"]
    return np.random.default_rng(np.random.SeedSequence(
        [design["seed"], streams[arm], streams[layout], streams[purpose]]
    ))


def t_statistics(sums: np.ndarray, weights: np.ndarray, alpha: float) -> tuple[np.ndarray, ...]:
    groups = len(weights)
    total = weights.sum()
    mean = sums.sum(axis=-1) / total
    se = np.sqrt(((sums - mean[..., None] * weights) ** 2).sum(axis=-1) * groups / (groups - 1)) / total
    half_width = stdtrit(groups - 1, 1 - alpha / 2) * se
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(mean == 0, 1, 2 * stdtr(groups - 1, -np.abs(mean) / se))
    return mean, mean - half_width, mean + half_width, p


def observed(contrasts: dict[str, np.ndarray], layout: Layout, design: Row, key: str,
             grid: np.ndarray | None = None) -> tuple[list[Row], list[Row]]:
    """Use the same bootstrap and sign vectors across contrasts within an arm."""
    names = list(contrasts)
    values = np.stack(list(contrasts.values()))
    rows: list[Row] = []
    family: list[Row] = []
    alpha = design["alpha"]
    for method, units in (
        ("naive", Layout.from_codes(np.arange(values.shape[1]), True)),
        ("repaired", layout),
    ):
        sums, weights = units.units(values)
        groups = len(weights)
        boot_rng = rng(design, "observed_arm", key, "bootstrap")
        flip_rng = rng(design, "observed_arm", key, "signflip")
        draw_indices = heads.bootstrap_resample_array(boot_rng, groups, design["observed_bootstrap_draws"])
        signs = flip_rng.integers(0, 2, size=(design["observed_signflip_draws"], groups)) * 2 - 1
        boot = heads.bootstrap_statistics(sums.T, weights, draw_indices)
        low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2], axis=0)
        estimate, t_low, t_high, p_t = t_statistics(sums, weights, alpha)
        if key == "heads_layout":
            total = values.shape[1]
            observed_t = heads.cr0_studentized(sums.T, weights, total)[0][0]
            flipped_t = heads.cr0_studentized(sums.T, weights, total, signs)[0]
            extremes = (np.abs(flipped_t) >= np.abs(observed_t)).sum(axis=0)
        else:
            flipped = np.abs(signs @ sums.T)
            target = np.abs(sums.sum(axis=1))
            tolerance = 4 * groups * np.finfo(float).eps * np.abs(sums).sum(axis=1)
            extremes = (flipped >= target - tolerance).sum(axis=0)
        p_flip = (1 + extremes) / (len(signs) + 1)
        p_boot = [heads.addone_two_sided_p(draws) for draws in boot.T]
        holm: dict[str, list[float]] = {}
        if grid is not None:
            holm = {
                "t": heads.holm(p_t[1:].tolist()), "signflip": heads.holm(p_flip[1:].tolist()),
                "bootstrap": heads.holm(p_boot[1:]),
            }
            grid_sums, _ = units.units(grid)
            grid_t = heads.cr0_studentized(grid_sums.T, weights, values.shape[1])[0][0]
            maxima = heads.signflip_max_t(grid_sums.T, weights, values.shape[1], signs)
            adjusted = heads.signflip_adjusted_p(grid_t, maxima, len(signs) + 1)
            family.extend({"method": method, "head_index": i, "p_adjusted": float(p)}
                          for i, p in enumerate(adjusted))
        for i, name in enumerate(names):
            rows.append({
                "contrast": name, "method": method, "units": groups, "estimate": float(estimate[i]),
                "low": float(low[i]), "high": float(high[i]), "t_low": float(t_low[i]),
                "t_high": float(t_high[i]), "p_t": float(p_t[i]), "p_signflip": float(p_flip[i]),
                "p_bootstrap": p_boot[i], "signflip_exceedances": int(extremes[i]),
                "p_t_holm": holm["t"][i - 1] if holm and i else None,
                "p_signflip_holm": holm["signflip"][i - 1] if holm and i else None,
                "p_bootstrap_holm": holm["bootstrap"][i - 1] if holm and i else None,
            })
    return rows, family


def simulate(layout: Layout, icc: float, design: Row, key: str) -> Iterator[Row]:
    """Independent Monte Carlo trials, paired by Gaussian draw and effect shift."""
    alpha = design["alpha"]
    n, groups = len(layout.index), len(layout.sizes)
    n_rep, n_draw = design["simulation_replicates"], design["simulation_resamples"]
    normal = rng(design, "simulation_arm", key, "gaussian")
    boot = rng(design, "simulation_arm", key, "bootstrap")
    flip = rng(design, "simulation_arm", key, "signflip")
    starts = np.cumsum(layout.sizes) - layout.sizes
    order = np.argsort(layout.index, kind="stable")
    for start in range(0, n_rep, design["simulation_batch_size"]):
        batch = min(n_rep - start, design["simulation_batch_size"])
        z = (sqrt(icc) * normal.standard_normal((batch, groups))[:, layout.index]
             + sqrt(1 - icc) * normal.standard_normal((batch, n)))
        block_sums = np.add.reduceat(z[:, order], starts, axis=1)
        weights = layout.sizes
        if not layout.row_weighted:
            block_sums = block_sums / weights
            weights = np.ones(groups)
        results: dict[str, np.ndarray] = {}
        effects = (("null", 0.0), ("planted", design["planted_effect_sd"]))
        for method, sums, counts in (("naive", z, np.ones(n)), ("repaired", block_sums, weights)):
            count = len(counts)
            index = boot.integers(count, size=(batch, n_draw, count))
            boot_values = np.take_along_axis(sums[:, None, :], index, axis=2).sum(axis=2) / counts[index].sum(axis=2)
            low, high = np.quantile(boot_values, (alpha / 2, 1 - alpha / 2), axis=1)
            signs = flip.integers(0, 2, size=(batch, n_draw, count), dtype=np.int8) * 2 - 1
            sign_sums = np.einsum("bdu,bu->bd", signs, sums)
            sign_counts = signs @ counts
            total = counts.sum()
            for effect, delta in effects:
                shifted = sums + delta * counts
                estimate, t_low, t_high, p_t = t_statistics(shifted, counts, alpha)
                flipped_sums = sign_sums + delta * sign_counts
                target = np.abs(estimate * total)
                if layout.row_weighted:
                    # CR0 denominator from the squared block residuals of each sign draw.
                    square_sum = (shifted**2).sum(axis=1)[:, None]
                    weighted_sums = np.einsum("bdu,bu->bd", signs, shifted * counts)
                    means = flipped_sums / total
                    residual_sq = square_sum - 2 * means * weighted_sums + means**2 * (counts @ counts)
                    observed_sq = ((shifted - estimate[:, None] * counts) ** 2).sum(axis=1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        flipped_sums = np.where(
                            residual_sq >= (heads.CR0_FLOOR * total)**2,
                            flipped_sums / np.sqrt(np.maximum(residual_sq, 0)), 0,
                        )
                        target = np.where(observed_sq >= (heads.CR0_FLOOR * total)**2,
                                          target / np.sqrt(observed_sq), 0)
                tolerance = 16 * count * np.finfo(float).eps * (1 + target)
                extreme = (np.abs(flipped_sums) >= (target - tolerance)[:, None]).sum(axis=1)
                outcomes = {
                    "t_reject": p_t <= alpha, "flip_reject": (1 + extreme) / (1 + n_draw) <= alpha,
                    "boot_reject": ((low + delta) > 0) | ((high + delta) < 0),
                    "boot_cover": (low <= 0) & (high >= 0),
                    "t_cover": (t_low <= delta) & (t_high >= delta),
                }
                results.update({f"{effect}_{method}_{name}": value for name, value in outcomes.items()})
        for offset in range(batch):
            yield {"layout": key, "replicate": start + offset,
                   **{name: int(values[offset]) for name, values in results.items()}}


def wilson(successes: int, count: int) -> list[float]:
    p = successes / count
    z = 1.959963984540054
    denom = 1 + z**2 / count
    center = (p + z**2 / (2 * count)) / denom
    half = z * sqrt(p * (1 - p) / count + z**2 / (4 * count**2)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def paired_rates(naive: np.ndarray, repaired: np.ndarray) -> Row:
    n = len(naive)
    delta = naive - repaired
    difference = float(delta.mean())
    half = 1.959963984540054 * float(delta.std(ddof=1)) / sqrt(n)
    if half == 0:
        half = wilson(0, n)[1]
    out: Row = {"n": n, "difference": difference,
                "difference_ci": [max(-1, difference - half), min(1, difference + half)],
                "naive_only": int((delta == 1).sum()), "repaired_only": int((delta == -1).sum())}
    for name, values in (("naive", naive), ("repaired", repaired)):
        out[name] = {"count": int(values.sum()), "rate": float(values.mean()),
                     "ci": wilson(int(values.sum()), n)}
    return out


def mapped_bounds(observed_sum: float, matched: int, eligible: int) -> list[float]:
    extent = (eligible - matched) * log(2)
    return [(observed_sum - extent) / eligible, (observed_sum + extent) / eligible]


def discordance_bounds(naive: int, repaired: int, total: int) -> tuple[int, int]:
    """Sharp range of total discordances given only paired binary marginals."""
    return abs(naive - repaired), min(naive + repaired, 2 * total - naive - repaired)

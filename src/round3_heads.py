"""Round 3 package A: CTCF head specificity and shuffled-readout nulls.

Everything here follows ``paper/round3/design.json`` (package ``heads``). The module has three layers:

* pure NumPy estimators (head effects, block bootstrap, max-|t| sign flips, contrasts, rank, readout
  nulls) that take plain arrays and are tested on synthetic data;
* a model layer that re-implements the original edit-position denoising intervention with cached
  prefix activations and batching (``optimized_*``) next to the original single-example path
  (``src.intervention_study.evaluate_pair``);
* helpers that assemble the retained, allowlisted outputs.

Nothing in this module reads an outcome file by itself; the runner ``tools/run_round3_heads.py``
calls the gate in ``src.round3_contract`` first.
"""

from __future__ import annotations

import contextlib
import json
import math
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SELECTED_HEAD: tuple[int, int] = (5, 8)
N_LAYERS = 12
N_HEADS_PER_LAYER = 12
BOOTSTRAP_DRAWS = 10000
SIGN_FLIP_DRAWS = 9999
READOUT_PERMUTATIONS = 999
CR0_FLOOR = 1e-12
VALIDATION_HEADS: tuple[tuple[int, int], ...] = ((5, 8), (0, 0), (11, 0))
TAIL_QUANTILES: tuple[float, ...] = (0.5, 0.9, 0.95, 0.99, 1.0)
ROLES: tuple[str, str] = ("motif", "sham")
HARD_CEILING_ABS = 2e-4


STREAM_ORDER: tuple[str, str, str, str] = ("block_bootstrap", "sign_flip", "readout_swap", "label_permutation")


class HeadsError(RuntimeError):
    """Raised when a Package A acceptance check or invariant fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise HeadsError(message)


def head_grid(heads: Sequence[tuple[int, int]] | None = None) -> list[tuple[int, int]]:
    """Layer-major head order; the full 12 x 12 grid unless an explicit (reduced) list is given."""
    if heads is None:
        return [(layer, head) for layer in range(N_LAYERS) for head in range(N_HEADS_PER_LAYER)]
    grid = [(int(layer), int(head)) for layer, head in heads]
    require(len(set(grid)) == len(grid), "duplicate heads in the grid")
    return sorted(grid)


# --------------------------------------------------------------------------- archived inputs


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass(frozen=True)
class ConfirmationSet:
    """The 135 confirmation edits in the fixed order: sorted sequence id, then numeric candidate index."""

    sequences: list[str]  # sorted sequence ids (64)
    block_codes: np.ndarray  # per sequence, codes of src.intervention_study.intervention_clusters
    pairs: list[dict[str, Any]]  # one controlled pair per edit, in edit order
    edit_sequence: np.ndarray  # per edit, index into ``sequences``

    @property
    def n_edits(self) -> int:
        return len(self.pairs)

    @property
    def n_sequences(self) -> int:
        return len(self.sequences)


def load_confirmation(root: Path) -> ConfirmationSet:
    """Load the archived confirmation edits (partition ``confirmation``) in the frozen order."""
    from .intervention_study import intervention_clusters

    path = root / "results/hardened/ctcf/interventions/controlled_pairs.jsonl"
    rows = read_jsonl(path)
    confirmation = [row for row in rows if row["partition"] == "confirmation"]
    require(bool(confirmation), "no confirmation pairs found")
    keys = [(row["motif"]["sequence_id"], int(row["candidate_index"])) for row in confirmation]
    require(len(set(keys)) == len(keys), "duplicated (sequence, candidate) edits in the archive")
    order = sorted(range(len(confirmation)), key=lambda i: keys[i])
    pairs = [confirmation[i] for i in order]
    sequences = sorted({pair["motif"]["sequence_id"] for pair in pairs})
    # Same construction as src.round3_contract._confirmation_blocks: sorted sequences, archived pair order.
    wanted = set(sequences)
    in_file_order = [row for row in confirmation if row["motif"]["sequence_id"] in wanted]
    codes = np.asarray(intervention_clusters(list(sequences), in_file_order), dtype=int)
    index = {name: i for i, name in enumerate(sequences)}
    edit_sequence = np.asarray([index[pair["motif"]["sequence_id"]] for pair in pairs], dtype=int)
    for pair in pairs:
        require(pair["motif"]["clean_sequence"] == pair["sham"]["clean_sequence"], "motif and sham clean sequences differ")
    return ConfirmationSet(sequences=sequences, block_codes=codes, pairs=pairs, edit_sequence=edit_sequence)


def archived_primary_rows(root: Path, selected: tuple[int, int] = SELECTED_HEAD) -> dict[tuple[str, int, str], dict[str, float]]:
    """Archived edit/denoise rows of the selected head keyed by (sequence_id, candidate_index, role)."""
    import csv

    path = root / "results/hardened/ctcf/interventions/confirmation_pair_effects.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out: dict[tuple[str, int, str], dict[str, float]] = {}
    for row in rows:
        if row["scheme"] != "edit" or row["direction"] != "denoise":
            continue
        if (int(row["layer"]), int(row["head"])) != selected:
            continue
        key = (row["sequence_id"], int(row["candidate_index"]), row["role"])
        require(key not in out, f"duplicated archived row {key}")
        out[key] = {name: float(row[name]) for name in ("clean_score", "corrupted_score", "patched_score", "absolute_effect")}
    return out


# --------------------------------------------------------------------------- estimators


def edit_effects(patched: np.ndarray, corrupted: np.ndarray) -> np.ndarray:
    """Per-edit motif-minus-sham signed (patched - corrupted) change.

    ``patched`` is ``(heads, edits, 2)`` with role order (motif, sham); ``corrupted`` is ``(edits, 2)``.
    Returns ``(heads, edits)``. Both roles must be present and finite for every edit.
    """
    patched = np.asarray(patched, dtype=float)
    corrupted = np.asarray(corrupted, dtype=float)
    require(patched.ndim == 3 and patched.shape[2] == 2, "patched scores must be (heads, edits, 2)")
    require(corrupted.shape == patched.shape[1:], "corrupted scores must be (edits, 2)")
    require(bool(np.isfinite(patched).all() and np.isfinite(corrupted).all()), "non-finite scores")
    change = patched - corrupted[None, :, :]
    return np.asarray(change[:, :, 0] - change[:, :, 1])


def sequence_values(edit_values: np.ndarray, edit_sequence: np.ndarray, n_sequences: int) -> np.ndarray:
    """Average edits within sequence: ``(heads, edits)`` -> ``(heads, sequences)``."""
    edit_values = np.asarray(edit_values, dtype=float)
    edit_sequence = np.asarray(edit_sequence, dtype=int)
    require(edit_values.shape[-1] == edit_sequence.shape[0], "edit values and edit-sequence map disagree")
    counts = np.bincount(edit_sequence, minlength=n_sequences)
    require(bool((counts > 0).all()) and len(counts) == n_sequences, "a sequence has no edits")
    sums = np.zeros(edit_values.shape[:-1] + (n_sequences,), dtype=float)
    for edit, sequence in enumerate(edit_sequence):
        sums[..., sequence] += edit_values[..., edit]
    return sums / counts


def block_layout(block_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Map sequence block codes to compact ascending block indices; returns (index, counts, n_blocks)."""
    codes = np.asarray(block_codes, dtype=int)
    unique = np.unique(codes)
    index = np.searchsorted(unique, codes)
    counts = np.bincount(index, minlength=len(unique))
    return index, counts, len(unique)


def block_sums(values: np.ndarray, block_index: np.ndarray, n_blocks: int) -> np.ndarray:
    """Per-block sums of sequence values: ``(..., sequences)`` -> ``(blocks, ...)`` with blocks first."""
    values = np.asarray(values, dtype=float)
    out = np.zeros((n_blocks,) + values.shape[:-1], dtype=float)
    for sequence, block in enumerate(np.asarray(block_index, dtype=int)):
        out[block] += values[..., sequence]
    return out


def bootstrap_resample_array(rng: np.random.Generator, n_blocks: int, draws: int = BOOTSTRAP_DRAWS) -> np.ndarray:
    """The frozen shared resample array, drawn once and first from the block-bootstrap stream."""
    return np.asarray(rng.integers(0, n_blocks, size=(draws, n_blocks)))


def bootstrap_statistics(sums: np.ndarray, counts: np.ndarray, resample: np.ndarray) -> np.ndarray:
    """theta*_k = sum of sampled block sums / sum of sampled block counts, for every column of ``sums``.

    ``sums`` is ``(blocks, columns)``; returns ``(draws, columns)``.
    """
    n_blocks = sums.shape[0]
    multiplicity = np.zeros((resample.shape[0], n_blocks), dtype=float)
    for column in range(resample.shape[1]):
        np.add.at(multiplicity, (np.arange(resample.shape[0]), resample[:, column]), 1.0)
    numerator = multiplicity @ sums
    denominator = multiplicity @ np.asarray(counts, dtype=float)
    require(bool((denominator > 0).all()), "empty bootstrap resample")
    return np.asarray(numerator / denominator[:, None])


def percentile_interval(draws: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    low = round((1.0 - level) / 2.0 * 100.0, 9)  # exactly 2.5 and 97.5 for a 95% interval
    high = round(100.0 - low, 9)
    return (
        np.asarray(np.percentile(draws, low, axis=0, method="linear")),
        np.asarray(np.percentile(draws, high, axis=0, method="linear")),
    )


def addone_two_sided_p(draws: np.ndarray) -> float:
    """min(1, 2 min((1 + #{theta* <= 0}) / (B + 1), (1 + #{theta* >= 0}) / (B + 1)))."""
    draws = np.asarray(draws, dtype=float)
    b = draws.shape[0]
    lower = (1 + int((draws <= 0).sum())) / (b + 1)
    upper = (1 + int((draws >= 0).sum())) / (b + 1)
    return float(min(1.0, 2.0 * min(lower, upper)))


def cr0_studentized(
    sums: np.ndarray, counts: np.ndarray, n_sequences: int, signs: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """t = mean / CR0 from block sums, optionally for a stack of per-block sign vectors.

    ``sums`` is ``(blocks, heads)``; ``signs`` is ``(flips, blocks)`` (ones when ``None``).
    Returns ``(t, mean, cr0)`` each ``(flips, heads)``. CR0 is taken around the (flipped) mean:
    sqrt(sum_g (S_g - N_g * mean)^2) / n. A CR0 below ``CR0_FLOOR`` gives t = 0 (not dropped).
    """
    sums = np.asarray(sums, dtype=float)
    counts = np.asarray(counts, dtype=float)
    flips = np.ones((1, sums.shape[0])) if signs is None else np.asarray(signs, dtype=float)
    flipped = flips[:, :, None] * sums[None, :, :]  # (flips, blocks, heads)
    mean = flipped.sum(axis=1) / n_sequences
    centered = flipped - counts[None, :, None] * mean[:, None, :]
    cr0 = np.sqrt((centered**2).sum(axis=1)) / n_sequences
    t = np.zeros_like(mean)
    good = cr0 >= CR0_FLOOR
    t[good] = mean[good] / cr0[good]
    return t, mean, cr0


def signflip_max_t(
    sums: np.ndarray, counts: np.ndarray, n_sequences: int, signs: np.ndarray, chunk: int = 500
) -> np.ndarray:
    """M*_k = max_h |t*_hk| for every sign vector, computed in chunks."""
    maxima = np.empty(signs.shape[0], dtype=float)
    for start in range(0, signs.shape[0], chunk):
        t, _, _ = cr0_studentized(sums, counts, n_sequences, signs[start : start + chunk])
        maxima[start : start + chunk] = np.abs(t).max(axis=1)
    return maxima


def signflip_adjusted_p(observed_t: np.ndarray, maxima: np.ndarray, denominator: int = 10000) -> np.ndarray:
    """p_adj,h = (1 + #{k : M*_k >= |t_h|}) / 10000 (the design's fixed denominator)."""
    absolute = np.abs(np.asarray(observed_t, dtype=float))
    return np.asarray([(1 + int((maxima >= value).sum())) / denominator for value in absolute])


def rank_descriptives(effects: np.ndarray, selected_index: int) -> dict[str, Any]:
    """Best rank = 1 + #strictly larger; worst rank = #effects >= the selected head's (itself included)."""
    effects = np.asarray(effects, dtype=float)
    value = effects[selected_index]
    strictly_larger = int((effects > value).sum())
    at_least = int((effects >= value).sum())
    n = int(effects.size)
    return {
        "heads": n,
        "selected_effect": float(value),
        "best_rank": 1 + strictly_larger,
        "worst_rank": at_least,
        "tied_with_selected": at_least - strictly_larger - 1,
        "random_head_prob_effect_ge_selected": at_least / n,
        "random_head_prob_effect_gt_selected": strictly_larger / n,
        "exact_enumeration": "uniform over the heads; probabilities are counts over the head grid, no sampling",
    }


def contrast_values(y: np.ndarray, selected_index: int, reference_indices: Sequence[int]) -> np.ndarray:
    """Per-sequence paired contrast: selected head minus the mean of the reference heads."""
    y = np.asarray(y, dtype=float)
    reference = [i for i in reference_indices if i != selected_index]
    require(len(reference) == len(list(reference_indices)), "the selected head is in its own reference set")
    return np.asarray(y[selected_index] - y[reference].mean(axis=0))


def holm(p_values: Sequence[float]) -> list[float]:
    from .inference import holm_adjust

    return [float(v) for v in holm_adjust(np.asarray(p_values, dtype=float))]


@dataclass(frozen=True)
class SpecificityResult:
    effects: np.ndarray  # (heads,)
    ci_low: np.ndarray
    ci_high: np.ndarray
    t: np.ndarray
    cr0: np.ndarray
    cr0_flagged: np.ndarray
    adjusted_p: np.ndarray
    max_t_draws: np.ndarray
    contrasts: dict[str, dict[str, Any]]
    rank: dict[str, Any]
    holm_adjusted: dict[str, float]


def analyse_heads(
    y: np.ndarray,
    block_codes: np.ndarray,
    grid: Sequence[tuple[int, int]],
    resample: np.ndarray,
    signs: np.ndarray,
    selected: tuple[int, int] = SELECTED_HEAD,
) -> SpecificityResult:
    """Head effects, intervals, max-|t| adjusted p, contrasts, rank and Holm for ``y`` = (heads, sequences)."""
    y = np.asarray(y, dtype=float)
    require(y.ndim == 2 and y.shape[0] == len(grid), "y must be (heads, sequences) matching the grid")
    require(bool(np.isfinite(y).all()), "non-finite sequence values")
    n_sequences = y.shape[1]
    block_index, counts, n_blocks = block_layout(block_codes)
    require(resample.shape[1] == n_blocks and signs.shape[1] == n_blocks, "resample/sign arrays disagree with the blocks")
    selected_index = list(grid).index(selected)
    same_layer = [i for i, (layer, _) in enumerate(grid) if layer == selected[0] and i != selected_index]
    others = [i for i in range(len(grid)) if i != selected_index]
    block_values = block_sums(y, block_index, n_blocks)  # (blocks, heads)
    # Head intervals in layer-major head order, then the two contrasts, from the one shared resample array.
    theta = bootstrap_statistics(block_values, counts, resample)
    low, high = percentile_interval(theta)
    contrast_sets = {"vs_other_143": others, "vs_other_11_same_layer": same_layer}
    contrasts: dict[str, dict[str, Any]] = {}
    for name, reference in contrast_sets.items():
        values = contrast_values(y, selected_index, reference)
        sums = block_sums(values[None, :], block_index, n_blocks)
        draws = bootstrap_statistics(sums, counts, resample)[:, 0]
        c_low, c_high = percentile_interval(draws[:, None])
        contrasts[name] = {
            "reference_heads": len(reference),
            "estimate": float(values.mean()),
            "ci_low": float(c_low[0]),
            "ci_high": float(c_high[0]),
            "p_unadjusted": addone_two_sided_p(draws),
            "draws": int(draws.shape[0]),
        }
    adjusted = holm([contrasts[name]["p_unadjusted"] for name in contrast_sets])
    for name, value in zip(contrast_sets, adjusted, strict=True):
        contrasts[name]["p_holm"] = value
    t, mean, cr0 = cr0_studentized(block_values, counts, n_sequences)
    maxima = signflip_max_t(block_values, counts, n_sequences, signs)
    observed_t = t[0]
    return SpecificityResult(
        effects=mean[0],
        ci_low=low,
        ci_high=high,
        t=observed_t,
        cr0=cr0[0],
        cr0_flagged=cr0[0] < CR0_FLOOR,
        adjusted_p=signflip_adjusted_p(observed_t, maxima, denominator=signs.shape[0] + 1),
        max_t_draws=maxima,
        contrasts=contrasts,
        rank=rank_descriptives(mean[0], selected_index),
        holm_adjusted={name: value for name, value in zip(contrast_sets, adjusted, strict=True)},
    )


def sequence_difference_vectors(pooled_difference: np.ndarray, edit_sequence: np.ndarray, n_sequences: int) -> np.ndarray:
    """Within-sequence mean of (motif - sham) pooled differences: ``(heads, edits, 2, d)`` -> ``(heads, sequences, d)``.

    Decision scores are affine in the pooled vector, so a readout's head effect is linear in these vectors.
    """
    pooled = np.asarray(pooled_difference, dtype=np.float64)
    require(pooled.ndim == 4 and pooled.shape[2] == 2, "pooled differences must be (heads, edits, 2, d)")
    return sequence_values(np.moveaxis(pooled[:, :, 0, :] - pooled[:, :, 1, :], 2, 1), edit_sequence, n_sequences).transpose(0, 2, 1)


@dataclass(frozen=True)
class ArchivedReadout:
    model: Any
    c: float
    validation_scores: list[dict[str, float]]
    digest: str
    train_x: np.ndarray
    train_y: np.ndarray
    pair_ids: list[str]
    chromosomes: list[str]


def load_archived_readout(root: Path, grid: Sequence[float] = (0.01, 0.1, 1.0), seed: int = 1729) -> ArchivedReadout:
    """Refit the archived residual-only readout in memory (original selection code, one BLAS thread)."""
    import csv

    from threadpoolctl import threadpool_limits

    from .incremental_prediction import classifier_digest, select_regularization

    ctcf = root / "results/hardened/ctcf"
    archive = np.load(ctcf / "ctcf_fresh_residuals.npz", allow_pickle=True)
    residual = np.asarray(archive["residual"], dtype=np.float32)
    names = [str(n) for n in archive["names"]]
    with (ctcf / "ctcf_case_control.tsv").open(newline="", encoding="utf-8") as handle:
        cohort = list(csv.DictReader(handle, delimiter="\t"))
    require(names == [row["name"] for row in cohort], "residual cache and cohort table disagree on example order")
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for partition in ("train", "validation"):
        index = [i for i, row in enumerate(cohort) if row["partition"] == partition]
        parts[partition] = (residual[index], np.asarray([int(cohort[i]["label"]) for i in index]))
    train_index = [i for i, row in enumerate(cohort) if row["partition"] == "train"]
    with threadpool_limits(limits=1):
        model, selected_c, history = select_regularization(*parts["train"], *parts["validation"], seed, tuple(grid))
        digest = classifier_digest(model)
    return ArchivedReadout(
        model=model,
        c=float(selected_c),
        validation_scores=[{"c": float(h["c"]), "validation_auroc": float(h["validation_auroc"])} for h in history],
        digest=digest,
        train_x=parts["train"][0],
        train_y=parts["train"][1],
        pair_ids=[cohort[i]["pair_id"] for i in train_index],
        chromosomes=[cohort[i]["chrom"] for i in train_index],
    )


# --------------------------------------------------------------------------- readout nulls


def swap_pairs_in_order(pair_ids: Sequence[str]) -> list[list[int]]:
    """Training pairs in ascending numeric order of the integer after the colon; rows in file order."""
    rows: dict[int, list[int]] = {}
    for position, pair_id in enumerate(pair_ids):
        rows.setdefault(int(str(pair_id).rsplit(":", 1)[1]), []).append(position)
    require(all(len(members) == 2 for members in rows.values()), "every training pair must hold exactly two rows")
    return [rows[key] for key in sorted(rows)]


def within_pair_swapped_labels(labels: np.ndarray, pairs: Sequence[Sequence[int]], swap: np.ndarray) -> np.ndarray:
    """Swap the two labels of every pair whose draw is 1 (class counts and matching preserved)."""
    out = np.array(labels, copy=True)
    for (first, second), flag in zip(pairs, np.asarray(swap), strict=True):
        if flag == 1:
            out[first], out[second] = labels[second], labels[first]
    return out


def chromosome_permuted_labels(
    labels: np.ndarray, chromosomes: Sequence[str], rng: np.random.Generator
) -> np.ndarray:
    """One ``rng.permutation`` of the label vector per chromosome (plain string order, file order of rows)."""
    out = np.array(labels, copy=True)
    for chromosome in sorted(set(chromosomes)):
        index = np.flatnonzero(np.asarray([c == chromosome for c in chromosomes]))
        out[index] = labels[index][rng.permutation(len(index))]
    return out


def fit_readout(train_x: np.ndarray, train_y: np.ndarray, c: float = 0.01, seed: int = 1729) -> tuple[Any, bool]:
    """Original recipe: StandardScaler + LogisticRegression(C, balanced, max_iter=3000). Returns (model, converged)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=seed))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train_x, train_y)
    classifier = model.steps[-1][1]
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught) and int(np.max(classifier.n_iter_)) < classifier.max_iter
    return model, bool(converged)


def readout_direction(model: Any) -> np.ndarray:
    """Weights on the raw feature scale: decision(x) - decision(x') = (x - x') . direction."""
    scaler, classifier = model.steps[0][1], model.steps[-1][1]
    return np.asarray(classifier.coef_[0], dtype=float) / np.asarray(scaler.scale_, dtype=float)


def readout_norm(model: Any) -> float:
    return float(np.linalg.norm(np.asarray(model.steps[-1][1].coef_[0], dtype=float)))


def projected_sequence_values(u: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Project per-head, per-sequence mean difference vectors ``u`` (heads, sequences, d) through readouts.

    ``directions`` is ``(d, draws)``; returns ``(draws, heads, sequences)``.
    """
    heads, sequences, dim = u.shape
    projected = u.reshape(heads * sequences, dim) @ directions
    return np.asarray(projected.reshape(heads, sequences, -1).transpose(2, 0, 1))


def readout_statistics(
    y: np.ndarray, block_codes: np.ndarray, selected_index: int
) -> dict[str, np.ndarray]:
    """Per-draw statistics from ``y`` = (draws, heads, sequences)."""
    block_index, counts, n_blocks = block_layout(block_codes)
    n_sequences = y.shape[2]
    effects = y.mean(axis=2)  # (draws, heads)
    studentized = np.empty_like(effects)
    for draw in range(y.shape[0]):
        sums = block_sums(y[draw], block_index, n_blocks)
        t, _, _ = cr0_studentized(sums, counts, n_sequences)
        studentized[draw] = t[0]
    return {
        "selected_head": effects[:, selected_index],
        "across_head_maximum": effects.max(axis=1),
        "across_head_max_abs": np.abs(effects).max(axis=1),
        "studentized_maximum": studentized.max(axis=1),
    }


def tail_fraction(shuffled: np.ndarray, observed: float) -> float:
    """(1 + #{shuffled >= observed}) / (1 + draws), one-sided upper tail."""
    shuffled = np.asarray(shuffled, dtype=float)
    return float((1 + int((shuffled >= observed).sum())) / (1 + shuffled.size))


def null_summary(shuffled: np.ndarray, observed: float) -> dict[str, Any]:
    quantiles = np.quantile(shuffled, TAIL_QUANTILES)
    return {
        "observed": float(observed),
        "draws": int(shuffled.size),
        "quantiles": {str(q): float(v) for q, v in zip(TAIL_QUANTILES, quantiles, strict=True)},
        "tail_fraction": tail_fraction(shuffled, observed),
        "shuffled_mean": float(np.mean(shuffled)),
    }


def run_readout_nulls(
    u: np.ndarray,
    block_codes: np.ndarray,
    selected_index: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    pair_ids: Sequence[str],
    chromosomes: Sequence[str],
    swap_rng: np.random.Generator,
    permutation_rng: np.random.Generator,
    true_model: Any,
    draws: int = READOUT_PERMUTATIONS,
    c: float = 0.01,
    seed: int = 1729,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Primary within-pair swap null and the pre-declared within-chromosome permutation sensitivity null."""
    pairs = swap_pairs_in_order(pair_ids)
    require(len(pairs) * 2 == len(train_y), "training pairs do not cover the training rows")
    true_direction = readout_direction(true_model)[:, None]
    observed_y = projected_sequence_values(u, true_direction)
    observed = {k: float(v[0]) for k, v in readout_statistics(observed_y, block_codes, selected_index).items()}
    results: dict[str, Any] = {"true_readout_norm": readout_norm(true_model), "observed_projected": observed}
    for name, make_labels in (
        ("within_pair_swap", lambda: within_pair_swapped_labels(train_y, pairs, swap_rng.integers(0, 2, size=len(pairs)))),
        ("within_chromosome_permutation", lambda: chromosome_permuted_labels(train_y, chromosomes, permutation_rng)),
    ):
        directions = np.empty((train_x.shape[1], draws))
        norms = np.empty(draws)
        converged = np.empty(draws, dtype=bool)
        counts_ok = True
        for draw in range(draws):
            labels = make_labels()
            counts_ok &= bool(np.array_equal(np.bincount(labels), np.bincount(train_y)))
            model, ok = fit_readout(train_x, labels, c=c, seed=seed)
            directions[:, draw] = readout_direction(model)
            norms[draw] = readout_norm(model)
            converged[draw] = ok
            if progress is not None and (draw + 1) % 100 == 0:
                progress(f"{name}: {draw + 1}/{draws} fits")
        stats = readout_statistics(projected_sequence_values(u, directions), block_codes, selected_index)
        results[name] = {
            "class_counts_preserved_every_draw": counts_ok,
            "converged_fits": int(converged.sum()),
            "nonconverged_fits": int((~converged).sum()),
            "readout_norm": {
                "true": results["true_readout_norm"],
                "shuffled_min": float(norms.min()),
                "shuffled_mean": float(norms.mean()),
                "shuffled_max": float(norms.max()),
            },
            "statistics": {key: null_summary(values, observed[key]) for key, values in stats.items()},
            "_draws": {key: values for key, values in stats.items()},
            "_norms": norms,
            "_converged": converged,
        }
    return results


# --------------------------------------------------------------------------- tolerances


def working_tolerance(max_discrepancy: float, ceiling: float = HARD_CEILING_ABS) -> float:
    """Maximum replay discrepancy rounded up to the next power of ten, never above the hard ceiling."""
    require(math.isfinite(max_discrepancy) and max_discrepancy >= 0, "replay discrepancy must be finite")
    require(max_discrepancy <= ceiling, f"replay discrepancy {max_discrepancy:.3e} exceeds the hard ceiling {ceiling:.1e}")
    if max_discrepancy == 0.0:
        return 1e-12
    return float(min(10.0 ** math.ceil(math.log10(max_discrepancy)), ceiling))


RAW_SCORES: tuple[str, str, str] = ("clean_score", "corrupted_score", "patched_score")
RowKey = tuple[str, int, str]  # (sequence_id, candidate_index, role)


def _finite_scores(rows: Mapping[Any, Mapping[str, float]]) -> list[Any]:
    return [key for key, row in sorted(rows.items()) if not all(math.isfinite(float(row[name])) for name in RAW_SCORES)]


def _raw_summary(
    entries: Sequence[tuple[tuple[Any, ...], str, float]],
    ceiling: float,
    token_counts: Mapping[RowKey, int] | None,
) -> dict[str, Any]:
    """Descriptive raw-score record: maxima per score, five largest rows (ties in sorted key order), rows above the ceiling."""
    maxima = {name: 0.0 for name in RAW_SCORES}
    for _, name, gap in entries:
        maxima[name] = max(maxima[name], gap)

    def describe(entry: tuple[tuple[Any, ...], str, float]) -> dict[str, Any]:
        key, name, gap = entry
        row_key = tuple(key[-3:])
        tokens = None if token_counts is None else token_counts.get(row_key)  # type: ignore[arg-type]
        return {"key": list(key), "score": name, "abs_difference": gap, "corrupted_token_count": tokens}

    ordered = sorted(entries, key=lambda entry: (-entry[2], entry[0], entry[1]))
    return {
        "max_abs_by_score": maxima,
        "max_abs": max(maxima.values()),
        "five_largest_rows": [describe(entry) for entry in ordered[:5]],
        "rows_above_ceiling": [describe(entry) for entry in ordered if entry[2] > ceiling],
        "role": "descriptive; decides nothing",
    }


def _endpoint_records(
    ours: Mapping[tuple[Any, ...], Mapping[str, float]], other: Mapping[tuple[Any, ...], Mapping[str, float]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[tuple[Any, ...], str, float]]]:
    """Per-row e, per-edit c (= e(motif) - e(sham)) and raw score differences for two aligned score tables."""
    row_records: list[dict[str, Any]] = []
    raw: list[tuple[tuple[Any, ...], str, float]] = []
    endpoint: dict[tuple[Any, ...], tuple[float, float]] = {}
    for key in sorted(ours):
        a, b = ours[key], other[key]
        e_ours = float(a["patched_score"]) - float(a["corrupted_score"])
        e_other = float(b["patched_score"]) - float(b["corrupted_score"])
        endpoint[key] = (e_ours, e_other)
        raw_gaps = {name: abs(float(a[name]) - float(b[name])) for name in RAW_SCORES}
        raw.extend((key, name, gap) for name, gap in raw_gaps.items())
        row_records.append({"key": list(key), "e_ours": e_ours, "e_other": e_other, "abs_difference_e": abs(e_ours - e_other), "abs_difference_raw": raw_gaps})
    edit_records: list[dict[str, Any]] = []
    for key in sorted(k for k in endpoint if k[-1] == "motif"):
        sham = (*key[:-1], "sham")
        c_ours = endpoint[key][0] - endpoint[sham][0]
        c_other = endpoint[key][1] - endpoint[sham][1]
        edit_records.append({"key": list(key[:-1]), "c_ours": c_ours, "c_other": c_other, "abs_difference_c": abs(c_ours - c_other)})
    return row_records, edit_records, raw


def compare_replay(
    ours: Mapping[RowKey, Mapping[str, float]],
    archived: Mapping[RowKey, Mapping[str, float]],
    token_counts: Mapping[RowKey, int] | None = None,
    ceiling: float = HARD_CEILING_ABS,
) -> dict[str, Any]:
    """Amended replay record: e = patched - corrupted per row, c = e(motif) - e(sham) per edit, raw scores descriptively.

    ``stop_reasons`` lists every reason the frozen rule stops the run: row keys differ, a non-finite value, or a
    maximum absolute difference of e or of c strictly above ``ceiling``. The record carries all per-row values so it
    can be written to the failure receipt before any stop is raised.
    """
    record: dict[str, Any] = {"hard_ceiling_abs": ceiling, "stop_reasons": [], "keys_equal": set(ours) == set(archived)}
    if not record["keys_equal"]:
        record["stop_reasons"].append("replayed and archived (sequence, candidate, role) keys differ")
        record["only_replayed"] = [list(k) for k in sorted(set(ours) - set(archived))][:10]
        record["only_archived"] = [list(k) for k in sorted(set(archived) - set(ours))][:10]
        return record
    bad = [list(k) for k in _finite_scores(ours)] + [list(k) for k in _finite_scores(archived)]
    if bad:
        record["stop_reasons"].append(f"non-finite replayed or archived scores in rows {bad[:5]}")
        return record
    rows, edits, raw = _endpoint_records(ours, archived)
    record.update(
        {
            "rows": rows, "edits": edits, "row_count": len(rows), "edit_count": len(edits),
            "max_abs_e": max(r["abs_difference_e"] for r in rows), "max_abs_c": max(r["abs_difference_c"] for r in edits),
            "raw": _raw_summary(raw, ceiling, token_counts),
        }
    )
    for name in ("e", "c"):
        if record[f"max_abs_{name}"] > ceiling:
            record["stop_reasons"].append(f"largest replay difference of {name} is {record[f'max_abs_{name}']:.3e}, above the hard ceiling {ceiling:.1e}")
    return record


def check_replay(record: Mapping[str, Any]) -> None:
    """Raise (stop the run) when the replay record lists any stop reason."""
    require(not record["stop_reasons"], "replay stop: " + "; ".join(record["stop_reasons"]))


def single_score_table(rows: Sequence[Mapping[str, Any]], heads: Sequence[tuple[int, int]]) -> dict[tuple[Any, ...], dict[str, float]]:
    """Original single-example rows keyed by (layer, head, sequence, candidate, role)."""
    table: dict[tuple[Any, ...], dict[str, float]] = {}
    wanted = {(int(layer), int(head)) for layer, head in heads}
    for row in rows:
        head = (int(row["layer"]), int(row["head"]))
        if head not in wanted:
            continue
        key = (head[0], head[1], str(row["sequence_id"]), int(row["candidate_index"]), str(row["role"]))
        require(key not in table, f"duplicated single-example row {key}")
        table[key] = {name: float(row[name]) for name in RAW_SCORES}
    return table


def grid_score_table(grid: GridResult, pairs: Sequence[Mapping[str, Any]], heads: Sequence[tuple[int, int]]) -> dict[tuple[Any, ...], dict[str, float]]:
    """Optimized-path scores keyed like :func:`single_score_table`."""
    slots = {head: i for i, head in enumerate(grid.heads)}
    table: dict[tuple[Any, ...], dict[str, float]] = {}
    for layer, head in heads:
        for edit, pair in enumerate(pairs):
            for role_index, role in enumerate(ROLES):
                key = (layer, head, str(pair["motif"]["sequence_id"]), int(pair["candidate_index"]), role)
                table[key] = {
                    "clean_score": float(grid.clean_score[edit]),
                    "corrupted_score": float(grid.corrupted_score[edit, role_index]),
                    "patched_score": float(grid.patched_score[slots[(layer, head)], edit, role_index]),
                }
    return table


def compare_optimized_to_single(
    optimized: Mapping[tuple[Any, ...], Mapping[str, float]],
    single: Mapping[tuple[Any, ...], Mapping[str, float]],
    tolerance: float,
    token_counts: Mapping[RowKey, int] | None = None,
    ceiling: float = HARD_CEILING_ABS,
) -> dict[str, Any]:
    """Amended optimized-versus-single check on e (within ``tolerance``) and c (within min(2 x tolerance, ceiling)).

    Raw clean, corrupted and patched differences are recorded descriptively. All per-row values are kept so a failure
    receipt holds them.
    """
    tolerance_c = min(2.0 * tolerance, ceiling)
    record: dict[str, Any] = {"tolerance_e": tolerance, "tolerance_c": tolerance_c, "hard_ceiling_abs": ceiling, "failures": []}
    if set(optimized) != set(single):
        record["failures"].append("optimized and single-example row keys differ")
        record["passed"] = False
        return record
    bad = [list(k) for k in _finite_scores(optimized)] + [list(k) for k in _finite_scores(single)]
    if bad:
        record["failures"].append(f"non-finite scores in rows {bad[:5]}")
        record["passed"] = False
        return record
    rows, edits, raw = _endpoint_records(optimized, single)
    record.update(
        {
            "rows": rows, "edits": edits, "row_count": len(rows), "edit_count": len(edits),
            "max_abs_e": max(r["abs_difference_e"] for r in rows), "max_abs_c": max(r["abs_difference_c"] for r in edits),
            "raw": _raw_summary(raw, ceiling, token_counts),
        }
    )
    if record["max_abs_e"] > tolerance:
        record["failures"].append(f"endpoint e differs by {record['max_abs_e']:.3e} (> {tolerance:.0e})")
    if record["max_abs_c"] > tolerance_c:
        record["failures"].append(f"contrast c differs by {record['max_abs_c']:.3e} (> {tolerance_c:.0e})")
    record["passed"] = not record["failures"]
    return record


def corrupted_token_counts(tokenizer: Any, pairs: Sequence[Mapping[str, Any]]) -> dict[RowKey, int]:
    """Token count (with special tokens) of the corrupted sequence of every (sequence, candidate, role) row."""
    counts: dict[RowKey, int] = {}
    for pair in pairs:
        for role in ROLES:
            key = (str(pair["motif"]["sequence_id"]), int(pair["candidate_index"]), role)
            counts[key] = len(tokenizer(pair[role]["corrupted_sequence"])["input_ids"])
    return counts


def timing_projection(median_seconds_per_edit_pair: float, heads: int = 144, edits: int = 135) -> float:
    return float(median_seconds_per_edit_pair * heads * edits / 3600.0)


def synthetic_timing_edits(rng: np.random.Generator, count: int = 16, length: int = 204) -> list[dict[str, str]]:
    """Frozen timing sequences: ``rng.integers(0, 4, size=(16, 204))`` mapped to ACGT, plus the stated edits.

    The corrupted sequence differs at the 19 nt positions 3 to 22 by the complement base, the sham
    edit by the transition base at the same positions. Timing only; no outcome.
    """
    letters = np.array(list("ACGT"))
    codes = rng.integers(0, 4, size=(count, length))
    complement = {"A": "T", "C": "G", "G": "C", "T": "A"}
    transition = {"A": "G", "G": "A", "C": "T", "T": "C"}
    out: list[dict[str, str]] = []
    for row in codes:
        clean = "".join(letters[row])
        motif = clean[:3] + "".join(complement[b] for b in clean[3:22]) + clean[22:]
        sham = clean[:3] + "".join(transition[b] for b in clean[3:22]) + clean[22:]
        out.append({"clean": clean, "motif": motif, "sham": sham})
    return out


# --------------------------------------------------------------------------- model layer


@contextlib.contextmanager
def forward_hooks(registrations: Sequence[tuple[Any, Callable[..., Any]]]) -> Iterator[None]:
    """Register forward hooks and always remove them, also when the body raises."""
    handles = [module.register_forward_hook(hook) for module, hook in registrations]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def hook_count(module: Any) -> int:
    return len(module._forward_hooks)


@dataclass
class EncoderOps:
    """The minimal view of an unpadded Mosaic-BERT style encoder that the optimized path needs."""

    layers: Sequence[Any]
    embed: Callable[[Any], Any]  # token ids (1, n) -> hidden (n, d) in the unpadded layout
    bias: Callable[[int], Any]  # n -> (1, heads, n, n) additive bias (ALiBi), mask contribution is zero
    probe_layer: int
    head_size: int
    n_heads: int


def _layer_inputs(torch: Any, batch: int, n: int, device: Any) -> dict[str, Any]:
    return {
        "cu_seqlens": torch.arange(batch + 1, dtype=torch.int32, device=device) * n,
        "indices": torch.arange(batch * n, dtype=torch.long, device=device),
        "attn_mask": torch.ones((batch, n), dtype=torch.long, device=device),
    }


def _run_layer(torch: Any, layer: Any, hidden: Any, batch: int, n: int, bias: Any) -> Any:
    device = hidden.device
    extra = _layer_inputs(torch, batch, n, device)
    return layer(hidden, extra["cu_seqlens"], n, None, extra["indices"], attn_mask=extra["attn_mask"], bias=bias)


@dataclass
class PrefixCache:
    """Unpatched activations of one sequence: input hidden state of every layer, self-attention outputs and pooled output."""

    n_tokens: int
    hidden_in: list[Any]  # hidden state entering layer l, (n, d)
    self_output: list[Any]  # attention.self output of layer l, (n, d)
    pooled: Any  # (d,) mean of the probe-layer output


def prefix_cache(torch: Any, ops: EncoderOps, input_ids: Any) -> PrefixCache:
    """One unpatched forward over layers 0..probe_layer, recording what patched runs reuse."""
    hidden = ops.embed(input_ids)
    n = int(hidden.shape[0])
    bias = ops.bias(n)
    hidden_in: list[Any] = []
    self_output: list[Any] = []
    with torch.no_grad():
        for index in range(ops.probe_layer + 1):
            hidden_in.append(hidden)
            captured: list[Any] = []

            def capture(_module: Any, _inputs: Any, output: Any, sink: list[Any] = captured) -> None:
                sink.append(output.detach())

            with forward_hooks([(ops.layers[index].attention.self, capture)]):
                hidden = _run_layer(torch, ops.layers[index], hidden, 1, n, bias)
            self_output.append(captured[0])
    return PrefixCache(n_tokens=n, hidden_in=hidden_in, self_output=self_output, pooled=hidden.mean(dim=0))


def patched_pooled(
    torch: Any,
    ops: EncoderOps,
    corrupted: PrefixCache,
    clean: PrefixCache,
    layer: int,
    heads: Sequence[int],
    positions: Sequence[int],
) -> Any:
    """Patch the clean per-head output at ``positions`` of ``layer`` for each head of the batch; return pooled (len(heads), d)."""
    require(clean.n_tokens == corrupted.n_tokens, "clean and corrupted token counts differ")
    n = corrupted.n_tokens
    batch = len(heads)
    valid = [int(p) for p in positions if 0 <= int(p) < n]
    require(bool(valid), "no valid patch positions")
    row_index = torch.as_tensor(valid, dtype=torch.long, device=clean.self_output[layer].device)
    bias = ops.bias(n)
    size = ops.head_size

    def patch(_module: Any, _inputs: Any, output: Any) -> Any:
        patched = output.clone()
        clean_out = clean.self_output[layer].to(device=output.device, dtype=output.dtype)
        for member, head in enumerate(heads):
            start, end = head * size, (head + 1) * size
            patched[member * n + row_index, start:end] = clean_out[row_index, start:end]
        return patched

    hidden = corrupted.hidden_in[layer].unsqueeze(0).expand(batch, n, -1).reshape(batch * n, -1).contiguous()
    with torch.no_grad():
        with forward_hooks([(ops.layers[layer].attention.self, patch)]):
            hidden = _run_layer(torch, ops.layers[layer], hidden, batch, n, bias)
        for index in range(layer + 1, ops.probe_layer + 1):
            hidden = _run_layer(torch, ops.layers[index], hidden, batch, n, bias)
    return hidden.reshape(batch, n, -1).mean(dim=1)


# --------------------------------------------------------------------------- bundle adapters


def encoder_ops_from_bundle(torch: Any, bundle: Any, probe_layer: int) -> EncoderOps:
    """Adapter for the DNABERT-2 remote-code model loaded by ``src.modeling.load_hooked_encoder``."""
    from .modeling import encoder_layers

    model = bundle.hf_model
    layers = encoder_layers(model)
    base = getattr(model, "base_model", model)
    embeddings = getattr(model, "embeddings", None) or base.embeddings
    encoder = getattr(model, "encoder", None) or base.encoder
    attention = layers[0].attention.self

    def embed(input_ids: Any) -> Any:
        token_type = torch.zeros_like(input_ids)
        out = embeddings(input_ids, token_type, None)
        require(out.shape[0] == 1, "the prefix pass embeds one sequence at a time")
        return out[0]

    def bias(n: int) -> Any:
        if encoder._current_alibi_size < n:
            encoder.rebuild_alibi_tensor(size=n, device=bundle.device)
        alibi = encoder.alibi
        if alibi.device.type != torch.device(bundle.device).type:
            alibi = alibi.to(bundle.device)
        return alibi[:, :, :n, :n]

    return EncoderOps(
        layers=layers,
        embed=embed,
        bias=bias,
        probe_layer=probe_layer,
        head_size=int(attention.attention_head_size),
        n_heads=int(attention.num_attention_heads),
    )


@dataclass
class GridResult:
    """Outputs of the optimized grid for a list of heads and a list of edits."""

    heads: list[tuple[int, int]]
    clean_score: np.ndarray  # (edits,)
    corrupted_score: np.ndarray  # (edits, 2)
    patched_score: np.ndarray  # (heads, edits, 2)
    pooled_difference: np.ndarray  # (heads, edits, 2, d) float32, patched pooled minus corrupted pooled
    positions: list[list[list[int]]]  # per edit, per role


def optimized_grid(
    bundle: Any,
    scorer: Any,
    config: Any,
    pairs: Sequence[Mapping[str, Any]],
    heads: Sequence[tuple[int, int]],
    progress: Callable[[str], None] | None = None,
    batch_by_layer: bool = True,
) -> GridResult:
    """Cached, batched edit-position denoising over ``heads`` for every pair and both roles."""
    import torch

    from .assay_alignment import intervention_positions, validate_patch_alignment
    from .modeling import encode_sequences

    ops = encoder_ops_from_bundle(torch, bundle, config.data.probe_layer)
    bundle.hf_model.eval()
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)
    heads_list: list[tuple[int, int]] = [(int(layer), int(head)) for layer, head in heads]
    dimension = 768
    clean_score = np.zeros(len(pairs))
    corrupted_score = np.zeros((len(pairs), 2))
    patched_score = np.zeros((len(heads_list), len(pairs), 2))
    pooled_difference = np.zeros((len(heads_list), len(pairs), 2, dimension), dtype=np.float32)
    all_positions: list[list[list[int]]] = []
    head_slot = {head: i for i, head in enumerate(heads_list)}

    def pooled_score(pooled: Any) -> np.ndarray:
        return np.asarray(scorer.decision_function(pooled.detach().cpu().numpy()), dtype=float)

    def ids(sequence: str) -> Any:
        return encode_sequences(bundle.tokenizer, sequence, bundle.device)["input_ids"]

    for edit, pair in enumerate(pairs):
        clean_sequence = pair["motif"]["clean_sequence"]
        clean = prefix_cache(torch, ops, ids(clean_sequence))
        clean_score[edit] = pooled_score(clean.pooled[None, :])[0]
        role_positions: list[list[int]] = []
        for role_index, role in enumerate(ROLES):
            record = pair[role]
            corrupt_sequence = record["corrupted_sequence"]
            corrupted = prefix_cache(torch, ops, ids(corrupt_sequence))
            corrupted_score[edit, role_index] = pooled_score(corrupted.pooled[None, :])[0]
            offsets = validate_patch_alignment(bundle.tokenizer, clean_sequence, corrupt_sequence)["clean_offsets"]
            positions = intervention_positions(offsets, (record["start"], record["end"]), "edit")
            validate_patch_alignment(bundle.tokenizer, clean_sequence, corrupt_sequence, positions)
            role_positions.append([int(p) for p in positions])
            for layer in sorted(by_layer):
                layer_heads = by_layer[layer]
                groups = [layer_heads] if batch_by_layer else [[h] for h in layer_heads]
                for group in groups:
                    pooled = patched_pooled(torch, ops, corrupted, clean, layer, group, positions)
                    scores = pooled_score(pooled)
                    difference = (pooled - corrupted.pooled[None, :]).detach().cpu().numpy()
                    for member, head in enumerate(group):
                        slot = head_slot[(layer, head)]
                        patched_score[slot, edit, role_index] = scores[member]
                        pooled_difference[slot, edit, role_index] = difference[member]
        all_positions.append(role_positions)
        if progress is not None and ((edit + 1) % 5 == 0 or edit + 1 == len(pairs)):
            progress(f"optimized grid: edit {edit + 1}/{len(pairs)}")
    return GridResult(heads_list, clean_score, corrupted_score, patched_score, pooled_difference, all_positions)


def single_example_rows(
    bundle: Any, scorer: Any, config: Any, pairs: Sequence[Mapping[str, Any]], heads: Sequence[tuple[int, int]],
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """The original ``src.intervention_study.evaluate_pair`` path (edit scheme, denoise) for ``heads``."""
    from .intervention_study import evaluate_pair

    rows: list[dict[str, Any]] = []
    for index, pair in enumerate(pairs):
        rows.extend(
            evaluate_pair(bundle, dict(pair), scorer, config, list(heads), schemes=("edit",), directions=("denoise",), seed=1729 + index)
        )
        if progress is not None and ((index + 1) % 15 == 0 or index + 1 == len(pairs)):
            progress(f"single-example path: pair {index + 1}/{len(pairs)}")
    return rows


# --------------------------------------------------------------------------- run helpers


def check_role_pairing(keys: Sequence[tuple[str, int, str]]) -> None:
    """Every (sequence, candidate) appears exactly once per role, and with both roles."""
    seen: dict[tuple[str, int], list[str]] = {}
    for sequence, candidate, role in keys:
        seen.setdefault((sequence, candidate), []).append(role)
    for key, roles in seen.items():
        require(sorted(roles) == sorted(ROLES), f"incomplete or duplicated role pairing for edit {key}: {roles}")


def reduced_grid(design: Mapping[str, Any]) -> list[tuple[int, int]]:
    """The frozen 45-head fallback grid: all 12 heads of the selected layer plus the 33 frozen sampled heads."""
    fallback = design["packages"]["heads"]["fallback"]["reduced_grid"]
    sample = [(int(a), int(b)) for a, b in fallback["frozen_sample_excluding_layer_5"]]
    selected_layer = [(SELECTED_HEAD[0], h) for h in range(N_HEADS_PER_LAYER)]
    return head_grid(sample + selected_layer)


def timing_pairs(edits: Sequence[Mapping[str, str]], tokenizer: Any, start: int = 3, end: int = 22) -> tuple[list[dict[str, Any]], int]:
    """Synthetic pairs for the timing protocol.

    The frozen complement/transition edits are used where the original path's alignment check accepts them.
    Where it does not (the original path would raise before any forward), the clean sequence stands in as its
    own corrupted sequence, which costs the same forwards. Returns (pairs, number of substituted roles).
    """
    from .assay_alignment import validate_patch_alignment

    pairs: list[dict[str, Any]] = []
    substituted = 0
    for index, edit in enumerate(edits):
        clean = edit["clean"]
        record: dict[str, Any] = {}
        for role in ROLES:
            corrupted = edit[role]
            try:
                validate_patch_alignment(tokenizer, clean, corrupted)
            except ValueError:
                corrupted = clean
                substituted += 1
            record[role] = {
                "sequence_id": f"timing{index}", "clean_sequence": clean, "corrupted_sequence": corrupted,
                "start": start, "end": end,
            }
        pairs.append({"candidate_index": 0, "edit_count": 1, "sham_distance_bp": 0, **record})
    return pairs, substituted


def peak_memory_bytes() -> int | None:
    """Peak working set of this process (psutil, Windows); ``None`` when unavailable. Metadata only."""
    try:
        import psutil

        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    except Exception:  # noqa: BLE001 - metadata only, never an outcome
        return None
    return int(peak) if peak else None


def directory_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0


def pid_alive(pid: int) -> bool:
    try:
        import psutil

        return bool(psutil.pid_exists(pid))
    except ImportError:
        import os

        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True


def acquire_inference_lock(
    root: Path,
    owner: str,
    poll_seconds: float = 30.0,
    stale_seconds: float = 6 * 3600.0,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
    alive: Callable[[int], bool] = pid_alive,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Exclusive heavy-inference lock ``.round3-tmp/inference.lock`` (O_CREAT|O_EXCL); polls while it exists.

    A lock older than ``stale_seconds`` whose recorded owner process is gone is treated as stale and replaced.
    """
    import os
    import time

    sleep = sleep or time.sleep
    clock = clock or time.time
    path = root / ".round3-tmp" / "inference.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = clock() - path.stat().st_mtime
                recorded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                age, recorded = 0.0, {}
            pid = int(recorded.get("pid", -1)) if isinstance(recorded, dict) else -1
            if age > stale_seconds and (pid < 0 or not alive(pid)):
                with contextlib.suppress(OSError):
                    path.unlink()
                continue
            if log is not None:
                log(f"inference lock held by {recorded.get('package', '?')} (pid {pid}); waiting {poll_seconds:.0f} s")
            sleep(poll_seconds)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"package": owner, "pid": os.getpid()}))
        return path


def release_inference_lock(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def package_streams(design: Any) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator, np.random.Generator]:
    """Fresh generators for the four inference streams, in the order ``analysis_bundle`` expects."""
    from .round3_contract import stream

    a, b, c, d = (stream(design, "heads", name) for name in STREAM_ORDER)
    return a, b, c, d


# --------------------------------------------------------------------------- analysis bundle


@dataclass(frozen=True)
class AnalysisInputs:
    """Everything the retained statistics need, with no model in sight."""

    grid: list[tuple[int, int]]
    patched: np.ndarray  # (heads, edits, 2)
    corrupted: np.ndarray  # (edits, 2)
    clean: np.ndarray  # (edits,)
    pooled_difference: np.ndarray  # (heads, edits, 2, d)
    edit_keys: list[tuple[str, int]]  # (sequence_id, candidate_index) per edit
    sequences: list[str]
    edit_sequence: np.ndarray
    block_codes: np.ndarray
    readout: ArchivedReadout
    selected: tuple[int, int] = SELECTED_HEAD


def _rank_by_effect(effects: np.ndarray) -> list[int]:
    """Descending-effect rank with ties sharing the best rank."""
    return [1 + int((effects > value).sum()) for value in effects]


def analysis_bundle(
    data: AnalysisInputs,
    bootstrap_rng: np.random.Generator,
    signflip_rng: np.random.Generator,
    swap_rng: np.random.Generator,
    permutation_rng: np.random.Generator,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    signflip_draws: int = SIGN_FLIP_DRAWS,
    permutations: int = READOUT_PERMUTATIONS,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Run the frozen statistics. Returns (results dict, {file name: text}). Draw order follows the design."""
    grid = data.grid
    selected_index = grid.index(data.selected)
    n_sequences = len(data.sequences)
    _, _, n_blocks = block_layout(data.block_codes)
    effects_edit = edit_effects(data.patched, data.corrupted)
    y = sequence_values(effects_edit, data.edit_sequence, n_sequences)
    require(y.shape == (len(grid), n_sequences), "sequence values have the wrong shape")
    # Draw order: the shared resample array is the first and only draw of the block-bootstrap stream.
    resample = bootstrap_resample_array(bootstrap_rng, n_blocks, bootstrap_draws)
    signs = signflip_rng.integers(0, 2, size=(signflip_draws, n_blocks)) * 2 - 1
    result = analyse_heads(y, data.block_codes, grid, resample, signs, data.selected)
    u = sequence_difference_vectors(data.pooled_difference, data.edit_sequence, n_sequences)
    nulls = run_readout_nulls(
        u, data.block_codes, selected_index, data.readout.train_x, data.readout.train_y, data.readout.pair_ids,
        data.readout.chromosomes, swap_rng, permutation_rng, data.readout.model, permutations, progress=progress,
    )
    projected = projected_sequence_values(u, readout_direction(data.readout.model)[:, None])[0]
    projection_gap = float(np.abs(projected.mean(axis=1) - result.effects).max())
    ranks = _rank_by_effect(result.effects)
    selected_summary = {
        "layer": data.selected[0], "head": data.selected[1], "effect": float(result.effects[selected_index]),
        "ci_low": float(result.ci_low[selected_index]), "ci_high": float(result.ci_high[selected_index]),
        "t_cr0": float(result.t[selected_index]), "signflip_adjusted_p": float(result.adjusted_p[selected_index]),
        "rank": result.rank,
    }
    maxima = result.max_t_draws
    argmax = int(np.abs(result.t).argmax())
    results: dict[str, Any] = {
        "observations": {
            "heads": len(grid), "edits": int(data.patched.shape[1]), "roles": 2, "sequences": n_sequences,
            "blocks": n_blocks, "patched_examples": int(data.patched.shape[0] * data.patched.shape[1] * 2),
            "sequence_values_per_head": n_sequences,
        },
        "selected_head": selected_summary,
        "specificity_contrasts": result.contrasts,
        "holm_family_A2": dict(result.holm_adjusted),
        "multiplicity_signflip": {
            "draws": int(signs.shape[0]), "p_denominator": int(signs.shape[0] + 1),
            "observed_max_abs_t": float(np.abs(result.t).max()),
            "observed_argmax_head": f"{grid[argmax][0]}/{grid[argmax][1]}",
            "null_max_abs_t_quantiles": {
                str(q): float(v) for q, v in zip(TAIL_QUANTILES, np.quantile(maxima, TAIL_QUANTILES), strict=True)
            },
            "heads_with_adjusted_p_le_0.05": int((result.adjusted_p <= 0.05).sum()),
            "cr0_flagged_heads": [f"{grid[i][0]}/{grid[i][1]}" for i in np.flatnonzero(result.cr0_flagged)],
            "assumption": "conditional on symmetry about zero of block-level effects with exchangeable blocks; not design-based",
        },
        "head_effect_range": {
            "min": float(result.effects.min()), "max": float(result.effects.max()),
            "mean": float(result.effects.mean()), "median": float(np.median(result.effects)),
            "heads_with_ci_excluding_zero": int(((result.ci_low > 0) | (result.ci_high < 0)).sum()),
        },
        "readout_nulls": {
            "true_readout_norm": nulls["true_readout_norm"],
            "observed_projected_through_true_readout": nulls["observed_projected"],
            "max_gap_projected_vs_decision_score_effects": projection_gap,
            **{
                name: {k: v for k, v in nulls[name].items() if not k.startswith("_")}
                for name in ("within_pair_swap", "within_chromosome_permutation")
            },
        },
    }
    require(math.isfinite(results["selected_head"]["effect"]), "selected-head effect is not finite")
    files: dict[str, str] = {}
    rows: list[list[Any]] = []
    for i, (layer, head) in enumerate(grid):
        rows.append([
            layer, head, float(result.effects[i]), float(result.ci_low[i]), float(result.ci_high[i]), float(result.t[i]),
            float(result.cr0[i]), int(result.cr0_flagged[i]), float(result.adjusted_p[i]), ranks[i], int((layer, head) == data.selected),
        ])
    files["head_effects.csv"] = csv_text(
        ["layer", "head", "effect", "ci_low", "ci_high", "t_cr0", "cr0", "cr0_flagged", "signflip_adjusted_p", "rank_by_effect", "selected"], rows
    )
    matrix = effect_matrix(result.effects, grid)
    files["effect_matrix.csv"] = csv_text(
        ["layer"] + [f"head_{h}" for h in range(N_HEADS_PER_LAYER)],
        [[layer] + ["" if v is None else v for v in matrix[layer]] for layer in range(N_LAYERS)],
    )
    files["sequence_values.csv"] = csv_text(
        ["layer", "head", "sequence_id", "block_code", "value"],
        [
            [layer, head, data.sequences[j], int(data.block_codes[j]), float(y[i, j])]
            for i, (layer, head) in enumerate(grid) for j in range(n_sequences)
        ],
    )
    files["edit_baselines.csv"] = csv_text(
        ["sequence_id", "candidate_index", "role", "clean_score", "corrupted_score"],
        [
            [data.edit_keys[e][0], data.edit_keys[e][1], ROLES[r], float(data.clean[e]), float(data.corrupted[e, r])]
            for e in range(len(data.edit_keys)) for r in range(2)
        ],
    )
    files["edit_scores.csv"] = csv_text(
        ["layer", "head", "sequence_id", "candidate_index", "role", "patched_score"],
        [
            [layer, head, data.edit_keys[e][0], data.edit_keys[e][1], ROLES[r], float(data.patched[i, e, r])]
            for i, (layer, head) in enumerate(grid) for e in range(len(data.edit_keys)) for r in range(2)
        ],
    )
    files["signflip_max_abs_t.csv"] = csv_text(["draw", "max_abs_t"], [[k, float(v)] for k, v in enumerate(maxima)])
    draw_rows: list[list[Any]] = []
    for name in ("within_pair_swap", "within_chromosome_permutation"):
        block = nulls[name]
        for d in range(permutations):
            draw_rows.append([
                name, d, float(block["_draws"]["selected_head"][d]), float(block["_draws"]["across_head_maximum"][d]),
                float(block["_draws"]["across_head_max_abs"][d]), float(block["_draws"]["studentized_maximum"][d]),
                float(block["_norms"][d]), int(block["_converged"][d]),
            ])
    files["readout_null_draws.csv"] = csv_text(
        ["null", "draw", "selected_head", "across_head_maximum", "across_head_max_abs", "studentized_maximum", "readout_norm", "converged"],
        draw_rows,
    )
    return results, files


def summary_markdown(results: Mapping[str, Any], extra: Mapping[str, Any]) -> str:
    """Plain-number summary; every figure is read from ``results`` (nothing is typed in)."""
    sel = results["selected_head"]
    rank = sel["rank"]
    c143 = results["specificity_contrasts"]["vs_other_143"]
    c11 = results["specificity_contrasts"]["vs_other_11_same_layer"]
    swap = results["readout_nulls"]["within_pair_swap"]
    perm = results["readout_nulls"]["within_chromosome_permutation"]
    mult = results["multiplicity_signflip"]
    lines = [
        "# Package A: CTCF head specificity and shuffled-readout nulls",
        "",
        "Retrospective, newly frozen analysis on the archived confirmation edits. Effects on a trained frozen readout only.",
        "",
        f"- Selected head {sel['layer']}/{sel['head']}: effect {sel['effect']:.6f} (95% block interval {sel['ci_low']:.6f} to {sel['ci_high']:.6f}), t = {sel['t_cr0']:.3f}, max-|t| adjusted p = {sel['signflip_adjusted_p']:.4f}.",
        f"- Rank among {rank['heads']} heads (descriptive): best {rank['best_rank']}, worst {rank['worst_rank']}; heads tied with it: {rank['tied_with_selected']}.",
        f"- Versus the other 143 heads: {c143['estimate']:.6f} ({c143['ci_low']:.6f} to {c143['ci_high']:.6f}); p = {c143['p_unadjusted']:.4f}, Holm {c143['p_holm']:.4f}.",
        f"- Versus the other 11 layer-5 heads: {c11['estimate']:.6f} ({c11['ci_low']:.6f} to {c11['ci_high']:.6f}); p = {c11['p_unadjusted']:.4f}, Holm {c11['p_holm']:.4f}.",
        f"- Max-|t| sign-flip family: observed maximum {mult['observed_max_abs_t']:.3f} at head {mult['observed_argmax_head']}; heads with adjusted p <= 0.05: {mult['heads_with_adjusted_p_le_0.05']}.",
    ]
    for label, block in (("Within-pair label swap (primary)", swap), ("Within-chromosome permutation (sensitivity)", perm)):
        stats = block["statistics"]
        lines.append(
            f"- {label}: tail fractions, selected head {stats['selected_head']['tail_fraction']:.4f}, "
            f"across-head maximum {stats['across_head_maximum']['tail_fraction']:.4f}, "
            f"studentized maximum {stats['studentized_maximum']['tail_fraction']:.4f}; nonconverged fits {block['nonconverged_fits']}."
        )
    for key, value in extra.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- tabular outputs


def effect_matrix(effects: np.ndarray, grid: Sequence[tuple[int, int]]) -> list[list[float | None]]:
    """12 x 12 layer-by-head matrix; heads absent from a reduced grid are ``None``."""
    matrix: list[list[float | None]] = [[None] * N_HEADS_PER_LAYER for _ in range(N_LAYERS)]
    for value, (layer, head) in zip(effects, grid, strict=True):
        matrix[layer][head] = float(value)
    return matrix


def csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    import csv
    import io

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in row])
    return buffer.getvalue()


def json_text(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"

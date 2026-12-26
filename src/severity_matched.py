"""Severity matching and block inference for the archived CTCF confirmation edits."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import round3_heads as rh
from .assay_alignment import intervention_positions, validate_patch_alignment
from .controlled_edits import edit_signature


@dataclass(frozen=True)
class Sham:
    start: int
    sequence: str
    original: bool = False


def sham_candidates(pair: dict[str, Any], motif: Any, tokenizer: Any) -> list[Sham]:
    """Reuse the archive's sham recipe, retaining each eligible window."""
    target, original = pair["motif"], pair["sham"]
    clean = target["clean_sequence"]
    start, end = target["start"], target["end"]
    width = end - start
    transitions = sorted(edit_signature(clean, target["corrupted_sequence"]).items())
    offsets = pair["motif_alignment"]["clean_offsets"]
    target_tokens = intervention_positions(offsets, (start, end))
    target_width = offsets[target_tokens[-1]][1] - offsets[target_tokens[0]][0]
    hits = {(left, right) for left, right, _ in motif.hits(clean)}
    archived = Sham(original["start"], original["corrupted_sequence"], True)
    candidates = [archived]
    for left in range(len(clean) - width + 1):
        right = left + width
        if any(left < hit_end and right > hit_start for hit_start, hit_end in hits):
            continue
        tokens = intervention_positions(offsets, (left, right))
        if len(tokens) != len(target_tokens) or offsets[tokens[-1]][1] - offsets[tokens[0]][0] != target_width:
            continue
        source = clean[left:right]
        letters = list(source)
        used: set[int] = set()
        for (old, new), count in transitions:
            available = [i for i, base in enumerate(source) if base == old and i not in used]
            if len(available) < count:
                break
            for index in available[:count]:
                letters[index] = new
                used.add(index)
        else:
            corrupted = clean[:left] + "".join(letters) + clean[right:]
            if (left, corrupted) == (archived.start, archived.sequence):
                continue
            try:
                validate_patch_alignment(tokenizer, clean, corrupted)
            except ValueError:
                continue
            if {(a, b) for a, b, _ in motif.hits(corrupted)} != hits:
                continue
            rh.require(Counter(clean) == Counter(corrupted), "sham altered nucleotide composition")
            candidates.append(Sham(left, corrupted))
    return candidates


def nearest_sham(
    candidates: list[Sham], candidate_gaps: np.ndarray, motif_gap: float, motif_start: int,
) -> tuple[int, float]:
    distance = np.abs(np.abs(candidate_gaps) - abs(motif_gap))
    index = min(
        range(len(candidates)),
        key=lambda i: (distance[i], not candidates[i].original, abs(candidates[i].start - motif_start),
                       candidates[i].start, candidates[i].sequence),
    )
    return index, float(distance[index])


@dataclass(frozen=True)
class Support:
    edit_sequence: np.ndarray
    block_codes: np.ndarray
    block_index: np.ndarray
    block_counts: np.ndarray
    resample: np.ndarray
    signs: np.ndarray

    @property
    def n_sequences(self) -> int:
        return len(self.block_codes)


def build_support(confirmation: rh.ConfirmationSet, indices: np.ndarray, inference: dict[str, Any], stream: int) -> Support:
    sequences, edit_sequence = np.unique(confirmation.edit_sequence[indices], return_inverse=True)
    codes = confirmation.block_codes[sequences]
    blocks, counts, n_blocks = rh.block_layout(codes)

    def rng(offset: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence(inference["seed"], spawn_key=(inference["package_id"], stream + offset)))

    return Support(
        edit_sequence, codes, blocks, counts,
        rh.bootstrap_resample_array(rng(0), n_blocks, inference["bootstrap_draws"]),
        rng(1).integers(0, 2, size=(inference["sign_flip_draws"], n_blocks)) * 2 - 1,
    )


def contrast(effects: np.ndarray, support: Support) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = rh.sequence_values(effects[:, :, 0] - effects[:, :, 1], support.edit_sequence, support.n_sequences)
    sums = rh.block_sums(values, support.block_index, len(support.block_counts))
    low, high = rh.percentile_interval(rh.bootstrap_statistics(sums, support.block_counts, support.resample))
    t, mean, cr0 = rh.cr0_studentized(sums, support.block_counts, support.n_sequences)
    maxima = rh.signflip_max_t(sums, support.block_counts, support.n_sequences, support.signs)
    return mean[0], low, high, cr0[0], rh.signflip_adjusted_p(t[0], maxima, len(maxima) + 1)


@dataclass(frozen=True)
class Regression:
    coefficients: np.ndarray | None
    low: np.ndarray | None
    high: np.ndarray | None
    motif_p: np.ndarray | None
    motif_score_cr0: np.ndarray | None
    valid_draws: int


def dose_response(effects: np.ndarray, gaps: np.ndarray, support: Support) -> Regression:
    """Sequence-weighted WLS, block bootstrap and a fixed-nuisance motif score test."""
    severity = np.abs(gaps).ravel()
    motif = np.tile([1.0, 0.0], len(gaps))
    x = np.column_stack((np.ones_like(severity), severity, motif))
    y = effects.reshape(len(effects), -1).T
    sequence = np.repeat(support.edit_sequence, 2)
    weights = 1.0 / np.bincount(sequence)[sequence]
    root_weights = np.sqrt(weights[:, None])
    wx, wy = x * root_weights, y * root_weights
    coefficients, _, rank, _ = np.linalg.lstsq(wx, wy, rcond=None)
    if rank < x.shape[1]:
        return Regression(None, None, None, None, None, 0)

    n_blocks = len(support.block_counts)
    block_xx = np.zeros((n_blocks, x.shape[1], x.shape[1]))
    block_xy = np.zeros((n_blocks, x.shape[1], y.shape[1]))
    for block in range(n_blocks):
        selected = support.block_index[sequence] == block
        block_xx[block] = wx[selected].T @ wx[selected]
        block_xy[block] = wx[selected].T @ wy[selected]
    multiplicity = np.zeros((len(support.resample), n_blocks))
    for column in support.resample.T:
        np.add.at(multiplicity, (np.arange(len(column)), column), 1)
    draw_xx = (multiplicity @ block_xx.reshape(n_blocks, -1)).reshape(-1, x.shape[1], x.shape[1])
    good = np.linalg.matrix_rank(draw_xx, hermitian=True) == x.shape[1]
    valid = int(good.sum())
    low = high = None
    if valid >= 0.95 * len(good):
        draw_xy = (multiplicity[good] @ block_xy.reshape(n_blocks, -1)).reshape(valid, x.shape[1], y.shape[1])
        low, high = rh.percentile_interval(np.linalg.solve(draw_xx[good], draw_xy))

    nuisance = wx[:, :2]
    residualize = np.column_stack((wx[:, 2], wy))
    residuals = residualize - nuisance @ np.linalg.lstsq(nuisance, residualize, rcond=None)[0]
    score = residuals[:, :1] * residuals[:, 1:]
    normalization = float(residuals[:, 0] @ residuals[:, 0])
    sums = rh.block_sums(score.T, support.block_index[sequence], n_blocks) * (support.n_sequences / normalization)
    t, mean, cr0 = rh.cr0_studentized(sums, support.block_counts, support.n_sequences)
    rh.require(bool(np.allclose(mean[0], coefficients[2])), "motif score does not reconstruct the WLS coefficient")
    maxima = rh.signflip_max_t(sums, support.block_counts, support.n_sequences, support.signs)
    p = rh.signflip_adjusted_p(t[0], maxima, len(maxima) + 1)
    return Regression(coefficients, low, high, p if low is not None else None, cr0[0] if low is not None else None, valid)


def balance(gaps: np.ndarray, support: Support) -> dict[str, Any]:
    def means(values: np.ndarray) -> np.ndarray:
        return np.asarray(rh.sequence_values(values.T, support.edit_sequence, support.n_sequences).mean(axis=-1))

    absolute = np.abs(gaps)
    average = means(absolute)
    variance = means((absolute - average) ** 2)
    pooled_sd = float(np.sqrt(variance.mean()))
    distance = np.abs(absolute[:, 0] - absolute[:, 1])
    return {
        "edits": len(gaps),
        "sequences": support.n_sequences,
        "blocks": len(support.block_counts),
        "signed_gap_means": means(gaps).tolist(),
        "severity_means": average.tolist(),
        "severity_difference": float(average[0] - average[1]),
        "severity_smd": float((average[0] - average[1]) / pooled_sd) if pooled_sd else None,
        "distance_mean": float(means(distance)),
        "distance_edit_median": float(np.median(distance)),
        "distance_edit_max": float(distance.max()),
        "discordant_edit_count": int(np.count_nonzero(np.sign(gaps[:, 0]) != np.sign(gaps[:, 1]))),
    }


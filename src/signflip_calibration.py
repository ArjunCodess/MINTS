"""Replay frozen planted block effects and compare clustered head tests."""

from typing import Any

import numpy as np
from scipy import stats

from src import planted_control as pc
from src import round3_heads as rh


def replay(job: tuple[dict[str, Any], int, dict[str, Any]]) -> dict[str, Any]:
    condition_values, index, param_values = job
    import torch

    torch.set_num_threads(1)
    condition = pc.Condition(**condition_values)
    params = pc.Params(**param_values)
    seed = index + params.seed_offset
    motif = pc.MOTIFS[condition.motif]
    motif_id = pc.motif_index(condition.motif)
    train = pc.generate_dataset(
        pc.make_rng("train", seed, motif_id),
        params.train_blocks,
        params.per_block,
        params,
        motif,
    )
    val = pc.generate_dataset(
        pc.make_rng("val", seed, motif_id),
        params.val_blocks,
        params.per_block,
        params,
        motif,
    )
    model = pc.build_model(
        params,
        motif,
        condition.routing,
        pc.torch_seed(seed, motif_id, condition.routing),
    )
    pc.train_model(
        model,
        params,
        train,
        condition.label_rule,
        pc.make_rng("batches", seed, motif_id),
        val,
    )

    if condition.role == "null":
        arm, blocks = "pool", params.pool_blocks
    else:
        arm, blocks = "audit", params.audit_blocks
    audit = pc.build_audit_set(
        pc.make_rng(arm, seed, motif_id),
        blocks,
        params.audit_per_block,
        params,
        motif,
        "tight",
    )
    arrays = pc.audit_arrays(model, audit, params)
    values = pc.sequence_effects(arrays)
    block_index, counts, n_blocks = rh.block_layout(arrays.block_codes)
    sums = rh.block_sums(values, block_index, n_blocks)
    return {
        "condition": condition.name,
        "seed": index,
        "arm": arm,
        "counts": counts,
        "sums": sums,
    }


def cr2_holm(sums: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, float]:
    """Intercept CR2 and Satterthwaite df for the iid sequence working model."""
    n = counts.sum()
    leverage = counts / n
    observed = sums.sum(axis=0) / n
    score = sums - counts[:, None] * observed
    se = np.sqrt((score**2 / (1 - leverage[:, None])).sum(axis=0)) / n
    t = np.divide(observed, se, out=np.zeros_like(observed), where=se >= rh.CR0_FLOOR)

    # Covariance of the adjusted block scores under the working model, up to a common factor.
    vector = leverage / np.sqrt(1 - leverage)
    covariance = -np.outer(vector, vector)
    np.fill_diagonal(covariance, leverage)
    df = float(1 / np.square(covariance).sum())
    return np.asarray(rh.holm(2 * stats.t.sf(np.abs(t), df))), df


def pairs_t(sums: np.ndarray, counts: np.ndarray, multiplicity: np.ndarray) -> np.ndarray:
    """Studentized recentered ratio means for ordinary resamples of independent blocks."""
    observed = sums.sum(axis=0) / counts.sum()
    residual = sums - counts[:, None] * observed
    total_count = (multiplicity @ counts)[:, None]
    mean = (multiplicity @ residual) / total_count
    score_ss = (
        multiplicity @ residual**2
        - 2 * mean * (multiplicity @ (residual * counts[:, None]))
        + mean**2 * (multiplicity @ counts**2)[:, None]
    )
    se = np.sqrt(np.maximum(score_ss, 0)) / total_count
    return np.divide(mean, se, out=np.zeros_like(mean), where=se >= rh.CR0_FLOOR)


def weighted_t(sums: np.ndarray, counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Same CR0 algebra as the frozen method, evaluated without a draws-by-blocks-by-heads array."""
    n = counts.sum()
    mean = (weights @ sums) / n
    score_ss = (weights**2 @ sums**2) - 2 * mean * (weights @ (sums * counts[:, None])) + mean**2 * (counts @ counts)
    se = np.sqrt(np.maximum(score_ss, 0)) / n
    return np.divide(mean, se, out=np.zeros_like(mean), where=se >= rh.CR0_FLOOR)


def sign_balance_holm(sums: np.ndarray) -> np.ndarray:
    """Exact sign-count test on independent block means after dropping zeros."""
    positive = (sums > 0).sum(axis=0)
    negative = (sums < 0).sum(axis=0)
    p = np.minimum(1, 2 * stats.binom.cdf(np.minimum(positive, negative), positive + negative, 0.5))
    return np.asarray(rh.holm(p))


def method_pvalues(
    sums: np.ndarray,
    counts: np.ndarray,
    signs: np.ndarray,
    pairs_rng: np.random.Generator,
    webb_rng: np.random.Generator,
    *,
    frozen_flips: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    draws, blocks = signs.shape
    n = int(counts.sum())
    observed_t, effects, _ = rh.cr0_studentized(sums, counts, n)
    if frozen_flips:
        flip_max = rh.signflip_max_t(sums, counts, n, signs)
    else:
        flip_max = np.abs(weighted_t(sums, counts, signs)).max(axis=1)
    sampled = pairs_rng.integers(0, blocks, size=(draws, blocks))
    frequencies = np.zeros((draws, blocks))
    np.add.at(frequencies, (np.arange(draws)[:, None], sampled), 1)
    webb_values = np.sqrt([0.5, 1, 1.5])
    webb = np.concatenate((-webb_values, webb_values))[webb_rng.integers(0, 6, size=(draws, blocks))]
    pairs_max = np.abs(pairs_t(sums, counts, frequencies)).max(axis=1)
    webb_max = np.abs(weighted_t(sums, counts, webb)).max(axis=1)
    cr2, _ = cr2_holm(sums, counts)
    pvalues = {
        "signflip": rh.signflip_adjusted_p(observed_t[0], flip_max, draws + 1),
        "cr2_holm": cr2,
        "pairs_bootstrap": rh.signflip_adjusted_p(observed_t[0], pairs_max, draws + 1),
        "webb": rh.signflip_adjusted_p(observed_t[0], webb_max, draws + 1),
        "median_sign_holm": sign_balance_holm(sums),
    }
    pvalues["material_signflip"] = pvalues["signflip"]
    return pvalues, effects[0]


def alternative_rng(condition: int, seed: int, arm: int, replicate: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(20261226, spawn_key=(condition, seed, arm, replicate, stream)))

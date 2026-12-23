"""Package A tests: synthetic data only, no model, no checkpoint (torch toy encoder for the hook logic)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import round3_contract as contract
from src import round3_heads as rh

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def design() -> contract.Design:
    return contract.load_design_path(ROOT / contract.DESIGN_RELPATH)


def synthetic(heads: int = 6, sequences: int = 12, blocks: int = 5, seed: int = 3) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    block_of_sequence = np.sort(rng.integers(0, blocks, size=sequences))
    block_of_sequence[:blocks] = np.arange(blocks)
    block_of_sequence = np.sort(block_of_sequence)
    return {
        "y": rng.normal(size=(heads, sequences)) * 0.1 + 0.02,
        "codes": block_of_sequence * 3 + 2,  # codes need not be contiguous
        "grid": [(i // 3, i % 3) for i in range(heads)],
    }


# --------------------------------------------------------------------------- frozen constants


def test_constants_match_design(design: contract.Design) -> None:
    data = design.data
    estimands = data["packages"]["heads"]["estimands"]
    assert rh.BOOTSTRAP_DRAWS == data["protocol"]["bootstrap_draws"] == estimands["bootstrap_recipe"]["draws"]
    assert rh.SIGN_FLIP_DRAWS == data["protocol"]["randomization_draws"] == estimands["multiplicity_null"]["draws"]
    assert rh.READOUT_PERMUTATIONS == data["protocol"]["label_permutations"] == estimands["readout_dependence"]["permutations"]
    selected = estimands["head_effect"]["selected_head"]
    assert rh.SELECTED_HEAD == (selected["layer"], selected["head"])
    assert [list(h) for h in rh.VALIDATION_HEADS] == data["packages"]["heads"]["tolerances"]["optimized_vs_single_example"]["heads"]
    assert rh.HARD_CEILING_ABS == data["packages"]["heads"]["tolerances"]["archived_replay"]["hard_ceiling_abs"]


def test_reduced_grid_is_the_frozen_45_heads(design: contract.Design) -> None:
    grid = rh.reduced_grid(design.data)
    assert len(grid) == 45
    assert [h for h in grid if h[0] == 5] == [(5, h) for h in range(12)]
    sample = contract.fallback_head_sample(design.seed, 3, layers=12, heads=12, selected_layer=5, per_layer=3)
    assert sorted(tuple(h) for h in sample) == [h for h in grid if h[0] != 5]


def test_archived_confirmation_membership(design: contract.Design) -> None:
    confirmation = rh.load_confirmation(ROOT)
    frozen = design.data["memberships"]["confirmation"]
    assert confirmation.n_edits == frozen["edits"] == 135
    assert confirmation.n_sequences == frozen["sequences"] == 64
    assert len(set(confirmation.block_codes.tolist())) == frozen["blocks"]["blocks"] == 45
    lines = [f"{s}\t{c}" for s, c in zip(confirmation.sequences, confirmation.block_codes.tolist(), strict=True)]
    assert contract._lines_digest(lines) == frozen["blocks"]["assignment_sha256"]
    assert np.bincount(confirmation.edit_sequence).min() >= 1


# --------------------------------------------------------------------------- estimators


def test_edit_effects_sign_and_swapped_roles() -> None:
    rng = np.random.default_rng(0)
    patched = rng.normal(size=(4, 7, 2))
    corrupted = rng.normal(size=(7, 2))
    effect = rh.edit_effects(patched, corrupted)
    manual = (patched[:, :, 0] - corrupted[:, 0]) - (patched[:, :, 1] - corrupted[:, 1])
    assert np.allclose(effect, manual, atol=1e-15)
    swapped = rh.edit_effects(patched[:, :, ::-1], corrupted[:, ::-1])
    assert np.allclose(swapped, -effect, atol=1e-15)  # swapped roles flip the sign exactly


def test_edit_effects_rejects_nonfinite_and_bad_shapes() -> None:
    patched = np.zeros((2, 3, 2))
    corrupted = np.zeros((3, 2))
    bad = patched.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(rh.HeadsError):
        rh.edit_effects(bad, corrupted)
    with pytest.raises(rh.HeadsError):
        rh.edit_effects(patched, np.zeros((4, 2)))
    with pytest.raises(rh.HeadsError):
        rh.edit_effects(np.zeros((2, 3, 3)), corrupted)


def test_sequence_average_handles_unequal_edit_counts() -> None:
    values = np.array([[1.0, 3.0, 5.0, 7.0, 11.0]])
    edit_sequence = np.array([0, 0, 1, 2, 2])
    out = rh.sequence_values(values, edit_sequence, 3)
    assert np.allclose(out, [[2.0, 5.0, 9.0]])
    with pytest.raises(rh.HeadsError):
        rh.sequence_values(values, edit_sequence, 4)  # a sequence without edits


def test_duplicated_edits_are_rejected(tmp_path: Path) -> None:
    root = tmp_path
    target = root / "results/hardened/ctcf/interventions"
    target.mkdir(parents=True)
    row = {"partition": "confirmation", "candidate_index": 0, "motif": {"sequence_id": "chr1:1-205", "clean_sequence": "A"}, "sham": {"clean_sequence": "A"}}
    (target / "controlled_pairs.jsonl").write_text("\n".join(json.dumps(r) for r in (row, row)) + "\n", encoding="utf-8")
    with pytest.raises(rh.HeadsError, match="duplicated"):
        rh.load_confirmation(root)


def test_role_pairing_check() -> None:
    ok = [("s", 0, "motif"), ("s", 0, "sham"), ("s", 1, "sham"), ("s", 1, "motif")]
    rh.check_role_pairing(ok)
    with pytest.raises(rh.HeadsError):
        rh.check_role_pairing(ok[:3])
    with pytest.raises(rh.HeadsError):
        rh.check_role_pairing(ok + [("s", 1, "motif")])


def test_bootstrap_statistics_match_brute_force() -> None:
    data = synthetic()
    index, counts, n_blocks = rh.block_layout(data["codes"])
    sums = rh.block_sums(data["y"], index, n_blocks)
    resample = rh.bootstrap_resample_array(np.random.default_rng(5), n_blocks, 200)
    fast = rh.bootstrap_statistics(sums, counts, resample)
    for draw in (0, 17, 199):
        chosen = resample[draw]
        sequences = np.concatenate([np.flatnonzero(index == b) for b in chosen])
        assert np.allclose(fast[draw], data["y"][:, sequences].mean(axis=1), atol=1e-12)


def test_signflip_statistic_matches_brute_force() -> None:
    data = synthetic()
    y, codes = data["y"], data["codes"]
    index, counts, n_blocks = rh.block_layout(codes)
    sums = rh.block_sums(y, index, n_blocks)
    signs = np.random.default_rng(9).integers(0, 2, size=(25, n_blocks)) * 2 - 1
    t, mean, cr0 = rh.cr0_studentized(sums, counts, y.shape[1], signs)
    for k in (0, 3, 24):
        flipped = y * signs[k][index][None, :]
        for h in range(y.shape[0]):
            mu = flipped[h].mean()
            cluster = np.sqrt(sum((flipped[h, index == g] - mu).sum() ** 2 for g in range(n_blocks))) / y.shape[1]
            assert mean[k, h] == pytest.approx(mu, abs=1e-12)
            assert cr0[k, h] == pytest.approx(cluster, abs=1e-12)
            assert t[k, h] == pytest.approx(mu / cluster, abs=1e-10)


def test_zero_cr0_gives_zero_t_and_is_flagged() -> None:
    y = np.zeros((2, 6))
    y[1] = np.linspace(-1, 1, 6)
    codes = np.array([0, 0, 1, 1, 2, 2])
    grid = [(0, 0), (0, 1)]
    n_blocks = rh.block_layout(codes)[2]
    resample = rh.bootstrap_resample_array(np.random.default_rng(1), n_blocks, 50)
    signs = np.random.default_rng(2).integers(0, 2, size=(30, n_blocks)) * 2 - 1
    result = rh.analyse_heads(y, codes, grid, resample, signs, selected=(0, 1))
    assert result.cr0_flagged.tolist() == [True, False]
    assert result.t[0] == 0.0
    assert np.isfinite(result.adjusted_p).all()  # the flagged head is kept, not dropped


def test_synchronized_resampling_identical_heads_move_together() -> None:
    data = synthetic(heads=4)
    y = data["y"].copy()
    y[2] = y[1]  # a duplicated head
    codes = data["codes"]
    grid = [(0, 0), (0, 1), (0, 2), (1, 0)]
    index, counts, n_blocks = rh.block_layout(codes)
    resample = rh.bootstrap_resample_array(np.random.default_rng(4), n_blocks, 300)
    signs = np.random.default_rng(6).integers(0, 2, size=(300, n_blocks)) * 2 - 1
    sums = rh.block_sums(y, index, n_blocks)
    theta = rh.bootstrap_statistics(sums, counts, resample)
    assert np.array_equal(theta[:, 1], theta[:, 2])  # one shared resample array for every head
    t, _, _ = rh.cr0_studentized(sums, counts, y.shape[1], signs)
    assert np.array_equal(t[:, 1], t[:, 2])  # one shared sign vector for every head
    result = rh.analyse_heads(y, codes, grid, resample, signs, selected=(0, 1))
    assert result.adjusted_p[1] == result.adjusted_p[2]
    assert result.ci_low[1] == result.ci_low[2]
    # the maximum is taken inside each flip over all heads, not per head
    maxima = rh.signflip_max_t(sums, counts, y.shape[1], signs, chunk=64)
    assert np.allclose(maxima, np.abs(t).max(axis=1), atol=1e-12)


def test_adjusted_p_has_fixed_denominator_and_add_one() -> None:
    maxima = np.array([1.0, 2.0, 3.0])
    p = rh.signflip_adjusted_p(np.array([0.5, 2.5, 99.0]), maxima, denominator=10)
    assert p.tolist() == [(1 + 3) / 10, (1 + 1) / 10, (1 + 0) / 10]


def test_addone_two_sided_p_and_percentile_interval() -> None:
    draws = np.array([0.1] * 90 + [-0.1] * 10)
    expected = min(1.0, 2 * min((1 + 10) / 101, (1 + 90) / 101))
    assert rh.addone_two_sided_p(draws) == pytest.approx(expected)
    zeros = np.zeros(10)
    assert rh.addone_two_sided_p(zeros) == 1.0
    low, high = rh.percentile_interval(np.arange(101.0)[:, None])
    assert (low[0], high[0]) == (2.5, 97.5)


def test_tied_heads_rank_and_probabilities() -> None:
    effects = np.array([0.5, 0.5, 0.2, 0.9, 0.5])
    info = rh.rank_descriptives(effects, 0)
    assert info["best_rank"] == 2  # one strictly larger head
    assert info["worst_rank"] == 4  # four heads with effect >= 0.5
    assert info["tied_with_selected"] == 2
    assert info["random_head_prob_effect_ge_selected"] == pytest.approx(4 / 5)
    assert info["random_head_prob_effect_gt_selected"] == pytest.approx(1 / 5)
    top = rh.rank_descriptives(np.array([1.0, 2.0, 3.0]), 2)
    assert (top["best_rank"], top["worst_rank"]) == (1, 1)


def test_contrast_excludes_selected_and_pairs_per_sequence() -> None:
    y = np.arange(12.0).reshape(4, 3)
    out = rh.contrast_values(y, 0, [1, 2, 3])
    assert np.allclose(out, y[0] - y[1:].mean(axis=0))
    with pytest.raises(rh.HeadsError):
        rh.contrast_values(y, 0, [0, 1])


def test_analyse_heads_matches_manual_effects_and_is_deterministic() -> None:
    data = synthetic(heads=9, sequences=20, blocks=6, seed=11)
    grid = [(i // 3, i % 3) for i in range(9)]
    _, _, n_blocks = rh.block_layout(data["codes"])

    def run(seed: int) -> rh.SpecificityResult:
        resample = rh.bootstrap_resample_array(np.random.default_rng(seed), n_blocks, 400)
        signs = np.random.default_rng(seed + 1).integers(0, 2, size=(399, n_blocks)) * 2 - 1
        return rh.analyse_heads(data["y"], data["codes"], grid, resample, signs, selected=(1, 1))

    first, second, other = run(1), run(1), run(2)
    assert np.allclose(first.effects, data["y"].mean(axis=1), atol=1e-14)
    for name in ("effects", "ci_low", "ci_high", "t", "adjusted_p", "max_t_draws"):
        assert np.array_equal(getattr(first, name), getattr(second, name))
    assert not np.array_equal(first.max_t_draws, other.max_t_draws)
    assert first.contrasts["vs_other_143"]["reference_heads"] == 8
    assert first.contrasts["vs_other_11_same_layer"]["reference_heads"] == 2
    holm = rh.holm([first.contrasts[k]["p_unadjusted"] for k in ("vs_other_143", "vs_other_11_same_layer")])
    assert holm == [first.contrasts["vs_other_143"]["p_holm"], first.contrasts["vs_other_11_same_layer"]["p_holm"]]
    assert all(first.contrasts[k]["p_holm"] >= first.contrasts[k]["p_unadjusted"] for k in first.contrasts)


# --------------------------------------------------------------------------- readout nulls


def _cohort(pairs: int = 20, features: int = 5, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    chroms = ["chr1", "chr10", "chr2", "chrX"]
    x, y, pair_ids, chrom = [], [], [], []
    for p in range(pairs):
        c = chroms[p % 4]
        base = rng.normal(size=features)
        x += [base + 0.3, base - 0.3]
        y += [1, 0]
        pair_ids += [f"train:{p}"] * 2
        chrom += [c, c]
    return np.asarray(x), np.asarray(y), pair_ids, chrom


def test_swap_pairs_follow_numeric_not_lexical_order() -> None:
    numbers = (0, 1, 10, 2, 11)  # file order; lexical order would put 10 and 11 before 2
    ids = [f"train:{p}" for p in numbers for _ in range(2)]
    pairs = rh.swap_pairs_in_order(ids)
    assert [int(ids[members[0]].split(":")[1]) for members in pairs] == [0, 1, 2, 10, 11]
    assert all(members[0] < members[1] for members in pairs)  # each pair keeps its rows in file order
    with pytest.raises(rh.HeadsError):
        rh.swap_pairs_in_order(["train:0", "train:0", "train:0"])


def test_within_pair_swap_preserves_pairs_and_chromosome_counts() -> None:
    _, y, pair_ids, chrom = _cohort()
    pairs = rh.swap_pairs_in_order(pair_ids)
    draw = np.random.default_rng(1).integers(0, 2, size=len(pairs))
    swapped = rh.within_pair_swapped_labels(y, pairs, draw)
    assert swapped.sum() == y.sum()
    for c in set(chrom):
        idx = [i for i, v in enumerate(chrom) if v == c]
        assert swapped[idx].sum() == y[idx].sum()
    for (a, b), flag in zip(pairs, draw, strict=True):
        assert {swapped[a], swapped[b]} == {0, 1}
        assert (swapped[a] != y[a]) == bool(flag)


def test_chromosome_permutation_preserves_counts_and_is_deterministic() -> None:
    _, y, _, chrom = _cohort()
    a = rh.chromosome_permuted_labels(y, chrom, np.random.default_rng(3))
    b = rh.chromosome_permuted_labels(y, chrom, np.random.default_rng(3))
    assert np.array_equal(a, b)
    for c in set(chrom):
        idx = [i for i, v in enumerate(chrom) if v == c]
        assert a[idx].sum() == y[idx].sum()
    assert not np.array_equal(a, y)


def test_projection_through_true_readout_equals_decision_score_difference() -> None:
    x, y, _, _ = _cohort(pairs=40, features=6)
    model, converged = rh.fit_readout(x, y)
    assert converged
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(5, 6)), rng.normal(size=(5, 6))
    direct = model.decision_function(a) - model.decision_function(b)
    projected = (a - b) @ rh.readout_direction(model)
    assert np.allclose(direct, projected, atol=1e-10)
    assert rh.readout_norm(model) > 0


def test_fit_readout_is_deterministic() -> None:
    x, y, _, _ = _cohort(pairs=30, features=4)
    m1, _ = rh.fit_readout(x, y)
    m2, _ = rh.fit_readout(x, y)
    assert np.array_equal(m1.steps[-1][1].coef_, m2.steps[-1][1].coef_)


def test_tail_fraction_and_summary() -> None:
    shuffled = np.array([0.1, 0.2, 0.3, 0.4])
    assert rh.tail_fraction(shuffled, 0.25) == (1 + 2) / 5
    assert rh.tail_fraction(shuffled, 9.0) == 1 / 5
    summary = rh.null_summary(shuffled, 0.25)
    assert set(summary["quantiles"]) == {"0.5", "0.9", "0.95", "0.99", "1.0"}
    assert summary["quantiles"]["1.0"] == 0.4


def _bundle_inputs(heads: int = 4, edits: int = 6, sequences: int = 4, blocks: int = 3, dim: int = 5, seed: int = 21) -> rh.AnalysisInputs:
    rng = np.random.default_rng(seed)
    x, y, pair_ids, chrom = _cohort(pairs=24, features=dim, seed=seed)
    model, _ = rh.fit_readout(x, y)
    readout = rh.ArchivedReadout(model, 0.01, [], "digest", x, y, pair_ids, chrom)
    edit_sequence = np.array([0, 0, 1, 2, 2, 3][:edits])
    corrupted = rng.normal(size=(edits, 2))
    pooled = rng.normal(size=(heads, edits, 2, dim)).astype(np.float32)
    direction = rh.readout_direction(model)
    patched = corrupted[None] + pooled.astype(np.float64) @ direction  # exactly consistent with the readout
    return rh.AnalysisInputs(
        grid=[(i // 2, i % 2) for i in range(heads)], patched=patched, corrupted=corrupted, clean=rng.normal(size=edits),
        pooled_difference=pooled, edit_keys=[(f"s{edit_sequence[e]}", e) for e in range(edits)],
        sequences=[f"s{i}" for i in range(sequences)], edit_sequence=edit_sequence,
        block_codes=np.array([0, 0, 1, 2][:sequences]), readout=readout, selected=(1, 0),
    )


def _streams(design: contract.Design) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator, np.random.Generator]:
    return rh.package_streams(design)


def test_analysis_bundle_smoke_is_reproducible_and_complete(design: contract.Design) -> None:
    data = _bundle_inputs()

    def run() -> tuple[dict[str, Any], dict[str, str]]:
        return rh.analysis_bundle(data, *_streams(design), bootstrap_draws=300, signflip_draws=199, permutations=7)

    results, files = run()
    again, files_again = run()
    assert json.dumps(results, sort_keys=True) == json.dumps(again, sort_keys=True)  # same seeds, identical draws
    assert files == files_again
    assert results["observations"]["patched_examples"] == 4 * 6 * 2
    assert results["readout_nulls"]["max_gap_projected_vs_decision_score_effects"] < 1e-5
    assert results["readout_nulls"]["within_pair_swap"]["class_counts_preserved_every_draw"]
    assert set(files) >= {"head_effects.csv", "effect_matrix.csv", "sequence_values.csv", "edit_scores.csv", "readout_null_draws.csv"}
    assert files["head_effects.csv"].count("\n") == 1 + 4
    text = rh.summary_markdown(results, {"smoke": True})
    assert "Selected head 1/0" in text
    assert json.dumps(results, allow_nan=False)  # finite everywhere


def test_streams_are_independent_and_seed_dependent(design: contract.Design) -> None:
    data = _bundle_inputs()
    first, _ = rh.analysis_bundle(data, *_streams(design), bootstrap_draws=200, signflip_draws=99, permutations=5)
    reseeded = {**design.data, "protocol": {**design.data["protocol"], "seed": 7}}
    a = rh.bootstrap_resample_array(contract.stream(design, "heads", "block_bootstrap"), 3, 50)
    b = rh.bootstrap_resample_array(contract.stream(reseeded, "heads", "block_bootstrap"), 3, 50)
    c = rh.bootstrap_resample_array(contract.stream(design, "heads", "sign_flip"), 3, 50)
    assert not np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(a, rh.bootstrap_resample_array(contract.stream(design, "heads", "block_bootstrap"), 3, 50))
    assert first["selected_head"]["effect"] == pytest.approx(
        float(np.mean(rh.sequence_values(rh.edit_effects(data.patched, data.corrupted), data.edit_sequence, 4)[data.grid.index((1, 0))]))
    )


def test_sequence_difference_vectors_are_linear_in_the_readout() -> None:
    data = _bundle_inputs()
    u = rh.sequence_difference_vectors(data.pooled_difference, data.edit_sequence, len(data.sequences))
    direction = rh.readout_direction(data.readout.model)
    projected = rh.projected_sequence_values(u, direction[:, None])[0]
    effects = rh.edit_effects(data.patched, data.corrupted)
    y = rh.sequence_values(effects, data.edit_sequence, len(data.sequences))
    assert np.allclose(projected, y, atol=1e-5)


# --------------------------------------------------------------------------- tolerances, timing, locks


def test_working_tolerance_rule() -> None:
    assert rh.working_tolerance(4.5e-6) == pytest.approx(1e-5)
    assert rh.working_tolerance(1e-5) == pytest.approx(1e-5)
    assert rh.working_tolerance(1.5e-4) == pytest.approx(2e-4)  # never above the ceiling
    assert rh.working_tolerance(0.0) == 1e-12
    with pytest.raises(rh.HeadsError):
        rh.working_tolerance(3e-4)  # above the hard ceiling stops the run
    with pytest.raises(rh.HeadsError):
        rh.working_tolerance(float("nan"))


def _row(clean: float, corrupted: float, patched: float) -> dict[str, float]:
    return {"clean_score": clean, "corrupted_score": corrupted, "patched_score": patched}


def _edit_rows(offset: float = 0.0, edits: int = 2) -> dict[tuple[str, int, str], dict[str, float]]:
    rows: dict[tuple[str, int, str], dict[str, float]] = {}
    for edit in range(edits):
        rows[("s", edit, "motif")] = _row(1.0, 2.0 + offset, 3.0 + offset + 0.1 * edit)
        rows[("s", edit, "sham")] = _row(1.0, 2.5, 2.6)
    return rows


def test_replay_common_mode_shift_cancels_in_endpoint_and_is_descriptive_only() -> None:
    shifted = _edit_rows(offset=5e-4)  # corrupted and patched of the motif rows move together by 5e-4
    record = rh.compare_replay(shifted, _edit_rows(), token_counts={("s", 0, "motif"): 45, ("s", 1, "motif"): 44})
    assert record["stop_reasons"] == [] and record["keys_equal"]
    assert record["max_abs_e"] < 1e-12 and record["max_abs_c"] < 1e-12
    rh.check_replay(record)  # no stop
    raw = record["raw"]
    assert raw["max_abs"] == pytest.approx(5e-4) and raw["max_abs_by_score"]["clean_score"] == 0.0
    flagged = raw["rows_above_ceiling"]
    assert {(tuple(r["key"]), r["score"]) for r in flagged} == {
        (("s", 0, "motif"), "corrupted_score"), (("s", 0, "motif"), "patched_score"),
        (("s", 1, "motif"), "corrupted_score"), (("s", 1, "motif"), "patched_score"),
    }
    assert {r["corrupted_token_count"] for r in flagged} == {44, 45}
    assert record["row_count"] == 4 and record["edit_count"] == 2


def test_replay_stop_rules_use_e_and_c_with_a_strict_ceiling() -> None:
    base = _edit_rows()
    over = {k: dict(v) for k, v in base.items()}
    over[("s", 0, "motif")]["patched_score"] += 2.5e-4  # moves e and c by 2.5e-4
    record = rh.compare_replay(over, base)
    assert record["max_abs_e"] == pytest.approx(2.5e-4) and record["max_abs_c"] == pytest.approx(2.5e-4)
    assert len(record["stop_reasons"]) == 2
    with pytest.raises(rh.HeadsError, match="replay stop"):
        rh.check_replay(record)
    # a contrast-only breach also stops: motif and sham move by the same endpoint amount in opposite directions
    contrast = {k: dict(v) for k, v in base.items()}
    contrast[("s", 0, "motif")]["patched_score"] += 1.5e-4
    contrast[("s", 0, "sham")]["patched_score"] -= 1.5e-4
    record = rh.compare_replay(contrast, base)
    assert record["max_abs_e"] == pytest.approx(1.5e-4) and record["max_abs_c"] == pytest.approx(3e-4)
    assert len(record["stop_reasons"]) == 1 and "c is" in record["stop_reasons"][0]
    # equal to the bound passes (strict "exceeds")
    equal = rh.compare_replay(base, base, ceiling=0.0)
    assert equal["stop_reasons"] == []


def test_replay_stops_on_key_mismatch_and_nonfinite_without_nan_in_the_record() -> None:
    base = _edit_rows()
    other = {("t", k[1], k[2]): v for k, v in base.items()}
    record = rh.compare_replay(base, other)
    assert not record["keys_equal"] and record["stop_reasons"]
    broken = {k: dict(v) for k, v in base.items()}
    broken[("s", 1, "sham")]["patched_score"] = float("nan")
    record = rh.compare_replay(broken, base)
    assert record["stop_reasons"] and "non-finite" in record["stop_reasons"][0]
    assert json.dumps(record, allow_nan=False)  # a failure receipt can be written
    with pytest.raises(rh.HeadsError):
        rh.check_replay(record)


def test_replay_ties_rank_in_sorted_key_order_and_record_holds_every_row() -> None:
    base = {("b", 0, "motif"): _row(1.0, 2.0, 3.0), ("a", 0, "motif"): _row(1.0, 2.0, 3.0), ("a", 0, "sham"): _row(1.0, 2.0, 3.0), ("b", 0, "sham"): _row(1.0, 2.0, 3.0)}
    shifted = {k: _row(1.0 + 2**-20, 2.0 + 2**-20, 3.0 + 2**-20) for k in base}  # every raw score ties exactly
    record = rh.compare_replay(shifted, base)
    top = record["raw"]["five_largest_rows"]
    keys = [(tuple(r["key"]), r["score"]) for r in top]
    assert keys == sorted(keys)  # ties break in ascending key order, not reverse
    assert keys[0] == (("a", 0, "motif"), "clean_score")
    assert len(record["rows"]) == 4 and len(record["edits"]) == 2
    assert all("e_ours" in r and "abs_difference_raw" in r for r in record["rows"])


def test_optimized_check_uses_e_within_tolerance_and_c_within_twice_it() -> None:
    single = {(5, 8, *k): v for k, v in _edit_rows().items()}
    close = {(5, 8, *k): dict(v) for k, v in _edit_rows().items()}
    close[(5, 8, "s", 0, "motif")]["patched_score"] += 9e-6  # e off by 9e-6, c off by 9e-6
    record = rh.compare_optimized_to_single(close, single, 1e-5)
    assert record["passed"] and record["tolerance_c"] == pytest.approx(2e-5)
    close[(5, 8, "s", 0, "sham")]["patched_score"] -= 9e-6  # c now off by 1.8e-5 (within 2 x), e still within
    record = rh.compare_optimized_to_single(close, single, 1e-5)
    assert record["passed"] and record["max_abs_c"] == pytest.approx(1.8e-5)
    close[(5, 8, "s", 0, "sham")]["patched_score"] -= 3e-6  # e of the sham row off by 1.2e-5, c by 2.1e-5: both fail
    record = rh.compare_optimized_to_single(close, single, 1e-5)
    assert not record["passed"] and len(record["failures"]) == 2 and "contrast c" in record["failures"][1]
    capped = rh.compare_optimized_to_single(single, single, 1.5e-4)
    assert capped["tolerance_c"] == pytest.approx(rh.HARD_CEILING_ABS)  # min(2 x tolerance, ceiling)
    # a raw-only common-mode difference decides nothing
    raw_only = {k: dict(v) for k, v in single.items()}
    raw_only[(5, 8, "s", 0, "motif")]["corrupted_score"] += 4e-4
    raw_only[(5, 8, "s", 0, "motif")]["patched_score"] += 4e-4
    record = rh.compare_optimized_to_single(raw_only, single, 1e-5)
    assert record["passed"] and len(record["raw"]["rows_above_ceiling"]) == 2
    assert not rh.compare_optimized_to_single({}, single, 1e-5)["passed"]


def test_timing_projection_formula_and_frozen_synthetic_sequences(design: contract.Design) -> None:
    assert rh.timing_projection(0.2) == pytest.approx(0.2 * 144 * 135 / 3600)
    rng = contract.stream(design, "heads", "timing_sequences")
    edits = rh.synthetic_timing_edits(rng)
    assert len(edits) == 16 and all(len(e["clean"]) == 204 for e in edits)
    again = rh.synthetic_timing_edits(contract.stream(design, "heads", "timing_sequences"))
    assert edits == again
    for e in edits:
        assert e["motif"][:3] == e["clean"][:3] and e["motif"][22:] == e["clean"][22:]
        assert all(a != b for a, b in zip(e["clean"][3:22], e["motif"][3:22], strict=True))
        assert all(a != b for a, b in zip(e["clean"][3:22], e["sham"][3:22], strict=True))


def test_inference_lock_exclusive_polling_and_stale(tmp_path: Path) -> None:
    sleeps: list[float] = []
    path = rh.acquire_inference_lock(tmp_path, "A", sleep=sleeps.append)
    assert path.is_file() and json.loads(path.read_text())["package"] == "A"
    clock = {"now": path.stat().st_mtime + 60.0}
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 2:
            rh.release_inference_lock(path)  # the holder finishes while we poll

    second = rh.acquire_inference_lock(tmp_path, "B", sleep=sleep, clock=lambda: clock["now"], alive=lambda pid: True)
    assert waits == [30.0, 30.0] and json.loads(second.read_text())["package"] == "B"
    # stale: older than 6 h and the owner process is gone
    clock["now"] = second.stat().st_mtime + 7 * 3600
    third = rh.acquire_inference_lock(tmp_path, "C", sleep=sleep, clock=lambda: clock["now"], alive=lambda pid: False)
    assert json.loads(third.read_text())["package"] == "C"
    # old but the owner is alive: not stale, so it waits
    clock["now"] = third.stat().st_mtime + 7 * 3600
    calls: list[float] = []

    def release_on_poll(seconds: float) -> None:
        calls.append(seconds)
        rh.release_inference_lock(third)

    fourth = rh.acquire_inference_lock(tmp_path, "D", sleep=release_on_poll, clock=lambda: clock["now"], alive=lambda pid: True)
    assert calls == [30.0] and json.loads(fourth.read_text())["package"] == "D"
    rh.release_inference_lock(fourth)
    assert not fourth.exists()


# --------------------------------------------------------------------------- hooks and the optimized path (torch toy)


def _toy_ops(torch: Any, layers: int = 4, dim: int = 8, heads: int = 2, seed: int = 0) -> tuple[rh.EncoderOps, Any]:
    nn = torch.nn
    torch.manual_seed(seed)

    class SelfAttention(nn.Module):  # same signature as the unpadded Mosaic-BERT attention
        def __init__(self) -> None:
            super().__init__()
            self.heads, self.size = heads, dim // heads
            self.qkv = nn.Linear(dim, 3 * dim)

        def forward(self, hidden: Any, cu_seqlens: Any, max_s: int, indices: Any, attn_mask: Any, bias: Any) -> Any:
            batch = hidden.shape[0] // max_s
            qkv = self.qkv(hidden).view(batch, max_s, 3, self.heads, self.size)
            q, k, v = (qkv[:, :, i].permute(0, 2, 1, 3) for i in range(3))
            scores = q @ k.transpose(-1, -2) / self.size**0.5 + bias
            out = torch.softmax(scores, dim=-1) @ v
            return out.permute(0, 2, 1, 3).reshape(batch * max_s, dim)

    class Output(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense, self.norm = nn.Linear(dim, dim), nn.LayerNorm(dim)

        def forward(self, hidden: Any, residual: Any) -> Any:
            return self.norm(self.dense(hidden) + residual)

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self = SelfAttention()
            self.output = Output()

        def forward(self, hidden: Any, cu_seqlens: Any, max_s: int, subset_idx: Any, indices: Any, attn_mask: Any, bias: Any) -> Any:
            return self.output(self.self(hidden, cu_seqlens, max_s, indices, attn_mask, bias), hidden)

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = Attention()
            self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU())

        def forward(self, hidden: Any, cu_seqlens: Any, seqlen: int, subset_idx: Any, indices: Any, attn_mask: Any = None, bias: Any = None) -> Any:
            return self.mlp(self.attention(hidden, cu_seqlens, seqlen, subset_idx, indices, attn_mask, bias))

    layer_list = nn.ModuleList([Layer() for _ in range(layers)]).eval()
    embedding = nn.Embedding(10, dim)
    alibi = -0.1 * torch.arange(1, heads + 1).view(1, heads, 1, 1) * (
        torch.arange(16).view(1, 1, 16, 1) - torch.arange(16).view(1, 1, 1, 16)
    ).abs()

    def embed(ids: Any) -> Any:
        return embedding(ids)[0].detach()

    def bias(n: int) -> Any:
        return alibi[:, :, :n, :n]

    return rh.EncoderOps(layers=list(layer_list), embed=embed, bias=bias, probe_layer=layers - 1, head_size=dim // heads, n_heads=heads), layer_list


def _naive_patched_pooled(torch: Any, ops: rh.EncoderOps, ids_clean: Any, ids_corrupt: Any, layer: int, head: int, positions: list[int]) -> Any:
    """Single-example reference: one full forward with a hook, as the original code path does."""

    def run(ids: Any, hook: Any = None, record: dict[int, Any] | None = None) -> Any:
        hidden = ops.embed(ids)
        n = hidden.shape[0]
        registrations = []
        if hook is not None:
            registrations.append((ops.layers[layer].attention.self, hook))
        if record is not None:
            for index, module in enumerate(ops.layers):
                registrations.append((module.attention.self, lambda _m, _i, out, index=index: record.__setitem__(index, out.detach())))
        with torch.no_grad(), rh.forward_hooks(registrations):
            for module in ops.layers:
                extra = rh._layer_inputs(torch, 1, n, hidden.device)
                hidden = module(hidden, extra["cu_seqlens"], n, None, extra["indices"], attn_mask=extra["attn_mask"], bias=ops.bias(n))
        return hidden.mean(dim=0)

    cache: dict[int, Any] = {}
    run(ids_clean, record=cache)
    size = ops.head_size

    def patch(_m: Any, _i: Any, out: Any) -> Any:
        patched = out.clone()
        patched[positions, head * size : (head + 1) * size] = cache[layer][positions, head * size : (head + 1) * size]
        return patched

    return run(ids_corrupt, hook=patch)


def test_hook_cleanup_after_success_and_failure() -> None:
    torch = pytest.importorskip("torch")
    ops, _ = _toy_ops(torch)
    module = ops.layers[1].attention.self
    assert rh.hook_count(module) == 0
    with rh.forward_hooks([(module, lambda *_: None)]):
        assert rh.hook_count(module) == 1
    assert rh.hook_count(module) == 0
    with pytest.raises(RuntimeError), rh.forward_hooks([(module, lambda *_: None)]):
        raise RuntimeError("boom")
    assert rh.hook_count(module) == 0
    ids_clean, ids_corrupt = torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[1, 2, 6, 4, 5]])
    clean, corrupt = rh.prefix_cache(torch, ops, ids_clean), rh.prefix_cache(torch, ops, ids_corrupt)
    rh.patched_pooled(torch, ops, corrupt, clean, 1, [0, 1], [2])
    assert all(rh.hook_count(layer.attention.self) == 0 for layer in ops.layers)
    with pytest.raises(rh.HeadsError):
        rh.patched_pooled(torch, ops, corrupt, clean, 1, [0], [99])  # no valid positions
    assert all(rh.hook_count(layer.attention.self) == 0 for layer in ops.layers)


def test_optimized_path_matches_single_example_on_toy_encoder() -> None:
    torch = pytest.importorskip("torch")
    ops, _ = _toy_ops(torch, layers=4)
    ids_clean = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    ids_corrupt = torch.tensor([[1, 2, 8, 9, 5, 6, 7]])
    clean, corrupt = rh.prefix_cache(torch, ops, ids_clean), rh.prefix_cache(torch, ops, ids_corrupt)
    positions = [2, 3]
    for layer in range(4):
        pooled = rh.patched_pooled(torch, ops, corrupt, clean, layer, [0, 1], positions)
        for member, head in enumerate((0, 1)):
            reference = _naive_patched_pooled(torch, ops, ids_clean, ids_corrupt, layer, head, positions)
            assert torch.allclose(pooled[member], reference, atol=1e-6)
            # an actual intervention: the patched output differs from the unpatched corrupted run
            assert not torch.allclose(pooled[member], corrupt.pooled, atol=1e-7)
    # batched and unbatched give the same numbers
    both = rh.patched_pooled(torch, ops, corrupt, clean, 1, [0, 1], positions)
    alone = rh.patched_pooled(torch, ops, corrupt, clean, 1, [1], positions)
    assert torch.allclose(both[1], alone[0], atol=1e-6)
    # with identical clean and corrupted inputs a patch changes nothing
    same = rh.prefix_cache(torch, ops, ids_clean)
    unchanged = rh.patched_pooled(torch, ops, same, clean, 2, [0, 1], positions)
    assert torch.allclose(unchanged[0], clean.pooled, atol=1e-6)
    assert torch.allclose(unchanged[1], clean.pooled, atol=1e-6)


def test_prefix_cache_is_deterministic_and_records_every_layer() -> None:
    torch = pytest.importorskip("torch")
    ops, _ = _toy_ops(torch)
    ids = torch.tensor([[3, 1, 4, 1, 5]])
    one, two = rh.prefix_cache(torch, ops, ids), rh.prefix_cache(torch, ops, ids)
    assert len(one.hidden_in) == len(one.self_output) == ops.probe_layer + 1
    assert torch.equal(one.pooled, two.pooled)
    assert one.n_tokens == 5


# --------------------------------------------------------------------------- output text


def test_csv_and_json_text_are_stable_and_finite_only() -> None:
    text = rh.csv_text(["a", "b"], [[1, 0.1], [2, float("1e-17")]])
    assert text == "a,b\n1,0.1\n2,1e-17\n"
    assert rh.json_text({"b": 1, "a": [1.5]}) == '{\n  "a": [\n    1.5\n  ],\n  "b": 1\n}\n'
    with pytest.raises(ValueError):
        rh.json_text({"x": float("nan")})


def test_effect_matrix_layout() -> None:
    effects = np.arange(4.0)
    matrix = rh.effect_matrix(effects, [(0, 0), (0, 1), (1, 0), (11, 11)])
    assert matrix[0][:2] == [0.0, 1.0] and matrix[1][0] == 2.0 and matrix[11][11] == 3.0 and matrix[5][5] is None


# --------------------------------------------------------------------------- runner


def test_runner_pins_allowlist_and_import_closure(design: contract.Design) -> None:
    from tools import run_round3_heads as runner

    assert runner.DESIGN_PIN == design.sha256
    assert contract.check_outputs_allowed(design, "heads", runner.planned_outputs()) == []
    assert contract.verify_import_closure(design, ROOT, runner.ENTRY_POINTS) == []
    assert runner.RETAINED == design.package("heads")["outputs"]["retained_dir"]
    assert runner.TEMPORARY == design.package("heads")["outputs"]["temporary_dir"]


def test_runner_smoke_writes_files_and_refuses_the_retained_directory(tmp_path: Path) -> None:
    from tools import run_round3_heads as runner

    results = runner.run_smoke(tmp_path / "smoke")
    assert results["observations"]["heads"] == 6
    written = {p.name for p in (tmp_path / "smoke").iterdir()}
    assert {"results.json", "summary.md", "head_effects.csv", "readout_null_draws.csv"} <= written
    with pytest.raises(SystemExit):
        runner.run_smoke(ROOT / runner.RETAINED / "smoke")
    assert not (ROOT / runner.RETAINED / "smoke").exists()
    with pytest.raises(FileExistsError):
        runner.write_exclusive(tmp_path / "smoke" / "results.json", "x")  # outputs are never overwritten

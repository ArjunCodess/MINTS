"""Small fixtures for match construction and the frozen inference paths."""
from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

from src import round3_heads as rh
from src import severity_matched as sm
from src.controlled_edits import MotifDefinition, edit_signature


def test_window_search_preserves_recipe_and_excludes_motif() -> None:
    clean = "ACGTACTAAC"
    corrupted = "CAGTACTAAC"
    offsets = [(0, 0), *((i, i + 1) for i in range(len(clean))), (0, 0)]
    pair = {
        "motif": {"clean_sequence": clean, "corrupted_sequence": corrupted, "start": 0, "end": 2},
        "sham": {"corrupted_sequence": "ACGTCATAAC", "start": 4},
        "motif_alignment": {"clean_offsets": offsets},
    }
    motif = MotifDefinition("fixture", pattern="ACGT", scan_reverse=False)

    def tokenizer(sequence: str, **_kwargs: bool) -> dict[str, list[tuple[int, int]]]:
        assert len(sequence) == len(clean)
        return {"offset_mapping": offsets}

    candidates = sm.sham_candidates(pair, motif, tokenizer)
    assert candidates == [
        sm.Sham(4, "ACGTCATAAC", True),
        sm.Sham(8, "ACGTACTACA"),
    ]
    for sham in candidates:
        assert edit_signature(clean, sham.sequence) == edit_signature(clean, corrupted)


def test_nearest_uses_absolute_gap_and_frozen_tie_break() -> None:
    candidates = [sm.Sham(20, "A", True), sm.Sham(12, "B"), sm.Sham(8, "C")]
    assert sm.nearest_sham(candidates, np.array([0.125, -0.375, 0.375]), 0.25, 10) == (0, 0.125)
    assert sm.nearest_sham(candidates, np.array([0.0, -0.25, 0.25]), 0.25, 10) == (2, 0.0)


def test_block_regression_recovers_coefficients_and_handles_rank_deficiency() -> None:
    mapping = np.array([0, 0, 0, 1, 2, 3, 4, 5])
    cohort = rh.ConfirmationSet(list("abcdef"), np.array([2, 2, 5, 6, 7, 8]), [{}] * len(mapping), mapping)
    inference = {"seed": 20261223, "package_id": 5, "bootstrap_draws": 80, "sign_flip_draws": 79}
    support = sm.build_support(cohort, np.arange(len(mapping)), inference, 0)
    severity = np.arange(16).reshape(8, 2) / 16
    gaps = severity * np.array([1, -1])
    effects = np.stack([0.2 + 0.3 * severity + np.array([0.1, 0]), -0.2 + 0.4 * severity])
    with threadpool_limits(limits=1):
        fit = sm.dose_response(effects, gaps, support)
        deficient = sm.dose_response(effects, np.ones_like(gaps), support)
        estimate, _, _, _, _ = sm.contrast(effects, support)
    assert fit.coefficients is not None and fit.low is not None and fit.high is not None
    np.testing.assert_allclose(fit.coefficients, [[0.2, -0.2], [0.3, 0.4], [0.1, 0]], atol=1e-12)
    np.testing.assert_allclose(fit.low, fit.coefficients, atol=1e-12)
    np.testing.assert_allclose(fit.high, fit.coefficients, atol=1e-12)
    np.testing.assert_allclose(estimate, [0.1 - 0.3 / 16, -0.4 / 16], atol=1e-12)
    assert deficient.coefficients is None
    assert sm.balance(gaps, support)["discordant_edit_count"] == len(mapping)

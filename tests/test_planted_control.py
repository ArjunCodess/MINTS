"""Planted-mechanism control: synthetic, fast tests (tiny models, no checkpoint, no network)."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

from src import planted_control as pc
from src import round2_benchmark
from src import round3_heads as rh

ROOT = Path(__file__).resolve().parents[1]
TINY = pc.Params(
    length=80, margin=3, jitter=2, train_blocks=10, val_blocks=4, per_block=4, d_model=16, n_heads=4, n_layers=2,
    side_dim=4, epochs=2, batch_size=16, audit_blocks=6, audit_per_block=3, edits_per_sequence=2, pool_blocks=12,
    bootstrap_draws=100, signflip_draws=99, calibration_replicates=12, calibration_signflips=49, n_seeds=2,
)
MOTIF = pc.MOTIFS["A"]


def tiny_audit(seed: int = 3) -> pc.AuditSet:
    return pc.build_audit_set(pc.make_rng("audit", seed), TINY.audit_blocks, TINY.audit_per_block, TINY, MOTIF)


def tool_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_planted_control", ROOT / "tools" / "run_planted_control.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- determinism and data structure


def test_streams_are_deterministic_and_separate() -> None:
    a = pc.make_rng("train", 5).integers(0, 1 << 30, 8)
    assert (a == pc.make_rng("train", 5).integers(0, 1 << 30, 8)).all()
    assert not (a == pc.make_rng("train", 6).integers(0, 1 << 30, 8)).all()
    assert not (a == pc.make_rng("val", 5).integers(0, 1 << 30, 8)).all()
    assert pc.torch_seed(1, 0, "single") == pc.torch_seed(1, 0, "single")
    assert pc.torch_seed(1, 0, "single") != pc.torch_seed(1, 0, "all")


def test_dataset_is_deterministic_and_conditions_share_sequences() -> None:
    first = pc.generate_dataset(pc.make_rng("train", 2), 6, 4, TINY, MOTIF)
    second = pc.generate_dataset(pc.make_rng("train", 2), 6, 4, TINY, MOTIF)
    assert (first.tokens == second.tokens).all() and (first.labels("motif") == second.labels("motif")).all()
    # The decoy rule changes only the labels, never the sequences.
    assert not (first.labels("motif") == first.labels("decoy")).all()
    assert first.tokens.shape == (24, TINY.length) and first.tokens.min() >= 0 and first.tokens.max() <= 3


def test_planted_motif_matches_label_up_to_noise_and_is_absent_otherwise() -> None:
    params = replace(TINY, label_noise=0.0)
    data = pc.generate_dataset(pc.make_rng("train", 9), 40, 6, params, MOTIF)
    present = pc.occurrences(data.tokens, MOTIF.codes()).any(axis=1)
    assert (present == data.has_motif).all()  # no accidental occurrences, every planted one is found
    assert (data.labels("motif") == data.has_motif).all()
    decoy_present = pc.occurrences(data.tokens, MOTIF.codes("decoy")).any(axis=1)
    assert (decoy_present == data.has_decoy).all()
    assert abs(float(data.has_motif.mean()) - 0.5) < 0.2
    # Label independence in the decoy rule: the motif says nothing about the decoy label.
    decoy_label = data.labels("decoy") > 0.5
    assert abs(float(decoy_label[data.has_motif].mean() - decoy_label[~data.has_motif].mean())) < 0.25


def test_blocks_are_clustered() -> None:
    params = replace(TINY, length=128, margin=8, jitter=6)
    data = pc.generate_dataset(pc.make_rng("train", 4), 20, 4, params, MOTIF)
    same, other = [], []
    for i in range(0, 80, 4):
        same.append((data.tokens[i] == data.tokens[i + 1]).mean())
        other.append((data.tokens[i] == data.tokens[(i + 40) % 80]).mean())
    assert float(np.mean(same)) > 0.75 and float(np.mean(other)) < 0.4
    # Block-level propensity makes the planted labels cluster within blocks beyond chance.
    big = pc.generate_dataset(pc.make_rng("train", 5), 200, 8, params, MOTIF)
    assert pc.intraclass_correlation(big.has_motif.astype(float), big.block) > 0.05


def test_intraclass_correlation_recovers_a_known_value() -> None:
    rng = np.random.default_rng(0)
    groups, size, rho = 400, 4, 0.5
    shared = rng.normal(size=groups)
    values = np.sqrt(rho) * np.repeat(shared, size) + np.sqrt(1 - rho) * rng.normal(size=groups * size)
    estimate = pc.intraclass_correlation(values, np.repeat(np.arange(groups), size))
    assert abs(estimate - rho) < 0.06
    assert abs(pc.intraclass_correlation(rng.normal(size=groups * size), np.repeat(np.arange(groups), size))) < 0.06


def test_tight_layout_shares_structure_within_blocks_and_loose_does_not() -> None:
    params = replace(TINY, length=128, margin=8, jitter=6, audit_blocks=10)
    tight = pc.build_audit_set(pc.make_rng("audit", 1), 10, 4, params, MOTIF, "tight")
    loose = pc.build_audit_set(pc.make_rng("audit", 1), 10, 4, params, MOTIF, "loose")
    for audit, shared in ((tight, True), (loose, False)):
        starts = audit.data.motif_start.reshape(10, 4)
        shams = audit.sham_start[:, 0].reshape(10, 4)
        if shared:
            assert (starts == starts[:, :1]).all()
            assert (shams == shams[:, :1]).mean() > 0.8  # re-drawn only where a clash with a decoy forced it
        else:
            assert (starts != starts[:, :1]).any() and (shams != shams[:, :1]).any()
    sims = [(tight.data.tokens[i] == tight.data.tokens[i + 1]).mean() for i in range(0, 40, 4)]
    assert float(np.mean(sims)) > 0.9


def test_audit_edits_are_matched_and_non_overlapping() -> None:
    audit = tiny_audit()
    data, k = audit.data, audit.motif_length
    assert data.has_motif.all() and audit.sham_start.shape == (audit.n_sequences, 2)
    for i in range(audit.n_sequences):
        starts = audit.sham_start[i]
        assert len(set(starts.tolist())) == 2
        for s in starts:
            assert abs(int(s) - int(data.motif_start[i])) >= k
            assert not (data.has_decoy[i] and abs(int(s) - int(data.decoy_start[i])) < k)
            assert TINY.margin <= s <= TINY.length - k - TINY.margin
    span = data.tokens[0, data.motif_start[0] : data.motif_start[0] + k]
    assert (pc.transition(span) != span).all() and (pc.transition(pc.transition(span)) == span).all()


# --------------------------------------------------------------------------- model and intervention


def test_batched_audit_equals_single_example_reference() -> None:
    audit = tiny_audit()
    model = pc.build_model(TINY, MOTIF, "single", seed=11)
    model.eval()
    arrays = pc.audit_arrays(model, audit, TINY)
    assert arrays.patched.shape == (TINY.n_layers * TINY.n_heads, audit.n_sequences * 2, 2)
    n_heads = TINY.n_heads
    for edit_index in (0, 3, 7):
        sequence, j = divmod(edit_index, audit.edits)
        for role in (0, 1):
            for layer, head in ((0, 0), (0, 2), (1, 1), (1, 3)):
                reference = pc.reference_patched_score(model, audit, sequence, j, role, layer, head)
                batched = float(arrays.patched[layer * n_heads + head, edit_index, role])
                assert abs(reference - batched) < 1e-4, (edit_index, role, layer, head)


def test_patching_identical_runs_changes_nothing_and_roles_are_paired() -> None:
    audit = tiny_audit()
    model = pc.build_model(TINY, MOTIF, "single", seed=12)
    model.eval()
    sequence = 2
    tokens = torch.as_tensor(audit.data.tokens[sequence : sequence + 1])
    # A patch that writes a head's own clean context back into the clean run is the identity.
    clean_score = float(model(tokens).detach())
    x = model.embed(tokens) + model.position[None]
    side = model.side_features(tokens)
    context = model.layers[0].attend(x, side)
    start = int(audit.data.motif_start[sequence])
    rows = torch.arange(start, start + audit.motif_length)[None, :]
    patched = float(model(tokens, patch=(0, 0, rows, context[:, 0, start : start + audit.motif_length, :])).detach())
    assert abs(patched - clean_score) < 1e-5
    arrays = pc.audit_arrays(model, audit, TINY)
    # Both roles present and finite for every edit; the clean score does not depend on the role.
    assert np.isfinite(arrays.patched).all() and arrays.corrupted.shape == (audit.n_sequences * 2, 2)
    assert np.allclose(arrays.clean, pc.scores(model, audit.data.tokens)[arrays.edit_sequence], atol=1e-4)


def test_side_channel_reaches_only_the_routed_heads() -> None:
    audit = tiny_audit()
    single = pc.build_model(TINY, MOTIF, "single", seed=3)
    single.eval()
    tokens = torch.as_tensor(audit.data.tokens[:3])
    x = single.embed(tokens) + single.position[None]
    side = single.side_features(tokens)
    with torch.no_grad():
        for parameter in single.layers[0].side_k.parameters():
            parameter.add_(1.0)
        with_side = single.layers[0].attend(x, side)
        without = single.layers[0].attend(x, torch.zeros_like(side))
    assert not torch.allclose(with_side[:, 0], without[:, 0])
    assert torch.allclose(with_side[:, 1:], without[:, 1:])  # unrouted heads see no side input


def test_run_job_is_deterministic_and_has_the_documented_columns() -> None:
    condition = pc.CONDITIONS[1]  # null_decoy: also exercises the calibration arm
    first = pc.run_job(condition, 0, TINY)
    second = pc.run_job(condition, 0, TINY)
    assert first.row == second.row and first.heads == second.heads and first.calibration == second.calibration
    assert set(first.row) == set(pc.JOB_COLUMNS) and len(first.heads) == TINY.n_layers * TINY.n_heads
    assert [c["layout"] for c in first.calibration] == ["tight", "loose"]
    assert all(set(c) == set(pc.CALIBRATION_COLUMNS) for c in first.calibration)
    other = pc.run_job(condition, 1, TINY)
    assert other.row != first.row


# --------------------------------------------------------------------------- estimators and calibration


def test_estimator_detects_an_injected_head_and_not_noise() -> None:
    rng = np.random.default_rng(5)
    blocks, size, heads = 20, 4, 12
    block_codes = np.repeat(np.arange(blocks), size)
    grid = [(i // 4, i % 4) for i in range(heads)]
    noise = rng.normal(size=(heads, blocks * size)) * 0.2 + np.repeat(rng.normal(size=(heads, blocks)) * 0.1, size, axis=1)
    planted = noise.copy()
    planted[0] += 1.0
    def audit(values: np.ndarray) -> pc.AuditResult:
        return pc.run_audit_inference(
            values, block_codes, grid, np.random.default_rng(1), np.random.default_rng(2), 300, 299
        )

    hit = audit(planted)
    assert hit.rank_best[0] == 1 and hit.adjusted_p[0] <= 0.01 and (hit.adjusted_p[1:] > 0.05).all()
    assert hit.ci_low[0] > 0 and hit.contrasts["vs_other_143"]["p_holm"] < 0.05
    miss = audit(noise)
    assert (miss.adjusted_p > 0.05).all()


def test_estimators_are_the_frozen_round3_functions() -> None:
    # Reuse, not a copy: the audit goes through rh.analyse_heads and the rh edit/sequence helpers.
    import inspect

    source = inspect.getsource(pc.run_audit_inference) + inspect.getsource(pc.sequence_effects)
    assert "rh.analyse_heads" in source and "rh.edit_effects" in source and "rh.sequence_values" in source
    patched = np.zeros((2, 3, 2))
    patched[0, :, 0] = 1.0
    assert np.allclose(rh.edit_effects(patched, np.zeros((3, 2)))[0], 1.0)


def test_null_calibration_smoke_and_case_level_inflation() -> None:
    rng = np.random.default_rng(8)
    blocks, size, heads, rho = 160, 4, 6, 0.7
    shared = rng.normal(size=(heads, blocks))
    y = np.sqrt(rho) * np.repeat(shared, size, axis=1) + np.sqrt(1 - rho) * rng.normal(size=(heads, blocks * size))
    params = replace(TINY, audit_blocks=20, calibration_replicates=300, calibration_signflips=99)
    stats = pc.calibration_arm(y, np.repeat(np.arange(blocks), size), params, np.random.default_rng(9))
    tests = stats["tests"]
    cluster, case = stats["cluster_t_rejections"] / tests, stats["case_t_rejections"] / tests
    assert 0.02 <= cluster <= 0.09  # nominal 0.05 for cluster-level t
    assert case > cluster + 0.10  # textbook design effect 1 + (m - 1) rho = 3.1
    assert stats["case_fw_rejections"] > stats["cluster_fw_rejections"]
    assert abs(stats["mean_icc"] - rho) < 0.12


def test_anchor_reproduces_the_textbook_design_effect() -> None:
    row = pc.anchor_arm(replace(TINY, calibration_replicates=160, calibration_signflips=49))
    assert set(row) == set(pc.ANCHOR_COLUMNS)
    tests = row["tests"]
    case, cluster = row["case_t_rejections"] / tests, row["cluster_t_rejections"] / tests
    assert 0.15 <= case <= 0.30 and 0.03 <= cluster <= 0.08  # repo benchmark: 0.2195 vs 0.0455


def test_wilson_matches_the_round2_benchmark() -> None:
    for successes, n in ((0, 20), (1, 20), (19, 20), (20, 20), (439, 2000)):
        expected = round2_benchmark._wilson(successes, n, 0.95)
        assert np.allclose(pc.wilson(successes, n), expected, atol=1e-9)


def test_criteria_evaluation_and_gates() -> None:
    summary = {"a": {"rate": 0.95}, "icc": 0.05, "b": 0.2}
    criteria: list[dict[str, Any]] = [
        {"id": "x", "description": "d", "metric": "a.rate", "op": ">=", "threshold": 0.9},
        {"id": "y", "description": "d", "metric": "b", "op": "<=", "threshold": 0.1},
        {"id": "z", "description": "d", "metric": "b", "op": ">=", "threshold": 0.1,
         "applies_if": {"metric": "icc", "op": ">=", "threshold": 0.15}},
        {"id": "w", "description": "d", "metric": "b", "op": "between", "threshold": [0.1, 0.3]},
        {"id": "v", "description": "d", "metric": "missing", "op": ">=", "threshold": 0.1},
    ]
    met = {c["id"]: c["met"] for c in pc.evaluate_criteria(summary, criteria)}
    assert met == {"x": True, "y": False, "z": None, "w": True, "v": None}


# --------------------------------------------------------------------------- bundle: freeze, run, check


def test_smoke_bundle_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    tool = tool_module()
    out = tmp_path / "planted"
    tool.command_freeze(out, smoke=True)
    with pytest.raises(tool.RunnerError):
        tool.command_freeze(out, smoke=True)  # frozen once
    tool.command_run(out, workers=2, smoke=True)
    tool.command_check(out)
    with pytest.raises(tool.RunnerError):
        tool.command_run(out, workers=2, smoke=True)  # run once
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["criteria"]) == len(pc.default_criteria())
    # Tamper with one per-seed value: the stored summary no longer matches the recomputation.
    path = out / "per_seed.csv"
    text = path.read_bytes().decode("utf-8")
    header, first, rest = text.split("\n", 2)
    columns = header.split(",")
    cells = first.split(",")
    cells[columns.index("selected_adjusted_p")] = "0.5" if cells[columns.index("selected_adjusted_p")] != "0.5" else "0.25"
    cells[columns.index("any_flagged")] = "1" if cells[columns.index("any_flagged")] == "0" else "0"
    path.write_bytes("\n".join([header, ",".join(cells), rest]).encode("utf-8"))
    with pytest.raises(tool.RunnerError):
        tool.command_check(out)


def test_design_hash_is_enforced(tmp_path: Path) -> None:
    tool = tool_module()
    out = tmp_path / "planted"
    tool.command_freeze(out, smoke=True)
    (out / "design.json").write_bytes((out / "design.json").read_bytes().replace(b'"smoke": true', b'"smoke": false'))
    with pytest.raises(tool.RunnerError):
        tool.command_run(out, workers=1, smoke=True)

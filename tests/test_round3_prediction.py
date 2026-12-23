import copy
import csv
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src import round3_contract as contract
from src import round3_prediction as rp
from tools import run_round3_prediction as runner

ROOT = Path(__file__).resolve().parents[1]
DESIGN = contract.load_design_path(ROOT / contract.DESIGN_RELPATH)
SPEC = DESIGN.package("prediction")["estimands"]


@pytest.fixture(scope="module")
def cohort() -> dict[str, Any]:
    return rp.synthetic_cohort()


def _analyse(cohort: dict[str, Any], draws: int = 60) -> tuple[dict[str, Any], list[dict[str, Any]], list[np.ndarray[Any, Any]]]:
    clusters = rp.held_out_blocks(cohort)
    resamples = rp.block_draws(clusters, contract.stream(DESIGN, "prediction", "block_bootstrap"), draws)
    with threadpool_limits(limits=1):
        analysis = rp.analyse(cohort, resamples)
    return analysis, rp.comparisons(cohort["labels"]["test"], analysis["predictions"], resamples), resamples


# --------------------------------------------------------------------------- frozen recipe


def test_constants_match_frozen_design() -> None:
    model = SPEC["elastic_net"]
    assert list(rp.GRID) == model["grid_C"] == DESIGN.package("prediction")["grids"]["C"]
    assert rp.L1_RATIO == DESIGN.package("prediction")["grids"]["l1_ratio"] == 0.5
    assert rp.TOL == DESIGN.package("prediction")["tolerances"]["saga_tol"]
    assert rp.MAX_ITER == DESIGN.package("prediction")["tolerances"]["max_iter"]
    assert rp.SEED == DESIGN.data["protocol"]["seed"] == 20261223
    assert rp.DRAWS == SPEC["interval"]["draws"] == DESIGN.data["protocol"]["bootstrap_draws"]
    assert list(rp.FEATURE_SETS) == model["feature_sets"]


def test_pipeline_is_the_declared_recipe() -> None:
    pipe = rp.elastic_net_pipeline(0.1)
    clf = pipe[-1]
    assert type(pipe[0]).__name__ == "StandardScaler"
    assert (clf.solver, clf.l1_ratio, clf.C, clf.class_weight, clf.tol, clf.max_iter, clf.random_state) == (
        "saga", 0.5, 0.1, "balanced", 1e-5, 10000, 20261223)


def _assert_pinned_to_frozen_parent(design: contract.Design, package: str, pinned: str) -> None:
    """The package ran against the frozen parent design; the heads amendment must not touch its section."""
    amendments = design.data["amendments"]
    assert amendments, "expected the dated amendment on the committed design"
    parent = amendments[0]["parent_design_sha256"]
    assert pinned == parent
    assert all(entry["package"] != package for entry in amendments)
    try:
        freeze = contract.find_freeze_commit(ROOT, contract.BASE_SHA, "HEAD")
        frozen = contract.load_design(contract.git_show(ROOT, freeze, contract.DESIGN_RELPATH))
    except contract.Round3Error:
        return  # freeze commit not in this checkout's history; the recorded parent hash was still checked
    assert frozen.sha256 == pinned and frozen.data["amendments"] == []
    assert design.data["packages"][package] == frozen.data["packages"][package]


def test_runner_pins_design_and_outputs_are_allowlisted() -> None:
    _assert_pinned_to_frozen_parent(DESIGN, "prediction", runner.DESIGN_SHA256)
    outputs = [f"{runner.RETAINED}/{name}" for name in runner.OUTPUT_NAMES]
    assert contract.check_outputs_allowed(DESIGN, "prediction", outputs) == []
    assert contract.verify_import_closure(DESIGN, ROOT, runner.ENTRY_POINTS) == []


# --------------------------------------------------------------------------- partition isolation


def test_overlapping_chromosomes_are_rejected(cohort: dict[str, Any]) -> None:
    names = copy.deepcopy(cohort["names"])
    names["test"][0] = names["train"][0]
    with pytest.raises(rp.PredictionError, match="share"):
        rp.check_partitions(names)
    shifted = copy.deepcopy(cohort["names"])
    shifted["validation"][0] = shifted["validation"][0].replace("chr18", "chr1")
    with pytest.raises(rp.PredictionError, match="chromosomes"):
        rp.check_partitions(shifted)


def test_shared_sequence_is_rejected(cohort: dict[str, Any]) -> None:
    sequences = copy.deepcopy(cohort["sequences"])
    sequences["test"][0] = sequences["train"][0]
    with pytest.raises(rp.PredictionError, match="sequences"):
        rp.check_partitions(cohort["names"], sequences)


def test_elastic_net_fit_uses_training_rows_only(cohort: dict[str, Any]) -> None:
    feats = cohort["features"]["residual"]
    labels = cohort["labels"]
    other = {**feats, "test": feats["test"] * 100.0 + 5.0}
    with threadpool_limits(limits=1):
        a = rp.fit_elastic_net_grid(feats, labels)
        b = rp.fit_elastic_net_grid(other, labels)
    assert a["scores"] == b["scores"] and a["selected_c"] == b["selected_c"]
    for c in rp.GRID:
        assert np.array_equal(a["models"][c][-1].coef_, b["models"][c][-1].coef_)
    perturbed = {**feats, "validation": feats["validation"][::-1].copy()}
    with threadpool_limits(limits=1):
        shuffled = rp.fit_elastic_net_grid(perturbed, {**labels, "validation": labels["validation"][::-1].copy()})
    for k in rp.GRID:  # reordering validation rows leaves the training-only fit untouched
        assert np.array_equal(a["models"][k][-1].coef_, shuffled["models"][k][-1].coef_)


def test_training_needs_both_labels(cohort: dict[str, Any]) -> None:
    labels = {**cohort["labels"], "train": np.zeros_like(cohort["labels"]["train"])}
    with pytest.raises(rp.PredictionError, match="both labels"):
        rp.fit_elastic_net_grid(cohort["features"]["residual"], labels)


# --------------------------------------------------------------------------- selection and ties


def _scores(values: list[tuple[float, float, bool]]) -> list[dict[str, Any]]:
    return [{"c": c, "validation_auroc": a, "converged": ok} for c, a, ok in values]


def test_tie_goes_to_smallest_c_in_any_order() -> None:
    scores = _scores([(1.0, 0.7, True), (0.01, 0.7, True), (0.1, 0.7, True)])
    assert rp.select_c(scores) == 0.01
    assert rp.select_c(list(reversed(scores))) == 0.01
    assert rp.select_c(_scores([(0.01, 0.6, True), (0.1, 0.7, True), (1.0, 0.7, True)])) == 0.1


def test_strictly_higher_validation_wins_even_at_larger_c() -> None:
    assert rp.select_c(_scores([(0.01, 0.6, True), (0.1, 0.65, True), (1.0, 0.7000000001, True)])) == 1.0
    # a difference in the last float bit is not a tie
    assert rp.select_c(_scores([(0.01, 0.7, True), (0.1, np.nextafter(0.7, 1.0), True)])) == 0.1


def test_converged_only_companion() -> None:
    scores = _scores([(0.01, 0.6, True), (0.1, 0.65, True), (1.0, 0.7, False)])
    assert rp.select_c(scores) == 1.0
    assert rp.select_c(scores, converged_only=True) == 0.1
    assert rp.select_c(_scores([(1.0, 0.7, False)]), converged_only=True) is None
    tied = _scores([(0.1, 0.65, True), (0.01, 0.65, True), (1.0, 0.9, False)])
    assert rp.select_c(tied, converged_only=True) == 0.01


def test_nonconvergence_is_flagged_not_repaired(cohort: dict[str, Any]) -> None:
    feats = cohort["features"]["residual"]
    _, info = rp.fit_elastic_net(feats["train"], cohort["labels"]["train"], 1.0, max_iter=2)
    assert info["converged"] is False and info["n_iter"] == 2
    _, info = rp.fit_elastic_net(feats["train"], cohort["labels"]["train"], 0.1)
    assert info["converged"] is True and info["n_iter"] < rp.MAX_ITER
    grid = rp.fit_elastic_net_grid(feats, cohort["labels"], max_iter=2)
    assert not any(s["converged"] for s in grid["scores"])
    assert grid["selected_converged"] is False and grid["companion_c"] is None


# --------------------------------------------------------------------------- determinism and intervals


def test_analysis_is_deterministic(cohort: dict[str, Any]) -> None:
    first, rows_a, _ = _analyse(cohort)
    second, rows_b, _ = _analyse(cohort)
    assert rows_a == rows_b
    for name in rp.FEATURE_SETS:
        for model, p in first["predictions"][name].items():
            assert np.array_equal(p, second["predictions"][name][model])
        assert first["feature_sets"][name]["elastic"] == second["feature_sets"][name]["elastic"]


def test_block_draws_come_from_the_frozen_stream_and_are_shared() -> None:
    clusters = np.repeat(np.arange(10), 3)
    a = rp.block_draws(clusters, contract.stream(DESIGN, "prediction", "block_bootstrap"), 25)
    b = rp.block_draws(clusters, contract.stream(DESIGN, "prediction", "block_bootstrap"), 25)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    # a block is resampled whole: every resample is a concatenation of complete blocks
    assert all(len(x) == len(clusters) for x in a)
    other = rp.block_draws(clusters, contract.stream(DESIGN, "heads", "block_bootstrap"), 25)
    assert not all(np.array_equal(x, y) for x, y in zip(a, other, strict=True))


def test_paired_interval_known_values() -> None:
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    perfect = y.astype(float)
    worst = 1.0 - perfect
    resamples = [np.arange(8)] * 5 + [np.array([0, 2, 1, 3, 4, 5, 6, 7])] * 5
    r = rp.paired_interval(y, perfect, worst, resamples)
    assert r["estimate"] == 1.0 - 0.0 and (r["ci_low"], r["ci_high"]) == (1.0, 1.0) and r["valid_draws"] == 10
    single = rp.paired_interval(y, perfect, None, resamples)
    assert single["estimate"] == 1.0
    # one-class resamples are skipped and counted
    mixed = [np.arange(8), np.array([0, 1, 4, 6])]
    assert rp.paired_interval(y, perfect, worst, mixed * 2)["valid_draws"] == 2
    with pytest.raises(rp.PredictionError):
        rp.paired_interval(y, perfect, worst, [np.array([0, 1, 4, 6])] * 4)


def test_comparison_rows_cover_the_declared_contrasts(cohort: dict[str, Any]) -> None:
    analysis, rows, _ = _analyse(cohort)
    contrasts = {(r["contrast"], r["model"]) for r in rows}
    assert ("baseline_plus_residual minus motif_position_composition", "archived_l2") in contrasts
    assert ("baseline_plus_residual minus motif_position_composition", "elastic_net_selected") in contrasts
    for name in rp.FEATURE_SETS:
        assert ("elastic_net_selected minus archived_l2", name) in contrasts
    y = cohort["labels"]["test"]
    p = analysis["predictions"]
    manual = rp.roc_auc_score(y, p["residual"]["elastic_net_selected"]) - rp.roc_auc_score(y, p["residual"]["archived_l2"])
    row = next(r for r in rows if r["contrast"] == "elastic_net_selected minus archived_l2" and r["model"] == "residual")
    assert row["estimate"] == pytest.approx(manual, abs=1e-15)
    for r in rows:
        assert r["ci_low"] <= r["ci_high"]


def test_reversal_wording_follows_the_sign(cohort: dict[str, Any]) -> None:
    analysis, rows, _ = _analyse(cohort)
    flipped = [dict(r) for r in rows]
    for r in flipped:
        if r["model"] == "elastic_net_selected" and r["contrast"].startswith("baseline_plus_residual"):
            r["estimate"], r["ci_low"], r["ci_high"] = -abs(r["estimate"]) - 1, -3.0, -2.0
    assert any("REVERSED" in n for n in rp.reversal_findings(analysis, flipped))
    assert not any("REVERSED" in n for n in rp.reversal_findings(analysis, rows))


def test_validation_rows_flag_selection(cohort: dict[str, Any]) -> None:
    analysis, _, _ = _analyse(cohort)
    rows = rp.validation_rows(analysis)
    assert len(rows) == 2 * len(rp.GRID) * len(rp.FEATURE_SETS)
    for name in rp.FEATURE_SETS:
        for model in ("archived_l2", "elastic_net"):
            chosen = [r for r in rows if r["feature_set"] == name and r["model"] == model and r["selected"]]
            assert len(chosen) == 1


# --------------------------------------------------------------------------- smoke and real replay


def test_smoke_mode_writes_only_to_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Smoke is synthetic: let it load the amended design on disk; the real pin is checked separately.
    monkeypatch.setattr(runner, "DESIGN_SHA256", DESIGN.sha256)
    before = sorted(p.name for p in (ROOT / runner.RETAINED).glob("*")) if (ROOT / runner.RETAINED).is_dir() else []
    assert runner.smoke(tmp_path / "smoke") == 0
    names = {p.name for p in (tmp_path / "smoke").iterdir()}
    assert {"validation_scores.csv", "test_metrics.csv", "paired_intervals.csv", "test_predictions.csv", "results.json", "summary.md"} <= names
    result = json.loads((tmp_path / "smoke" / "results.json").read_text(encoding="utf-8"))
    assert result["recipe"]["solver"] == "saga" and result["partitions"] == {"train": 120, "validation": 50, "test": 50}
    after = sorted(p.name for p in (ROOT / runner.RETAINED).glob("*")) if (ROOT / runner.RETAINED).is_dir() else []
    assert before == after


def test_outputs_are_byte_deterministic(cohort: dict[str, Any]) -> None:
    def render() -> dict[str, str]:
        analysis, rows, _ = _analyse(cohort)
        return rp.render_outputs(cohort, analysis, rows, rp.held_out_blocks(cohort), {}, 60, {})

    assert render() == render()
    assert "run_metadata.json" not in render()  # timing and memory stay out of the deterministic content


def l2_replay_record() -> dict[str, Any]:
    """Refit the archived L2 procedure and return the unrounded fitted quantities, for portability diagnostics.

    The record is what the classifier digest hashes (scaler mean and scale, coefficients, intercept) plus the test
    probabilities, together with the BLAS build in use, so a refit on another machine can be compared with the archive
    numerically instead of only by digest.
    """
    from threadpoolctl import threadpool_info

    data = rp.load_cohort(ROOT)
    record: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "blas": [{k: d.get(k) for k in ("internal_api", "version", "architecture", "filepath")} for d in threadpool_info()],
        "sets": {},
    }
    with threadpool_limits(limits=1):
        for name in rp.FEATURE_SETS:
            replay = rp.replay_archived(data["features"][name], data["labels"])
            model = replay["model"]
            scaler, clf = model.steps[0][1], model.steps[-1][1]
            record["sets"][name] = {
                "c": replay["c"],
                "classifier_sha256": replay["classifier_sha256"],
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "coef": clf.coef_.ravel().tolist(),
                "intercept": clf.intercept_.tolist(),
                "n_iter": np.asarray(clf.n_iter_).tolist(),
                "test_proba": model.predict_proba(data["features"][name]["test"])[:, 1].tolist(),
            }
    return record


def write_l2_replay_record(path: str) -> None:
    """Entry point for the CI diagnostic step: ``python -c`` imports this module and writes the record as JSON."""
    Path(path).write_text(json.dumps(l2_replay_record()), encoding="utf-8")


# The frozen classifier digests are SHA-256 of the raw bytes of the fitted scaler, coefficients and intercept. L2
# logistic regression is solved with floating-point dot products whose summation order depends on the BLAS kernel, so
# the bytes are not portable: the same code, versions and data give coefficients that differ in the last bits on a
# machine whose OpenBLAS selects another CPU kernel (measured: Linux and Windows hosted runners use the SkylakeX
# kernel, the machine that produced the archive the Haswell kernel; see docs/round3_evidence.md). Exact digest
# equality is therefore asserted only where the BLAS is the one under which the digests were produced; everywhere
# the replay must reproduce the selected C, the archived test probabilities and the unrounded reference coefficients
# to the tolerance below. Observed worst differences on the hosted runners: 8.2e-14 (probabilities) and 3.5e-14
# (coefficients), so 1e-9 leaves four orders of magnitude of headroom.
L2_REPLAY_TOLERANCE = 1e-9
L2_REFERENCE = ROOT / "tests/data/round3_l2_reference.json"


def _digest_of_reference(entry: dict[str, Any]) -> str:
    """``classifier_digest`` recomputed from stored arrays (same bytes as the fitted pipeline hands to it)."""
    import hashlib

    digest = hashlib.sha256()
    for values in (entry["scaler_mean"], entry["scaler_scale"], [entry["coef"]], entry["intercept"]):
        digest.update(np.asarray(values, dtype=np.float64).tobytes())
    digest.update(np.asarray([0, 1], dtype=np.int64).tobytes())
    return digest.hexdigest()


def reference_blas_environment() -> bool:
    """True on the BLAS under which the frozen digests were produced: Windows with every OpenBLAS on the Haswell kernel.

    The archive's run_metadata.json does not record the BLAS kernel. This condition is inferred: it is the environment
    in which the replay reproduces all three frozen digests bit for bit, whereas the SkylakeX kernel of the hosted
    Windows and Linux runners does not (same OpenBLAS 0.3.31.188.0 build, same Python, same wheels).
    """
    from threadpoolctl import threadpool_info

    blas = [d for d in threadpool_info() if d.get("internal_api") == "openblas"]
    return platform.system() == "Windows" and bool(blas) and all(d.get("architecture") == "Haswell" for d in blas)


def test_l2_reference_reproduces_the_frozen_digests() -> None:
    """The stored reference coefficients are the archive's: they hash to the frozen digests on every platform."""
    reference = json.loads(L2_REFERENCE.read_text(encoding="utf-8"))["sets"]
    frozen = SPEC["replay"]["archived_classifier_sha256"]
    assert set(reference) == set(rp.FEATURE_SETS) == set(frozen)
    for name in rp.FEATURE_SETS:
        assert _digest_of_reference(reference[name]) == frozen[name], name


def test_archived_l2_replays_to_frozen_digests() -> None:
    data = rp.load_cohort(ROOT)
    frozen = SPEC["replay"]["archived_classifier_sha256"]
    reference = json.loads(L2_REFERENCE.read_text(encoding="utf-8"))["sets"]
    archived_rows = list(csv.DictReader((ROOT / "paper/round3/prediction/test_predictions.csv").open(encoding="utf-8", newline="")))
    archived_c = json.loads((ROOT / "paper/round3/prediction/results.json").read_text(encoding="utf-8"))["feature_sets"]
    assert {p: len(data["names"][p]) for p in rp.PARTITIONS} == {"train": 1024, "validation": 256, "test": 256}
    assert [r["name"] for r in archived_rows] == data["names"]["test"]
    exact = reference_blas_environment()
    with threadpool_limits(limits=1):
        for name in rp.FEATURE_SETS:
            replay = rp.replay_archived(data["features"][name], data["labels"])
            model = replay["model"]
            scaler, clf = model.steps[0][1], model.steps[-1][1]
            # Platform independent: the same C is selected and the refit agrees numerically with the archive.
            assert replay["c"] == archived_c[name]["archived_l2"]["c"]
            ref = reference[name]
            for label, got, want in (
                ("scaler mean", scaler.mean_, ref["scaler_mean"]),
                ("scaler scale", scaler.scale_, ref["scaler_scale"]),
                ("coefficients", clf.coef_.ravel(), ref["coef"]),
                ("intercept", clf.intercept_, ref["intercept"]),
            ):
                worst = float(np.max(np.abs(np.asarray(got) - np.asarray(want))))
                assert worst <= L2_REPLAY_TOLERANCE, f"{name} {label}: max abs difference {worst:.3e}"
            proba = model.predict_proba(data["features"][name]["test"])[:, 1]
            archived = np.array([float(r[f"{name}.archived_l2"]) for r in archived_rows])
            worst = float(np.max(np.abs(proba - archived)))
            assert worst <= L2_REPLAY_TOLERANCE, f"{name} test probabilities: max abs difference {worst:.3e}"
            if exact:
                assert replay["classifier_sha256"] == frozen[name], f"{name}: bitwise digest on the reference BLAS"
        residual = rp.replay_archived(data["features"]["residual"], data["labels"])
    assert residual["c"] == DESIGN.data["scorer_reconstruction"]["selected_c"]

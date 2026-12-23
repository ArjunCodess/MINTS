"""Tests for Round 3 package B (native floors and responsiveness). Synthetic data only; no model download."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src import round3_contract as contract
from src import round3_native as native
from src.mapped_variant import mapped_logits
from src.variant_assay import js_divergence
from tools import run_round3_native as runner

ROOT = Path(__file__).resolve().parents[1]
SPECIALS = [0, 1, 2, 3]


@pytest.fixture(scope="module")
def design() -> contract.Design:
    return contract.load_design_path(ROOT / contract.DESIGN_RELPATH)


@pytest.fixture(scope="module")
def scored():
    bundle = native.synthetic_bundle(seed=5)
    cases = native.synthetic_cases(seed=5)
    records, logits = native.score_cases(bundle, cases)
    return bundle, cases, records, logits


# --------------------------------------------------------------------------- Jensen-Shannon and the replay rule


def test_independent_js_matches_the_archive_implementation_and_basic_properties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(size=300) * 3, rng.normal(size=300) * 3
        reference = js_divergence(torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32))
        assert abs(native.js_independent(a.astype(np.float32), b.astype(np.float32)) - reference) < 1e-12
        assert native.js_independent(a, b) == pytest.approx(native.js_independent(b, a), abs=1e-15)
        assert native.js_independent(a, a) == 0.0
    assert native.js_independent([0.0, 0.0], [50.0, -50.0]) <= math.log(2) + 1e-12
    with pytest.raises(ValueError):
        native.js_independent([0.0, np.inf], [0.0, 1.0])


def test_replay_rule_boundary():
    archived = 0.02
    limit = 1e-6 + 1e-3 * archived
    assert native.replay_ratio(archived + limit, archived) == pytest.approx(1.0)
    assert native.replay_ratio(archived + 1.01 * limit, archived) > 1
    # near zero the absolute term dominates
    assert native.replay_ratio(1e-7, 0.0) == pytest.approx(0.1)


def test_replay_summary_counts_weak_checks_and_rejects_violations():
    records = [{"js_variant_replay": 0.02, "js_sham_replay": 5e-6}, {"js_variant_replay": 0.2, "js_sham_replay": 0.3}]
    variant = np.array([0.02 + 1e-8, 0.2])
    sham = np.array([5e-6 + 5e-7, 0.3])
    summary = native.replay_summary(records, variant, sham)
    assert summary["passed"] and summary["sham"]["weakly_checked_below_1e-5"] == 1
    native.require_replay(summary)
    bad = native.replay_summary(records, variant + np.array([0.0, 1e-3]), sham)
    assert not bad["passed"] and bad["variant"]["violations"] == 1
    with pytest.raises(native.ReplayError):
        native.require_replay(bad)


def test_safe_ratio_refuses_near_zero_denominator():
    assert native.safe_ratio(1.0, 0.0) is None
    assert native.safe_ratio(1.0, 5e-13) is None
    assert native.safe_ratio(1.0, 1e-12) == pytest.approx(1e12)
    assert native.safe_ratio(1.0, float("nan")) is None


# --------------------------------------------------------------------------- ablation


def test_ablation_takes_nearest_non_special_tokens_each_side():
    ids = [1, 10, 11, 12, 13, 3, 14, 15, 16, 17, 2]
    selected = native.ablation_positions(ids, 5, 2, SPECIALS)
    assert selected["left"] == [3, 4] and selected["right"] == [6, 7]
    assert selected["masked"] == 4 and selected["clipped_left"] == 0 and selected["clipped_right"] == 0
    out = native.apply_ablation(ids, selected, 3)
    assert out == [1, 10, 11, 3, 3, 3, 3, 3, 16, 17, 2] and len(out) == len(ids)


def test_ablation_clips_at_sequence_ends_and_never_touches_special_tokens():
    ids = [1, 10, 11, 3, 14, 2]
    selected = native.ablation_positions(ids, 3, 8, SPECIALS)
    assert selected["left"] == [1, 2] and selected["right"] == [4]
    assert selected["clipped_left"] == 6 and selected["clipped_right"] == 7 and selected["masked"] == 3
    out = native.apply_ablation(ids, selected, 3)
    assert out[0] == 1 and out[-1] == 2


def test_ablation_skips_interior_special_tokens_without_counting_them():
    ids = [1, 10, 0, 11, 12, 3, 13, 2, 14, 15, 2]
    selected = native.ablation_positions(ids, 5, 2, SPECIALS)
    assert selected["left"] == [3, 4] and selected["right"] == [6, 8]
    assert all(ids[p] not in SPECIALS for p in [*selected["left"], *selected["right"]])
    with pytest.raises(ValueError):
        native.ablation_positions(ids, 5, 0, SPECIALS)
    with pytest.raises(ValueError):
        native.ablation_positions(ids, 99, 2, SPECIALS)


# --------------------------------------------------------------------------- aggregation and intervals


def test_aggregation_follows_the_frozen_weights():
    values = np.array([1.0, 3.0, 10.0, 20.0, 5.0])
    case_index = np.array([0, 0, 1, 1, 2])
    widths = np.array([1.0, 3.0, 2.0, 2.0, 4.0])
    per_case = native.case_values(values, case_index, widths, 3)
    assert per_case == pytest.approx([2.5, 15.0, 5.0])
    ids, per_cluster = native.cluster_values(per_case, np.array([7, 7, 2]))
    assert list(ids) == [2, 7] and per_cluster == pytest.approx([5.0, 8.75])
    with pytest.raises(ValueError):
        native.case_values(values, case_index, widths, 4)


def test_bootstrap_array_and_interval_are_reproducible(design):
    first = native.bootstrap_indices(contract.stream(design, "native", "block_bootstrap"), 60)
    second = native.bootstrap_indices(contract.stream(design, "native", "block_bootstrap"), 60)
    assert first.shape == (10000, 60) and first.min() >= 0 and first.max() <= 59
    assert np.array_equal(first, second)
    values = np.linspace(0.0, 1.0, 60)
    result = native.interval(values, first)
    assert result["estimate"] == pytest.approx(0.5)
    assert result["ci_low"] < 0.5 < result["ci_high"]
    draws = values[first].mean(axis=1)
    assert result["ci_low"] == pytest.approx(np.percentile(draws, 2.5))
    assert result["ci_high"] == pytest.approx(np.percentile(draws, 97.5))


def test_exceedance_is_strict_and_dose_verdicts():
    assert native.exceedance(np.array([0.0, 1e-17, 2e-17, 5.0]), 1e-17) == 2
    assert native.dose_verdict(0.1, 0.2).startswith("consistent")
    assert native.dose_verdict(-0.2, -0.1).startswith("reversed")
    assert native.dose_verdict(-0.1, 0.2).startswith("absent")


# --------------------------------------------------------------------------- query identity and archive alignment


def test_query_identity_checks():
    case = native.synthetic_cases(seed=1)[0]
    query = case["queries"][0]
    native.validate_query_identity(case, query, SPECIALS, 3)
    bad_token = {**query, "token_id": query["token_id"] + 1}
    with pytest.raises(contract.Round3Error, match="identity"):
        native.validate_query_identity(case, bad_token, SPECIALS, 3)
    special = copy.deepcopy(case)
    for row in special["ids"]:
        row[query["indices"][0]] = 0
    with pytest.raises(contract.Round3Error, match="special"):
        native.validate_query_identity(special, {**query, "token_id": 0}, SPECIALS, 3)
    with pytest.raises(contract.Round3Error, match="sequence end"):
        native.validate_query_identity(case, {**query, "indices": [0, 0, 0]}, SPECIALS, 3)
    erased = copy.deepcopy(case)
    erased["ids"][1] = list(erased["ids"][0])
    with pytest.raises(contract.Round3Error, match="erased"):
        native.validate_query_identity(erased, query, SPECIALS, 3)


def test_membership_alignment_errors(scored):
    _, cases, records, _ = scored
    archived = native.archive_from_records(cases, records)
    assert native.validate_membership(cases, archived, None)["queries"] == len(records)
    with pytest.raises(contract.Round3Error, match="expected 61"):
        native.validate_membership(cases, archived)
    shuffled = [archived[1], archived[0], *archived[2:]]
    with pytest.raises(contract.Round3Error, match="order"):
        native.validate_membership(cases, shuffled, None)
    altered = copy.deepcopy(archived)
    altered[0]["query_diagnostics"][0]["query"]["span"] = [0, 1]
    with pytest.raises(contract.Round3Error, match="archived query"):
        native.validate_membership(cases, altered, None)


def test_real_archive_membership_matches_the_frozen_counts():
    cases, archived = native.load_archive(ROOT)
    membership = native.validate_membership(cases, archived)
    assert membership == {"cases": 61, "clusters": 60, "queries": 438, "cluster_size_histogram": {"1": 59, "2": 1}}
    aggregates = native.archived_aggregates(cases, archived, ROOT / "results/mapped_variant/cluster_scores.csv")
    assert aggregates["check"]["case_value_max_abs_difference"] < 1e-12
    assert float(np.mean(aggregates["cluster_variant"])) == pytest.approx(0.013053, abs=5e-7)
    assert float(np.mean(aggregates["cluster_sham"])) == pytest.approx(0.029018, abs=5e-7)


def test_archived_aggregates_reject_a_tampered_cluster_file(tmp_path, scored):
    _, cases, records, _ = scored
    archived = native.archive_from_records(cases, records)
    aggregates = native.archived_aggregates(cases, archived, None)
    lines = ["cluster,contrast,variant,sham,absolute_pwm,cases"]
    for i, cid in enumerate(aggregates["cluster_ids"]):
        variant = float(aggregates["cluster_variant"][i]) + (1e-6 if i == 0 else 0.0)
        lines.append(f"{cid},0,{variant!r},{float(aggregates['cluster_sham'][i])!r},0,1")
    path = tmp_path / "cluster_scores.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(contract.Round3Error, match="do not recompute"):
        native.archived_aggregates(cases, archived, path)


# --------------------------------------------------------------------------- synthetic end-to-end


def test_identity_hook_is_a_floor_and_a_foreign_donor_is_not(scored):
    bundle, cases, records, _ = scored
    assert max(r["js_repeat"] for r in records) < 1e-12
    assert max(r["js_identity_0_0"] for r in records) < 1e-12
    assert max(r["js_identity_5_8"] for r in records) < 1e-12
    # the hook is live: replaying another input's head output changes the distribution
    case = cases[0]
    query = case["queries"][0]
    masked = list(case["ids"][0])
    masked[query["indices"][0]] = 3
    other = list(case["ids"][1])
    other = [x if i != 7 else 4 + (x - 3) % 30 for i, x in enumerate(masked)]
    other[query["indices"][0]] = 3
    _, foreign = mapped_logits(bundle, other, query["indices"][0], cache=True)
    base, _ = mapped_logits(bundle, masked, query["indices"][0])
    hooked, _ = mapped_logits(bundle, masked, query["indices"][0], donor=foreign, head=(5, 8))
    assert js_divergence(base, hooked) > 1e-8


def test_scoring_records_ablation_extent_and_responses(scored):
    _, cases, records, _ = scored
    assert len(records) == sum(len(c["queries"]) for c in cases)
    for record in records:
        assert record["weak_masked"] <= 4 and record["strong_masked"] <= 16
        assert record["weak_masked"] == record["weak_left"] + record["weak_right"]
        assert record["js_weak"] > 0 and record["js_strong"] > 0
        assert len(record["strong_positions"].split(";")) == record["strong_masked"]
    assert np.mean([r["js_strong"] for r in records]) > np.mean([r["js_weak"] for r in records])
    assert any(r["strong_clipped"] > 0 for r in records) or all(r["strong_masked"] == 16 for r in records)


def test_ablation_changes_only_context_and_keeps_the_query_masked(scored):
    _, cases, _, _ = scored
    case = cases[0]
    query = case["queries"][0]
    position = query["indices"][0]
    masked = list(case["ids"][0])
    masked[position] = 3
    selected = native.ablation_positions(masked, position, 2, [*SPECIALS, 3])
    out = native.apply_ablation(masked, selected, 3)
    changed = [i for i, (a, b) in enumerate(zip(masked, out)) if a != b]
    assert changed == sorted([*selected["left"], *selected["right"]]) and out[position] == 3
    assert out[0] == 1 and out[-1] == 2


def test_independent_recompute_and_its_failure_mode(scored):
    _, _, records, logits = scored
    assert native.independent_recompute(records, logits)["passed"]
    tampered = {k: v.copy() for k, v in logits.items()}
    tampered["weak"][0, 5] += 0.5
    summary = native.independent_recompute(records, tampered)
    assert not summary["passed"] and summary["max_abs_difference"] > 1e-6


def test_logit_check_stops_a_run_whose_repeat_pass_drifts():
    bundle = native.synthetic_bundle(seed=2)
    case = native.synthetic_cases(seed=2)[0]
    calls = {"n": 0}
    original = bundle.hf_model.forward

    def drifting(input_ids, attention_mask=None, return_dict=True):
        result = original(input_ids, attention_mask, return_dict)
        calls["n"] += 1
        if calls["n"] == 2:  # the repeat forward
            result.logits = result.logits + 1e-3
        return result

    bundle.hf_model.forward = drifting
    with pytest.raises(contract.Round3Error, match="maximum-logit"):
        native.score_query(bundle, case, case["queries"][0])


def _evaluate(scored, design, **kwargs):
    _, cases, records, logits = scored
    archived = kwargs.pop("archived", None) or native.archive_from_records(cases, records)
    return native.evaluate(
        cases, archived, records, logits, contract.stream(design, "native", "block_bootstrap"),
        design_sha256=design.sha256, cluster_scores=None, expected_counts=None, **kwargs,
    )


def test_evaluate_is_deterministic_finite_and_complete(scored, design):
    _, files = _evaluate(scored, design)
    _, files_again = _evaluate(scored, design)
    assert files == files_again
    assert set(files) == {"query_scores.csv", "case_scores.csv", "cluster_scores.csv", "intervals.csv", "summary.json", "report.md"}
    parsed = json.loads(files["summary.json"])
    assert parsed["replay"]["passed"] and parsed["independent_recompute"]["passed"]
    assert set(parsed["result"]["intervals"]) == {
        "weak", "strong", "archived_sham", "strong_minus_weak", "weak_minus_archived_sham", "strong_minus_archived_sham"
    }
    assert b"nan" not in files["query_scores.csv"].lower()
    assert len(files["query_scores.csv"].splitlines()) == len(scored[2]) + 1
    # every ratio is withheld because the floor is below 1e-12
    for entry in parsed["result"]["floor_exceedance"].values():
        assert entry["median_to_floor_ratio"] is None
    assert "no hypothesis test" in parsed["claim_boundary"]


def test_interval_order_matches_the_frozen_recipe(scored, design):
    summary, _ = _evaluate(scored, design)
    _, cases, records, _ = scored
    clusters = np.array([c["cluster"] for c in cases])
    case_index = np.array([r["case_index"] for r in records])
    widths = np.array([r["width"] for r in records], dtype=float)
    weak_cluster = native.cluster_values(
        native.case_values(np.array([r["js_weak"] for r in records]), case_index, widths, len(cases)), clusters
    )[1]
    idx = contract.stream(design, "native", "block_bootstrap").integers(0, len(weak_cluster), size=(10000, len(weak_cluster)))
    expected = native.interval(weak_cluster, idx)
    assert summary["result"]["intervals"]["weak"] == pytest.approx(expected)


def test_replay_failure_stops_the_evaluation(scored, design):
    _, cases, records, _ = scored
    archived = native.archive_from_records(cases, records)
    first = archived[0]
    first["query_diagnostics"][0]["variant_js"] += 1e-3
    weights = [d["query"]["width"] for d in first["query_diagnostics"]]
    first["variant_divergence"] = float(np.average([d["variant_js"] for d in first["query_diagnostics"]], weights=weights))
    with pytest.raises(native.ReplayError):
        _evaluate(scored, design, archived=archived)


def test_absent_dose_ordering_is_reported_not_hidden(scored, design):
    _, cases, records, logits = scored
    swapped = copy.deepcopy(records)
    for record in swapped:  # a reversed dose ordering must be labeled as such
        record["js_weak"], record["js_strong"] = record["js_strong"], record["js_weak"]
    swapped_logits = dict(logits)
    swapped_logits["weak"], swapped_logits["strong"] = logits["strong"], logits["weak"]
    archived = native.archive_from_records(cases, swapped)
    summary, _ = native.evaluate(
        cases, archived, swapped, swapped_logits, contract.stream(design, "native", "block_bootstrap"),
        design_sha256=design.sha256, cluster_scores=None, expected_counts=None,
    )
    assert summary["result"]["dose_ordering"]["verdict"].startswith("reversed")
    assert "reversed" in summary["verdict"]


def test_not_detectable_when_the_archived_sham_scale_is_larger(scored, design):
    _, cases, records, _ = scored
    archived = native.archive_from_records(cases, records)
    aggregates = native.archived_aggregates(cases, archived, None)
    aggregates = {**aggregates, "cluster_sham": np.full_like(aggregates["cluster_sham"], 1.0)}
    result = native.analyze(records, cases, aggregates, contract.stream(design, "native", "block_bootstrap"))
    assert not result["detectability"]["weak"]["detectable"] and not result["detectability"]["strong"]["detectable"]
    assert result["intervals"]["strong_minus_archived_sham"]["ci_high"] < 0
    assert "not detectable" in native.verdict_text(result)


# --------------------------------------------------------------------------- timing


def test_time_forward_follows_the_frozen_formula():
    bundle = native.synthetic_bundle(seed=1)

    class Tokenizer:
        mask_token_id = 3
        all_special_ids = SPECIALS

        def __call__(self, sequence, add_special_tokens=True, truncation=False):
            return {"input_ids": [1] + [4 + "ACGT".index(c) for c in sequence] + [2]}

    bundle.tokenizer = Tokenizer()
    ticks = iter(float(i) * 0.5 for i in range(1000))
    sequences = native.timing_sequences(np.random.default_rng(0))
    assert len(sequences) == 16 and all(len(s) == 204 and set(s) <= set("ACGT") for s in sequences)
    result = native.time_forward(bundle, sequences, clock=lambda: next(ticks))
    assert result["timed_forwards"] == 48 and result["median_seconds_per_forward"] == 0.5
    assert result["projected_hours"] == pytest.approx(0.5 * 438 * 7 / 3600)
    assert result["fallback_triggered"] is False


# --------------------------------------------------------------------------- lock


def test_lock_is_exclusive_waits_and_releases(tmp_path):
    path = tmp_path / ".round3-tmp" / "inference.lock"
    sleeps: list[float] = []
    first = native.InferenceLock(path, "B")
    first.acquire()
    assert json.loads(path.read_text())["package"] == "B"
    second = native.InferenceLock(path, "C", sleep=sleeps.append, poll_seconds=30.0)
    with pytest.raises(TimeoutError):
        second.acquire(timeout=60)
    assert sleeps == [30.0, 30.0] and path.exists()
    second.release()  # not the owner: must not remove the file
    assert path.exists()
    first.release()
    assert not path.exists()
    with native.InferenceLock(path, "C"):
        assert path.exists()
    assert not path.exists()


def test_stale_lock_needs_age_and_a_dead_owner(tmp_path):
    path = tmp_path / "inference.lock"
    path.write_text(json.dumps({"package": "A", "pid": 4242}), encoding="utf-8")
    mtime = path.stat().st_mtime
    young = native.InferenceLock(path, "B", clock=lambda: mtime + 3600, alive=lambda pid: False, sleep=lambda s: None)
    with pytest.raises(TimeoutError):
        young.acquire(timeout=0)
    old_alive = native.InferenceLock(path, "B", clock=lambda: mtime + 7 * 3600, alive=lambda pid: True, sleep=lambda s: None)
    with pytest.raises(TimeoutError):
        old_alive.acquire(timeout=0)
    old_dead = native.InferenceLock(path, "B", clock=lambda: mtime + 7 * 3600, alive=lambda pid: False, sleep=lambda s: None)
    old_dead.acquire(timeout=0)
    assert json.loads(path.read_text())["package"] == "B"
    old_dead.release()
    # an unreadable old lock cannot be attributed to a live owner and counts as stale
    path.write_text("A", encoding="utf-8")
    mtime = path.stat().st_mtime
    unreadable = native.InferenceLock(path, "B", clock=lambda: mtime + 7 * 3600, sleep=lambda s: None)
    unreadable.acquire(timeout=0)
    unreadable.release()


def test_pid_alive_recognizes_this_process_and_rejects_nonsense():
    import os

    assert native.pid_alive(os.getpid())
    assert not native.pid_alive(0)


# --------------------------------------------------------------------------- readiness


def _git_repo(path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    (path / "src").mkdir()
    (path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "x"],
        cwd=path, check=True,
    )


def test_package_finished_needs_a_finished_receipt(tmp_path):
    receipts = tmp_path / "paper" / "round3" / "heads" / "receipts"
    receipts.mkdir(parents=True)
    (receipts / "started_0000.json").write_text("{}", encoding="utf-8")
    assert not native.package_finished(tmp_path, "heads") and not native.package_finished(tmp_path, "transfer")
    (receipts / "finished_0000.json").write_text("{}", encoding="utf-8")
    assert native.package_finished(tmp_path, "heads")


def test_wait_until_ready_blocks_on_unfinished_packages_and_dirty_source(tmp_path):
    _git_repo(tmp_path)
    sleeps: list[float] = []
    receipts = tmp_path / "paper" / "round3" / "heads" / "receipts"
    with pytest.raises(TimeoutError):
        native.wait_until_ready(tmp_path, ["heads"], poll_seconds=5, max_wait_seconds=10, sleep=sleeps.append)
    assert sleeps == [5, 5]
    receipts.mkdir(parents=True)
    (receipts / "finished_0000.json").write_text("{}", encoding="utf-8")
    native.wait_until_ready(tmp_path, ["heads"], sleep=sleeps.append)
    (tmp_path / "src" / "b.py").write_text("y = 2\n", encoding="utf-8")
    assert native.dirty_source(tmp_path) == ["?? src/b.py"]
    with pytest.raises(TimeoutError, match="dirty source"):
        native.wait_until_ready(tmp_path, ["heads"], poll_seconds=1, max_wait_seconds=0, sleep=sleeps.append)


# --------------------------------------------------------------------------- runner and contract wiring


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


def test_runner_pins_the_frozen_design_and_stays_inside_the_allowlist(design):
    _assert_pinned_to_frozen_parent(design, "native", runner.DESIGN_SHA256)
    assert contract.check_outputs_allowed(design, "native", runner.output_paths()) == []
    assert len(set(runner.output_paths())) == len(runner.output_paths())
    outputs = design.package("native")["outputs"]
    assert outputs["retained_dir"] == runner.RETAINED and outputs["temporary_dir"] == runner.TEMPORARY
    assert contract.check_outputs_allowed(design, "native", ["paper/round3/heads/x.json", "results/x.json"])


def test_runner_import_closure_is_pinned_or_round3(design):
    assert contract.verify_import_closure(design, ROOT, runner.ENTRY_POINTS) == []


def test_design_constants_agree_with_the_module(design):
    spec = design.package("native")
    assert spec["estimands"]["context_ablation"]["weak"]["tokens_each_side"] == native.ABLATION_STRENGTHS["weak"]
    assert spec["estimands"]["context_ablation"]["strong"]["tokens_each_side"] == native.ABLATION_STRENGTHS["strong"]
    assert spec["tolerances"]["maximum_logit_implementation_check_abs"] == native.LOGIT_TOLERANCE
    assert spec["tolerances"]["js_independent_recompute_abs"] == native.JS_RECOMPUTE_ABS
    assert "1e-6 + 1e-3" in spec["tolerances"]["archived_js_replay"]["rule"]
    assert spec["estimands"]["paired_contrast"]["interval"]["draws"] == native.BOOTSTRAP_DRAWS
    assert design.data["memberships"]["native"]["queries"] == native.EXPECTED_QUERIES
    assert design.data["protocol"]["timing_protocol"]["native"]["trigger_hours"] == native.TIMING_TRIGGER_HOURS


def test_smoke_mode_runs_and_refuses_to_overwrite(tmp_path, monkeypatch, design):
    # Smoke is synthetic: let it load the amended design on disk; the real pin is checked above.
    monkeypatch.setattr(runner, "DESIGN_SHA256", design.sha256)
    directory = tmp_path / "smoke"
    out = runner.run_smoke(directory)
    assert out["summary"]["membership"]["queries"] > 0 and (directory / "summary.json").is_file()
    with pytest.raises(FileExistsError):
        runner.run_smoke(directory)
    assert runner.main(["--smoke", "--smoke-dir", str(tmp_path / "second")]) == 0

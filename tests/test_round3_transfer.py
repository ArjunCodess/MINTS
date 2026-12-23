"""Package C (second tokenizer and checkpoint): synthetic tests; no checkpoint, no network, no gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import round3_contract as contract
from src import round3_transfer as transfer
from tools import run_round3_transfer as runner

ROOT = Path(__file__).resolve().parents[1]
JASPAR = ROOT / transfer.JASPAR_PATH
SPECIAL = frozenset({"<cls>", "<unk>", "<pad>", "<mask>"})


@pytest.fixture(scope="module")
def design() -> contract.Design:
    return contract.load_design_path(ROOT / contract.DESIGN_RELPATH)


# --------------------------------------------------------------------------- NT span reconstruction


def test_reconstruct_six_mers_with_cls_and_terminal_fragment() -> None:
    sequence = "ACGTACGTACGTACGTA"
    tokens = ["<cls>", "ACGTAC", "GTACGT", "A", "C", "G", "T", "A"]
    result = transfer.nt_reconstruct(sequence, tokens, SPECIAL)
    assert result.intervals == [(0, 0), (0, 6), (6, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17)]
    assert result.audit["complete_coverage"] and result.reason is None
    assert result.audit["terminal_fragment_tokens"] == 5 and result.audit["interior_fragment_tokens"] == 0
    assert result.audit["special_tokens"] == 1 and result.audit["max_width"] == 6


def test_reconstruct_ambiguous_base_splits_tiling_and_counts_fragments() -> None:
    sequence = "ACGTNNACGTACGTAC"
    tokens = ["<cls>", "A", "C", "G", "T", "N", "N", "ACGTAC", "G", "T", "A", "C"]
    result = transfer.nt_reconstruct(sequence, tokens, SPECIAL)
    assert result.audit["complete_coverage"]
    assert result.audit["sequence_ambiguous_bases"] == 2 and result.audit["ambiguous_tokens"] == 2
    assert result.audit["interior_fragment_tokens"] == 4 and result.audit["terminal_fragment_tokens"] == 4
    assert result.intervals is not None and result.intervals[-1] == (15, 16)


@pytest.mark.parametrize(
    ("sequence", "tokens", "reason"),
    [
        ("acgtacgt", ["<cls>", "<unk>"], "unk_token"),
        ("ACGTRYACGTAC", ["<cls>", "A", "C", "G", "T", "<unk>", "ACGTAC"], "unk_token"),
        ("ACGTAC", ["<cls>", "ACGTAA"], "does_not_match"),
        ("ACGTACGT", ["<cls>", "ACGTAC"], "tokens_end_at_6_of_8"),
        ("ACGTAC", ["<cls>", "ACGTAC", "A"], "does_not_match"),
        ("ACGTAC", ["<cls>", "ACG-AC"], "non_nucleotide"),
    ],
)
def test_reconstruct_failures_are_explicit_and_leave_no_intervals(sequence: str, tokens: list[str], reason: str) -> None:
    result = transfer.nt_reconstruct(sequence, tokens, SPECIAL)
    assert result.intervals is None
    assert result.reason is not None and reason in result.reason
    assert result.audit["complete_coverage"] is False


def test_encode_nt_forbids_truncation() -> None:
    class Tokenizer:
        model_max_length = 4
        unk_token = "<unk>"
        all_special_tokens = ("<cls>", "<unk>")

        def __call__(self, sequence: str, **kwargs: Any) -> dict[str, list[int]]:
            assert kwargs["truncation"] is False
            return {"input_ids": [3, 4, 4, 4, 4]}

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return ["<cls>"] + ["ACGTAC"] * (len(ids) - 1)

    with pytest.raises(transfer.TransferStop, match="truncation is forbidden"):
        transfer.encode_nt(Tokenizer(), "ACGTAC" * 4)


def test_real_nt_tokenizer_matches_reconstruction_when_cached(design: contract.Design) -> None:
    spec = design.data["inputs"]["models"]["nt_v2_100m"]
    if not contract.model_snapshot(contract.hf_cache_dir(), spec).is_dir():
        pytest.skip("NT snapshot is not cached")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        transfer.repo_id_from_cache_dir(spec["cache_dir"]), revision=spec["revision"], trust_remote_code=True, local_files_only=True
    )
    clean = transfer.encode_nt(tokenizer, "ACGTAC" * 3)
    assert clean.intervals == [(0, 0), (0, 6), (6, 12), (12, 18)] and clean.audit["complete_coverage"]
    tail = transfer.encode_nt(tokenizer, "ACGTACGTACGTACGTA")
    assert tail.audit["terminal_fragment_tokens"] == 5 and tail.intervals is not None and tail.intervals[-1] == (16, 17)
    ambiguous = transfer.encode_nt(tokenizer, "ACGTNNACGTACGTAC")
    assert ambiguous.audit["complete_coverage"] and ambiguous.audit["ambiguous_tokens"] == 2
    lower = transfer.encode_nt(tokenizer, "acgtacgt")
    assert lower.intervals is None and "unk_token" in str(lower.reason)


# --------------------------------------------------------------------------- pair classification


def _enc(intervals: list[tuple[int, int]], ids: list[int] | None = None) -> transfer.Encoded:
    return transfer.Encoded(ids=ids or list(range(len(intervals))), intervals=intervals)


def test_classify_pair_categories_and_edit_local_statistics() -> None:
    base = [(0, 0), (0, 3), (3, 6), (6, 9), (9, 9)]
    strict = transfer.classify_pair(_enc(base), _enc(base, [0, 1, 9, 3, 4]), 4, 5)
    assert strict["category"] == transfer.CATEGORY_STRICT
    assert strict["edit_width_clean"] == 1 and strict["token_id_changes"] == 1 and strict["edit_local_mismatch"] == 0

    shifted = [(0, 0), (0, 3), (3, 7), (7, 9), (9, 9)]
    local = transfer.classify_pair(_enc(base), _enc(shifted), 4, 5)
    assert local["category"] == transfer.CATEGORY_MISMATCH
    assert local["edit_local_mismatch"] == 1 and local["mismatch_outside_edit"] == 1 and local["mismatch_indices"] == 2

    away = transfer.classify_pair(_enc(base), _enc([(0, 0), (0, 2), (2, 6), (6, 9), (9, 9)]), 7, 8)
    assert away["category"] == transfer.CATEGORY_MISMATCH
    assert away["edit_local_mismatch"] == 0 and away["mismatch_outside_edit"] == 1

    unequal = transfer.classify_pair(_enc(base), _enc(base[:-1]), 4, 5)
    assert unequal["category"] == transfer.CATEGORY_UNEQUAL and unequal["edit_width_clean"] == 1
    assert unequal["mismatch_indices"] is None

    failed = transfer.classify_pair(_enc(base), transfer.Encoded(ids=[], intervals=None, reason="unk_token_at_index_1"), 4, 5)
    assert failed["category"] == transfer.CATEGORY_UNAVAILABLE and "unk_token" in failed["reason"]

    unsupported = transfer.classify_pair(_enc(base), _enc(base), 20, 21)
    assert unsupported["category"] == transfer.CATEGORY_UNAVAILABLE and unsupported["reason"] == "edit_span_without_token_support"


def test_classification_reproduces_the_pinned_historical_count_semantics() -> None:
    from tools import count_historical_correspondence as historical

    rng = np.random.default_rng(7)
    rows = []
    for i in range(80):
        clean = "".join("ACGT"[j] for j in rng.integers(0, 4, size=40))
        start = int(rng.integers(2, 30))
        swap = "GC" if i % 3 == 0 else "AA"
        rows.append(
            {"sequence_id": f"r{i}", "task": "t", "clean_sequence": clean,
             "corrupted_sequence": clean[:start] + swap + clean[start + 2 :], "start": str(start), "end": str(start + 2)}
        )
    pinned = historical.count(rows, None, lambda _tokenizer, sequence: transfer._fake_dnabert2(sequence).intervals)
    records = transfer.compare_population(rows, "p", {"dnabert2": transfer._fake_dnabert2})
    summary = transfer.summarize_tokenizer(records, "dnabert2")
    assert {key: summary[key] for key in transfer.ARCHIVED_COUNT_KEYS} == {key: pinned[key] for key in transfer.ARCHIVED_COUNT_KEYS}
    assert pinned["unequal_token_count"] > 0 and pinned["interval_mismatch_any_index"] > 0 and pinned["strict_equal_intervals"] > 0
    assert transfer.stage_zero_problems(summary, pinned, "p") == []
    altered = dict(pinned, strict_equal_intervals=pinned["strict_equal_intervals"] + 1)
    assert "strict_equal_intervals" in transfer.stage_zero_problems(summary, altered, "p")[0]


def test_transitions_cross_tabulate_both_tokenizers() -> None:
    rows = [{"dnabert2_category": a, "nt_category": b} for a, b in [
        ("unequal_token_count", "strict_correspondence")] * 3 + [("strict_correspondence", "strict_correspondence")] * 2]
    table = transfer.transitions(rows, "dnabert2", "nt")
    assert table == {"unequal_token_count": {"strict_correspondence": 3}, "strict_correspondence": {"strict_correspondence": 2}}


# --------------------------------------------------------------------------- representations and prediction


def test_mean_pool_ignores_padding_and_batching_is_invariant() -> None:
    forward = transfer.fake_model_loader(6)()["forward"]
    sequences = ["ACGTACGTACGT", "ACGTACGTACGTACGTACGTACGTA", "GGGGGGCCCCCCAAAAAA"]
    batched = transfer.embed_sequences(forward, sequences, 3)
    single = transfer.embed_sequences(forward, sequences, 1)
    assert np.max(np.abs(batched - single)) < 1e-6
    hidden, mask = forward(sequences)
    assert mask.sum(axis=1).tolist() == [3, 6, 4] and not hidden[0, 3:].any()  # padding rows are not pooled
    manual = hidden[0, :3].mean(axis=0)
    assert np.allclose(batched[0], manual, atol=1e-6)


def test_embed_rejects_non_finite_hidden_states() -> None:
    def forward(sequences: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        hidden = np.ones((len(sequences), 3, 4), dtype=np.float32)
        hidden[0, 1, 2] = np.nan
        return hidden, np.ones((len(sequences), 3), dtype=np.int64)

    with pytest.raises(transfer.TransferStop, match="non-finite"):
        transfer.embed_sequences(forward, ["A", "C"], 2)


def test_frozen_examples_are_fixed_by_rule() -> None:
    assert transfer.frozen_example_indices(1536) == list(range(0, 1536, 96))
    assert len(transfer.frozen_example_indices(1536)) == 16


def test_fit_uses_only_train_and_validation_and_is_deterministic(tmp_path: Path, design: contract.Design) -> None:
    smoke = transfer.build_smoke_root(tmp_path / "root", JASPAR, design)
    assert smoke.data["memberships"]["correspondence"]["promoter_tata_all_pairs"]["pairs_in_file"] == 9
    cohort = transfer.load_cohort(tmp_path / "root" / transfer.CTCF_DIR / "ctcf_case_control.tsv")
    features = np.random.default_rng(1).normal(size=(len(cohort.names), 5)).astype(np.float32)
    first = transfer.fit_method(features, cohort)
    again = transfer.fit_method(features, cohort)
    assert first["classifier_sha256"] == again["classifier_sha256"]
    assert np.array_equal(first["test_probability"], again["test_probability"])
    perturbed = features.copy()
    perturbed[cohort.index("test")] += 5.0  # held-out rows change; the fitted model must not
    third = transfer.fit_method(perturbed, cohort)
    assert third["classifier_sha256"] == first["classifier_sha256"] and third["c"] == first["c"]
    relabeled = transfer.Cohort(cohort.names, cohort.sequences, np.where(cohort.partitions == "test", 1 - cohort.labels, cohort.labels), cohort.partitions)
    assert transfer.fit_method(features, relabeled)["classifier_sha256"] == first["classifier_sha256"]
    assert first["c"] in transfer.GRID and len(first["history"]) == 3


def test_paired_contrasts_share_draws_and_zero_for_identical(design: contract.Design) -> None:
    rng = np.random.default_rng(3)
    labels = np.asarray([0, 1] * 30)
    blocks = np.repeat(np.arange(15), 4)
    score = labels + rng.normal(size=labels.size)
    other = rng.normal(size=labels.size)
    probabilities = {"a": score, "b": other, "c": score.copy()}
    factory = lambda: contract.stream(design, "transfer", "block_bootstrap")
    rows = transfer.paired_contrasts(labels, probabilities, blocks, [("a", "b"), ("a", "c")], factory, 300)
    assert rows[0]["difference"] > 0 and rows[0]["clusters"] == 15 and rows[0]["resampling_unit"] == "genomic_block"
    assert rows[1]["difference"] == 0 and rows[1]["ci_low"] == 0 and rows[1]["ci_high"] == 0
    again = transfer.paired_contrasts(labels, probabilities, blocks, [("a", "b")], factory, 300)
    assert again[0]["ci_low"] == rows[0]["ci_low"] and again[0]["ci_high"] == rows[0]["ci_high"]


# --------------------------------------------------------------------------- inference lock


def test_lock_create_release_and_wait(tmp_path: Path) -> None:
    path = tmp_path / ".round3-tmp" / "inference.lock"
    with transfer.inference_lock(path, "C", log=lambda _m: None) as info:
        assert path.is_file() and info["waited_seconds"] >= 0
        body = json.loads(path.read_text())
        assert body["package"] == "C" and body["pid"] == os.getpid()
    assert not path.exists()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"package": "A", "pid": os.getpid(), "token": "other"}))
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        path.unlink()  # the holder finishes

    with transfer.inference_lock(path, "C", poll_seconds=30, sleep=sleep, log=lambda _m: None):
        assert path.is_file()
    assert sleeps == [30]
    assert not path.exists()


def test_lock_released_on_failure_and_foreign_lock_is_not_removed(tmp_path: Path) -> None:
    path = tmp_path / "inference.lock"
    with pytest.raises(RuntimeError), transfer.inference_lock(path, "C", log=lambda _m: None):
        raise RuntimeError("boom")
    assert not path.exists()
    with transfer.inference_lock(path, "C", log=lambda _m: None):
        path.write_text(json.dumps({"package": "X", "pid": 1, "token": "someone-else"}))  # replaced under us
    assert path.exists()  # not ours any more: left alone


def test_stale_requires_age_and_a_dead_known_owner(tmp_path: Path) -> None:
    path = tmp_path / "inference.lock"
    dead = int(subprocess.run([sys.executable, "-c", "import os;print(os.getpid())"], capture_output=True, text=True, check=True).stdout)

    def lock(content: str, age: float) -> None:
        path.write_text(content)
        os.utime(path, (time.time() - age, time.time() - age))

    lock(json.dumps({"package": "A", "pid": dead, "token": "t"}), 7 * 3600)
    assert transfer.lock_is_stale(path, now=time.time())
    lock(json.dumps({"package": "A", "pid": dead, "token": "t"}), 3600)
    assert not transfer.lock_is_stale(path, now=time.time())  # young
    lock(json.dumps({"package": "A", "pid": os.getpid(), "token": "t"}), 7 * 3600)
    assert not transfer.lock_is_stale(path, now=time.time())  # owner alive
    lock("package A, running for a long time", 7 * 3600)
    assert not transfer.lock_is_stale(path, now=time.time())  # owner unknown: never stolen
    lock(f"package A pid={dead}", 7 * 3600)
    assert transfer.lock_is_stale(path, now=time.time())  # free-text pid is understood
    lock(json.dumps({"package": "A", "pid": dead, "token": "t"}), 7 * 3600)
    with transfer.inference_lock(path, "C", log=lambda _m: None):
        assert json.loads(path.read_text())["package"] == "C"


# --------------------------------------------------------------------------- smoke pipeline and failure rules


def test_smoke_pipeline_is_complete_and_deterministic(tmp_path: Path, design: contract.Design) -> None:
    results, files, _meta = transfer.run_smoke(tmp_path / "a", design, JASPAR, lock_path=tmp_path / "lock")
    assert results["status"] == "complete" and results["prediction"]["status"] == "run"
    assert not (tmp_path / "lock").exists()
    out = tmp_path / "a" / "out"
    assert sorted(p.name for p in out.iterdir()) == sorted(files)
    for name in ("tokenizer_pairs.csv", "prediction_metrics.csv", "prediction_paired_comparisons.csv", "results.json"):
        assert (out / name).stat().st_size > 0
    comparisons = results["prediction"]["paired_comparisons"]
    assert [(c["first"], c["second"]) for c in comparisons] == [
        ("nt_residual", "motif_position_composition"),
        ("nt_baseline_plus_residual", "motif_position_composition"),
        ("nt_residual", "dnabert2_residual"),
        ("nt_baseline_plus_residual", "dnabert2_baseline_plus_residual"),
    ]
    assert results["prediction"]["singleton_vs_batched"]["within_ceiling"]
    assert results["prediction"]["replay_dnabert2"]["all_within_tolerance"]
    # populations are reported separately, never pooled
    assert set(results["tokenizer"]["populations"]) == set(transfer.POPULATION_SOURCES)
    again, _, _ = transfer.run_smoke(tmp_path / "b", design, JASPAR)
    assert json.dumps(again["prediction"]["metrics"], sort_keys=True) == json.dumps(results["prediction"]["metrics"], sort_keys=True)
    assert (out / "results.json").read_text() == (tmp_path / "b" / "out" / "results.json").read_text()


def test_outputs_are_never_overwritten(tmp_path: Path, design: contract.Design) -> None:
    transfer.run_smoke(tmp_path / "w", design, JASPAR)
    before = (tmp_path / "w" / "out" / "results.json").read_text()
    with pytest.raises(FileExistsError):
        transfer.write_new(tmp_path / "w" / "out" / "results.json", "{}")
    assert (tmp_path / "w" / "out" / "results.json").read_text() == before


def test_model_load_failure_retains_the_tokenizer_comparison(tmp_path: Path, design: contract.Design) -> None:
    smoke = transfer.build_smoke_root(tmp_path / "root", JASPAR, design)

    def broken() -> dict[str, Any]:
        raise OSError("checkpoint missing")

    results, files, _ = transfer.run_package(
        tmp_path / "root", smoke, tmp_path / "out", tmp_path / "tmp",
        encoder_factory=transfer.fake_encoders, model_loader=broken, lock_path=None, draws=100,
    )
    assert results["status"] == "tokenizer_only"
    assert results["prediction"]["status"] == "not_run" and "model_load_failure" in results["prediction"]["reason"]
    assert {"tokenizer_pairs.csv", "tokenizer_summary.json", "results.json", "summary.md"} <= set(files)
    assert "prediction_metrics.csv" not in files and "Not run" in (tmp_path / "out" / "summary.md").read_text()


def test_stage_zero_mismatch_stops_before_any_output(tmp_path: Path, design: contract.Design) -> None:
    smoke = transfer.build_smoke_root(tmp_path / "root", JASPAR, design)
    path = tmp_path / "root" / transfer.HISTORICAL_PATH
    archived = json.loads(path.read_text())
    archived["results"]["splice_donor_all_pairs"]["strict_equal_intervals"] += 1
    path.write_text(json.dumps(archived))
    with pytest.raises(transfer.TransferStop, match="stage zero"):
        transfer.run_package(
            tmp_path / "root", smoke, tmp_path / "out", tmp_path / "tmp",
            encoder_factory=transfer.fake_encoders, model_loader=transfer.fake_model_loader(), lock_path=None, draws=50,
        )
    assert not (tmp_path / "out").exists()


def test_replay_difference_blocks_prediction_but_keeps_tokenizers(tmp_path: Path, design: contract.Design) -> None:
    smoke = transfer.build_smoke_root(tmp_path / "root", JASPAR, design)
    path = tmp_path / "root" / transfer.CTCF_DIR / "ctcf_accessible_peak_overlap_predictions.csv"
    lines = path.read_text().splitlines()
    header, rows = lines[0], [line.split(",") for line in lines[1:]]
    for row in rows[: len(rows) // 2]:
        row[4] = str(1.0 - float(row[4]))  # break the archived DNABERT-2 residual predictions
    path.write_text("\n".join([header] + [",".join(r) for r in rows]) + "\n")
    results, files, _ = transfer.run_package(
        tmp_path / "root", smoke, tmp_path / "out", tmp_path / "tmp",
        encoder_factory=transfer.fake_encoders, model_loader=transfer.fake_model_loader(), lock_path=None, draws=50,
    )
    assert results["prediction"]["status"] == "not_run" and "replay" in results["prediction"]["reason"]
    assert "replay_dnabert2.json" in files and "prediction_metrics.csv" not in files


def test_batch_dependent_model_trips_the_singleton_ceiling(tmp_path: Path, design: contract.Design) -> None:
    smoke = transfer.build_smoke_root(tmp_path / "root", JASPAR, design)
    base = transfer.fake_model_loader()()

    def loader() -> dict[str, Any]:
        def forward(sequences: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
            hidden, mask = base["forward"](sequences)
            return hidden + np.float32(1e-3 * (len(sequences) > 1)), mask

        return {**base, "forward": forward}

    results, files, _ = transfer.run_package(
        tmp_path / "root", smoke, tmp_path / "out", tmp_path / "tmp",
        encoder_factory=transfer.fake_encoders, model_loader=loader, lock_path=None, draws=50,
    )
    assert results["prediction"]["status"] == "not_run" and "singleton" in results["prediction"]["reason"]
    check = json.loads((tmp_path / "out" / "singleton_vs_batched.json").read_text())
    assert check["within_ceiling"] is False and check["max_abs_singleton_vs_batched"] > transfer.SINGLETON_BATCHED_CEILING
    assert "prediction_metrics.csv" not in files


def test_incomplete_cohort_coverage_stops_prediction(tmp_path: Path, design: contract.Design) -> None:
    smoke = transfer.build_smoke_root(tmp_path / "root", JASPAR, design)
    path = tmp_path / "root" / transfer.CTCF_DIR / "ctcf_case_control.tsv"
    text = path.read_text()
    first_sequence = text.splitlines()[1].split("\t")[1]
    path.write_text(text.replace(first_sequence, "R" + first_sequence[1:], 1))
    results, _files, _ = transfer.run_package(
        tmp_path / "root", smoke, tmp_path / "out", tmp_path / "tmp",
        encoder_factory=transfer.fake_encoders, model_loader=transfer.fake_model_loader(), lock_path=None, draws=50,
    )
    assert results["prediction"]["status"] == "not_run"
    assert "coverage is incomplete" in results["prediction"]["reason"] or "replay" in results["prediction"]["reason"]


# --------------------------------------------------------------------------- contract wiring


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


def test_runner_pins_the_design_and_allowlisted_outputs(design: contract.Design) -> None:
    _assert_pinned_to_frozen_parent(design, "transfer", runner.DESIGN_SHA256)
    assert contract.check_outputs_allowed(design, "transfer", runner.output_paths()) == []
    assert contract.check_outputs_allowed(design, "transfer", ["paper/round3/heads/x.json", "paper/round3/transfer/x.npz"])
    spec = design.data["packages"]["transfer"]["outputs"]
    assert spec["retained_dir"] == runner.RETAINED and spec["temporary_dir"] == runner.TEMPORARY


def test_runner_import_closure_is_pinned_or_round3(design: contract.Design) -> None:
    assert contract.verify_import_closure(design, ROOT, list(runner.ENTRY_POINTS)) == []


def test_design_declares_the_frozen_recipe(design: contract.Design) -> None:
    package = design.data["packages"]["transfer"]
    assert package["grids"] == {"C": [0.01, 0.1, 1.0], "layer": "hidden_states[-1]", "pooling": "mean"}
    assert package["tolerances"]["singleton_vs_batched_representation"]["hard_ceiling_abs"] == transfer.SINGLETON_BATCHED_CEILING
    assert package["estimands"]["prediction_transfer"]["interval"]["draws"] == 10000
    assert transfer.GRID == tuple(package["grids"]["C"])
    populations = package["estimands"]["tokenizer_correspondence"]["populations"]
    assert populations == {"promoter_tata_all_pairs": 327, "promoter_tata_heldout_pairs": 10, "splice_donor_all_pairs": 13303}


def test_earlier_package_wait_reads_finished_receipts(tmp_path: Path) -> None:
    assert runner.finished_packages(tmp_path, ("heads", "native")) == {"heads": False, "native": False}
    receipts = tmp_path / "paper/round3/heads/receipts"
    receipts.mkdir(parents=True)
    (receipts / "started_0000.json").write_text("{}")
    assert runner.finished_packages(tmp_path, ("heads",)) == {"heads": False}
    (receipts / "finished_0000.json").write_text("{}")
    assert runner.finished_packages(tmp_path, ("heads",)) == {"heads": True}


def test_smoke_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, design: contract.Design) -> None:
    # Smoke is synthetic: let it load the amended design on disk; the real pin is checked above.
    monkeypatch.setattr(runner, "DESIGN_SHA256", design.sha256)
    assert runner.main(["--smoke", "--smoke-dir", str(tmp_path / "cli")]) == 0
    assert (tmp_path / "cli" / "out" / "results.json").is_file()

"""Tests for the Round 3 evidence builder (``tools/build_round3.py``).

The checks that need git history run on the real repository. Tamper tests run on a copy of ``paper/round3`` with
``git_checks=False`` so that a refreshed receipt or lineage hash, which an attacker or a careless edit can always
produce, is shown to be caught by the independent recomputation and the derivation of every bundle file from the
saved outputs.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import re
import shutil
import subprocess
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from src import round3_contract as contract
from tools import build_round2 as r2
from tools import build_round3 as b

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / b.BUNDLE_NAME
HEAD = {"head": "a" * 40, "generator_status": []}
Verified = tuple[b.Inputs, dict[str, list[dict[str, Any]]], b.Comparator]


def _pinned_environment_gap() -> str | None:
    """Why the interpreter and packages differ from lineage.json, or ``None`` when they are exactly the pinned ones.

    The strict regeneration and the byte comparison of lineage.json are meaningful only in the recorded environment
    (CPython 3.14.0 with the numpy, scipy and matplotlib pins). Elsewhere those tests are skipped with this reason; the
    pinned-environment jobs (linux-strict-regen, and cpu checks wherever the pinned CPython is installable) run them.
    """
    recorded = json.loads((BUNDLE / "lineage.json").read_text(encoding="utf-8"))["package_versions"]
    here = b.package_versions()
    gap = {k: (recorded[k], here.get(k)) for k in recorded if recorded[k] != here.get(k)}
    return None if not gap else "environment differs from lineage.json package_versions (recorded, here): " + repr(gap)


PINNED_GAP = _pinned_environment_gap()
needs_pinned_environment = pytest.mark.skipif(PINNED_GAP is not None, reason=PINNED_GAP or "pinned environment")


def test_pinned_environment_gap_is_reported_exactly() -> None:
    """The skip condition is the strict check's own condition, so a skipped test is never one that would have run."""
    problems = b.check_bundle(BUNDLE, strict=True)
    strict_gap = "strict check needs the pinned package versions and Python implementation in lineage.json" in problems
    assert strict_gap == (PINNED_GAP is not None)


# --------------------------------------------------------------------------- fixtures and helpers


@pytest.fixture(scope="module")
def pristine(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repository-shaped copy: ``paper/round3`` and the four generator sources, without git."""
    root = tmp_path_factory.mktemp("round3-root")
    shutil.copytree(ROOT / "paper/round3", root / "paper/round3")
    for name in b.GENERATORS:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, root / name)
    return root


@pytest.fixture(scope="module")
def verified(pristine: Path) -> Verified:
    inp = b.load_inputs(pristine)
    runs, comparator = b.verify_inputs(inp, git_checks=False)
    return inp, runs, comparator


@pytest.fixture
def work(pristine: Path, tmp_path: Path) -> Path:
    root = tmp_path / "root"
    shutil.copytree(pristine, root)
    return root


def bundle_of(root: Path) -> Path:
    return root / b.BUNDLE_NAME


def problems_of(root: Path, verified: Verified, *, strict: bool = False) -> list[str]:
    """Bundle check against the unmodified inputs (the tamper is in the bundle)."""
    return b.check_bundle(bundle_of(root), root=root, strict=strict, git_checks=False, inputs=verified)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_bytes(b.dump_json(payload))


def refresh_lineage(bundle: Path) -> None:
    """Make the lineage agree with the bundle files, as a forger who recomputes hashes would."""
    lineage = read_json(bundle / "lineage.json")
    lineage["artifacts"] = {name: b.sha256_path(bundle / name) for name in b.LINEAGE_ARTIFACTS}
    lineage["pdf_check"]["content_sha256"] = {name: r2.pdf_content_sha256((bundle / name).read_bytes()) for name in b.PDF_NAMES}
    write_json(bundle / "lineage.json", lineage)
    metadata = read_json(bundle / "run_metadata.json")
    metadata["pdf_sha256"] = {name: b.sha256_path(bundle / name) for name in b.PDF_NAMES}
    write_json(bundle / "run_metadata.json", metadata)


def refresh_receipt(root: Path, package: str, name: str) -> None:
    """Write the current hash of ``name`` into the package's success receipt."""
    directory = root / b.ROUND3_NAME / package
    receipt = max(directory.glob("receipts/finished_*.json"))
    payload = read_json(receipt)
    key = next(k for k in b.HASH_KEYS if k in payload)
    assert name in payload[key], f"{name} is not in the {package} receipt hash table"
    payload[key][name] = b.sha256_path(directory / name)
    write_json(receipt, payload)


def edit_json(path: Path, edit: Callable[[Any], None]) -> None:
    payload = read_json(path)
    edit(payload)
    path.write_bytes(b.dump_json(payload))


def edit_csv(path: Path, edit: Callable[[list[dict[str, str]]], None]) -> None:
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"), newline="")))
    columns = list(rows[0])
    edit(rows)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(buffer.getvalue().encode("utf-8"))


def recompress(pdf: bytes, level: int = 1, change: bool = False) -> bytes:
    """Another zlib's output for the same PDF; ``change`` also alters the decoded content of the largest stream."""
    streams = b.r2.pdf_streams(pdf)
    biggest = max(streams, key=lambda s: len(s[4]))[0]
    parts, cursor = [], 0
    for obj, start, end, _, decoded in streams:
        text = decoded + b"\n% altered" if change and obj == biggest else decoded
        parts += [pdf[cursor:start], zlib.compress(text, level)]
        cursor = end
    return b"".join([*parts, pdf[cursor:]])


# --------------------------------------------------------------------------- the committed bundle


@needs_pinned_environment
def test_committed_bundle_passes_the_strict_check() -> None:
    assert b.check_bundle(BUNDLE, strict=True) == []


def test_committed_bundle_has_exactly_the_declared_files() -> None:
    assert {p.name for p in BUNDLE.iterdir()} == b.BUNDLE_FILES
    assert len(b.BUNDLE_FILES) == 14


def test_committed_lineage_names_a_clean_generator_revision() -> None:
    lineage = read_json(BUNDLE / "lineage.json")
    head = lineage["source_revision"]["head"]
    assert re.fullmatch(r"[0-9a-f]{40}", head)
    assert lineage["source_revision"]["generator_status"] == []
    assert lineage["generators"] == b.generator_hashes()
    b.verify_generator_snapshot(head, lineage["generators"])
    assert set(lineage) == b.LINEAGE_KEYS


def test_deterministic_files_carry_no_time_or_platform(pristine: Path) -> None:
    for name in (*b.CONTENT_NAMES, "lineage.json"):
        text = (BUNDLE / name).read_text(encoding="utf-8")
        assert not re.search(r"20\d\d-\d\d-\d\dT\d\d:", text), name
        for word in ("Windows", "Linux", "win32", "AMD", "Intel", "zlib"):
            assert word not in text.replace("zlib implementation", ""), (name, word)
    lineage = read_json(BUNDLE / "lineage.json")
    assert set(lineage["platform"]) == {"python_implementation", "operating_system_and_cpu"}
    assert lineage["platform"]["operating_system_and_cpu"] == b.PLATFORM_NOTE
    metadata = read_json(BUNDLE / "run_metadata.json")
    assert set(metadata) == b.METADATA_KEYS and "started_utc" in metadata


def test_frozen_directories_are_unchanged_from_the_base() -> None:
    design = contract.load_design_path(ROOT / b.DESIGN_RELPATH)
    assert b.r2.check_preservation(ROOT, design.base_sha, b.PRESERVED_PATHS) == []


# --------------------------------------------------------------------------- receipts and history


def test_receipts_show_exactly_the_expected_runs(verified: Verified) -> None:
    _, runs, _ = verified
    assert {p: [(r["run"], r["status"]) for r in items] for p, items in runs.items()} == {
        "heads": [(0, "failed"), (1, "success")],
        "native": [(0, "success")],
        "transfer": [(0, "success")],
        "prediction": [(0, "success")],
    }
    design_hashes = {p: [r["design_sha256"] for r in items] for p, items in runs.items()}
    assert design_hashes["heads"] == [b.FREEZE_DESIGN_SHA256, b.FROZEN_DESIGN_SHA256]
    for package in ("native", "transfer", "prediction"):
        assert design_hashes[package] == [b.FREEZE_DESIGN_SHA256]
    failed = runs["heads"][0]
    assert failed["failure"]["stage"] == "replay_5_8"
    assert failed["failure"]["receipt_sha256"] == b.FAILURE_RECEIPT_SHA256
    assert all(r["freeze_commit"] == "dbca6f1e26baef972a7d6bc6ac0cc381964da386" for items in runs.values() for r in items)


def test_history_check_passes_on_the_repository() -> None:
    inp = b.load_inputs()
    runs, problems = b.verify_receipts(inp)
    assert problems == []
    assert b.verify_history(inp, runs) == []


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("head_commit", "0" * 40, "commit"),
        ("src_tree", "0" * 40, "tree"),
        ("tools_tree", "0" * 40, "tree"),
        ("design_sha256", "0" * 64, "design"),
    ],
)
def test_history_check_rejects_a_receipt_that_disagrees_with_git(field: str, value: str, expected: str) -> None:
    inp = b.load_inputs()
    runs, _ = b.verify_receipts(inp)
    altered = copy.deepcopy(runs)
    altered["native"][0][field] = value
    problems = b.verify_history(inp, altered)
    assert problems and any(expected in p for p in problems), problems


def test_history_check_rejects_a_run_before_the_freeze() -> None:
    inp = b.load_inputs()
    runs, _ = b.verify_receipts(inp)
    altered = copy.deepcopy(runs)
    altered["native"][0]["head_commit"] = contract.resolve_commit(ROOT, inp.design.base_sha)
    assert b.verify_history(inp, altered)


@pytest.mark.parametrize(
    "mutation",
    [
        "delete_failure_receipt",
        "delete_finished_failed_run",
        "extra_started_receipt",
        "native_marked_failed",
        "design_pin_changed",
        "failure_receipt_changed",
        "package_changed",
    ],
)
def test_wrong_or_missing_receipts_are_reported(work: Path, mutation: str) -> None:
    heads = work / "paper/round3/heads/receipts"
    native = work / "paper/round3/native/receipts"
    if mutation == "delete_failure_receipt":
        (heads / "failed/failure_0000.json").unlink()
    elif mutation == "delete_finished_failed_run":
        (heads / "finished_0000.json").unlink()
    elif mutation == "extra_started_receipt":
        shutil.copy(native / "started_0000.json", native / "started_0001.json")
    elif mutation == "native_marked_failed":
        edit_json(native / "finished_0000.json", lambda p: p.update(status="failed"))
    elif mutation == "design_pin_changed":
        edit_json(native / "started_0000.json", lambda p: p["gate"].update(design_sha256="0" * 64))
    elif mutation == "failure_receipt_changed":
        edit_json(heads / "failed/failure_0000.json", lambda p: p.update(stage="replay_0_0"))
    else:
        edit_json(native / "started_0000.json", lambda p: p["gate"].update(package="heads"))
    _, problems = b.verify_receipts(b.load_inputs(work))
    assert problems, mutation


def test_an_unlisted_or_unhashed_output_is_reported(work: Path) -> None:
    (work / "paper/round3/native/extra.csv").write_text("a\n1\n", encoding="utf-8")
    _, problems = b.verify_receipts(b.load_inputs(work))
    assert any("extra.csv" in p for p in problems), problems


def test_a_missing_output_is_reported(work: Path) -> None:
    (work / "paper/round3/heads/head_effects.csv").unlink()
    _, problems = b.verify_receipts(b.load_inputs(work))
    assert any("head_effects.csv" in p for p in problems), problems


def test_an_output_changed_without_its_receipt_is_reported(work: Path) -> None:
    edit_json(work / "paper/round3/native/summary.json", lambda p: p["result"]["intervals"]["weak"].update(estimate=0.5))
    _, problems = b.verify_receipts(b.load_inputs(work))
    assert any("summary.json" in p for p in problems), problems


def test_a_changed_design_is_rejected_by_the_freeze_pin(work: Path) -> None:
    path = work / b.DESIGN_RELPATH
    path.write_bytes(path.read_bytes().replace(b"20261223", b"20261224", 1))
    with pytest.raises((b.Round3ReportError, contract.Round3Error)):
        b.load_inputs(work)


# --------------------------------------------------------------------------- independent recomputation


def test_headline_estimands_are_recomputed_and_match(verified: Verified) -> None:
    inp, _, comparator = verified
    assert comparator.problems == []
    assert comparator.count > 30000
    values = b.collect_values(inp)
    results = read_json(ROOT / "paper/round3/heads/results.json")
    assert values["heads/selected_head/effect"]["value"] == results["selected_head"]["effect"]
    # Largest observed differences are far below the declared tolerance.
    assert max(comparator.max_diff.values()) < 1e-5


# Edits of a stored aggregate or of a per-row array. The receipt hash is refreshed afterwards, so only the
# recomputation from the per-row outputs can notice.
TAMPERS: dict[str, tuple[str, str, Callable[[Path], None]]] = {
    "heads results effect": ("heads", "results.json", lambda p: edit_json(p, lambda d: d["selected_head"].update(effect=d["selected_head"]["effect"] + 0.001))),
    "heads results ci": ("heads", "results.json", lambda p: edit_json(p, lambda d: d["selected_head"].update(ci_low=0.0))),
    "heads contrast p": ("heads", "results.json", lambda p: edit_json(p, lambda d: d["specificity_contrasts"]["vs_other_143"].update(p_holm=0.5))),
    "heads head_effects csv": ("heads", "head_effects.csv", lambda p: edit_csv(p, lambda rows: rows[0].update(effect="0.3"))),
    "heads sequence_values array": ("heads", "sequence_values.csv", lambda p: edit_csv(p, lambda rows: rows[0].update(value="0.5"))),
    "heads null draws array": ("heads", "readout_null_draws.csv", lambda p: edit_csv(p, lambda rows: rows[3].update(selected_head="9.0"))),
    "native intervals csv": ("native", "intervals.csv", lambda p: edit_csv(p, lambda rows: rows[0].update(ci_low="0.1"))),
    "native summary": ("native", "summary.json", lambda p: edit_json(p, lambda d: d["result"]["intervals"]["strong"].update(estimate=0.1))),
    "native query array": ("native", "query_scores.csv", lambda p: edit_csv(p, lambda rows: rows[0].update(js_weak="0.9"))),
    "transfer metric csv": ("transfer", "prediction_metrics.csv", lambda p: edit_csv(p, lambda rows: rows[0].update(auroc_ci_high="0.99"))),
    "transfer prediction array": ("transfer", "prediction_test_predictions.csv", lambda p: edit_csv(p, lambda rows: rows[0].update(nt_residual="0.123"))),
    "prediction metrics csv": ("prediction", "test_metrics.csv", lambda p: edit_csv(p, lambda rows: rows[0].update(test_auroc="0.5"))),
    "prediction predictions array": ("prediction", "test_predictions.csv", lambda p: edit_csv(p, lambda rows: rows[0].update(**{"residual.elastic_net_selected": "0.9"}))),
}


@pytest.mark.parametrize("case", sorted(TAMPERS))
def test_altered_values_are_caught_even_with_refreshed_hashes(work: Path, case: str) -> None:
    package, name, tamper = TAMPERS[case]
    tamper(work / b.ROUND3_NAME / package / name)
    refresh_receipt(work, package, name)
    inp = b.load_inputs(work)
    _, problems = b.verify_receipts(inp)
    assert problems == [], "the refreshed receipt must make the hash check pass for this test to mean anything"
    comparator = b.Comparator()
    getattr(b, f"recompute_{package}")(inp, comparator)
    assert comparator.problems, f"{case}: the recomputation from the per-row outputs did not notice"


def test_build_refuses_tampered_saved_outputs_and_creates_nothing(work: Path, tmp_path: Path) -> None:
    package, name, tamper = TAMPERS["native summary"]
    tamper(work / b.ROUND3_NAME / package / name)
    refresh_receipt(work, package, name)
    out = tmp_path / "out"
    with pytest.raises(b.Round3ReportError, match="recomputation differs"):
        b.build_bundle(out, root=work, git_checks=False, head=HEAD)
    assert not out.exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".out")] == []


# --------------------------------------------------------------------------- values, claims, macros, tables


def test_values_are_copied_from_saved_files(verified: Verified) -> None:
    inp, _, _ = verified
    values = b.collect_values(inp)
    assert len(values) > 1000
    assert b.verify_value_sources(inp, values) == []
    altered = copy.deepcopy(values)
    altered["heads/selected_head/effect"]["value"] += 1e-9
    assert b.verify_value_sources(inp, altered)
    pointer = copy.deepcopy(values)
    pointer["heads/selected_head/effect"]["source"] = "paper/round3/heads/results.json#/selected_head/ci_low"
    assert b.verify_value_sources(inp, pointer)


def test_every_macro_and_claim_refers_to_a_registered_value(verified: Verified) -> None:
    inp, runs, _ = verified
    values = b.collect_values(inp)
    names = [name for name, _, _ in b.MACROS]
    assert len(names) == len(set(names))
    for name, identifier, kind in b.MACROS:
        assert identifier in values, name
        assert re.fullmatch(r"[A-Za-z]+", name), "macro names must be letters only"
        b.render_kind(values[identifier]["value"], kind)
    claims = b.build_claims(values, inp.design, runs)
    assert [c["id"] for c in claims] == list(b.CLAIM_ORDER)
    for claim in claims:
        assert set(claim["values"]) <= set(values)
        assert claim["evidence_class"] and claim["boundary"] and claim["statement"]
        if claim["package"] in b.PACKAGES:
            assert claim["boundary"] == inp.design.package(claim["package"])["claim_boundary"]


def test_macros_render_the_saved_headline_values() -> None:
    macros = (BUNDLE / "macros.tex").read_text(encoding="utf-8")
    results = read_json(ROOT / "paper/round3/heads/results.json")
    effect = results["selected_head"]["effect"]
    assert f"{{\\rIIIHeadsSelectedEffect}}{{{effect:.4f}}}" in macros
    summary = read_json(ROOT / "paper/round3/native/summary.json")
    strong = summary["result"]["intervals"]["strong_minus_archived_sham"]
    assert f"{{\\rIIINativeStrongMinusShamLow}}{{{strong['ci_low']:.3f}}}" in macros
    prediction = read_json(ROOT / "paper/round3/prediction/results.json")
    assert prediction["feature_sets"]["residual"]["elastic_net"]["selected_c"] == 0.1


def test_claims_and_macros_follow_the_saved_values_not_constants(verified: Verified) -> None:
    inp, runs, _ = verified
    content, _ = b.derive_content(inp, runs, 1)
    altered = copy.copy(inp)
    altered.files = dict(inp.files)
    altered._json = {}
    altered._csv = {}
    relpath = f"{b.ROUND3_NAME}/heads/results.json"
    document = json.loads(inp.files[relpath])
    document["selected_head"]["effect"] = 0.0123
    altered.files[relpath] = b.dump_json(document)
    other, _ = b.derive_content(altered, runs, 1)
    assert other["macros.tex"] != content["macros.tex"]
    assert b"0.0123" in other["macros.tex"] and b"0.0123" in other["claims.json"]
    assert b"0.0123" not in content["macros.tex"]


def test_claims_keep_the_declared_boundaries(verified: Verified) -> None:
    inp, runs, _ = verified
    claims = {c["id"]: c for c in b.build_claims(b.collect_values(inp), inp.design, runs)}
    assert "No biological randomization" in claims["heads.selected_effect"]["boundary"]
    assert "previously failed native gate remains closed" in claims["native.archived_scale"]["boundary"]
    assert "DNABERT-2-specific" in claims["transfer.representation"]["boundary"]
    assert "No new cohort" in claims["prediction.elastic_net"]["boundary"]
    # Wording follows the data: the elastic-net interval includes 0, the archived one does not.
    assert claims["prediction.elastic_net"]["flags"]["elastic_interval"] == "includes 0"
    assert claims["prediction.convergence"]["flags"]["unconverged_fits"] == 1
    assert claims["native.dose_ordering"]["flags"]["verdict"].startswith("consistent")
    assert claims["heads.contrasts"]["flags"]["all_other_interval"] == "lies above 0"


def test_tables_and_figure_environments_are_well_formed() -> None:
    tables = (BUNDLE / "tables.tex").read_text(encoding="utf-8")
    figures = (BUNDLE / "figures.tex").read_text(encoding="utf-8")
    labels = re.findall(r"\\label\{([^}]+)\}", tables + figures)
    assert len(labels) == len(set(labels))
    assert len(re.findall(r"\\begin\{table\}", tables)) == len(re.findall(r"\\end\{table\}", tables)) == 9
    assert {label for label in labels if label.startswith("tab:r3-")} == {
        "tab:r3-heads-effect", "tab:r3-heads-rank", "tab:r3-heads-contrasts", "tab:r3-heads-null",
        "tab:r3-native-floor", "tab:r3-native-ablation", "tab:r3-tokenizer", "tab:r3-nt-prediction", "tab:r3-elastic-net",
    }
    assert {label for label in labels if label.startswith("fig:r3-")} == {
        "fig:r3-heads", "fig:r3-native", "fig:r3-tokenizer", "fig:r3-auroc",
    }
    for name in b.PDF_NAMES:
        assert f"{b.TEX_FIGURE_DIR}/{name}" in figures
    for column in re.findall(r"\\begin\{tabular\}\{([^}]+)\}", tables):
        assert column
    macros_used = set(re.findall(r"\\rIII[A-Za-z]+", figures))
    defined = set(re.findall(r"\\providecommand\{(\\rIII[A-Za-z]+)\}", (BUNDLE / "macros.tex").read_text(encoding="utf-8")))
    assert macros_used <= defined


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is not installed")
def test_tex_compiles(tmp_path: Path) -> None:  # pragma: no cover - only where TeX is installed
    for name in (*b.TEX_NAMES, *b.PDF_NAMES):
        target = tmp_path / b.TEX_FIGURE_DIR / name if name.endswith(".pdf") else tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(BUNDLE / name, target)
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\usepackage{booktabs,graphicx}\\input{macros.tex}\\begin{document}"
        "\\input{tables.tex}\\input{figures.tex}\\end{document}\n", encoding="utf-8")
    result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout[-2000:]


# --------------------------------------------------------------------------- figures and plotted coordinates


def test_figure_data_is_derived_from_saved_outputs(verified: Verified) -> None:
    inp, _, _ = verified
    for name in b.FIGURES:
        raw = b.csv_bytes(b.FIGURE_COLUMNS, b.FIGURE_ROWS[name](inp))
        assert raw == (BUNDLE / f"{name}_data.csv").read_bytes(), name
        rows = b.read_figure_csv(raw)
        assert rows and all(set(r) == set(b.FIGURE_COLUMNS) for r in rows)
    heads = b.read_figure_csv((BUNDLE / "fig_heads_data.csv").read_bytes())
    cells = [r for r in heads if r["panel"] == "heatmap"]
    assert len(cells) == 144
    assert [(int(r["y"]), int(r["x"])) for r in cells if r["flag"] == "selected"] == [b.SELECTED_HEAD]
    saved = {(int(r["layer"]), int(r["head"])): float(r["effect"]) for r in inp.csv("paper/round3/heads/head_effects.csv")}
    assert all(float(r["value"]) == saved[(int(r["y"]), int(r["x"]))] for r in cells)


@pytest.mark.parametrize("name", b.FIGURES)
def test_drawn_coordinates_match_the_data_files(name: str) -> None:
    rows = b.read_figure_csv((BUNDLE / f"{name}_data.csv").read_bytes())
    assert b.figure_problems(name, rows) == []


def perturbed(monkeypatch: pytest.MonkeyPatch, change: Callable[[Any], None]) -> None:
    original = b.build_figure

    def build(name: str, rows: Any) -> Any:
        figure = original(name, rows)
        change(figure)
        return figure

    monkeypatch.setattr(b, "build_figure", build)


def test_a_moved_selected_head_box_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    def move(figure: Any) -> None:
        box = next(p for p in figure.axes[0].patches if (p.get_gid() or "").startswith("selected|"))
        box.set_x(box.get_x() + 1)

    perturbed(monkeypatch, move)
    rows = b.read_figure_csv((BUNDLE / "fig_heads_data.csv").read_bytes())
    assert any("selected-head box" in p for p in b.figure_problems("fig_heads", rows))


def test_a_shifted_curve_or_interval_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    def shift(figure: Any) -> None:
        line = next(a for a in figure.axes[0].lines if a.get_gid() == "ecdf|weak")
        line.set_ydata(line.get_ydata() * 0.5)
        interval = next(a for a in figure.axes[1].collections if (a.get_gid() or "").startswith("interval|forest|strong_minus_weak"))
        interval.set_segments([[(0.0, 2.0), (0.1, 2.0)]])

    perturbed(monkeypatch, shift)
    rows = b.read_figure_csv((BUNDLE / "fig_native_data.csv").read_bytes())
    problems = b.figure_problems("fig_native", rows)
    assert any("ECDF of weak" in p for p in problems) and any("strong_minus_weak" in p for p in problems)


def test_a_misplaced_tokenizer_bar_or_forest_point_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    def shift(figure: Any) -> None:
        bar = next(p for p in figure.axes[0].patches if (p.get_gid() or "").startswith("stack|"))
        bar.set_width(bar.get_width() * 0.5)

    perturbed(monkeypatch, shift)
    rows = b.read_figure_csv((BUNDLE / "fig_tokenizer_data.csv").read_bytes())
    assert any("differs from the data file" in p for p in b.figure_problems("fig_tokenizer", rows))

    def move_point(figure: Any) -> None:
        point = next(a for a in figure.axes[0].lines if (a.get_gid() or "").startswith("point|classifiers|"))
        point.set_xdata([0.0])

    monkeypatch.undo()
    perturbed(monkeypatch, move_point)
    rows = b.read_figure_csv((BUNDLE / "fig_auroc_data.csv").read_bytes())
    assert any("point classifiers" in p for p in b.figure_problems("fig_auroc", rows))


def test_a_data_file_with_a_changed_coordinate_is_not_the_saved_output(work: Path, verified: Verified) -> None:
    bundle = bundle_of(work)
    edit_csv(bundle / "fig_native_data.csv", lambda rows: rows[-1].update(value="0.0", x="0.0"))
    refresh_lineage(bundle)
    problems = problems_of(work, verified)
    assert any("fig_native_data.csv differs from its derivation" in p for p in problems), problems


# --------------------------------------------------------------------------- bundle tampering


def test_untouched_copy_passes(work: Path, verified: Verified) -> None:
    assert problems_of(work, verified) == []


@pytest.mark.parametrize("name", [*b.CONTENT_NAMES])
def test_altered_content_is_caught_even_with_refreshed_lineage(work: Path, verified: Verified, name: str) -> None:
    bundle = bundle_of(work)
    raw = (bundle / name).read_bytes()
    marker, replacement = {
        "macros.tex": (b"0.0157", b"0.9999"), "tables.tex": (b"0.0157", b"0.9999"), "figures.tex": (b"fig_heads", b"fig_other"),
    }.get(name, (b"0", b"7"))
    assert marker in raw
    (bundle / name).write_bytes(raw.replace(marker, replacement, 1))
    refresh_lineage(bundle)
    problems = problems_of(work, verified)
    assert any(f"{name} differs from its derivation" in p for p in problems), problems


def test_altered_content_is_caught_by_the_lineage_hash(work: Path, verified: Verified) -> None:
    bundle = bundle_of(work)
    path = bundle / "tables.tex"
    path.write_bytes(path.read_bytes() + b"% extra\n")
    problems = problems_of(work, verified)
    assert any("tables.tex differs from its derivation" in p for p in problems)
    assert any("hash mismatch for artifact tables.tex" in p for p in problems)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p.update(extra=1),
        lambda p: p["inputs"].update({"paper/round3/native/summary.json": "0" * 64}),
        lambda p: p["generators"].update({"tools/build_round3.py": "0" * 64}),
        lambda p: p["runs"]["heads"].pop(),
        lambda p: p["recompute"].update(comparisons=1),
        lambda p: p["design"].update(sha256="0" * 64),
        lambda p: p["canonical_commands"].pop(),
        lambda p: p["source_revision"].update(head="not-a-revision"),
        lambda p: p["source_revision"].update(generator_status=[" M tools/build_round3.py"]),
        lambda p: p["package_versions"].update(numpy=""),
        lambda p: p["platform"].update(operating_system_and_cpu="Windows 10, AMD64"),
        lambda p: p["pdf_check"].update(default="checked"),
        lambda p: p["pdf_check"]["content_sha256"].update({"fig_heads.pdf": "0" * 64}),
        lambda p: p["numerical_tolerance"].update(rel_tol=1.0),
        lambda p: p.update(scope="Round 3 replicates everything."),
    ],
    ids=[
        "extra key", "input hash", "generator hash", "run record", "recompute count", "design pin", "commands",
        "source revision", "dirty generators", "versions", "platform", "pdf_check text", "pdf digest", "tolerance", "scope",
    ],
)
def test_lineage_must_agree_with_the_verified_state(work: Path, verified: Verified, mutation: Callable[[Any], None]) -> None:
    edit_json(bundle_of(work) / "lineage.json", mutation)
    assert problems_of(work, verified), "an altered lineage was accepted"


def test_files_missing_or_unexpected_in_the_bundle_are_reported(work: Path, verified: Verified) -> None:
    bundle = bundle_of(work)
    (bundle / "extra.txt").write_text("x", encoding="utf-8")
    assert any("unexpected" in p for p in problems_of(work, verified))
    (bundle / "extra.txt").unlink()
    (bundle / "fig_auroc.pdf").unlink()
    assert any("missing" in p for p in problems_of(work, verified))


def test_run_metadata_is_presence_only(work: Path, verified: Verified) -> None:
    path = bundle_of(work) / "run_metadata.json"
    edit_json(path, lambda p: p.update(started_utc="2001-01-01T00:00:00+00:00", duration_seconds={"total": 1e9}))
    assert problems_of(work, verified) == []
    edit_json(path, lambda p: p.pop("environment"))
    assert problems_of(work, verified)
    edit_json(path, lambda p: p.update(environment={"system": "x"}, head_revision="b" * 40))
    assert problems_of(work, verified)


def test_a_pdf_that_does_not_match_its_recorded_hashes_is_reported(work: Path, verified: Verified) -> None:
    bundle = bundle_of(work)
    (bundle / "fig_heads.pdf").write_bytes((bundle / "fig_native.pdf").read_bytes())
    problems = problems_of(work, verified)
    assert any("fig_heads.pdf decoded content differs" in p for p in problems)
    assert any("run_metadata.json" in p for p in problems)
    (bundle / "fig_heads.pdf").write_bytes((bundle / "fig_heads.pdf").read_bytes()[:-20])
    assert any("not a complete PDF" in p for p in problems_of(work, verified))


@needs_pinned_environment
def test_recompressed_pdfs_pass_by_decoded_content_but_changed_content_does_not(work: Path, verified: Verified) -> None:
    bundle = bundle_of(work)
    for name in b.PDF_NAMES:
        original = (bundle / name).read_bytes()
        again = recompress(original, 1)
        assert again != original and r2.pdf_content_sha256(again) == r2.pdf_content_sha256(original)
        (bundle / name).write_bytes(again)
    metadata = read_json(bundle / "run_metadata.json")
    metadata["pdf_sha256"] = {name: b.sha256_path(bundle / name) for name in b.PDF_NAMES}
    write_json(bundle / "run_metadata.json", metadata)
    assert problems_of(work, verified) == []
    assert problems_of(work, verified, strict=True) == []
    # Altered decoded content: caught by the digest in the lineage ...
    (bundle / "fig_native.pdf").write_bytes(recompress((bundle / "fig_native.pdf").read_bytes(), 6, change=True))
    assert any("decoded content differs" in p for p in problems_of(work, verified))
    # ... and, when a forger refreshes every recorded hash, by the strict regeneration.
    refresh_lineage(bundle)
    assert problems_of(work, verified) == []
    assert any("strict: fig_native.pdf decoded content differs" in p for p in problems_of(work, verified, strict=True))


def test_strict_needs_the_pinned_package_versions(work: Path, verified: Verified) -> None:
    edit_json(bundle_of(work) / "lineage.json", lambda p: p["package_versions"].update(numpy="0.0.1"))
    problems = problems_of(work, verified, strict=True)
    assert any("pinned package versions" in p for p in problems), problems
    # The default route does not insist on the versions (they are compared in lineage only when strict).
    default = problems_of(work, verified)
    assert not any("pinned package versions" in p for p in default)


@needs_pinned_environment
def test_strict_regeneration_compares_each_pdf(work: Path, verified: Verified, monkeypatch: pytest.MonkeyPatch) -> None:
    real = b.render_pdf
    monkeypatch.setattr(b, "render_pdf", lambda name, rows: recompress(real(name, rows), 6, change=True))
    problems = problems_of(work, verified, strict=True)
    assert [p for p in problems if p.startswith("strict:")] == [
        f"strict: {name}.pdf decoded content differs from deterministic regeneration" for name in b.FIGURES
    ], problems


# --------------------------------------------------------------------------- build


@needs_pinned_environment
def test_build_reproduces_the_committed_deterministic_files(work: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    lineage = read_json(BUNDLE / "lineage.json")
    head = {"head": lineage["source_revision"]["head"], "generator_status": []}
    b.build_bundle(out, root=work, git_checks=False, head=head)
    assert {p.name for p in out.iterdir()} == b.BUNDLE_FILES
    for name in (*b.CONTENT_NAMES, "lineage.json"):
        assert (out / name).read_bytes() == (BUNDLE / name).read_bytes(), name
    for name in b.PDF_NAMES:
        assert r2.pdf_content_sha256((out / name).read_bytes()) == r2.pdf_content_sha256((BUNDLE / name).read_bytes())
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out")]
    assert b.check_bundle(out, root=work, git_checks=False, snapshot=False) == []


def test_build_refuses_to_overwrite(work: Path, tmp_path: Path, verified: Verified,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    skip_verification(monkeypatch, verified)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(b.Round3ReportError, match="refusing to overwrite"):
        b.build_bundle(out, root=work, git_checks=False, head=HEAD)
    assert (out / "keep.txt").read_text(encoding="utf-8") == "mine"
    with pytest.raises(b.Round3ReportError, match="parent directory"):
        b.build_bundle(tmp_path / "missing" / "out", root=work, git_checks=False, head=HEAD)


def skip_verification(monkeypatch: pytest.MonkeyPatch, verified: Verified) -> None:
    """These tests are about publication, not about the verification, which other tests run in full."""
    _, runs, comparator = verified
    monkeypatch.setattr(b, "verify_inputs", lambda inp, git_checks: (runs, comparator))


def test_failed_build_leaves_no_staging_and_no_output(work: Path, tmp_path: Path, verified: Verified,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    skip_verification(monkeypatch, verified)

    def explode(name: str, rows: Any) -> bytes:
        raise b.Round3ReportError("synthetic failure")

    monkeypatch.setattr(b, "render_pdf", explode)
    out = tmp_path / "out"
    with pytest.raises(b.Round3ReportError, match="synthetic"):
        b.build_bundle(out, root=work, git_checks=False, head=HEAD)
    assert not out.exists()
    assert list(tmp_path.glob(".out*")) == []


def test_staged_bundle_that_fails_its_check_is_not_published(work: Path, tmp_path: Path, verified: Verified,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    skip_verification(monkeypatch, verified)
    monkeypatch.setattr(b, "figure_problems", lambda name, rows: [f"{name}: forced"] if name == "fig_auroc" else [])
    out = tmp_path / "out"
    with pytest.raises(b.Round3ReportError, match="figure check failed"):
        b.build_bundle(out, root=work, git_checks=False, head=HEAD)
    assert not out.exists() and list(tmp_path.glob(".out*")) == []


def test_publishing_requires_a_clean_committed_generator_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    real = subprocess.check_output

    def dirty(command: list[str], *args: Any, **kwargs: Any) -> str:
        if command[:2] == ["git", "status"]:
            return " M tools/build_round3.py\n"
        return real(command, *args, **kwargs)  # type: ignore[no-any-return]

    monkeypatch.setattr(b.subprocess, "check_output", dirty)
    with pytest.raises(b.Round3ReportError, match="clean committed generator snapshot"):
        b.generator_revision(b.generator_hashes())


# --------------------------------------------------------------------------- command line


def test_cli_check_passes_and_fails(work: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert b.main(["check"]) == 0
    assert "round3 check passed" in capsys.readouterr().out
    broken = tmp_path / "broken"
    shutil.copytree(BUNDLE, broken)
    (broken / "macros.tex").write_bytes((broken / "macros.tex").read_bytes() + b"% tamper\n")
    assert b.main(["check", "--bundle", str(broken)]) == 1
    assert "round3 check FAILED" in capsys.readouterr().err
    assert b.main(["check", "--bundle", str(tmp_path / "absent")]) == 1


def test_cli_build_refuses_an_existing_destination(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tmp_path.joinpath("exists").mkdir()
    assert b.main(["build", "--out", str(tmp_path / "exists")]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err


def test_builder_is_wired_into_the_runner_and_workflows() -> None:
    from tools import reproduce_cpu

    assert "tools/build_round3.py" in reproduce_cpu.NEW_MODULES
    assert ["tools/build_round3.py", "check"] in [c[1:] for _, c in reproduce_cpu.STEPS]
    cpu = (ROOT / ".github/workflows/cpu.yml").read_text(encoding="utf-8")
    assert "python tools/build_round3.py check" in cpu and "fetch-depth: 0" in cpu
    strict = (ROOT / ".github/workflows/linux-strict-regen.yml").read_text(encoding="utf-8")
    assert "paper/round3/report" in strict


def test_generators_and_inputs_are_frozen_pins() -> None:
    assert contract.design_sha256((ROOT / b.DESIGN_RELPATH).read_bytes()) == b.FROZEN_DESIGN_SHA256
    assert set(b.GENERATORS) == {
        "src/round3_contract.py", "tools/build_round2.py", "tools/build_round3.py", "tools/build_sensitivity.py",
    }
    assert b.r2.sha256_path(ROOT / "paper/round3/heads/earlier_replay_diagnostic.md") == b.EXTRA_OUTPUTS["heads"]["earlier_replay_diagnostic.md"]


def iter_tex_numbers(text: str) -> Iterator[str]:
    yield from re.findall(r"\d+\.\d+", text)


def test_table_numbers_come_from_the_saved_files(verified: Verified) -> None:
    """Every decimal printed in the tables is a rounding of a number found in a saved output or the value registry."""
    inp, _, _ = verified
    tables = (BUNDLE / "tables.tex").read_text(encoding="utf-8")
    saved = [float(x) for x in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", b"\n".join(inp.files.values()).decode("utf-8", "ignore"))]
    rounded = {(round(abs(x), d), d) for x in saved for d in (1, 2, 3, 4)}
    missing = []
    printed = re.sub(r"\\label\{[^}]*\}|\\caption\{[^}]*\}|\\footnotesize[^\n]*|\d\.\d+\\times10\^\{-?\d+\}", "", tables)
    for text in iter_tex_numbers(printed):
        digits = len(text.split(".")[1])
        if digits in (1, 2, 3, 4) and (round(float(text), digits), digits) not in rounded:
            missing.append(text)
    assert missing == []

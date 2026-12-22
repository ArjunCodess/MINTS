import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import build_round2 as report


@pytest.fixture(scope="module")
def design() -> report.Design:
    return report.load_design(report.DESIGN_PATH.read_bytes())


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    return shutil.copytree(report.BUNDLE_DIR, tmp_path / "round2")


def test_design_hash_rejects_even_equivalent_json(design: report.Design) -> None:
    assert design.sha256 == report.FROZEN_DESIGN_SHA256
    with pytest.raises(report.Round2Error, match="differs from the pinned"):
        report.load_design(design.raw + b"\n")


def test_build_refuses_existing_destination(tmp_path: Path) -> None:
    existing = tmp_path / "round2"
    existing.mkdir()
    sentinel = existing / "keep"
    sentinel.write_bytes(b"original")
    with pytest.raises(report.Round2Error, match="refusing to overwrite"):
        report.build_bundle(existing)
    assert list(tmp_path.iterdir()) == [existing]
    assert sentinel.read_bytes() == b"original"


def test_build_cleans_staging_after_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(staging: Path, *args: object, **kwargs: object) -> None:
        (staging / "partial").write_bytes(b"incomplete report")
        raise OSError("simulated write failure")

    monkeypatch.setattr(report, "write_bundle", fail)
    with pytest.raises(OSError, match="simulated write failure"):
        report.build_bundle(tmp_path / "round2", verify_preservation=False)
    assert list(tmp_path.iterdir()) == []


def test_publish_cannot_replace_a_racing_empty_directory(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    out = tmp_path / "round2"
    staging.mkdir()
    (staging / "report").write_bytes(b"checked")
    out.mkdir()
    with pytest.raises(FileExistsError):
        report.publish_staging(staging, out)
    assert list(out.iterdir()) == []
    assert (staging / "report").read_bytes() == b"checked"


@pytest.mark.parametrize(
    ("path", "accept_crlf"),
    [
        ("results/archived.csv", False),
        ("results/patching/promoter_tata_dnabert_activation_patching.csv", True),
    ],
)
def test_preservation_checks_raw_bytes_even_when_git_diff_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, accept_crlf: bool
) -> None:
    saved = b"case,score\n1,0.2\n"
    working = tmp_path / path
    working.parent.mkdir(parents=True)
    working.write_bytes(saved)
    blob = f"blob {len(saved)}\0".encode("ascii") + saved
    digest = hashlib.sha1(blob, usedforsecurity=False).hexdigest()

    def git(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        output = {
            "ls-tree": f"100644 blob {digest}\t{path}\0",
            "ls-files": f"i/lf    w/crlf   attr/                  \t{path}\0" if "--eol" in args else "",
        }
        return subprocess.CompletedProcess(args, 0, stdout=output.get(args[3], ""), stderr="")

    monkeypatch.setattr(report.subprocess, "run", git)
    monkeypatch.setattr(report, "os", SimpleNamespace(name="nt"))
    assert report.check_preservation(tmp_path, "base") == []
    working.write_bytes(saved.replace(b"\n", b"\r\n"))
    expected = [] if accept_crlf else [f"frozen path bytes differ from base: {path}"]
    assert report.check_preservation(tmp_path, "base") == expected


@pytest.mark.artifact
@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("unknown_commit", "does not resolve to a commit"),
        ("commit_without_generator", "has no blob"),
        ("dirty_status", "must record a clean committed generator revision"),
    ],
)
def test_stored_verification_checks_generator_revision(bundle: Path, mutation: str, expected: str) -> None:
    lineage_path = bundle / report.LINEAGE_NAME
    metadata_path = bundle / report.METADATA_NAME
    lineage = report.parse_json(lineage_path.read_bytes(), lineage_path.name)
    metadata = report.parse_json(metadata_path.read_bytes(), metadata_path.name)
    source = lineage["source_revision"]
    if mutation == "dirty_status":
        source["generator_status"] = [f"ZZ {report.GENERATORS[0]}"]
    else:
        source["head"] = "0" * 40 if mutation == "unknown_commit" else source["base_sha"]
        metadata["head_revision"] = source["head"]
    lineage_path.write_bytes(report.dump_json(lineage))
    metadata_path.write_bytes(report.dump_json(metadata))
    assert any(expected in problem for problem in report.check_bundle(bundle, mode="stored"))


@pytest.mark.artifact
@pytest.mark.parametrize(
    ("column", "replacement", "error"),
    [
        ("cohort", "other", "cohort differs from membership"),
        ("reference_motif", "False", "reference_motif contradicts"),
        ("trinucleotide_candidates", "-1", "expected a nonnegative integer"),
        ("variant_id", "unjoined-id", "diagnostic case IDs differ"),
    ],
)
def test_join_checks_survive_refreshed_execution_digest(
    tmp_path: Path, design: report.Design, column: str, replacement: str, error: str
) -> None:
    archive = report.load_archive(report.ROOT, design)
    for name in archive.input_sha256:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(report.ROOT / name, target)

    cases = tmp_path / design.adapter["inputs"]["diagnostic_cases"]["path"]
    chosen = archive.rows[0]["variant_id"]
    with cases.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        records = list(reader)
    next(row for row in records if row["variant_id"] == chosen)[column] = replacement
    with cases.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or [], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    execution = cases.with_name("execution.json")
    receipt = json.loads(execution.read_text(encoding="utf-8"))
    receipt["artifacts"][cases.name] = report.sha256_path(cases)
    execution.write_bytes(report.dump_json(receipt))
    with pytest.raises(report.Round2Error, match=error):
        report.load_archive(tmp_path, design)


@pytest.mark.artifact
@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("estimate", "benchmark_smoke.json.rows[0].bias"),
        ("profile", "benchmark profile"),
        ("encoding", "strict: benchmark_smoke.json differs"),
        ("layout_id", "layout identity"),
        ("cluster_size", "sizes differ"),
        ("draw_count", "draw counts"),
        ("target", "target is not delta"),
        ("schema", "lacks the schema version"),
        ("calibration_flag", "calibration diagnostic"),
    ],
)
def test_report_checks_survive_refreshed_artifact_digest(
    bundle: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, expected: str
) -> None:
    path = bundle / ("benchmark.json" if mutation == "calibration_flag" else "benchmark_smoke.json")
    stored = report.parse_json(path.read_bytes(), path.name)
    if mutation == "estimate":
        stored["rows"][0]["bias"] += 0.01
    elif mutation == "profile":
        stored["profile"] = "full"
    elif mutation == "layout_id":
        stored["layouts"][0]["id"] = False
    elif mutation == "cluster_size":
        stored["layouts"][0]["sizes"][0] = True
    elif mutation == "draw_count":
        stored["rows"][0]["sign_flip_draws"] = False
    elif mutation == "target":
        stored["rows"][0]["target"] = False
    elif mutation == "schema":
        stored["schema_version"] = True
    elif mutation == "calibration_flag":
        calibration = stored["diagnostics"]["normal_t_calibration"]
        assert calibration["coverage_pass"] is True
        calibration["coverage_pass"] = 1
    path.write_bytes(report.dump_json(stored) + (b"\n" if mutation == "encoding" else b""))
    lineage_path = bundle / report.LINEAGE_NAME
    lineage = report.parse_json(lineage_path.read_bytes(), lineage_path.name)
    lineage["artifacts"][path.name] = report.sha256_path(path)
    lineage_path.write_bytes(report.dump_json(lineage))
    mode = "stored" if mutation == "calibration_flag" else "smoke"
    if mutation == "encoding":
        # Reuse the checked full grid here so this test exercises strict encoding without a full simulation.
        original = report.make_benchmark_report

        def benchmark(
            engines: report.Engines, design: report.Design, archive: report.Archive, profile: str
        ) -> dict:
            if profile == "full":
                return report.parse_json((report.BUNDLE_DIR / "benchmark.json").read_bytes(), "benchmark.json")
            return original(engines, design, archive, profile)

        monkeypatch.setattr(report, "make_benchmark_report", benchmark)
        monkeypatch.setattr(report, "platform_record", lambda: lineage["platform"])
        monkeypatch.setattr(report, "package_versions", lambda: lineage["package_versions"])
        mode = "strict"
    assert any(expected in problem for problem in report.check_bundle(bundle, mode=mode))


@pytest.mark.artifact
def test_smoke_is_read_only_and_platform_neutral(bundle: Path) -> None:
    lineage_path = bundle / report.LINEAGE_NAME
    lineage = report.parse_json(lineage_path.read_bytes(), lineage_path.name)
    lineage["platform"]["system"] = "another publication platform"
    lineage_path.write_bytes(report.dump_json(lineage))
    before = {path.name: path.read_bytes() for path in bundle.iterdir()}
    assert report.check_bundle(bundle) == []
    assert {path.name: path.read_bytes() for path in bundle.iterdir()} == before


@pytest.mark.artifact
def test_figure_distinguishes_stress_axes_and_rejects_artist_mismatch(
    design: report.Design, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = report.read_figure_csv((report.BUNDLE_DIR / "figure_data.csv").read_bytes())
    synthetic = [row for row in rows if row["panel"] == "synthetic"]
    assert {(row["layout_stress"], row["regime_stress"]) for row in synthetic} == {
        ("false", "false"), ("false", "true"), ("true", "false"), ("true", "true")
    }
    assert report.figure_problems(rows, design) == []
    original = report.build_figure

    def wrong_limits(plot_rows: list[dict[str, str]], plot_design: report.Design):
        figure = original(plot_rows, plot_design)
        figure.axes[2].set_ylim(0.0, 0.05)
        return figure

    monkeypatch.setattr(report, "build_figure", wrong_limits)
    assert any("interval outside the axis limits" in problem for problem in report.figure_problems(rows, design))

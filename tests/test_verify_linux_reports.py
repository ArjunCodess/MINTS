import json
import shutil
import sys
import zlib
from collections.abc import Sequence
from pathlib import Path

import pytest

from tools import verify_linux_reports as v

ROOT = Path(__file__).resolve().parents[1]
COMMITTED_PDFS = [
    ROOT / "paper/sensitivity/sensitivity.pdf",
    ROOT / "paper/round2/round2.pdf",
    *sorted((ROOT / "paper/round3/report").glob("fig_*.pdf")),
]


def dumps(payload: object) -> bytes:
    return (json.dumps(payload, indent=2) + "\n").encode()


def test_identical_and_line_endings() -> None:
    assert v.classify("round2.tex", b"a\nb\n", b"a\nb\n") == (v.IDENTICAL, [])
    category, details = v.classify("round2.tex", b"a\nb\n", b"a\r\nb\r\n")
    assert category == v.LINE_ENDINGS
    assert "(0, 2) -> (2, 0)" in details[-1]


def test_text_difference_reports_first_changed_line() -> None:
    category, details = v.classify("round2.tex", b"same\nold\n", b"same\nnew\n")
    assert category == v.TEXT
    assert "first changed line 2: b'old' -> b'new'" in details


def test_json_key_order_and_tolerated_float() -> None:
    category, details = v.classify("support.json", dumps({"a": 1, "b": 0.1}), dumps({"b": 0.1, "a": 1}))
    assert category == v.ORDER_OR_FLOAT
    assert any("key order" in d for d in details)
    category, _ = v.classify("support.json", dumps({"x": 1.0}), dumps({"x": 1.0 + 1e-12}))
    assert category == v.ORDER_OR_FLOAT


def test_json_value_type_and_reorder_are_hard_differences() -> None:
    assert v.classify("support.json", dumps({"x": 1.0}), dumps({"x": 1.1}))[0] == v.VALUES
    assert v.classify("support.json", dumps({"x": 1}), dumps({"x": 1.0}))[0] == v.VALUES
    category, details = v.classify("support.json", dumps({"x": [1, 2]}), dumps({"x": [2, 1]}))
    assert category == v.VALUES
    assert any("reordered" in d for d in details)


def test_json_serialization_only() -> None:
    category, _ = v.classify("support.json", b'{"x": 1.0}\n', b'{"x":1.0}\n')
    assert category == v.SERIALIZATION


def test_lineage_pdf_file_hash_is_classified_separately() -> None:
    stored = {"outputs": {"paper/sensitivity/sensitivity.pdf": "aa", "paper/sensitivity/sensitivity.json": "cc"}}
    fresh = json.loads(json.dumps(stored))
    fresh["outputs"]["paper/sensitivity/sensitivity.pdf"] = "bb"
    assert v.classify("lineage.json", dumps(stored), dumps(fresh))[0] == v.LINEAGE_PDF_HASH
    fresh["outputs"]["paper/sensitivity/sensitivity.json"] = "dd"
    assert v.classify("lineage.json", dumps(stored), dumps(fresh))[0] == v.VALUES
    # The same field change outside lineage.json is a value difference.
    assert v.classify("support.json", dumps(stored), dumps(fresh))[0] == v.VALUES


def test_environment_fields_in_lineage_are_value_differences() -> None:
    """The Round 2 receipt holds no OS or zlib fact, so any such change in lineage.json is a real failure."""
    stored = {"platform": {"python_implementation": "CPython"}, "package_versions": {"numpy": "2.4.4"}}
    for path, value in ((("platform", "python_implementation"), "PyPy"), (("package_versions", "numpy"), "2.4.5")):
        fresh = json.loads(json.dumps(stored))
        fresh[path[0]][path[1]] = value
        assert v.classify("lineage.json", dumps(stored), dumps(fresh))[0] == v.VALUES


@pytest.mark.parametrize(
    ("bundle", "result", "passed"),
    [
        (v.ROUND2, {"round2.pdf": v.PDF_RECOMPRESSED, "lineage.json": v.IDENTICAL}, True),
        (v.ROUND2, {"round2.pdf": v.PDF_RECOMPRESSED, "lineage.json": v.LINEAGE_PDF_HASH}, False),
        (v.ROUND2, {"round2.pdf": v.PDF_CONTENT, "lineage.json": v.IDENTICAL}, False),
        (v.ROUND3, {"fig_heads.pdf": v.PDF_RECOMPRESSED, "fig_auroc.pdf": v.IDENTICAL, "lineage.json": v.IDENTICAL}, True),
        # The Round 3 lineage records decoded-content digests only, so a changed lineage is never a PDF hash move.
        (v.ROUND3, {"fig_heads.pdf": v.PDF_RECOMPRESSED, "lineage.json": v.LINEAGE_PDF_HASH}, False),
        (v.ROUND3, {"fig_heads.pdf": v.PDF_CONTENT, "lineage.json": v.IDENTICAL}, False),
        (v.ROUND3, {"claims.json": v.ORDER_OR_FLOAT, "lineage.json": v.IDENTICAL}, False),
        (v.SENSITIVITY, {"sensitivity.pdf": v.PDF_RECOMPRESSED, "lineage.json": v.LINEAGE_PDF_HASH}, True),
        (v.SENSITIVITY, {"sensitivity.pdf": v.PDF_CONTENT, "lineage.json": v.LINEAGE_PDF_HASH}, False),
        (v.SENSITIVITY, {"sensitivity.pdf": v.IDENTICAL, "lineage.json": v.VALUES}, False),
        (v.SENSITIVITY, {"sensitivity.pdf": v.IDENTICAL, "sensitivity.tex": v.LINE_ENDINGS}, False),
    ],
)
def test_bundle_pass_rules(bundle: str, result: dict[str, str], passed: bool) -> None:
    assert v.bundle_passed(bundle, result) is passed


def test_csv_float_tolerance_and_row_order() -> None:
    header = b"panel,series,value\n"
    old = header + b"a,s,0.5\nb,s,1.0\n"
    assert v.classify("figure_data.csv", old, header + b"a,s,0.50000000000001\nb,s,1.0\n")[0] == v.ORDER_OR_FLOAT
    assert v.classify("figure_data.csv", old, header + b"a,s,0.6\nb,s,1.0\n")[0] == v.VALUES
    category, details = v.classify("figure_data.csv", old, header + b"b,s,1.0\na,s,0.5\n")
    assert category == v.VALUES
    assert any("reordered" in d for d in details)


def synthetic_pdf(contents: Sequence[bytes], level: int) -> bytes:
    """A minimal Matplotlib-shaped PDF: indirect and direct stream lengths, a multi-line stream dictionary (as
    Matplotlib writes for Form XObjects and patterns), xref and startxref."""
    out = [b"%PDF-1.4\n"]
    for number, content in enumerate(contents, 1):
        body = zlib.compress(content, level)
        out.append(b"%d 0 obj\n<< /Length %d 0 R /Filter /FlateDecode >>\nstream\n" % (number, 100 + number))
        out.append(body + b"\nendstream\nendobj\n")
        out.append(b"%d 0 obj\n%d\nendobj\n" % (100 + number, len(body)))
    form = zlib.compress(b"0 0 m 10 10 l S " * 50, level)
    out.append(b"8 0 obj\n<< /Type /XObject /Subtype /Form /BBox [ 0 0 1 1 ] /Length %d\n/Filter /FlateDecode >>"
               b"\nstream\n%s\nendstream\nendobj\n" % (len(form), form))
    out.append(b"9 0 obj\n<< /Creator (MINTS) /Producer (matplotlib) >>\nendobj\n")
    xref_at = sum(map(len, out))
    out.append(b"xref\n0 2\n0000000000 65535 f \n%010d 00000 n \ntrailer\n<< /Size 2 >>\n" % xref_at)
    out.append(b"startxref\n%d\n%%%%EOF\n" % xref_at)
    return b"".join(out)


CONTENT = [b"q 1 0 0 1 0 0 cm " * 400 + bytes(range(256)) * 8, b"BT /F1 12 Tf (label) Tj ET " * 300]


def test_pdf_recompression_is_distinguished_from_content_change() -> None:
    fast, best = synthetic_pdf(CONTENT, 1), synthetic_pdf(CONTENT, 9)
    assert fast != best
    category, details = v.classify("round2.pdf", fast, best)
    assert category == v.PDF_RECOMPRESSED, details
    assert any("same decoded bytes but different compressed bytes=[1, 2, 8]" in d for d in details)
    assert v.r2.pdf_content_sha256(fast) == v.r2.pdf_content_sha256(best)
    changed = synthetic_pdf([CONTENT[0], CONTENT[1].replace(b"label", b"lab3l")], 9)
    category, details = v.classify("round2.pdf", fast, changed)
    assert category == v.PDF_CONTENT
    assert any("different decoded bytes=[2]" in d for d in details)


def test_pdf_metadata_change_is_content() -> None:
    pdf = synthetic_pdf(CONTENT, 6)
    category, details = v.classify("round2.pdf", pdf, pdf.replace(b"(MINTS)", b"(OTHER)"))
    assert category == v.PDF_CONTENT
    assert any("document info" in d and "->" in d for d in details)
    assert v.r2.pdf_content_sha256(pdf) != v.r2.pdf_content_sha256(pdf.replace(b"(MINTS)", b"(OTHER)"))


def test_pdf_content_digest_refuses_streams_it_cannot_parse() -> None:
    pdf = synthetic_pdf(CONTENT, 6)
    # A stream whose header the parser does not recognize would leave compressed bytes in the digest input.
    hidden = pdf.replace(b"1 0 obj\n<< /Length", b"1 0 obj\n[ ] << /Length", 1)
    with pytest.raises(v.r2.Round2Error, match="cannot parse"):
        v.r2.pdf_content_sha256(hidden)
    with pytest.raises(v.r2.Round2Error, match="without FlateDecode"):
        v.r2.pdf_content_sha256(pdf.replace(b"/Filter /FlateDecode", b"/Filter /LZWDecode", 1))
    assert v.classify("round2.pdf", pdf, hidden)[0] == v.UNPARSED


@pytest.mark.parametrize("path", COMMITTED_PDFS, ids=lambda p: p.name)
def test_committed_pdfs_parse_and_recompression_is_recognized(path: Path) -> None:
    data = path.read_bytes()
    streams = v.pdf_streams(data)
    assert streams, "the Matplotlib Flate stream layout was not recognized"
    # Recompress every stream at another level without fixing lengths or offsets, as a different zlib would.
    parts, cursor = [], 0
    for _, start, end, _, decoded in streams:
        parts += [data[cursor:start], zlib.compress(decoded, 1)]
        cursor = end
    recompressed = b"".join([*parts, data[cursor:]])
    assert recompressed != data
    assert data.count(b"endstream") == len(streams), "every stream object, including multi-line headers"
    assert v.classify(path.name, data, recompressed)[0] == v.PDF_RECOMPRESSED
    assert v.r2.pdf_content_sha256(recompressed) == v.r2.pdf_content_sha256(data)


def write_bundle(directory: Path, files: dict[str, bytes]) -> Path:
    directory.mkdir(parents=True)
    for name, data in files.items():
        (directory / name).write_bytes(data)
    return directory


def test_compare_bundles_excludes_receipt_and_flags_missing_and_unexpected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = {name: b"x\n" for name in v.BUNDLES[v.ROUND2]}
    left = write_bundle(tmp_path / "left", files)
    right = write_bundle(tmp_path / "right", {**files, v.r2.METADATA_NAME: b"other timestamps\n"})
    result = v.compare_bundles(left, right, v.ROUND2, "receipt")
    assert result[v.r2.METADATA_NAME] == v.RECEIPT
    assert set(result.values()) == {v.IDENTICAL, v.RECEIPT}
    assert "receipt: PASS" in capsys.readouterr().out

    (right / "round2.tex").unlink()
    (right / "extra.txt").write_bytes(b"")
    result = v.compare_bundles(left, right, v.ROUND2, "broken")
    assert result["round2.tex"] == v.MISSING
    assert result["<unexpected extra.txt>"] == v.VALUES
    assert "broken: FAIL" in capsys.readouterr().out


def test_help_launches_nothing(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("--help must not launch a subprocess")

    monkeypatch.setattr(v.subprocess, "run", unexpected)
    with pytest.raises(SystemExit) as exc:
        v.main(["--help"])
    assert exc.value.code == 0
    assert "--same-platform-only" in capsys.readouterr().out


def test_build_environment_varies_hash_seed_and_drops_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1")
    monkeypatch.setenv("MATPLOTLIBRC", "elsewhere")
    env = v.build_env("2", "cfg")
    assert env["PYTHONHASHSEED"] == "2" and env["MPLCONFIGDIR"] == "cfg" and env["MPLBACKEND"] == "Agg"
    assert "SOURCE_DATE_EPOCH" not in env and "MATPLOTLIBRC" not in env


class FakeRepository:
    """Stand-in for clones and builder subprocesses: builds copy the committed bundles."""

    def __init__(self, tmp_path: Path, round2_revision: str, round3_revision: str) -> None:
        self.calls: list[tuple[list[str], Path, str]] = []
        self.clones: dict[str, Path] = {}
        self.round2_revision = round2_revision
        self.round3_revision = round3_revision
        self.mutate: tuple[str, str] | None = None
        self.recompress: str | None = None
        self.failing: str | None = None

    def clone(self, revision: str, destination: Path) -> Path:
        for bundle, relpath in v.BUNDLE_PATHS.items():
            shutil.copytree(ROOT / relpath, destination / relpath)
        for bundle, recorded in ((v.ROUND2, self.round2_revision), (v.ROUND3, self.round3_revision)):
            lineage = destination / v.BUNDLE_PATHS[bundle] / "lineage.json"
            payload = json.loads(lineage.read_text(encoding="utf-8"))
            payload["source_revision"]["head"] = recorded
            lineage.write_bytes(dumps(payload))
        self.clones[revision] = destination
        return destination

    def run(self, args: Sequence[str], cwd: Path, scratch: Path, *, hash_seed: str = "0") -> bool:
        self.calls.append((list(args), cwd, hash_seed))
        if self.failing and self.failing in " ".join(args):
            return False
        target = None
        if "--output-dir" in args:
            target, bundle = Path(args[args.index("--output-dir") + 1]), v.SENSITIVITY
        elif args[:2] == ["tools/build_round2.py", "build"]:
            target, bundle = Path(args[args.index("--out") + 1]), v.ROUND2
        elif args[:2] == ["tools/build_round3.py", "build"]:
            target, bundle = Path(args[args.index("--out") + 1]), v.ROUND3
        if target is not None:
            shutil.copytree(self.clones[next(iter(self.clones))] / v.BUNDLE_PATHS[bundle], target)
            if self.mutate and self.mutate[0] == bundle and hash_seed == "1":
                path = target / self.mutate[1]
                path.write_bytes(path.read_bytes() + b"\n")
            if self.recompress == bundle and hash_seed == "1":
                recompress_bundle_pdf(target, bundle)
        return True


def recompress_bundle_pdf(target: Path, bundle: str) -> None:
    """What a build with another zlib produces: same decoded PDF content, other bytes, self-consistent hashes."""
    for pdf in sorted(target.glob("*.pdf")):
        data = pdf.read_bytes()
        parts, cursor = [], 0
        for _, start, end, _, decoded in v.pdf_streams(data):
            parts += [data[cursor:start], zlib.compress(decoded, 9)]
            cursor = end
        pdf.write_bytes(b"".join([*parts, data[cursor:]]))
    if bundle == v.SENSITIVITY:
        lineage = target / "lineage.json"
        payload = json.loads(lineage.read_text(encoding="utf-8"))
        payload["outputs"]["paper/sensitivity/sensitivity.pdf"] = v.digest(pdf.read_bytes())
        lineage.write_bytes(dumps(payload))


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeRepository:
    head, recorded2, recorded3 = "1" * 40, "2" * 40, "3" * 40
    repository = FakeRepository(tmp_path, recorded2, recorded3)
    monkeypatch.setattr(v, "git", lambda *args, cwd=ROOT: head)
    monkeypatch.setattr(v, "clone", repository.clone)
    monkeypatch.setattr(v, "run", repository.run)
    return repository


def test_verify_passes_only_when_every_file_matches(fake: FakeRepository, tmp_path: Path,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    assert v.verify(tmp_path / "scratch-ok", same_platform_only=False) == 0
    out = capsys.readouterr().out
    assert "Strict regeneration verification: PASS" in out
    assert set(fake.clones) == {"1" * 40, "2" * 40, "3" * 40}, "Rounds 2 and 3 must be rebuilt at their recorded revisions"
    for script, revision in (("tools/build_round2.py", "2" * 40), ("tools/build_round3.py", "3" * 40)):
        builds = [(cwd, seed) for args, cwd, seed in fake.calls if args[:2] == [script, "build"] and "--out" in args]
        assert builds == [(fake.clones[revision], "1"), (fake.clones[revision], "2")]
    assert any("--strict" in args for args, *_ in fake.calls)
    assert any(args == ["tools/build_round3.py", "check", "--strict"] for args, *_ in fake.calls)


def test_verify_reuses_one_clone_when_both_bundles_record_the_same_revision(
    fake: FakeRepository, tmp_path: Path
) -> None:
    fake.round3_revision = fake.round2_revision
    assert v.verify(tmp_path / "scratch-shared", same_platform_only=False) == 0
    assert set(fake.clones) == {"1" * 40, "2" * 40}


@pytest.mark.parametrize(
    "bundle,name",
    [(v.SENSITIVITY, "sensitivity.tex"), (v.ROUND2, "support.json"), (v.ROUND3, "claims.json"), (v.ROUND3, "tables.tex")],
)
def test_verify_fails_on_any_byte_difference(fake: FakeRepository, tmp_path: Path, bundle: str, name: str,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    fake.mutate = (bundle, name)
    assert v.verify(tmp_path / "scratch-diff", same_platform_only=False) == 1
    out = capsys.readouterr().out
    assert f"FAIL  same platform / {bundle}" in out
    assert f"FAIL  committed vs regenerated / {bundle}" in out
    assert "Strict regeneration verification: FAIL" in out


@pytest.mark.parametrize("bundle", [v.SENSITIVITY, v.ROUND2, v.ROUND3])
def test_verify_accepts_pdf_recompression_by_decoded_content(fake: FakeRepository, tmp_path: Path, bundle: str,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    fake.recompress = bundle
    assert v.verify(tmp_path / "scratch-zlib", same_platform_only=False) == 0
    out = capsys.readouterr().out
    pdf_name = "fig_heads.pdf" if bundle == v.ROUND3 else f"{bundle}.pdf"
    assert f"{pdf_name}: {v.PDF_RECOMPRESSED}" in out
    assert "Strict regeneration verification: PASS" in out
    strict_sensitivity = any(args[:3] == ["tools/build_sensitivity.py", "--check", "--strict"]
                             for args, *_ in fake.calls)
    # The frozen sensitivity checker compares PDF bytes, so it runs only when the compressor reproduced them.
    assert strict_sensitivity is (bundle != v.SENSITIVITY)
    assert any(args[:2] == ["tools/build_round2.py", "check"] and "--strict" in args for args, *_ in fake.calls)
    assert any(args == ["tools/build_round3.py", "check", "--strict"] for args, *_ in fake.calls)


def test_verify_fails_when_a_builder_check_fails(fake: FakeRepository, tmp_path: Path) -> None:
    fake.failing = "--check --strict"
    assert v.verify(tmp_path / "scratch-check", same_platform_only=False) == 1


def test_round3_bundle_is_registered_with_its_directory_and_receipt() -> None:
    from tools import build_round3 as r3

    assert v.BUNDLES[v.ROUND3] == r3.BUNDLE_FILES
    assert v.BUNDLE_PATHS[v.ROUND3] == "paper/round3/report"
    assert v.RECEIPTS[v.ROUND3] == frozenset({r3.METADATA_NAME})
    # The Round 3 lineage holds decoded-content digests, never a PDF file hash, so it must match byte for byte.
    assert v.ROUND3 not in v.PDF_HASH_IN_LINEAGE
    for relpath in v.BUNDLE_PATHS.values():
        assert (ROOT / relpath / "lineage.json").is_file()
    revision = v.recorded_revision(ROOT, v.ROUND3)
    assert len(revision) == 40


def test_same_platform_only_skips_committed_comparison(fake: FakeRepository, tmp_path: Path,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    fake.mutate = (v.ROUND2, "design.json")
    assert v.verify(tmp_path / "scratch-same", same_platform_only=True) == 1
    out = capsys.readouterr().out
    assert "committed vs regenerated" not in out
    assert not any("--check" in args or "check" in args for args, *_ in fake.calls)


def test_module_runs_from_any_directory() -> None:
    assert str(ROOT) in sys.path
    assert v.ROOT == ROOT


def test_verifier_is_linted_and_the_linux_job_is_blocking_and_pins_the_recorded_interpreter() -> None:
    from tools import reproduce_cpu

    assert "tools/verify_linux_reports.py" in reproduce_cpu.NEW_MODULES
    workflow = (ROOT / ".github/workflows/linux-strict-regen.yml").read_text(encoding="utf-8")
    job = workflow.split("jobs:", 1)[1]
    # observed green on hosted Ubuntu 24.04 in both zlib variants in three runs (run 51150084365 at a18b9b9)
    assert not any("continue-on-error" in line for line in job.splitlines() if not line.lstrip().startswith("#"))
    assert "python-version: '3.14.0'" in job
    assert "python tools/verify_linux_reports.py" in job
    assert "paper/round3/report" in workflow.split("jobs:", 1)[0]

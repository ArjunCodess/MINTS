"""Regenerate the sensitivity, Round 2 and Round 3 report bundles and require byte identity with the committed ones.

The check works on fresh clones of the repository, never on the working tree:

* ``head``: a clone at ``HEAD``. Its ``paper/sensitivity`` and ``paper/round2`` are the committed baselines, and
  the sensitivity bundle is regenerated from it.
* ``round2-source``: a clone at the ``source_revision.head`` recorded in ``paper/round2/lineage.json``. The Round 2
  builder records the commit it ran from, so a rebuild at any later commit would differ by construction.
* ``round3-source``: the same for ``paper/round3/report/lineage.json``. The Round 3 builder reads only the saved
  outputs under ``paper/round3`` and validates their receipts against the git history of that clone, so it needs no
  checkpoint, network or inference.

Each bundle is built twice (with different ``PYTHONHASHSEED`` values, to expose hash-order dependence). The two
builds must match each other, and the first must match the committed bundle:

* every JSON, CSV and TeX file byte for byte, including ``paper/round2/lineage.json`` and
  ``paper/round3/report/lineage.json``, which record no OS, CPU, zlib or FreeType fact and identify each PDF by
  decoded content;
* each PDF by decoded content: every Flate stream must decompress to the same bytes and every other byte must match
  once stream lengths and xref offsets are blanked (``build_round2.pdf_skeleton``). Compressed stream bytes depend
  on the zlib implementation (zlib-ng in the python.org Windows build, the system zlib on Linux) and are reported
  but not required to match. Rendered pages are not compared;
* ``paper/sensitivity/lineage.json`` byte for byte, except that it may differ in the SHA-256 it records for
  ``sensitivity.pdf`` when that PDF is content-identical. That bundle and its generator are frozen by the Round 2
  design (``preserve_against_base_sha``), so its PDF file hash cannot move out of the lineage;
* ``run_metadata.json`` (timestamps, durations, observed environment, PDF file hashes; for Round 3 also the largest
  observed recomputation differences) for presence only.

The builders' own read-only checks also run on the committed bundles (``build_round3.py check --strict`` also
recomputes the headline estimands from the per-row outputs and regenerates every figure). On any difference the file is classified
(line endings, key or row order, floats within the report tolerance, PDF recompression with identical decoded
content, the sensitivity lineage PDF hash, or a real value difference) so a platform failure can be diagnosed from
the log alone.

Exit status is 0 only when every comparison passes these rules and every builder check passes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import locale
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import build_round2 as r2
from tools import build_round3 as r3
from tools import build_sensitivity as r1

SENSITIVITY = "sensitivity"
ROUND2 = "round2"
ROUND3 = "round3"
BUNDLES: dict[str, frozenset[str]] = {
    SENSITIVITY: frozenset((*r1.OUTPUT_FILES, "lineage.json")),
    ROUND2: r2.BUNDLE_FILES,
    ROUND3: r3.BUNDLE_FILES,
}
# Directory of each committed bundle, relative to the repository root.
BUNDLE_PATHS: dict[str, str] = {SENSITIVITY: "paper/sensitivity", ROUND2: r2.BUNDLE_NAME, ROUND3: r3.BUNDLE_NAME}
# Files that record wall-clock time, durations and the observed environment; compared for presence only.
RECEIPTS: dict[str, frozenset[str]] = {
    SENSITIVITY: frozenset(),
    ROUND2: frozenset({r2.METADATA_NAME}),
    ROUND3: frozenset({r3.METADATA_NAME}),
}
# Bundles whose frozen lineage records the PDF file hash; that one field may follow a content-identical PDF.
PDF_HASH_IN_LINEAGE = frozenset({SENSITIVITY})
REL_TOL = min(r1.CHECK_RELATIVE_TOLERANCE, r2.REL_TOL)
ABS_TOL = min(r1.CHECK_ABSOLUTE_TOLERANCE, r2.ABS_TOL)
CSV_FLOAT_FIELDS = frozenset({"delta", "value", "lower", "upper"})

IDENTICAL = "identical"
RECEIPT = "receipt (timestamps; presence only)"
MISSING = "missing or not a regular file"
LINE_ENDINGS = "line endings only"
SERIALIZATION = "serialization only (parsed values and order identical)"
ORDER_OR_FLOAT = "order or float differences within report tolerance"
LINEAGE_PDF_HASH = "lineage PDF file hash only"
PDF_RECOMPRESSED = "PDF recompression only (identical decoded streams and object structure)"
PDF_CONTENT = "PDF content differs"
VALUES = "values or structure differ"
TEXT = "text differs"
UNPARSED = "differs (diagnostic parse failed)"

PDF_FONT = re.compile(rb"/(?:BaseFont|FontName) /([^\s/>\]]+)")
PDF_INFO = re.compile(rb"/(Creator|Producer|CreationDate|ModDate) \(([^\r\n)]*)\)")
SAMPLE = 8


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- structured diffs


@dataclass(frozen=True)
class Difference:
    path: str
    tolerated: bool  # an order change or a float within the report tolerance
    detail: str


def float_difference(path: str, left: float, right: float, serialized: str = "") -> Difference:
    close = math.isclose(left, right, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    where = "within" if close else "outside"
    return Difference(path, close, f"{path}: float {left!r} -> {right!r}, delta={right - left:.17g} "
                                   f"({where} rel_tol={REL_TOL:g}, abs_tol={ABS_TOL:g}){serialized}")


def json_differences(left: Any, right: Any, path: str = "$") -> Iterator[Difference]:
    """Compare parsed JSON; key order, list order and type changes are reported, floats against the tolerance."""
    if type(left) is not type(right):
        yield Difference(path, False, f"{path}: {type(left).__name__} {left!r} -> {type(right).__name__} {right!r}")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            yield Difference(path, False, f"{path}: keys removed={sorted(left.keys() - right.keys())}, "
                                          f"added={sorted(right.keys() - left.keys())}")
        elif list(left) != list(right):
            yield Difference(path, True, f"{path}: object key order changed")
        for key in sorted(left.keys() & right.keys()):
            yield from json_differences(left[key], right[key], f"{path}[{key!r}]")
    elif isinstance(left, list):
        if len(left) != len(right):
            yield Difference(path, False, f"{path}: array length {len(left)} -> {len(right)}")
            return
        if left != right and Counter(map(_canonical, left)) == Counter(map(_canonical, right)):
            yield Difference(path, False, f"{path}: array items reordered")
            return
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            yield from json_differences(a, b, f"{path}[{index}]")
    elif isinstance(left, float):
        if left.hex() != right.hex():
            yield float_difference(path, left, right)
    elif left != right:
        yield Difference(path, False, f"{path}: {left!r} -> {right!r}")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def csv_differences(left: bytes, right: bytes) -> Iterator[Difference]:
    a, b = ([*csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)] for data in (left, right))
    if not a or not b or a[0] != b[0]:
        yield Difference("header", False, f"CSV header changed: {a[:1]!r} -> {b[:1]!r}")
        return
    header = a[0]
    if len(a) != len(b):
        yield Difference("rows", False, f"CSV data row count {len(a) - 1} -> {len(b) - 1}")
        return
    if a != b and Counter(map(tuple, a[1:])) == Counter(map(tuple, b[1:])):
        yield Difference("rows", False, "CSV data rows reordered")
        return
    for line, (old, new) in enumerate(zip(a[1:], b[1:], strict=True), 2):
        if len(old) != len(header) or len(new) != len(header):
            yield Difference(f"line {line}", False,
                             f"CSV line {line}: expected {len(header)} fields, found {len(old)} -> {len(new)}")
            continue
        for field, x, y in zip(header, old, new, strict=True):
            if x == y:
                continue
            path = f"CSV line {line}, {field}"
            if field in CSV_FLOAT_FIELDS and x and y:
                try:
                    yield float_difference(path, float(x), float(y), f", serialized {x!r} -> {y!r}")
                    continue
                except ValueError:
                    pass
            yield Difference(path, False, f"{path}: {x!r} -> {y!r}")


def pdf_hash_only(name: str, differences: Sequence[Difference]) -> bool:
    """True when every difference in a lineage file is the SHA-256 recorded for a PDF file."""
    return name == "lineage.json" and all(d.path.endswith(".pdf']") for d in differences)


def classify_parsed(name: str, differences: Sequence[Difference]) -> tuple[str, list[str]]:
    hard = [d for d in differences if not d.tolerated]
    shown = [d.detail for d in (hard or list(differences))[:SAMPLE]]
    if not differences:
        return SERIALIZATION, ["parsed values and order match exactly; only the serialized bytes differ"]
    summary = f"{len(hard)} value/structural and {len(differences) - len(hard)} tolerated differences"
    if not hard:
        return ORDER_OR_FLOAT, [*shown, summary]
    if pdf_hash_only(name, hard):
        return LINEAGE_PDF_HASH, [*shown, summary]
    return VALUES, [*shown, summary]


# --------------------------------------------------------------------------- PDF


# One parser for the builder's content digest and for this diagnosis.
pdf_streams = r2.pdf_streams
pdf_skeleton = r2.pdf_skeleton


def classify_pdf(left: bytes, right: bytes) -> tuple[str, list[str]]:
    details = []
    for label, pattern in (("fonts", PDF_FONT), ("document info", PDF_INFO)):
        a, b = (sorted(set(pattern.findall(data))) for data in (left, right))
        details.append(f"PDF {label}: {a!r}" + (f" -> {b!r}" if a != b else " (match)"))
    a_streams, b_streams = ({obj: (enc, dec) for obj, _, _, enc, dec in pdf_streams(d)} for d in (left, right))
    if not a_streams or not b_streams:
        return PDF_CONTENT, [*details, "expected Matplotlib Flate streams were missing"]
    if a_streams.keys() != b_streams.keys():
        details.append(f"PDF stream objects removed={sorted(a_streams.keys() - b_streams.keys())}, "
                       f"added={sorted(b_streams.keys() - a_streams.keys())}")
    decoded = [o for o in sorted(a_streams.keys() & b_streams.keys()) if a_streams[o][1] != b_streams[o][1]]
    recompressed = [o for o in sorted(a_streams.keys() & b_streams.keys())
                    if a_streams[o][1] == b_streams[o][1] and a_streams[o][0] != b_streams[o][0]]
    details.append(f"PDF stream objects with different decoded bytes={decoded}; "
                   f"same decoded bytes but different compressed bytes={recompressed}")
    if pdf_skeleton(left) == pdf_skeleton(right):
        return PDF_RECOMPRESSED, [*details, ("decoded streams and all non-stream bytes match after blanking "
                                             "stream lengths and xref offsets; rendered pages were not compared")]
    return PDF_CONTENT, details


# --------------------------------------------------------------------------- per-file classification


def first_difference(left: bytes, right: bytes) -> int:
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def classify(name: str, left: bytes, right: bytes) -> tuple[str, list[str]]:
    """Classify a byte difference between a stored (left) and regenerated (right) file."""
    if left == right:
        return IDENTICAL, []
    offset = first_difference(left, right)
    details = [(f"first differing byte at offset {offset}: "
                f"{left[offset:offset + 16].hex()} -> {right[offset:offset + 16].hex()}")]
    suffix = Path(name).suffix
    try:
        if suffix == ".pdf":
            category, more = classify_pdf(left, right)
            return category, details + more
        a, b = (data.replace(b"\r\n", b"\n") for data in (left, right))
        if a == b:
            counts = [(d.count(b"\r\n"), d.count(b"\n") - d.count(b"\r\n")) for d in (left, right)]
            return LINE_ENDINGS, [*details, f"line endings (CRLF, LF): {counts[0]} -> {counts[1]}"]
        if suffix == ".json":
            category, more = classify_parsed(name, [*json_differences(json.loads(left), json.loads(right))])
            return category, details + more
        if suffix == ".csv":
            category, more = classify_parsed(name, [*csv_differences(left, right)])
            return category, details + more
    except (ValueError, csv.Error, zlib.error, r2.Round2Error) as error:
        return UNPARSED, [*details, f"diagnostic parse failed: {error}"]
    a_lines, b_lines = a.split(b"\n"), b.split(b"\n")
    for line, (x, y) in enumerate(zip(a_lines, b_lines), 1):
        if x != y:
            details.append(f"first changed line {line}: {x[:200]!r} -> {y[:200]!r}")
            break
    if len(a_lines) != len(b_lines):
        details.append(f"line count {len(a_lines)} -> {len(b_lines)}")
    return TEXT, details


def compare_bundles(left: Path, right: Path, bundle: str, label: str) -> dict[str, str]:
    """Print a byte comparison of two bundle directories and return each file's classification."""
    names, receipts = BUNDLES[bundle], RECEIPTS[bundle]
    print(f"\n== {label}: {left} -> {right}", flush=True)
    result: dict[str, str] = {}
    for path in (left, right):
        found = {p.name for p in path.iterdir()} if path.is_dir() else set()
        for extra in sorted(found - names):
            print(f"  unexpected file {path / extra}")
            result[f"<unexpected {extra}>"] = VALUES
    for name in sorted(names):
        a, b = (_read_regular(directory / name) for directory in (left, right))
        if a is None or b is None:
            category, details = MISSING, [f"{d / name}: missing or not a regular file"
                                          for d, data in ((left, a), (right, b)) if data is None]
        elif name in receipts:
            category, details = RECEIPT, []
        else:
            category, details = classify(name, a, b)
        result[name] = category
        hashes = " -> ".join("-" if data is None else f"{digest(data)[:16]} ({len(data)} B)" for data in (a, b))
        print(f"  {name}: {category} [{hashes}]")
        for detail in details:
            print(f"      {detail}")
    print(f"{label}: {'PASS' if bundle_passed(bundle, result) else 'FAIL'}", flush=True)
    return result


def bundle_passed(bundle: str, result: dict[str, str]) -> bool:
    """Byte identity, except content-identical PDFs and, where frozen, the lineage hash of such a PDF."""
    allowed = {IDENTICAL, RECEIPT, PDF_RECOMPRESSED}
    pdfs = [category for name, category in result.items() if name.endswith(".pdf")]
    if bundle in PDF_HASH_IN_LINEAGE and pdfs and set(pdfs) <= {IDENTICAL, PDF_RECOMPRESSED}:
        allowed.add(LINEAGE_PDF_HASH)
    return set(result.values()) <= allowed


def _read_regular(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() and not path.is_symlink() else None


# --------------------------------------------------------------------------- environment and processes


def print_environment() -> None:
    import matplotlib as mpl
    import numpy as np
    from matplotlib import font_manager, ft2font

    packages = ("numpy", "scipy", "matplotlib", "fonttools", "pillow", "contourpy", "kiwisolver", "pyparsing")
    installed: dict[str, str | None] = {}
    for name in packages:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    print("Runtime:", platform.platform(), platform.python_implementation(), platform.python_version())
    print("Round 2 receipt fields here:", r2.package_versions(), r2.platform_record())
    print("Round 2 run_metadata environment here:", json.dumps(r2.environment_record(), sort_keys=True))
    print("Round 3 receipt fields here:", r3.package_versions(), r3.platform_record())
    print("Packages:", installed)
    print("Runner:", {key: os.environ.get(key) for key in ("ImageOS", "ImageVersion", "RUNNER_ARCH")})
    print(f"zlib compile={zlib.ZLIB_VERSION} runtime={zlib.ZLIB_RUNTIME_VERSION}; "
          f"FreeType={ft2font.__freetype_version__}; libc={platform.libc_ver()}")
    print(f"Locale={locale.setlocale(locale.LC_ALL)!r}, preferred encoding={locale.getpreferredencoding(False)}, "
          f"filesystem encoding={sys.getfilesystemencoding()}, os.linesep={os.linesep!r}")
    print(f"Matplotlib rc={mpl.matplotlib_fname()}, backend={mpl.get_backend()}, "
          f"font.family={mpl.rcParams['font.family']}, pdf.compression={mpl.rcParams['pdf.compression']}, "
          f"pdf.fonttype={mpl.rcParams['pdf.fonttype']}")
    for family in ("sans-serif", "DejaVu Sans"):
        path = Path(font_manager.findfont(font_manager.FontProperties(family=[family])))
        print(f"Resolved {family!r} -> {path}: sha256={digest(path.read_bytes())}")
    np.show_runtime()


def build_env(hash_seed: str, mpl_config: str) -> dict[str, str]:
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED=hash_seed, PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl_config, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in ("MATPLOTLIBRC", "SOURCE_DATE_EPOCH", "PYTHONPATH"):
        env.pop(key, None)
    return env


def run(args: Sequence[str], cwd: Path, scratch: Path, *, hash_seed: str = "0") -> bool:
    with tempfile.TemporaryDirectory(prefix="mpl-", dir=scratch) as mpl_config:
        print(f"\n$ (cwd {cwd}) PYTHONHASHSEED={hash_seed} python {' '.join(args)}", flush=True)
        result = subprocess.run([sys.executable, *args], cwd=cwd, env=build_env(hash_seed, mpl_config), check=False)
    if result.returncode:
        print(f"FAILED (exit {result.returncode}): {' '.join(args)}", flush=True)
    return result.returncode == 0


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def clone(revision: str, destination: Path) -> Path:
    """Clone the committed repository at ``revision`` with checkout bytes independent of user git config.

    ``--shared`` borrows the source object store, so the clone costs only its working tree and cleanup never
    touches the source repository's objects.
    """
    subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--quiet", "--no-checkout", "--shared", str(ROOT),
                    str(destination)], check=True)
    for key, value in (("core.autocrlf", "false"), ("core.eol", "lf"), ("core.safecrlf", "false")):
        git("config", key, value, cwd=destination)
    git("checkout", "--quiet", "--detach", revision, cwd=destination)
    print(f"cloned {revision} into {destination}", flush=True)
    return destination


def recorded_revision(checkout: Path, bundle: str) -> str:
    """The commit a bundle's builder recorded as its source (``lineage.json`` ``source_revision.head``)."""
    relpath = f"{BUNDLE_PATHS[bundle]}/lineage.json"
    lineage = json.loads((checkout / relpath).read_text(encoding="utf-8"))
    revision = lineage["source_revision"]["head"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise SystemExit(f"{relpath} has no usable source_revision.head: {revision!r}")
    return revision


def recorded_round2_revision(checkout: Path) -> str:
    return recorded_revision(checkout, ROUND2)


# --------------------------------------------------------------------------- orchestration


def verify(scratch: Path, *, same_platform_only: bool) -> int:
    head_sha = git("rev-parse", "HEAD")
    head = clone(head_sha, scratch / "head")
    recorded = {ROUND2: recorded_revision(head, ROUND2), ROUND3: recorded_revision(head, ROUND3)}
    checkouts = {head_sha: head}
    source = {SENSITIVITY: head}
    for bundle, sha in recorded.items():
        if sha not in checkouts:
            checkouts[sha] = clone(sha, scratch / f"{bundle}-source")
        source[bundle] = checkouts[sha]
    print(f"HEAD={head_sha}; Round 2 bundle regenerated from its recorded revision {recorded[ROUND2]}; "
          f"Round 3 bundle from {recorded[ROUND3]}", flush=True)

    checks: dict[str, bool] = {"environment": run([str(Path(__file__).resolve()), "--environment"], head, scratch)}
    builds = {seed: scratch / f"build-seed{seed}" for seed in ("1", "2")}
    for seed, out in builds.items():
        out.mkdir()
        checks[f"build sensitivity (seed {seed})"] = run(
            ["tools/build_sensitivity.py", "--output-dir", str(out / SENSITIVITY)], source[SENSITIVITY], scratch,
            hash_seed=seed)
        checks[f"build round2 (seed {seed})"] = run(
            ["tools/build_round2.py", "build", "--out", str(out / ROUND2)], source[ROUND2], scratch, hash_seed=seed)
        checks[f"build round3 (seed {seed})"] = run(
            ["tools/build_round3.py", "build", "--out", str(out / ROUND3)], source[ROUND3], scratch, hash_seed=seed)

    first, second = builds.values()
    tables: dict[str, dict[str, str]] = {}
    for bundle in BUNDLES:
        tables[f"same platform / {bundle}"] = compare_bundles(first / bundle, second / bundle, bundle,
                                                              f"Same platform, seeds 1 vs 2 / {bundle}")
    if not same_platform_only:
        for bundle in BUNDLES:
            tables[f"committed vs regenerated / {bundle}"] = compare_bundles(
                head / BUNDLE_PATHS[bundle], first / bundle, bundle, f"Committed vs regenerated / {bundle}")
        checks["sensitivity --check (committed)"] = run(["tools/build_sensitivity.py", "--check"], head, scratch)
        pdf_name = "sensitivity.pdf"
        if tables[f"committed vs regenerated / {SENSITIVITY}"].get(pdf_name) == IDENTICAL:
            checks["sensitivity --check --strict (committed)"] = run(
                ["tools/build_sensitivity.py", "--check", "--strict"], head, scratch)
        else:
            print(f"\nSkipping build_sensitivity.py --check --strict: it requires byte-identical {pdf_name} "
                  f"compression, which this zlib does not reproduce. That generator and bundle are frozen by the "
                  f"Round 2 design, so the content comparison above is the strict check here.", flush=True)
        checks["round2 check --full --strict (committed)"] = run(
            ["tools/build_round2.py", "check", "--bundle", r2.BUNDLE_NAME, "--full", "--strict"], head, scratch)
        checks["round3 check --strict (committed)"] = run(["tools/build_round3.py", "check", "--strict"], head, scratch)

    print("\n== Summary")
    for label, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    verdicts = {}
    for label, table in tables.items():
        counts = Counter(table.values())
        verdicts[label] = ok = bundle_passed(label.rsplit(" / ", 1)[1], table)
        print(f"  {'PASS' if ok else 'FAIL'}  {label}: " + ", ".join(f"{n} {c}" for c, n in sorted(counts.items())))
        for name, category in sorted(table.items()):
            if category not in (IDENTICAL, RECEIPT):
                print(f"          {name}: {category}")
    passed = all(checks.values()) and all(verdicts.values())
    print(f"\nStrict regeneration verification: {'PASS' if passed else 'FAIL'} on {platform.platform()}")
    return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--same-platform-only", action="store_true",
                        help="only compare two fresh builds with each other, not with the committed bundles")
    parser.add_argument("--keep", type=Path, help="use this new directory as scratch and keep it for inspection")
    parser.add_argument("--environment", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.environment:
        print_environment()
        return 0
    if args.keep is not None:
        args.keep.mkdir(parents=True)
        return verify(args.keep.resolve(), same_platform_only=args.same_platform_only)
    with tempfile.TemporaryDirectory(prefix="mints-strict-reports-") as scratch:
        return verify(Path(scratch).resolve(), same_platform_only=args.same_platform_only)


if __name__ == "__main__":
    raise SystemExit(main())

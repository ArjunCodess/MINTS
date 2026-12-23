"""Build and check the Round 3 evidence bundle (Package E of ``docs/IMPROVEMENT_PLAN_R3.md``).

Reads only the saved numerical outputs of Round 3 packages A to D under ``paper/round3/{heads,native,transfer,
prediction}``, the frozen design and its reviews. No checkpoint, tokenizer, network or model inference is involved,
so the default route runs on Windows and on Linux CPU CI. It writes ``paper/round3/report``:

* ``claims.json``: every value the manuscript may cite, each with its source file and JSON pointer, plus the claims
  built from those values (statement, evidence class, claim boundary);
* ``macros.tex``, ``tables.tex``, ``figures.tex``: LaTeX macros, the tables and the figure environments;
* four figures (``fig_heads``, ``fig_native``, ``fig_tokenizer``, ``fig_auroc``) as PDF with a CSV of the plotted
  coordinates beside each;
* ``lineage.json``: deterministic provenance (design, input and artifact hashes, generators, commands, versions,
  verified runs, source revision, decoded-content digests of the PDFs);
* ``run_metadata.json``: timestamps, durations, the observed environment and the PDF file hashes. It is never
  compared across builds.

Every number in the bundle is copied from a saved output. Nothing here produces a new scientific estimate. Before a
bundle is written or accepted, the headline estimands are recomputed independently from the saved per-row arrays and
compared with the stored values (``rel_tol=1e-9, abs_tol=1e-12``, see ``recompute_*``). The recomputation is a
verification only: its floating point results never enter a deterministic file, so a platform with another BLAS
build reproduces every byte.

Commands::

    python tools/build_round3.py build --out NEW_DIR
    python tools/build_round3.py check
    python tools/build_round3.py check --strict

``build`` writes to a fresh destination through temporary staging beside it and publishes only after the staged
bundle passes the stored-artifact check. It refuses to overwrite. ``check`` never writes. It verifies the frozen
design and reviews, the receipts of every run (exactly the expected runs, the committed outputs are the allowlisted
ones with the recorded hashes, the run commits, trees and design pins from git history), recomputes the headline
estimands from the per-row outputs, re-derives every bundle file from the saved outputs, compares the plotted
coordinates of each figure with its CSV and the lineage with the files. ``check --strict`` additionally regenerates
the whole bundle in a temporary directory, requires byte identity for every JSON, CSV and TeX file, compares each
regenerated PDF by decoded content (compressed stream bytes depend on the zlib build) and requires the package
versions recorded in ``lineage.json``.

The runs themselves were gated by ``src.round3_contract.verify_run``, which pins every ``src`` and ``tools`` file
at the base commit. That gate is a run-time check of the live tree, so it cannot be repeated after Package E edits
``tools/reproduce_cpu.py`` and ``tools/verify_linux_reports.py``. This module therefore validates the committed
receipts and the freeze-time design and pins from git history (``verify_history``): each run's recorded commit,
source and tools trees, design hash and unchanged pinned sources are checked at that commit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import round3_contract as contract
from tools import build_round2 as r2

BUNDLE_NAME = "paper/round3/report"
BUNDLE_DIR = ROOT / BUNDLE_NAME
ROUND3_NAME = "paper/round3"
DESIGN_RELPATH = contract.DESIGN_RELPATH
REVIEWS_RELPATH = contract.REVIEWS_RELPATH
PACKAGES = contract.PACKAGES
LINEAGE_NAME = "lineage.json"
METADATA_NAME = "run_metadata.json"
CLAIMS_NAME = "claims.json"
FIGURES = ("fig_heads", "fig_native", "fig_tokenizer", "fig_auroc")
PDF_NAMES = tuple(f"{name}.pdf" for name in FIGURES)
CSV_NAMES = tuple(f"{name}_data.csv" for name in FIGURES)
TEX_NAMES = ("macros.tex", "tables.tex", "figures.tex")
# Deterministic files: pure functions of the saved outputs. The PDFs are compared by decoded content.
CONTENT_NAMES = (CLAIMS_NAME, *TEX_NAMES, *CSV_NAMES)
BUNDLE_FILES = frozenset({LINEAGE_NAME, METADATA_NAME, *CONTENT_NAMES, *PDF_NAMES})
LINEAGE_ARTIFACTS = tuple(sorted(CONTENT_NAMES))
GENERATORS = (
    "src/round3_contract.py",
    "tools/build_round2.py",
    "tools/build_round3.py",
    "tools/build_sensitivity.py",
)
COMMANDS = (
    "python tools/build_round3.py build --out NEW_DIR",
    "python tools/build_round3.py check",
    "python tools/build_round3.py check --strict",
)
TEX_FIGURE_DIR = "round3/report"
REL_TOL = 1e-9
ABS_TOL = 1e-12
LINEAGE_KEYS = frozenset(
    {
        "schema_version",
        "scope",
        "design",
        "inputs",
        "generators",
        "artifacts",
        "canonical_commands",
        "source_revision",
        "runs",
        "recompute",
        "package_versions",
        "platform",
        "numerical_tolerance",
        "pdf_check",
    }
)
METADATA_KEYS = frozenset(
    {"started_utc", "finished_utc", "duration_seconds", "head_revision", "note", "environment", "pdf_sha256",
     "recompute_diagnostics"}
)
PACKAGE_VERSIONS = ("matplotlib", "numpy", "scipy")
METADATA_NOTE = (
    "non-canonical run metadata: timestamps, durations, the observed environment, the largest observed recompute "
    "differences and the PDF file hashes as written; excluded from lineage hashes and from every comparison"
)
PLATFORM_NOTE = r2.PLATFORM_NOTE
PDF_CHECK_TEXT = {
    "default": (
        "hash_only: %PDF- header, %%EOF trailer and the decoded-content SHA-256 recorded here for each figure; drawn "
        "coordinates are verified against the fig_*_data.csv files through artist coordinates, and those files "
        "against the saved outputs, not by regenerating the PDFs"
    ),
    "strict": (
        "regenerated_content: every PDF is regenerated and its decoded content must equal content_sha256; compressed "
        "stream bytes depend on the zlib implementation and are not compared"
    ),
    "content_method": r2.PDF_CHECK_TEXT["content_method"],
}
SCOPE_TEXT = (
    "Round 3 re-examines a retrospective audit of off-the-shelf pretrained models on genomic benchmarks. Every "
    "analysis was frozen before it ran and was run once on a population that had already been inspected, so none is "
    "independent replication. The native endpoint gate that failed earlier stays closed. The values below are copied "
    "from saved outputs after an independent recomputation of the headline estimands from the per-row outputs."
)

# Frozen designs: the one in force (design.json) and the one the runs of packages B to D pinned. Package A's second
# run pinned the amended design.
FROZEN_DESIGN_SHA256 = "f6634c88f9aae47f12e9db7270b76da77b351529e4ec5c1ba2329a5ef9340ccc"
FREEZE_DESIGN_SHA256 = "5b0c0cc568a754ed0ae3dda409609328769fc3e24f731585f9530fb14027545f"
FAILURE_RECEIPT_SHA256 = "198cd4e4d822a76add39ea075fb69339518d34c52311882470ebe453dfc33309"
# (run index, status, design the run pinned). Package A keeps its failed first attempt.
RUN_PLAN: dict[str, tuple[tuple[int, str, str], ...]] = {
    "heads": ((0, "failed", "freeze"), (1, "success", "current")),
    "native": ((0, "success", "freeze"),),
    "transfer": ((0, "success", "freeze"),),
    "prediction": ((0, "success", "freeze"),),
}
# Committed in the package directory and allowlisted by suffix, but written outside the run (descriptive records
# that decide nothing). Pinned by hash so that they cannot change silently.
EXTRA_OUTPUTS: dict[str, dict[str, str]] = {
    "heads": {"earlier_replay_diagnostic.md": "5efe96dfff97df293aab4178ab083526801dc590f84a2ed764efa2f0bfc3dd19"},
}
HASH_KEYS = ("outputs_sha256", "artifacts_sha256", "output_sha256")
RECEIPT_NAME = re.compile(r"(started|finished)_(\d{4})\.json")
SELECTED_HEAD = (5, 8)
TAIL_QUANTILES = (0.5, 0.9, 0.95, 0.99, 1.0)
CR0_FLOOR = 1e-12
PRESERVED_PATHS = ("results", "paper/sensitivity", "paper/round2")
CODE_FILES = {
    "heads": ("src/round3_heads.py", "tools/run_round3_heads.py"),
    "native": ("src/round3_native.py", "tools/run_round3_native.py"),
    "transfer": ("src/round3_transfer.py", "tools/run_round3_transfer.py"),
    "prediction": ("src/round3_prediction.py", "tools/run_round3_prediction.py"),
}


class Round3ReportError(RuntimeError):
    """Raised when the design, a receipt, a saved output, a recomputation or a stored artifact fails verification."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise Round3ReportError(message)


# --------------------------------------------------------------------------- hashing, JSON, CSV


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


dump_json = r2.dump_json
parse_json = r2.parse_json


def parse_csv(raw: bytes, where: str) -> list[dict[str, str]]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise Round3ReportError(f"{where} is not UTF-8: {error}") from error
    return list(csv.DictReader(io.StringIO(text, newline=""), strict=True))


def csv_cell(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        require(math.isfinite(value), "non-finite value in a figure data file")
        return repr(value)
    return str(value)


def csv_bytes(columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([csv_cell(row.get(column)) for column in columns])
    return buffer.getvalue().encode("utf-8")


def fnum(text: str) -> float:
    return float(text)


# --------------------------------------------------------------------------- comparison of stored and fresh numbers


class Comparator:
    """Collects stored-versus-recomputed comparisons; counts are deterministic, magnitudes are diagnostics."""

    def __init__(self) -> None:
        self.problems: list[str] = []
        self.count = 0
        self.max_diff: dict[str, float] = {}

    def close(self, where: str, stored: Any, fresh: Any, *, rel: float = REL_TOL, absolute: float = ABS_TOL) -> None:
        self.count += 1
        try:
            a, b = float(stored), float(fresh)
        except (TypeError, ValueError):
            self.problems.append(f"{where}: {stored!r} is not comparable with recomputed {fresh!r}")
            return
        if isinstance(stored, bool) or not (math.isfinite(a) and math.isfinite(b)):
            self.problems.append(f"{where}: non-finite or boolean value {stored!r} against {fresh!r}")
            return
        group = where.split("[", 1)[0]
        self.max_diff[group] = max(self.max_diff.get(group, 0.0), abs(a - b))
        if not math.isclose(a, b, rel_tol=rel, abs_tol=absolute):
            self.problems.append(f"{where}: stored {a!r} differs from recomputed {b!r}")

    def equal(self, where: str, stored: Any, fresh: Any) -> None:
        self.count += 1
        if type(stored) is not type(fresh) and not (
            isinstance(stored, (int, float)) and isinstance(fresh, (int, float))
            and not isinstance(stored, bool) and not isinstance(fresh, bool)
        ):
            self.problems.append(f"{where}: stored {stored!r} and recomputed {fresh!r} differ in type")
        elif stored != fresh:
            self.problems.append(f"{where}: stored {stored!r} differs from recomputed {fresh!r}")

    def mapping(self, where: str, stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> None:
        """Compare two flat mappings of numbers key by key (the key sets must be equal)."""
        if set(stored) != set(fresh):
            self.count += 1
            self.problems.append(f"{where}: keys {sorted(stored)} differ from recomputed {sorted(fresh)}")
            return
        for key in sorted(stored):
            if isinstance(fresh[key], (int, float)) and not isinstance(fresh[key], bool):
                if isinstance(fresh[key], int) and isinstance(stored[key], int):
                    self.equal(f"{where}.{key}", stored[key], fresh[key])
                else:
                    self.close(f"{where}.{key}", stored[key], fresh[key])
            else:
                self.equal(f"{where}.{key}", stored[key], fresh[key])


# --------------------------------------------------------------------------- inputs


@dataclass
class Inputs:
    """The frozen design and every saved file the bundle depends on, read once."""

    root: Path
    design: contract.Design
    files: dict[str, bytes]
    _json: dict[str, Any] = field(default_factory=dict)
    _csv: dict[str, list[dict[str, str]]] = field(default_factory=dict)

    def json(self, relpath: str) -> Any:
        if relpath not in self._json:
            self._json[relpath] = parse_json(self.files[relpath], relpath)
        return self._json[relpath]

    def csv(self, relpath: str) -> list[dict[str, str]]:
        if relpath not in self._csv:
            self._csv[relpath] = parse_csv(self.files[relpath], relpath)
        return self._csv[relpath]

    def hashes(self) -> dict[str, str]:
        return {name: sha256_bytes(data) for name, data in sorted(self.files.items())}

    def package_files(self, package: str) -> list[str]:
        prefix = f"{ROUND3_NAME}/{package}/"
        return sorted(name for name in self.files if name.startswith(prefix))


def design_chain(design: contract.Design) -> list[str]:
    """Design hashes from the frozen design to the one in force."""
    return [*(str(a["parent_design_sha256"]) for a in design.data["amendments"]), design.sha256]


def load_inputs(root: Path = ROOT, *, enforce_frozen: bool = True) -> Inputs:
    """Read the design, its reviews and every file under the four package directories."""
    try:
        design = contract.load_design_path(
            root / DESIGN_RELPATH, expected_sha256=FROZEN_DESIGN_SHA256 if enforce_frozen else None
        )
        reviews = (root / REVIEWS_RELPATH).read_bytes()
        contract.check_frozen_reviews(reviews, design.sha256, REVIEWS_RELPATH)
    except (contract.Round3Error, OSError) as error:
        raise Round3ReportError(f"frozen design or reviews failed verification: {error}") from error
    if enforce_frozen:
        chain = design_chain(design)
        require(chain[0] == FREEZE_DESIGN_SHA256, "the design chain does not start at the frozen design")
    files: dict[str, bytes] = {DESIGN_RELPATH: design.raw, REVIEWS_RELPATH: reviews}
    for package in PACKAGES:
        directory = root / ROUND3_NAME / package
        require(directory.is_dir(), f"package directory {package} is missing")
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise Round3ReportError(f"{path} is a symbolic link")
            if path.is_file():
                files[path.relative_to(root).as_posix()] = path.read_bytes()
    return Inputs(root=root, design=design, files=files)


def package_dir(package: str) -> str:
    return f"{ROUND3_NAME}/{package}"


# --------------------------------------------------------------------------- receipts and history


def _receipt_json(inp: Inputs, package: str, name: str) -> dict[str, Any]:
    value = inp.json(f"{package_dir(package)}/receipts/{name}")
    require(isinstance(value, dict), f"{package}/receipts/{name} is not an object")
    return dict(value)


def verify_receipts(inp: Inputs) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Exactly the expected runs, the committed outputs are the allowlisted ones, hashes match the receipts.

    Returns the deterministic run record (no timestamps, pids or durations) and the problems.
    """
    design = inp.design
    chain = design_chain(design)
    pinned = {"freeze": chain[0], "current": chain[-1]}
    record: dict[str, list[dict[str, Any]]] = {}
    problems: list[str] = []
    for package in PACKAGES:
        directory = package_dir(package)
        receipts = f"{directory}/receipts/"
        names = sorted(name for name in inp.files if name.startswith(receipts))
        plan = RUN_PLAN[package]
        expected = {f"{receipts}started_{run:04d}.json" for run, _, _ in plan}
        expected |= {f"{receipts}finished_{run:04d}.json" for run, _, _ in plan}
        expected |= {f"{receipts}failed/failure_{run:04d}.json" for run, status, _ in plan if status == "failed"}
        if set(names) != expected:
            problems.append(f"{package}: receipts differ from the expected runs: missing "
                            f"{sorted(expected - set(names))}, unexpected {sorted(set(names) - expected)}")
            continue
        runs: list[dict[str, Any]] = []
        success_hashes: dict[str, str] = {}
        for run, status, which in plan:
            tag = f"{package} run {run}"
            started = _receipt_json(inp, package, f"started_{run:04d}.json")
            finished = _receipt_json(inp, package, f"finished_{run:04d}.json")
            gate = started.get("gate")
            if not isinstance(gate, dict):
                problems.append(f"{tag}: the started receipt has no gate record")
                continue
            if finished.get("status") != status or finished.get("run") != run:
                problems.append(f"{tag}: finished receipt records status {finished.get('status')!r}, expected {status!r}")
            if gate.get("design_sha256") != pinned[which] or started.get("design_sha256", pinned[which]) != pinned[which]:
                problems.append(f"{tag}: pinned design {gate.get('design_sha256')} is not the {which} design")
            if gate.get("package") != package or gate.get("base_commit") != design.base_sha:
                problems.append(f"{tag}: gate names another package or base commit")
            if gate.get("amendments_applied") != chain.index(pinned[which]):
                problems.append(f"{tag}: amendments applied {gate.get('amendments_applied')} do not match the pinned design")
            if not (gate.get("source_clean") is True and gate.get("archive_unchanged_since_base") is True):
                problems.append(f"{tag}: the gate did not record a clean source and unchanged archive")
            checks = gate.get("checks")
            if not (isinstance(checks, dict) and checks.get("memberships") is True and checks.get("scorer") is True
                    and checks.get("environment") is True):
                problems.append(f"{tag}: the gate did not run the membership, scorer and environment checks")
            if started.get("head", gate.get("head_commit")) != gate.get("head_commit"):
                problems.append(f"{tag}: started receipt head differs from the gate head commit")
            if started.get("seed", design.data["protocol"]["seed"]) != design.data["protocol"]["seed"]:
                problems.append(f"{tag}: seed differs from the design")
            if started.get("streams", design.data["protocol"]["streams"][package]) != design.data["protocol"]["streams"][package]:
                problems.append(f"{tag}: streams differ from the design")
            entry: dict[str, Any] = {
                "run": run,
                "status": status,
                "design_sha256": pinned[which],
                "head_commit": gate.get("head_commit"),
                "src_tree": gate.get("src_tree"),
                "tools_tree": gate.get("tools_tree"),
                "freeze_commit": gate.get("freeze_commit"),
            }
            if status == "failed":
                failure_path = f"{receipts}failed/failure_{run:04d}.json"
                failure = _receipt_json(inp, package, f"failed/failure_{run:04d}.json")
                recorded = str(finished.get("failure_receipt", "")).replace("\\", "/")
                if recorded != failure_path:
                    problems.append(f"{tag}: the finished receipt names {recorded!r}, not {failure_path!r}")
                if sha256_bytes(inp.files[failure_path]) != FAILURE_RECEIPT_SHA256:
                    problems.append(f"{tag}: the preserved failure receipt differs from the hash recorded in the design review")
                if failure.get("head") != started.get("head") or failure.get("run") != run:
                    problems.append(f"{tag}: the failure receipt belongs to another run")
                entry["failure"] = {"stage": failure.get("stage"), "error_type": failure.get("error_type"),
                                    "receipt_sha256": FAILURE_RECEIPT_SHA256}
            else:
                keys = [key for key in HASH_KEYS if key in finished]
                if len(keys) != 1 or not isinstance(finished[keys[0]], dict):
                    problems.append(f"{tag}: the success receipt carries no output hash table")
                else:
                    success_hashes = dict(finished[keys[0]])
            runs.append(entry)
        record[package] = runs
        problems += _allowlist_problems(inp, package, success_hashes)
    return record, problems


def _allowlist_problems(inp: Inputs, package: str, receipt_hashes: Mapping[str, str]) -> list[str]:
    """The committed non-receipt files are the allowlisted outputs of the one successful run, with its hashes."""
    design = inp.design
    directory = package_dir(package)
    outputs = [name for name in inp.package_files(package) if not name.startswith(f"{directory}/receipts/")]
    problems = [f"{package}: output {problem}" for problem in contract.check_outputs_allowed(design, package, outputs)]
    on_disk = {PurePosixPath(name).relative_to(directory).as_posix(): name for name in outputs}
    extras = EXTRA_OUTPUTS.get(package, {})
    required = {*receipt_hashes, "run_metadata.json"}
    if set(on_disk) != required | set(extras):
        problems.append(f"{package}: committed outputs {sorted(on_disk)} differ from the receipt's "
                        f"{sorted(required | set(extras))}")
        return problems
    for name, expected in sorted(receipt_hashes.items()):
        if sha256_bytes(inp.files[on_disk[name]]) != expected:
            problems.append(f"{package}: {name} does not match the hash in the success receipt")
    for name, expected in sorted(extras.items()):
        if sha256_bytes(inp.files[on_disk[name]]) != expected:
            problems.append(f"{package}: {name} differs from its recorded hash")
    limit = float(design.package(package)["outputs"]["retained_max_mb"]) * 1_000_000
    total = sum(len(inp.files[name]) for name in outputs)
    if total > limit:
        problems.append(f"{package}: retained outputs are {total} bytes, over the {limit:.0f} byte limit")
    return problems


def verify_history(inp: Inputs, record: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    """Check the receipts against git history instead of the live tree.

    The run gate pins every ``src`` and ``tools`` file at the base commit for the live tree. After the runs, Package E
    edits two pinned tools, so the live check cannot be repeated. Here each run's recorded commit must hold the
    recorded source and tools trees and the pinned design, with no pinned file changed since the base. The package's
    own code and the gate files must be unchanged since the run, files of the pinned set that changed later must lie
    outside the import closure of the runner, outputs and receipts must never have been modified or deleted since the
    freeze, and the archived evidence must equal the base commit.
    """
    root, design = inp.root, inp.design
    base = design.base_sha
    problems: list[str] = []
    git = contract.git
    try:
        head = contract.resolve_commit(root, "HEAD")
        freeze = contract.find_freeze_commit(root, base, head)
    except contract.Round3Error as error:
        return [f"history: {error}"]
    for package in PACKAGES:
        directory = package_dir(package)
        tracked = set(git(root, "ls-files", "--", directory).stdout.split("\n")) - {""}
        if tracked != set(inp.package_files(package)):
            problems.append(f"history: {package} files on disk are not exactly the tracked files")
        try:
            contract.verify_no_deleted_outputs(root, design, package, freeze)
        except contract.Round3Error as error:
            problems.append(f"history: {error}")
    changed = git(root, "log", "--diff-filter=MD", "--name-only", "--format=", f"{freeze}..HEAD", "--",
                  *[package_dir(p) for p in PACKAGES]).stdout.split()
    if changed:
        problems.append(f"history: committed outputs or receipts were modified or deleted after the freeze: {sorted(set(changed))[:5]}")
    for package, runs in record.items():
        for entry in runs:
            tag = f"history: {package} run {entry['run']}"
            run_head = str(entry["head_commit"])
            try:
                resolved = contract.resolve_commit(root, run_head)
            except contract.Round3Error as error:
                problems.append(f"{tag}: {error}")
                continue
            if resolved != run_head or entry["freeze_commit"] != freeze:
                problems.append(f"{tag}: recorded commit or freeze commit is not the one derived from history")
            if not (contract.is_ancestor(root, freeze, run_head) and contract.is_ancestor(root, run_head, head)):
                problems.append(f"{tag}: the run commit is not between the freeze commit and HEAD")
                continue
            for relpath, key in (("src", "src_tree"), ("tools", "tools_tree")):
                actual = git(root, "rev-parse", f"{run_head}:{relpath}").stdout.strip()
                if actual != entry[key]:
                    problems.append(f"{tag}: {relpath} tree at the run commit is {actual}, the receipt records {entry[key]}")
            try:
                at_run = contract.design_sha256(contract.git_show(root, run_head, DESIGN_RELPATH))
            except contract.Round3Error as error:
                problems.append(f"{tag}: {error}")
            else:
                if at_run != entry["design_sha256"]:
                    problems.append(f"{tag}: the design at the run commit is {at_run}, the receipt pins {entry['design_sha256']}")
            drift = git(root, "diff", "--name-only", "--no-renames", "--diff-filter=MDT", base, run_head, "--", "src",
                        "tools").stdout.split()
            if drift:
                problems.append(f"{tag}: pinned source changed between the base and the run commit: {drift[:5]}")
    for package in PACKAGES:
        run_head = str(record[package][-1]["head_commit"]) if record.get(package) else ""
        if not run_head:
            continue
        code = [*CODE_FILES[package], *contract.GATE_FILES]
        moved = git(root, "diff", "--name-only", "--no-renames", run_head, "HEAD", "--", *code, check=False).stdout.split()
        if moved:
            problems.append(f"history: {package} code or the gate changed since its run commit: {moved}")
        later = git(root, "diff", "--name-only", "--no-renames", "--diff-filter=MDT", run_head, "HEAD", "--", "src",
                    "tools", check=False).stdout.split()
        try:
            closure = contract.import_closure(root, list(CODE_FILES[package]))
        except (OSError, SyntaxError) as error:
            problems.append(f"history: cannot compute the import closure of {package}: {error}")
            continue
        overlap = sorted(set(later) & closure)
        if overlap:
            problems.append(f"history: files in the import closure of the {package} runner changed after its run: {overlap}")
    problems += [f"history: {line}" for line in r2.check_preservation(root, base, PRESERVED_PATHS)]
    return problems


# --------------------------------------------------------------------------- independent recomputation


def _stream(design: contract.Design, package: str, name: str) -> np.random.Generator:
    return contract.stream(design, package, name)


def _percentile_pair(draws: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray(np.percentile(draws, 2.5, axis=axis)), np.asarray(np.percentile(draws, 97.5, axis=axis)))


def _grid() -> list[tuple[int, int]]:
    return [(layer, head) for layer in range(12) for head in range(12)]


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def addone_two_sided(draws: np.ndarray) -> float:
    b = draws.size
    low = (1 + int((draws <= 0).sum())) / (b + 1)
    high = (1 + int((draws >= 0).sum())) / (b + 1)
    return float(min(1.0, 2.0 * min(low, high)))


def recompute_heads(inp: Inputs, cmp: Comparator) -> None:
    """Head effects, ranks, intervals, contrasts, sign-flip adjustment and readout-null summaries from the per-row scores."""
    base = f"{package_dir('heads')}/"
    design = inp.design
    results = inp.json(base + "results.json")
    grid = _grid()
    slot = {head: index for index, head in enumerate(grid)}
    # Per-edit corrupted scores and per-row patched scores -> signed patched-minus-corrupted, motif minus sham.
    corrupted: dict[tuple[str, int, str], float] = {}
    edit_index: dict[tuple[str, int], int] = {}
    for row in inp.csv(base + "edit_baselines.csv"):
        key = (row["sequence_id"], int(row["candidate_index"]))
        edit_index.setdefault(key, len(edit_index))
        corrupted[(*key, row["role"])] = fnum(row["corrupted_score"])
    edit_keys = list(edit_index)
    n_edits = len(edit_keys)
    cmp.equal("heads.edits", results["observations"]["edits"], n_edits)
    patched = np.full((len(grid), n_edits, 2), np.nan)
    rows = inp.csv(base + "edit_scores.csv")
    cmp.equal("heads.score_rows", len(rows), len(grid) * n_edits * 2)
    for row in rows:
        h = slot[(int(row["layer"]), int(row["head"]))]
        e = edit_index[(row["sequence_id"], int(row["candidate_index"]))]
        role = {"motif": 0, "sham": 1}[row["role"]]
        require(np.isnan(patched[h, e, role]), "a patched score row is duplicated")
        patched[h, e, role] = fnum(row["patched_score"])
    require(bool(np.isfinite(patched).all()), "patched scores are incomplete or non-finite")
    base_scores = np.array([[corrupted[(*key, "motif")], corrupted[(*key, "sham")]] for key in edit_keys])
    change = patched - base_scores[None]
    contrast = change[:, :, 0] - change[:, :, 1]
    # Sequence order and genomic blocks come from the stored sequence values of head 0/0.
    stored_values = inp.csv(base + "sequence_values.csv")
    sequences: list[str] = []
    block_code: dict[str, int] = {}
    for row in stored_values:
        if row["layer"] == "0" and row["head"] == "0":
            sequences.append(row["sequence_id"])
            block_code[row["sequence_id"]] = int(row["block_code"])
    n_sequences = len(sequences)
    sequence_index = {s: i for i, s in enumerate(sequences)}
    edit_sequence = np.array([sequence_index[key[0]] for key in edit_keys])
    counts_per_sequence = np.bincount(edit_sequence, minlength=n_sequences)
    y = np.zeros((len(grid), n_sequences))
    for e in range(n_edits):
        y[:, edit_sequence[e]] += contrast[:, e]
    y /= counts_per_sequence
    cmp.equal("heads.sequences", results["observations"]["sequences"], n_sequences)
    cmp.equal("heads.sequence_value_rows", len(stored_values), len(grid) * n_sequences)
    seen: set[tuple[int, int, str]] = set()
    for row in stored_values:
        triple = (int(row["layer"]), int(row["head"]), row["sequence_id"])
        require(triple not in seen, "a sequence value row is duplicated")
        seen.add(triple)
        cmp.equal("heads.block_code", int(row["block_code"]), block_code[row["sequence_id"]])
        cmp.close("heads.sequence_value", fnum(row["value"]), y[slot[(triple[0], triple[1])], sequence_index[triple[2]]])
    codes = np.array([block_code[s] for s in sequences])
    unique_codes, block_index = np.unique(codes, return_inverse=True)
    n_blocks = len(unique_codes)
    block_counts = np.bincount(block_index, minlength=n_blocks).astype(float)
    cmp.equal("heads.blocks", results["observations"]["blocks"], n_blocks)
    cmp.equal("heads.patched_examples", results["observations"]["patched_examples"], int(patched.size))
    sums = np.zeros((n_blocks, len(grid)))
    for s in range(n_sequences):
        sums[block_index[s]] += y[:, s]
    effects = y.mean(axis=1)
    mean = sums.sum(axis=0) / n_sequences
    cr0 = np.sqrt(((sums - block_counts[:, None] * mean) ** 2).sum(axis=0)) / n_sequences
    t = np.where(cr0 >= CR0_FLOOR, mean / np.where(cr0 >= CR0_FLOOR, cr0, 1.0), 0.0)
    for row in inp.csv(base + "effect_matrix.csv"):
        layer = int(row["layer"])
        for head in range(12):
            cmp.close("heads.effect_matrix", fnum(row[f"head_{head}"]), effects[slot[(layer, head)]])
    # One shared resample array drawn first from the block-bootstrap stream, as the design freezes.
    draws = int(design.data["protocol"]["bootstrap_draws"])
    resample = _stream(design, "heads", "block_bootstrap").integers(0, n_blocks, size=(draws, n_blocks))
    multiplicity = (resample[:, :, None] == np.arange(n_blocks)).sum(axis=1).astype(float)
    denominator = multiplicity @ block_counts
    theta = (multiplicity @ sums) / denominator[:, None]
    low, high = _percentile_pair(theta)
    flips = int(design.data["protocol"]["randomization_draws"])
    signs = _stream(design, "heads", "sign_flip").integers(0, 2, size=(flips, n_blocks)) * 2 - 1
    maxima = np.empty(flips)
    for start in range(0, flips, 500):
        flipped = signs[start:start + 500, :, None] * sums[None]
        m = flipped.sum(axis=1) / n_sequences
        spread = np.sqrt(((flipped - block_counts[None, :, None] * m[:, None, :]) ** 2).sum(axis=1)) / n_sequences
        flipped_t = np.where(spread >= CR0_FLOOR, m / np.where(spread >= CR0_FLOOR, spread, 1.0), 0.0)
        maxima[start:start + 500] = np.abs(flipped_t).max(axis=1)
    adjusted = np.array([(1 + int((maxima >= abs(v)).sum())) / (flips + 1) for v in t])
    selected = slot[SELECTED_HEAD]
    ranks = [1 + int((effects > value).sum()) for value in effects]
    table = inp.csv(base + "head_effects.csv")
    cmp.equal("heads.head_rows", len(table), len(grid))
    for row in table:
        h = slot[(int(row["layer"]), int(row["head"]))]
        cmp.close("heads.effect", fnum(row["effect"]), effects[h])
        cmp.close("heads.ci_low", fnum(row["ci_low"]), low[h])
        cmp.close("heads.ci_high", fnum(row["ci_high"]), high[h])
        cmp.close("heads.t_cr0", fnum(row["t_cr0"]), t[h])
        cmp.close("heads.cr0", fnum(row["cr0"]), cr0[h])
        cmp.equal("heads.cr0_flagged", int(row["cr0_flagged"]), int(cr0[h] < CR0_FLOOR))
        cmp.close("heads.adjusted_p", fnum(row["signflip_adjusted_p"]), adjusted[h], rel=0.0, absolute=1e-15)
        cmp.equal("heads.rank", int(row["rank_by_effect"]), ranks[h])
        cmp.equal("heads.selected_flag", int(row["selected"]), int(h == selected))
    stored_maxima = inp.csv(base + "signflip_max_abs_t.csv")
    cmp.equal("heads.signflip_rows", len(stored_maxima), flips)
    for row, value in zip(stored_maxima, maxima, strict=True):
        cmp.close("heads.signflip_max", fnum(row["max_abs_t"]), value)
    # Headline summary in results.json.
    sel = results["selected_head"]
    cmp.equal("heads.selected.layer", sel["layer"], SELECTED_HEAD[0])
    cmp.equal("heads.selected.head", sel["head"], SELECTED_HEAD[1])
    cmp.close("heads.selected.effect", sel["effect"], effects[selected])
    cmp.close("heads.selected.ci_low", sel["ci_low"], low[selected])
    cmp.close("heads.selected.ci_high", sel["ci_high"], high[selected])
    cmp.close("heads.selected.t_cr0", sel["t_cr0"], t[selected])
    cmp.close("heads.selected.adjusted_p", sel["signflip_adjusted_p"], adjusted[selected], rel=0.0, absolute=1e-15)
    value = effects[selected]
    larger, at_least = int((effects > value).sum()), int((effects >= value).sum())
    cmp.mapping("heads.selected.rank", {k: v for k, v in sel["rank"].items() if k != "exact_enumeration"}, {
        "heads": len(grid), "selected_effect": float(value), "best_rank": 1 + larger, "worst_rank": at_least,
        "tied_with_selected": at_least - larger - 1,
        "random_head_prob_effect_ge_selected": at_least / len(grid),
        "random_head_prob_effect_gt_selected": larger / len(grid),
    })
    same_layer = [i for i, (layer, _) in enumerate(grid) if layer == SELECTED_HEAD[0] and i != selected]
    others = [i for i in range(len(grid)) if i != selected]
    contrasts: dict[str, dict[str, Any]] = {}
    for name, reference in (("vs_other_143", others), ("vs_other_11_same_layer", same_layer)):
        values = y[selected] - y[reference].mean(axis=0)
        block_sum = np.zeros(n_blocks)
        for s in range(n_sequences):
            block_sum[block_index[s]] += values[s]
        stat = (multiplicity @ block_sum) / denominator
        c_low, c_high = np.percentile(stat, [2.5, 97.5])
        contrasts[name] = {"reference_heads": len(reference), "estimate": float(values.mean()), "ci_low": float(c_low),
                           "ci_high": float(c_high), "p_unadjusted": addone_two_sided(stat), "draws": draws}
    holm = holm_adjust([contrasts["vs_other_143"]["p_unadjusted"], contrasts["vs_other_11_same_layer"]["p_unadjusted"]])
    contrasts["vs_other_143"]["p_holm"], contrasts["vs_other_11_same_layer"]["p_holm"] = holm
    for name, fresh in contrasts.items():
        cmp.mapping(f"heads.contrast.{name}", results["specificity_contrasts"][name], fresh)
        cmp.close(f"heads.holm.{name}", results["holm_family_A2"][name], fresh["p_holm"])
    flipping = results["multiplicity_signflip"]
    argmax = int(np.abs(t).argmax())
    cmp.equal("heads.signflip.draws", flipping["draws"], flips)
    cmp.equal("heads.signflip.denominator", flipping["p_denominator"], flips + 1)
    cmp.close("heads.signflip.observed_max", flipping["observed_max_abs_t"], float(np.abs(t).max()))
    cmp.equal("heads.signflip.argmax", flipping["observed_argmax_head"], f"{grid[argmax][0]}/{grid[argmax][1]}")
    cmp.equal("heads.signflip.significant", flipping["heads_with_adjusted_p_le_0.05"], int((adjusted <= 0.05).sum()))
    cmp.equal("heads.signflip.flagged", flipping["cr0_flagged_heads"],
              [f"{grid[i][0]}/{grid[i][1]}" for i in np.flatnonzero(cr0 < CR0_FLOOR)])
    quantiles = np.quantile(maxima, TAIL_QUANTILES)
    cmp.mapping("heads.signflip.quantiles", flipping["null_max_abs_t_quantiles"],
                {str(q): float(v) for q, v in zip(TAIL_QUANTILES, quantiles, strict=True)})
    cmp.mapping("heads.effect_range", results["head_effect_range"], {
        "min": float(effects.min()), "max": float(effects.max()), "mean": float(effects.mean()),
        "median": float(np.median(effects)), "heads_with_ci_excluding_zero": int(((low > 0) | (high < 0)).sum()),
    })
    # Readout nulls: summaries recomputed from the saved per-draw statistics.
    nulls = results["readout_nulls"]
    observed = nulls["observed_projected_through_true_readout"]
    cmp.close("heads.readout.observed.selected", observed["selected_head"], effects[selected], rel=1e-5, absolute=1e-7)
    cmp.close("heads.readout.observed.maximum", observed["across_head_maximum"], effects.max(), rel=1e-5, absolute=1e-7)
    cmp.close("heads.readout.observed.max_abs", observed["across_head_max_abs"], np.abs(effects).max(), rel=1e-5, absolute=1e-7)
    cmp.close("heads.readout.observed.studentized", observed["studentized_maximum"], t.max(), rel=1e-4, absolute=1e-5)
    require(nulls["max_gap_projected_vs_decision_score_effects"] < 1e-7, "projected and decision-score effects disagree")
    per_null: dict[str, list[dict[str, str]]] = {}
    for row in inp.csv(base + "readout_null_draws.csv"):
        per_null.setdefault(row["null"], []).append(row)
    permutations = int(design.data["protocol"]["label_permutations"])
    cmp.equal("heads.readout.nulls", sorted(per_null), ["within_chromosome_permutation", "within_pair_swap"])
    for name, draw_rows in per_null.items():
        stored = nulls[name]
        cmp.equal(f"heads.readout.{name}.draws", len(draw_rows), permutations)
        cmp.equal(f"heads.readout.{name}.order", [int(r["draw"]) for r in draw_rows], list(range(permutations)))
        converged = np.array([int(r["converged"]) for r in draw_rows], dtype=bool)
        cmp.equal(f"heads.readout.{name}.converged", stored["converged_fits"], int(converged.sum()))
        cmp.equal(f"heads.readout.{name}.nonconverged", stored["nonconverged_fits"], int((~converged).sum()))
        norms = np.array([fnum(r["readout_norm"]) for r in draw_rows])
        cmp.mapping(f"heads.readout.{name}.norm", stored["readout_norm"], {
            "true": nulls["true_readout_norm"], "shuffled_min": float(norms.min()),
            "shuffled_mean": float(norms.mean()), "shuffled_max": float(norms.max()),
        })
        for stat in ("selected_head", "across_head_maximum", "across_head_max_abs", "studentized_maximum"):
            shuffled = np.array([fnum(r[stat]) for r in draw_rows])
            summary = stored["statistics"][stat]
            cmp.equal(f"heads.readout.{name}.{stat}.draws", summary["draws"], shuffled.size)
            cmp.close(f"heads.readout.{name}.{stat}.tail", summary["tail_fraction"],
                      (1 + int((shuffled >= summary["observed"]).sum())) / (1 + shuffled.size), rel=0.0, absolute=1e-15)
            cmp.close(f"heads.readout.{name}.{stat}.mean", summary["shuffled_mean"], float(shuffled.mean()))
            cmp.mapping(f"heads.readout.{name}.{stat}.quantiles", summary["quantiles"],
                        {str(q): float(v) for q, v in zip(TAIL_QUANTILES, np.quantile(shuffled, TAIL_QUANTILES), strict=True)})
    # Replay of the archived head 5/8 effect, from the saved per-row comparison.
    replay = inp.json(base + "replay_and_validation.json")
    rows_e = replay["replay"]["rows"]
    cmp.equal("heads.replay.rows", len(rows_e), 2 * n_edits)
    differences = {tuple(r["key"]): abs(r["e_ours"] - r["e_other"]) for r in rows_e}
    cmp.close("heads.replay.max_abs_e", replay["replay"]["max_abs_e"], max(differences.values()))
    by_edit: dict[tuple[str, int], dict[str, tuple[float, float]]] = {}
    for r in rows_e:
        by_edit.setdefault((r["key"][0], int(r["key"][1])), {})[r["key"][2]] = (r["e_ours"], r["e_other"])
    c_diff = [abs((v["motif"][0] - v["sham"][0]) - (v["motif"][1] - v["sham"][1])) for v in by_edit.values()]
    cmp.close("heads.replay.max_abs_c", replay["replay"]["max_abs_c"], max(c_diff))
    cmp.close("heads.replay.effect_grid", replay["selected_head_effect_grid"], effects[selected])
    cmp.close("heads.replay.effect_difference", replay["selected_head_effect_abs_difference"],
              abs(replay["selected_head_effect_grid"] - replay["selected_head_effect_archived"]))
    require(replay["optimized_vs_single"]["passed"] is True and not replay["optimized_vs_single"]["failures"],
            "the optimized-versus-single-example check did not pass")
    require(replay["replay"]["keys_equal"] is True, "the replay row keys differ from the archive")


def describe(values: np.ndarray) -> dict[str, float | int]:
    q = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(values.size), "min": float(values.min()), "p05": float(q[0]), "p25": float(q[1]),
            "median": float(q[2]), "p75": float(q[3]), "p95": float(q[4]), "max": float(values.max()),
            "mean": float(values.mean())}


def recompute_native(inp: Inputs, cmp: Comparator) -> None:
    """Case, cluster and interval estimates, floors, exceedance and dose counts from the 438 saved query scores."""
    base = f"{package_dir('native')}/"
    design = inp.design
    summary = inp.json(base + "summary.json")
    result = summary["result"]
    queries = inp.csv(base + "query_scores.csv")
    cases = inp.csv(base + "case_scores.csv")
    clusters_table = inp.csv(base + "cluster_scores.csv")
    column = {name: np.array([fnum(r[name]) for r in queries]) for name in (
        "width", "js_repeat", "js_identity_0_0", "js_identity_5_8", "js_weak", "js_strong", "js_variant_replay",
        "js_sham_replay", "archived_variant_js", "archived_sham_js", "weak_masked", "strong_masked", "weak_clipped",
        "strong_clipped")}
    case_index = np.array([int(r["case_index"]) for r in queries])
    n_cases = len(cases)
    case_cluster = np.array([int(r["cluster"]) for r in cases])
    cluster_ids = np.unique(case_cluster)
    cmp.mapping("native.membership", {"cases": summary["membership"]["cases"], "clusters": summary["membership"]["clusters"],
                                      "queries": summary["membership"]["queries"]},
                {"cases": n_cases, "clusters": int(cluster_ids.size), "queries": len(queries)})
    sizes = Counter(Counter(case_cluster.tolist()).values())
    cmp.equal("native.cluster_sizes", summary["membership"]["cluster_size_histogram"],
              {str(k): sizes[k] for k in sorted(sizes)})

    def case_values(values: np.ndarray) -> np.ndarray:
        return np.array([np.average(values[case_index == k], weights=column["width"][case_index == k])
                         for k in range(n_cases)])

    def cluster_values(values: np.ndarray) -> np.ndarray:
        return np.array([values[case_cluster == c].mean() for c in cluster_ids])

    per_case = {name: case_values(column[f"js_{name}"]) for name in ("repeat", "identity_0_0", "identity_5_8", "weak", "strong")}
    stored_variant = np.array([fnum(r["archived_variant"]) for r in cases])
    stored_sham = np.array([fnum(r["archived_sham"]) for r in cases])
    # The archived case values are width-weighted means of the archived query values.
    for name, stored, queries_col in (("variant", stored_variant, "archived_variant_js"), ("sham", stored_sham, "archived_sham_js")):
        for k, value in enumerate(case_values(column[queries_col])):
            cmp.close(f"native.archived_case_{name}", stored[k], value)
    per_cluster = {name: cluster_values(values) for name, values in per_case.items()}
    per_cluster["archived_variant"] = cluster_values(stored_variant)
    per_cluster["archived_sham"] = cluster_values(stored_sham)
    for row in clusters_table:
        k = int(np.flatnonzero(cluster_ids == int(row["cluster"]))[0])
        for name in ("repeat", "identity_0_0", "identity_5_8", "weak", "strong", "archived_variant", "archived_sham"):
            cmp.close(f"native.cluster_scores.{name}", fnum(row[name]), per_cluster[name][k])
    draws = int(design.data["protocol"]["bootstrap_draws"])
    n = cluster_ids.size
    idx = _stream(design, "native", "block_bootstrap").integers(0, n, size=(draws, n))

    def interval(values: np.ndarray) -> dict[str, float]:
        low, high = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
        return {"estimate": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}

    cv = per_cluster
    primary = {
        "weak": cv["weak"], "strong": cv["strong"], "archived_sham": cv["archived_sham"],
        "strong_minus_weak": cv["strong"] - cv["weak"],
        "weak_minus_archived_sham": cv["weak"] - cv["archived_sham"],
        "strong_minus_archived_sham": cv["strong"] - cv["archived_sham"],
    }
    supplementary = {
        "archived_variant": cv["archived_variant"],
        "archived_variant_minus_archived_sham": cv["archived_variant"] - cv["archived_sham"],
        "repeat_forward": cv["repeat"], "identity_hook_0_0": cv["identity_0_0"], "identity_hook_5_8": cv["identity_5_8"],
    }
    table = {row["quantity"]: row for row in inp.csv(base + "intervals.csv")}
    cmp.equal("native.interval_rows", sorted(table), sorted({**primary, **supplementary}))
    for name, values in {**primary, **supplementary}.items():
        fresh = interval(values)
        stored = result["intervals"][name] if name in primary else result["supplementary_intervals_same_resamples"][name]
        cmp.mapping(f"native.interval.{name}", stored, fresh)
        cmp.mapping(f"native.interval_csv.{name}", {k: fnum(table[name][k]) for k in ("estimate", "ci_low", "ci_high")}, fresh)
    # Floors, exceedance, dose ordering, ablation extent.
    components = {"repeat_forward": column["js_repeat"], "identity_hook_0_0": column["js_identity_0_0"],
                  "identity_hook_5_8": column["js_identity_5_8"]}
    floor = float(max(v.max() for v in components.values()))
    cmp.close("native.floor", result["floors"]["value"], floor, rel=0.0, absolute=0.0)
    for name, values in components.items():
        stored = result["floors"]["components"][name]
        cmp.mapping(f"native.floor_component.{name}",
                    {k: v for k, v in stored.items()},
                    {**describe(values), "nonzero_queries": int((values > 0).sum()),
                     "at_or_above_1e-12_queries": int((values >= 1e-12).sum())})
    subjects = {
        "weak": (column["js_weak"], per_case["weak"]), "strong": (column["js_strong"], per_case["strong"]),
        "archived_variant": (column["archived_variant_js"], stored_variant),
        "archived_sham": (column["archived_sham_js"], stored_sham),
    }
    for name, (per_query, case_level) in subjects.items():
        cmp.mapping(f"native.exceedance.{name}", {k: v for k, v in result["floor_exceedance"][name].items()
                                                  if k not in ("median_minus_floor_query", "median_to_floor_ratio")}, {
            "queries_above_floor": int((per_query > floor).sum()), "queries": int(per_query.size),
            "cases_above_floor": int((case_level > floor).sum()), "cases": int(case_level.size)})
        cmp.close(f"native.median_minus_floor.{name}", result["floor_exceedance"][name]["median_minus_floor_query"],
                  float(np.median(per_query) - floor))
        cmp.mapping(f"native.distribution.query.{name}", result["distributions"]["query_level"][name], describe(per_query))
        cmp.mapping(f"native.distribution.case.{name}", result["distributions"]["case_level"][name], describe(case_level))
        cmp.mapping(f"native.distribution.cluster.{name}", result["distributions"]["cluster_level"][name],
                    describe(cv[name]))
    strong_q, weak_q = column["js_strong"], column["js_weak"]
    dose = result["dose_ordering"]
    cmp.mapping("native.dose", {k: v for k, v in dose.items() if k not in ("descriptive_only", "verdict", "median_query_strong_minus_weak")}, {
        "queries_strong_above_weak": int((strong_q > weak_q).sum()), "queries_equal": int((strong_q == weak_q).sum()),
        "queries_strong_below_weak": int((strong_q < weak_q).sum()),
        "clusters_strong_above_weak": int((cv["strong"] > cv["weak"]).sum()),
        "clusters_equal": int((cv["strong"] == cv["weak"]).sum()),
        "clusters_strong_below_weak": int((cv["strong"] < cv["weak"]).sum()),
    })
    cmp.close("native.dose.median", dose["median_query_strong_minus_weak"], float(np.median(strong_q - weak_q)))
    verdict = ("consistent: strong-minus-weak interval lies above 0" if interval(primary["strong_minus_weak"])["ci_low"] > 0
              else "reversed: strong-minus-weak interval lies below 0" if interval(primary["strong_minus_weak"])["ci_high"] < 0
              else "absent: strong-minus-weak interval includes 0")
    cmp.equal("native.dose.verdict", dose["verdict"], verdict)
    for name in ("weak", "strong"):
        masked = column[f"{name}_masked"]
        cmp.mapping(f"native.ablation.{name}", result["ablation_extent"][name], {
            "masked_tokens": describe(masked), "queries_clipped": int((column[f"{name}_clipped"] > 0).sum()),
            "total_clipped_tokens": int(column[f"{name}_clipped"].sum())})
        low = interval(primary[f"{name}_minus_archived_sham"])["ci_low"]
        cmp.mapping(f"native.detectable.{name}", result["detectability"][name],
                    {"ci_low_of_ablation_minus_archived_sham": low, "detectable": bool(low > 0)})
    # Archived replay acceptance: replayed against archived JS with the frozen allowance.
    replay = summary["replay"]
    for name, replayed, archived in (("variant", column["js_variant_replay"], column["archived_variant_js"]),
                                     ("sham", column["js_sham_replay"], column["archived_sham_js"])):
        difference = np.abs(replayed - archived)
        allowance = 1e-6 + 1e-3 * archived
        ratio = difference / allowance
        cmp.mapping(f"native.replay.{name}", {k: v for k, v in replay[name].items() if k != "max_relative_difference"}, {
            "max_abs_difference": float(difference.max()), "max_ratio": float(ratio.max()),
            "violations": int((difference > allowance).sum()), "weakly_checked_below_1e-5": int((archived < 1e-5).sum())})
    cmp.equal("native.replay.passed", replay["passed"], True)
    cmp.equal("native.independent_recompute.passed", summary["independent_recompute"]["passed"], True)


def _auroc_columns(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    positives = int(labels.sum())
    negatives = int(labels.size) - positives
    ranks = rankdata(scores, axis=0)
    return np.asarray((ranks[labels == 1].sum(axis=0) - positives * (positives + 1) / 2) / (positives * negatives))


def _average_precision(labels: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    y, s = labels[order], score[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[np.diff(s) != 0, True]
    precision = tp[last] / (tp[last] + fp[last])
    recall = tp[last] / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _block_draws(blocks: np.ndarray, rng: np.random.Generator, draws: int) -> Iterable[np.ndarray]:
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    for _ in range(draws):
        yield np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])


def _bootstrap_auroc(labels: np.ndarray, scores: np.ndarray, blocks: np.ndarray, rng: np.random.Generator,
                     draws: int) -> np.ndarray:
    values = []
    for index in _block_draws(blocks, rng, draws):
        if np.unique(labels[index]).size == 2:
            values.append(_auroc_columns(labels[index], scores[index]))
    require(len(values) >= max(2, draws // 2), "too few valid two-class block bootstrap draws")
    return np.asarray(values)


def recompute_transfer(inp: Inputs, cmp: Comparator) -> None:
    """Tokenizer categories, transitions and edit widths from the 13,640 saved pairs; AUROC and block intervals."""
    base = f"{package_dir('transfer')}/"
    design = inp.design
    results = inp.json(base + "results.json")
    pairs = inp.csv(base + "tokenizer_pairs.csv")
    populations: dict[str, list[dict[str, str]]] = {}
    for row in pairs:
        populations.setdefault(row["population"], []).append(row)
    stored_populations = results["tokenizer"]["populations"]
    cmp.equal("transfer.populations", sorted(populations), sorted(stored_populations))
    for population, rows in populations.items():
        for tokenizer in ("dnabert2", "nt"):
            stored = stored_populations[population][tokenizer]
            category = Counter(r[f"{tokenizer}_category"] for r in rows)
            equal_rows = [r for r in rows if r[f"{tokenizer}_category"] in ("equal_count_with_interval_mismatch", "strict_correspondence")]
            available = [r for r in rows if r[f"{tokenizer}_category"] != "unavailable"]
            where = f"transfer.{population}.{tokenizer}"
            cmp.mapping(where, {k: stored[k] for k in (
                "pairs", "available_pairs", "unavailable_pairs", "unequal_token_count", "shape_compatible",
                "interval_mismatch_any_index", "interval_mismatch_at_edit_tokens", "strict_equal_intervals",
                "mismatch_outside_edit_pairs")}, {
                "pairs": len(rows), "available_pairs": len(available), "unavailable_pairs": category["unavailable"],
                "unequal_token_count": category["unequal_token_count"], "shape_compatible": len(equal_rows),
                "interval_mismatch_any_index": category["equal_count_with_interval_mismatch"],
                "interval_mismatch_at_edit_tokens": sum(int(r[f"{tokenizer}_edit_local_mismatch"]) for r in equal_rows),
                "strict_equal_intervals": category["strict_correspondence"],
                "mismatch_outside_edit_pairs": sum(int(r[f"{tokenizer}_mismatch_outside_edit"]) for r in equal_rows)})
            for side in ("clean", "corrupted"):
                widths = Counter(int(r[f"{tokenizer}_edit_width_{side}"]) for r in available)
                cmp.equal(f"{where}.edit_width_{side}", stored[f"edit_width_{side}"]["histogram"],
                          {str(k): widths[k] for k in sorted(widths)})
                cmp.close(f"{where}.edit_width_{side}.mean", stored[f"edit_width_{side}"]["mean"],
                          float(np.mean([int(r[f"{tokenizer}_edit_width_{side}"]) for r in available])))
        cross = Counter((r["dnabert2_category"], r["nt_category"]) for r in rows)
        stored_cross = stored_populations[population]["transitions_dnabert2_to_nt"]
        fresh_cross: dict[str, dict[str, int]] = {}
        for (first, second), count in sorted(cross.items()):
            fresh_cross.setdefault(first, {})[second] = count
        cmp.equal(f"transfer.{population}.transitions", stored_cross, fresh_cross)
    csv_rows = {(r["population"], r["dnabert2_category"], r["nt_category"]): int(r["pairs"])
                for r in inp.csv(base + "tokenizer_transitions.csv")}
    fresh_rows = {}
    for population, rows in populations.items():
        for (first, second), count in Counter((r["dnabert2_category"], r["nt_category"]) for r in rows).items():
            fresh_rows[(population, first, second)] = count
    cmp.equal("transfer.transitions_csv", csv_rows, fresh_rows)
    # Predictions: AUROC, AUPRC, block-bootstrap intervals and paired differences.
    names = ("nt_residual", "nt_baseline_plus_residual", "motif_position_composition", "dnabert2_residual",
             "dnabert2_baseline_plus_residual")
    predictions = inp.csv(base + "prediction_test_predictions.csv")
    blocks_by_name = {r["name"]: int(r["block"]) for r in inp.csv(f"{package_dir('prediction')}/test_predictions.csv")}
    labels = np.array([int(r["label"]) for r in predictions])
    blocks = np.array([blocks_by_name[r["name"]] for r in predictions])
    scores = np.array([[fnum(r[name]) for name in names] for r in predictions])
    prediction = results["prediction"]
    draws = int(design.data["protocol"]["bootstrap_draws"])
    values = _bootstrap_auroc(labels, scores, blocks, _stream(design, "transfer", "block_bootstrap"), draws)
    low, high = np.quantile(values, [0.025, 0.975], axis=0)
    point = _auroc_columns(labels, scores)
    cmp.equal("transfer.blocks", prediction["blocks"], int(np.unique(blocks).size))
    metrics = {r["classifier"]: r for r in inp.csv(base + "prediction_metrics.csv")}
    for i, name in enumerate(names):
        stored = next(m for m in prediction["metrics"] if m["classifier"] == name)
        fresh = {"auroc": float(point[i]), "auprc": _average_precision(labels, scores[:, i]),
                 "auroc_ci_low": float(low[i]), "auroc_ci_high": float(high[i])}
        cmp.mapping(f"transfer.metric.{name}", {k: stored[k] for k in fresh}, fresh)
        cmp.mapping(f"transfer.metric_csv.{name}", {k: fnum(metrics[name][k]) for k in fresh}, fresh)
        cmp.equal(f"transfer.valid_draws.{name}", stored["valid_draws"], int(values.shape[0]))
    for comparison in prediction["paired_comparisons"]:
        a, b = names.index(comparison["first"]), names.index(comparison["second"])
        diff = values[:, a] - values[:, b]
        c_low, c_high = np.quantile(diff, [0.025, 0.975])
        cmp.mapping(f"transfer.paired.{comparison['first']}.{comparison['second']}",
                    {k: comparison[k] for k in ("difference", "ci_low", "ci_high")},
                    {"difference": float(point[a] - point[b]), "ci_low": float(c_low), "ci_high": float(c_high)})
    # Validation selection: highest validation AUROC, an exact tie goes to the smallest C.
    for name in ("nt_residual", "nt_baseline_plus_residual"):
        scores_by_c = prediction["selection"][name]["validation_scores"]
        best = None
        for item in sorted(scores_by_c, key=lambda s: float(s["c"])):
            if best is None or float(item["validation_auroc"]) > float(best["validation_auroc"]):
                best = item
        assert best is not None
        cmp.close(f"transfer.selected_c.{name}", prediction["selection"][name]["c"], best["c"], rel=0.0, absolute=0.0)
        stored = next(m for m in prediction["metrics"] if m["classifier"] == name)
        cmp.close(f"transfer.validation_auroc.{name}", stored["validation_auroc"], best["validation_auroc"], rel=0.0, absolute=0.0)
    # The archived classifiers replay to their archived test AUROC.
    for key, name in (("residual", "dnabert2_residual"), ("baseline_plus_residual", "dnabert2_baseline_plus_residual"),
                      ("motif_position_composition", "motif_position_composition")):
        cmp.close(f"transfer.replay.{key}", prediction["replay_dnabert2"][key]["replay_auroc"], point[names.index(name)])
    require(prediction["representation"]["all_finite"] is True and prediction["singleton_vs_batched"]["within_ceiling"] is True,
            "the NT representation audit did not pass")


def recompute_prediction(inp: Inputs, cmp: Comparator) -> None:
    """Held-out AUROC, AUPRC, paired block intervals and the validation selection of Package D from its saved scores."""
    base = f"{package_dir('prediction')}/"
    design = inp.design
    results = inp.json(base + "results.json")
    predictions = inp.csv(base + "test_predictions.csv")
    labels = np.array([int(r["label"]) for r in predictions])
    blocks = np.array([int(r["block"]) for r in predictions])
    columns = [c for c in predictions[0] if c not in ("name", "label", "block")]
    scores = np.array([[fnum(r[c]) for c in columns] for r in predictions])
    draws = int(design.data["protocol"]["bootstrap_draws"])
    values = _bootstrap_auroc(labels, scores, blocks, _stream(design, "prediction", "block_bootstrap"), draws)
    point = _auroc_columns(labels, scores)
    low, high = np.quantile(values, [0.025, 0.975], axis=0)
    cmp.equal("prediction.blocks", results["recipe"]["blocks"], int(np.unique(blocks).size))
    column_index = {c: i for i, c in enumerate(columns)}
    metrics = {(r["feature_set"], r["model"]): r for r in inp.csv(base + "test_metrics.csv")}
    cmp.equal("prediction.metric_rows", len(metrics), len(columns))
    for (feature_set, model), row in metrics.items():
        i = column_index[f"{feature_set}.{model}"]
        fresh = {"test_auroc": float(point[i]), "test_auprc": _average_precision(labels, scores[:, i]),
                 "auroc_ci_low": float(low[i]), "auroc_ci_high": float(high[i])}
        cmp.mapping(f"prediction.metric.{feature_set}.{model}", {k: fnum(row[k]) for k in fresh}, fresh)
        cmp.equal(f"prediction.valid_draws.{feature_set}.{model}", int(row["valid_draws"]), int(values.shape[0]))
    for row in inp.csv(base + "paired_intervals.csv"):
        first, second = (part.strip() for part in row["contrast"].split(" minus "))
        model = row["model"]
        if first in ("baseline_plus_residual",):
            a, b = column_index[f"{first}.{model}"], column_index[f"{second}.{model}"]
        else:
            a, b = column_index[f"{model}.{first}"], column_index[f"{model}.{second}"]
        diff = values[:, a] - values[:, b]
        c_low, c_high = np.quantile(diff, [0.025, 0.975])
        cmp.mapping(f"prediction.paired.{row['contrast']}.{model}", {k: fnum(row[k]) for k in ("estimate", "ci_low", "ci_high")},
                    {"estimate": float(point[a] - point[b]), "ci_low": float(c_low), "ci_high": float(c_high)})
    # Validation selection and convergence flags.
    by_set: dict[str, list[dict[str, str]]] = {}
    for row in inp.csv(base + "validation_scores.csv"):
        by_set.setdefault(row["feature_set"], []).append(row)
    for feature_set, rows in by_set.items():
        for model in ("archived_l2", "elastic_net"):
            grid = sorted((r for r in rows if r["model"] == model), key=lambda r: fnum(r["c"]))
            best = None
            for r in grid:
                if best is None or fnum(r["validation_auroc"]) > fnum(best["validation_auroc"]):
                    best = r
            chosen = [r["c"] for r in grid if r["selected"] == "True"]
            assert best is not None
            cmp.equal(f"prediction.selected.{feature_set}.{model}", chosen, [best["c"]])
            if model == "elastic_net":
                eligible = [r for r in grid if r["converged"] == "True"]
                top = None
                for r in eligible:
                    if top is None or fnum(r["validation_auroc"]) > fnum(top["validation_auroc"]):
                        top = r
                assert top is not None
                cmp.equal(f"prediction.companion.{feature_set}", [r["c"] for r in grid if r["converged_companion"] == "True"], [top["c"]])
                stored = results["feature_sets"][feature_set]["elastic_net"]
                cmp.close(f"prediction.stored_selected_c.{feature_set}", stored["selected_c"], fnum(best["c"]), rel=0.0, absolute=0.0)
                cmp.equal(f"prediction.stored_converged.{feature_set}", stored["selected_converged"], best["converged"] == "True")
                for score in stored["scores"]:
                    row = next(r for r in grid if fnum(r["c"]) == float(score["c"]))
                    cmp.close(f"prediction.validation.{feature_set}.{score['c']}", score["validation_auroc"], fnum(row["validation_auroc"]), rel=0.0, absolute=0.0)
                    cmp.equal(f"prediction.n_iter.{feature_set}.{score['c']}", score["n_iter"], int(row["n_iter"]))
    cmp.equal("prediction.partitions", results["partitions"], {"test": len(predictions), "train": 1024, "validation": 256})


def recompute_all(inp: Inputs) -> Comparator:
    cmp = Comparator()
    for function in (recompute_heads, recompute_native, recompute_transfer, recompute_prediction):
        function(inp, cmp)
    return cmp


# --------------------------------------------------------------------------- values registry


def _leaf_id(value: Any, index: int) -> str:
    """Stable name of a list element: its classifier, its first/second pair, its C, or its position."""
    if isinstance(value, dict):
        if isinstance(value.get("classifier"), str):
            return str(value["classifier"])
        if isinstance(value.get("first"), str) and isinstance(value.get("second"), str):
            return f"{value['first']}__{value['second']}"
        if isinstance(value.get("c"), float) and "validation_auroc" in value:
            return repr(value["c"])
    return str(index)


def flatten(value: Any, names: tuple[str, ...], pointer: tuple[str, ...]) -> Iterable[tuple[str, str, Any]]:
    """Yield (id path, JSON pointer, scalar) for every scalar leaf; ``None`` leaves are skipped."""
    if isinstance(value, dict):
        for key in sorted(value):
            yield from flatten(value[key], (*names, str(key)), (*pointer, str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from flatten(item, (*names, _leaf_id(item, index)), (*pointer, str(index)))
    elif value is not None:
        yield "/".join(names), "/" + "/".join(p.replace("~", "~0").replace("/", "~1") for p in pointer), value


def csv_slug(text: str) -> str:
    return text.replace(" minus ", "_minus_").replace(" ", "_")


def collect_values(inp: Inputs) -> dict[str, dict[str, Any]]:
    """Every saved scalar the manuscript may cite, with its source; plain copies of saved values."""
    values: dict[str, dict[str, Any]] = {}

    def register(identifier: str, source: str, value: Any) -> None:
        require(identifier not in values, f"duplicate value id {identifier}")
        require(isinstance(value, (bool, int, float, str)), f"{identifier} is not a scalar")
        if isinstance(value, float):
            require(math.isfinite(value), f"{identifier} is not finite")
        values[identifier] = {"value": value, "source": source}

    documents = (
        ("heads", f"{package_dir('heads')}/results.json", ()),
        ("heads/replay_and_validation", f"{package_dir('heads')}/replay_and_validation.json", ("replay", "optimized_vs_single")),
        ("native", f"{package_dir('native')}/summary.json", ()),
        ("transfer", f"{package_dir('transfer')}/results.json", ()),
        ("prediction", f"{package_dir('prediction')}/results.json", ()),
    )
    for prefix, relpath, only in documents:
        document = inp.json(relpath)
        if only:
            document = {key: document[key] for key in (*only, "selected_head_effect_archived", "selected_head_effect_grid",
                                                        "selected_head_effect_abs_difference", "timing", "precision", "device")}
            if "replay" in document:
                document["replay"] = {k: v for k, v in document["replay"].items() if k not in ("rows", "raw", "edits")}
            if "optimized_vs_single" in document:
                document["optimized_vs_single"] = {k: v for k, v in document["optimized_vs_single"].items()
                                                   if k not in ("rows", "raw", "edits")}
        for path, pointer, value in flatten(document, (), ()):
            register(f"{prefix}/{path}", f"{relpath}#{pointer}", value)
    base = package_dir("transfer")
    for row in inp.csv(f"{base}/prediction_metrics.csv"):
        for key, text in row.items():
            if key not in ("classifier", "source") and text != "":
                register(f"transfer/csv/metrics/{row['classifier']}/{key}", f"{base}/prediction_metrics.csv#{row['classifier']}.{key}", fnum(text))
    base = package_dir("prediction")
    for row in inp.csv(f"{base}/test_metrics.csv"):
        for key in ("c", "test_auroc", "test_auprc", "auroc_ci_low", "auroc_ci_high", "valid_draws"):
            register(f"prediction/csv/metrics/{row['feature_set']}/{row['model']}/{key}",
                     f"{base}/test_metrics.csv#{row['feature_set']}.{row['model']}.{key}", fnum(row[key]))
    for row in inp.csv(f"{base}/paired_intervals.csv"):
        for key in ("estimate", "ci_low", "ci_high", "valid_draws"):
            register(f"prediction/csv/paired/{csv_slug(row['contrast'])}/{row['model']}/{key}",
                     f"{base}/paired_intervals.csv#{csv_slug(row['contrast'])}.{row['model']}.{key}", fnum(row[key]))
    for row in inp.csv(f"{base}/validation_scores.csv"):
        for key in ("validation_auroc",):
            register(f"prediction/csv/validation/{row['feature_set']}/{row['model']}/{row['c']}/{key}",
                     f"{base}/validation_scores.csv#{row['feature_set']}.{row['model']}.{row['c']}.{key}", fnum(row[key]))
        for key in ("converged", "n_iter"):
            if row[key] != "":
                register(f"prediction/csv/validation/{row['feature_set']}/{row['model']}/{row['c']}/{key}",
                         f"{base}/validation_scores.csv#{row['feature_set']}.{row['model']}.{row['c']}.{key}",
                         row[key] == "True" if key == "converged" else int(row[key]))
    return dict(sorted(values.items()))


def verify_value_sources(inp: Inputs, values: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Each JSON-sourced value must equal the leaf its pointer names in the saved file."""
    problems = []
    for identifier, item in values.items():
        relpath, _, pointer = str(item["source"]).partition("#")
        if not relpath.endswith(".json") or not pointer.startswith("/"):
            continue
        node: Any = inp.json(relpath)
        try:
            for part in pointer.split("/")[1:]:
                part = part.replace("~1", "/").replace("~0", "~")
                node = node[int(part)] if isinstance(node, list) else node[part]
        except (KeyError, IndexError, ValueError, TypeError):
            problems.append(f"{identifier}: pointer {item['source']} does not resolve")
            continue
        if node != item["value"] or type(node) is not type(item["value"]):
            problems.append(f"{identifier}: {item['value']!r} differs from the saved {node!r}")
    return problems


# --------------------------------------------------------------------------- number formatting


def fixed(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def tex_number(value: float, digits: int) -> str:
    return fixed(value, digits).replace("-", "$-$")


def tex_sci(value: float, digits: int = 2) -> str:
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    sign = "$-$" if mantissa.startswith("-") else ""
    return f"{sign}${mantissa.lstrip('-')}\\times10^{{{int(exponent)}}}$"


def tex_int(value: int) -> str:
    text = f"{value:,d}"
    return text.replace(",", "{,}")


def tex_escape(text: str) -> str:
    return r2.tex_escape(text)


def render_kind(value: Any, kind: str) -> str:
    if kind == "int":
        return tex_int(int(value))
    if kind == "text":
        return tex_escape(str(value))
    if kind == "bool":
        return "yes" if value else "no"
    if kind.startswith("sci"):
        return tex_sci(float(value), int(kind[3:] or 2))
    if kind.startswith("f"):
        return tex_number(float(value), int(kind[1:]))
    raise Round3ReportError(f"unknown value kind {kind!r}")


# Macro name (letters only), value id, kind. Selected so that the manuscript can cite the Round 3 results by macro.
MACROS: tuple[tuple[str, str, str], ...] = (
    ("HeadsNHeads", "heads/observations/heads", "int"),
    ("HeadsNEdits", "heads/observations/edits", "int"),
    ("HeadsNSequences", "heads/observations/sequences", "int"),
    ("HeadsNBlocks", "heads/observations/blocks", "int"),
    ("HeadsNPatched", "heads/observations/patched_examples", "int"),
    ("HeadsSelectedEffect", "heads/selected_head/effect", "f4"),
    ("HeadsSelectedLow", "heads/selected_head/ci_low", "f4"),
    ("HeadsSelectedHigh", "heads/selected_head/ci_high", "f4"),
    ("HeadsSelectedT", "heads/selected_head/t_cr0", "f2"),
    ("HeadsSelectedAdjP", "heads/selected_head/signflip_adjusted_p", "f4"),
    ("HeadsRankBest", "heads/selected_head/rank/best_rank", "int"),
    ("HeadsRankWorst", "heads/selected_head/rank/worst_rank", "int"),
    ("HeadsRandomProb", "heads/selected_head/rank/random_head_prob_effect_ge_selected", "f4"),
    ("HeadsCIExcludeZero", "heads/head_effect_range/heads_with_ci_excluding_zero", "int"),
    ("HeadsEffectMin", "heads/head_effect_range/min", "f4"),
    ("HeadsEffectMedian", "heads/head_effect_range/median", "f4"),
    ("HeadsEffectMax", "heads/head_effect_range/max", "f4"),
    ("HeadsAllOtherEstimate", "heads/specificity_contrasts/vs_other_143/estimate", "f4"),
    ("HeadsAllOtherLow", "heads/specificity_contrasts/vs_other_143/ci_low", "f4"),
    ("HeadsAllOtherHigh", "heads/specificity_contrasts/vs_other_143/ci_high", "f4"),
    ("HeadsAllOtherP", "heads/specificity_contrasts/vs_other_143/p_unadjusted", "f4"),
    ("HeadsAllOtherHolm", "heads/specificity_contrasts/vs_other_143/p_holm", "f4"),
    ("HeadsSameLayerEstimate", "heads/specificity_contrasts/vs_other_11_same_layer/estimate", "f4"),
    ("HeadsSameLayerLow", "heads/specificity_contrasts/vs_other_11_same_layer/ci_low", "f4"),
    ("HeadsSameLayerHigh", "heads/specificity_contrasts/vs_other_11_same_layer/ci_high", "f4"),
    ("HeadsSameLayerP", "heads/specificity_contrasts/vs_other_11_same_layer/p_unadjusted", "f4"),
    ("HeadsSameLayerHolm", "heads/specificity_contrasts/vs_other_11_same_layer/p_holm", "f4"),
    ("HeadsSignflipDraws", "heads/multiplicity_signflip/draws", "int"),
    ("HeadsSignflipMaxT", "heads/multiplicity_signflip/observed_max_abs_t", "f3"),
    ("HeadsSignflipArgmax", "heads/multiplicity_signflip/observed_argmax_head", "text"),
    ("HeadsSignflipSignificant", "heads/multiplicity_signflip/heads_with_adjusted_p_le_0.05", "int"),
    ("HeadsSignflipNullQNinetyFive", "heads/multiplicity_signflip/null_max_abs_t_quantiles/0.95", "f3"),
    ("HeadsSwapSelectedTail", "heads/readout_nulls/within_pair_swap/statistics/selected_head/tail_fraction", "f4"),
    ("HeadsSwapMaximumTail", "heads/readout_nulls/within_pair_swap/statistics/across_head_maximum/tail_fraction", "f4"),
    ("HeadsSwapStudentizedTail", "heads/readout_nulls/within_pair_swap/statistics/studentized_maximum/tail_fraction", "f4"),
    ("HeadsPermSelectedTail", "heads/readout_nulls/within_chromosome_permutation/statistics/selected_head/tail_fraction", "f4"),
    ("HeadsPermMaximumTail", "heads/readout_nulls/within_chromosome_permutation/statistics/across_head_maximum/tail_fraction", "f4"),
    ("HeadsPermStudentizedTail", "heads/readout_nulls/within_chromosome_permutation/statistics/studentized_maximum/tail_fraction", "f4"),
    ("HeadsSwapConverged", "heads/readout_nulls/within_pair_swap/converged_fits", "int"),
    ("HeadsTrueReadoutNorm", "heads/readout_nulls/true_readout_norm", "f3"),
    ("HeadsReplayMaxE", "heads/replay_and_validation/replay/max_abs_e", "sci2"),
    ("HeadsReplayMaxC", "heads/replay_and_validation/replay/max_abs_c", "sci2"),
    ("HeadsReplayEffectDifference", "heads/replay_and_validation/selected_head_effect_abs_difference", "sci2"),
    ("NativeQueries", "native/membership/queries", "int"),
    ("NativeCases", "native/membership/cases", "int"),
    ("NativeClusters", "native/membership/clusters", "int"),
    ("NativeFloorMax", "native/result/floors/value", "sci2"),
    ("NativeWeakMeanJS", "native/result/intervals/weak/estimate", "f3"),
    ("NativeStrongMeanJS", "native/result/intervals/strong/estimate", "f3"),
    ("NativeShamMeanJS", "native/result/intervals/archived_sham/estimate", "f4"),
    ("NativeVariantMeanJS", "native/result/supplementary_intervals_same_resamples/archived_variant/estimate", "f4"),
    ("NativeWeakMinusShamEstimate", "native/result/intervals/weak_minus_archived_sham/estimate", "f3"),
    ("NativeWeakMinusShamLow", "native/result/intervals/weak_minus_archived_sham/ci_low", "f3"),
    ("NativeWeakMinusShamHigh", "native/result/intervals/weak_minus_archived_sham/ci_high", "f3"),
    ("NativeStrongMinusShamEstimate", "native/result/intervals/strong_minus_archived_sham/estimate", "f3"),
    ("NativeStrongMinusShamLow", "native/result/intervals/strong_minus_archived_sham/ci_low", "f3"),
    ("NativeStrongMinusShamHigh", "native/result/intervals/strong_minus_archived_sham/ci_high", "f3"),
    ("NativeStrongMinusWeakEstimate", "native/result/intervals/strong_minus_weak/estimate", "f4"),
    ("NativeStrongMinusWeakLow", "native/result/intervals/strong_minus_weak/ci_low", "f4"),
    ("NativeStrongMinusWeakHigh", "native/result/intervals/strong_minus_weak/ci_high", "f4"),
    ("NativeVariantMinusShamEstimate", "native/result/supplementary_intervals_same_resamples/archived_variant_minus_archived_sham/estimate", "f4"),
    ("NativeVariantMinusShamLow", "native/result/supplementary_intervals_same_resamples/archived_variant_minus_archived_sham/ci_low", "f4"),
    ("NativeVariantMinusShamHigh", "native/result/supplementary_intervals_same_resamples/archived_variant_minus_archived_sham/ci_high", "f4"),
    ("NativeDoseQueriesAbove", "native/result/dose_ordering/queries_strong_above_weak", "int"),
    ("NativeDoseClustersAbove", "native/result/dose_ordering/clusters_strong_above_weak", "int"),
    ("NativeWeakMasked", "native/result/ablation_extent/weak/masked_tokens/mean", "f1"),
    ("NativeStrongMasked", "native/result/ablation_extent/strong/masked_tokens/mean", "f1"),
    ("TransferTataPairs", "transfer/tokenizer/populations/promoter_tata_all_pairs/dnabert2/pairs", "int"),
    ("TransferTataDnabertStrict", "transfer/tokenizer/populations/promoter_tata_all_pairs/dnabert2/strict_equal_intervals", "int"),
    ("TransferTataNtStrict", "transfer/tokenizer/populations/promoter_tata_all_pairs/nt/strict_equal_intervals", "int"),
    ("TransferSplicePairs", "transfer/tokenizer/populations/splice_donor_all_pairs/dnabert2/pairs", "int"),
    ("TransferSpliceDnabertStrict", "transfer/tokenizer/populations/splice_donor_all_pairs/dnabert2/strict_equal_intervals", "int"),
    ("TransferSpliceNtStrict", "transfer/tokenizer/populations/splice_donor_all_pairs/nt/strict_equal_intervals", "int"),
    ("TransferHeldoutPairs", "transfer/tokenizer/populations/promoter_tata_heldout_pairs/dnabert2/pairs", "int"),
    ("TransferHeldoutDnabertStrict", "transfer/tokenizer/populations/promoter_tata_heldout_pairs/dnabert2/strict_equal_intervals", "int"),
    ("TransferHeldoutNtStrict", "transfer/tokenizer/populations/promoter_tata_heldout_pairs/nt/strict_equal_intervals", "int"),
    ("TransferNtResidualAuroc", "transfer/prediction/metrics/nt_residual/auroc", "f3"),
    ("TransferNtResidualLow", "transfer/prediction/metrics/nt_residual/auroc_ci_low", "f3"),
    ("TransferNtResidualHigh", "transfer/prediction/metrics/nt_residual/auroc_ci_high", "f3"),
    ("TransferNtCombinedAuroc", "transfer/prediction/metrics/nt_baseline_plus_residual/auroc", "f3"),
    ("TransferNtCombinedLow", "transfer/prediction/metrics/nt_baseline_plus_residual/auroc_ci_low", "f3"),
    ("TransferNtCombinedHigh", "transfer/prediction/metrics/nt_baseline_plus_residual/auroc_ci_high", "f3"),
    ("TransferBaselineAuroc", "transfer/prediction/metrics/motif_position_composition/auroc", "f3"),
    ("TransferDnabertResidualAuroc", "transfer/prediction/metrics/dnabert2_residual/auroc", "f3"),
    ("TransferDnabertCombinedAuroc", "transfer/prediction/metrics/dnabert2_baseline_plus_residual/auroc", "f3"),
    ("TransferNtCombinedMinusBaseline", "transfer/prediction/paired_comparisons/nt_baseline_plus_residual__motif_position_composition/difference", "f3"),
    ("TransferNtCombinedMinusBaselineLow", "transfer/prediction/paired_comparisons/nt_baseline_plus_residual__motif_position_composition/ci_low", "f3"),
    ("TransferNtCombinedMinusBaselineHigh", "transfer/prediction/paired_comparisons/nt_baseline_plus_residual__motif_position_composition/ci_high", "f3"),
    ("TransferNtMinusDnabertCombined", "transfer/prediction/paired_comparisons/nt_baseline_plus_residual__dnabert2_baseline_plus_residual/difference", "f3"),
    ("TransferNtMinusDnabertCombinedLow", "transfer/prediction/paired_comparisons/nt_baseline_plus_residual__dnabert2_baseline_plus_residual/ci_low", "f3"),
    ("TransferNtMinusDnabertCombinedHigh", "transfer/prediction/paired_comparisons/nt_baseline_plus_residual__dnabert2_baseline_plus_residual/ci_high", "f3"),
    ("TransferNtMinusDnabertResidual", "transfer/prediction/paired_comparisons/nt_residual__dnabert2_residual/difference", "f3"),
    ("TransferNtMinusDnabertResidualLow", "transfer/prediction/paired_comparisons/nt_residual__dnabert2_residual/ci_low", "f3"),
    ("TransferNtMinusDnabertResidualHigh", "transfer/prediction/paired_comparisons/nt_residual__dnabert2_residual/ci_high", "f3"),
    ("PredictionBaselineAuroc", "prediction/csv/metrics/motif_position_composition/archived_l2/test_auroc", "f4"),
    ("PredictionArchivedCombinedAuroc", "prediction/csv/metrics/baseline_plus_residual/archived_l2/test_auroc", "f4"),
    ("PredictionElasticCombinedAuroc", "prediction/csv/metrics/baseline_plus_residual/elastic_net_selected/test_auroc", "f4"),
    ("PredictionElasticCombinedLow", "prediction/csv/metrics/baseline_plus_residual/elastic_net_selected/auroc_ci_low", "f4"),
    ("PredictionElasticCombinedHigh", "prediction/csv/metrics/baseline_plus_residual/elastic_net_selected/auroc_ci_high", "f4"),
    ("PredictionElasticCombinedC", "prediction/csv/metrics/baseline_plus_residual/elastic_net_selected/c", "f2"),
    ("PredictionElasticResidualAuroc", "prediction/csv/metrics/residual/elastic_net_selected/test_auroc", "f4"),
    ("PredictionArchivedResidualAuroc", "prediction/csv/metrics/residual/archived_l2/test_auroc", "f4"),
    ("PredictionArchivedCombinedMinusBaseline", "prediction/csv/paired/baseline_plus_residual_minus_motif_position_composition/archived_l2/estimate", "f4"),
    ("PredictionArchivedCombinedMinusBaselineLow", "prediction/csv/paired/baseline_plus_residual_minus_motif_position_composition/archived_l2/ci_low", "f4"),
    ("PredictionArchivedCombinedMinusBaselineHigh", "prediction/csv/paired/baseline_plus_residual_minus_motif_position_composition/archived_l2/ci_high", "f4"),
    ("PredictionElasticCombinedMinusBaseline", "prediction/csv/paired/baseline_plus_residual_minus_motif_position_composition/elastic_net_selected/estimate", "f4"),
    ("PredictionElasticCombinedMinusBaselineLow", "prediction/csv/paired/baseline_plus_residual_minus_motif_position_composition/elastic_net_selected/ci_low", "f4"),
    ("PredictionElasticCombinedMinusBaselineHigh", "prediction/csv/paired/baseline_plus_residual_minus_motif_position_composition/elastic_net_selected/ci_high", "f4"),
)


def macro_name(name: str) -> str:
    require(re.fullmatch(r"[A-Za-z]+", name) is not None, f"macro name {name!r} must contain letters only")
    return "\\rIII" + name


def render_macros(values: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        "% Generated by tools/build_round3.py from saved Round 3 outputs; do not edit.",
        "% Each macro is a saved value formatted for text; claims.json gives its id and source file.",
    ]
    for name, identifier, kind in MACROS:
        require(identifier in values, f"macro {name}: unknown value {identifier}")
        lines.append(f"\\providecommand{{{macro_name(name)}}}{{{render_kind(values[identifier]['value'], kind)}}}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- claims

CLAIM_ORDER = (
    "heads.selected_effect", "heads.rank", "heads.contrasts", "heads.multiplicity", "heads.readout_nulls",
    "heads.replay", "native.floor", "native.ablation", "native.dose_ordering", "native.archived_scale",
    "transfer.tokenizer", "transfer.nt_prediction", "transfer.representation", "prediction.elastic_net",
    "prediction.convergence", "runs.receipts",
)


def interval_text(low: float, high: float, digits: int = 4) -> str:
    return f"[{fixed(low, digits)}, {fixed(high, digits)}]"


def zero_position(low: float, high: float) -> str:
    return "lies above 0" if low > 0 else "lies below 0" if high < 0 else "includes 0"


def build_claims(values: Mapping[str, Mapping[str, Any]], design: contract.Design,
                 runs: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Claims in prose, every number taken from ``values``; wording follows the sign and interval position."""
    def v(identifier: str) -> Any:
        return values[identifier]["value"]

    def claim(identifier: str, package: str, statement: str, ids: Sequence[str], **flags: Any) -> dict[str, Any]:
        for item in ids:
            require(item in values, f"claim {identifier}: unknown value {item}")
        return {
            "id": identifier,
            "package": package,
            "evidence_class": design.package(package)["evidence_class"] if package in PACKAGES else "verification",
            "statement": statement,
            "values": sorted(ids),
            "flags": flags,
            "boundary": design.package(package)["claim_boundary"] if package in PACKAGES else
            "Receipts and recomputation establish that the committed outputs are the ones the frozen runs produced.",
        }

    sel = "heads/selected_head"
    swap = "heads/readout_nulls/within_pair_swap/statistics"
    perm = "heads/readout_nulls/within_chromosome_permutation/statistics"
    draws = int(v("heads/readout_nulls/within_pair_swap/statistics/selected_head/draws"))

    def exceedances(prefix: str, key: str) -> int:
        return round(v(f"{prefix}/{key}/tail_fraction") * (draws + 1)) - 1

    claims: list[dict[str, Any]] = []
    claims.append(claim(
        "heads.selected_effect", "heads",
        f"Layer {v(sel + '/layer')} head {v(sel + '/head')} has a mean motif-minus-sham effect on the frozen readout of "
        f"{fixed(v(sel + '/effect'), 4)} (95% block interval {interval_text(v(sel + '/ci_low'), v(sel + '/ci_high'))}; "
        f"studentized t = {fixed(v(sel + '/t_cr0'), 2)}) over {v('heads/observations/sequences')} sequences in "
        f"{v('heads/observations/blocks')} genomic blocks. Effects are on a trained frozen readout only.",
        [sel + "/effect", sel + "/ci_low", sel + "/ci_high", sel + "/t_cr0", "heads/observations/sequences",
         "heads/observations/blocks"], interval_position=zero_position(v(sel + "/ci_low"), v(sel + "/ci_high"))))
    claims.append(claim(
        "heads.rank", "heads",
        f"Among all {v('heads/observations/heads')} heads the selected head ranks {v(sel + '/rank/best_rank')} "
        f"(worst-case rank {v(sel + '/rank/worst_rank')}, {v(sel + '/rank/tied_with_selected')} ties). By exact "
        f"enumeration a uniformly random head has an effect at least as large with probability "
        f"{fixed(v(sel + '/rank/random_head_prob_effect_ge_selected'), 4)}. "
        f"{v('heads/head_effect_range/heads_with_ci_excluding_zero')} heads have an unadjusted 95% interval excluding 0. "
        "The rank is descriptive because heads are heterogeneous.",
        [sel + "/rank/best_rank", sel + "/rank/worst_rank", sel + "/rank/tied_with_selected",
         sel + "/rank/random_head_prob_effect_ge_selected", "heads/head_effect_range/heads_with_ci_excluding_zero",
         "heads/observations/heads"]))
    a, b = "heads/specificity_contrasts/vs_other_143", "heads/specificity_contrasts/vs_other_11_same_layer"
    claims.append(claim(
        "heads.contrasts", "heads",
        f"Against the mean of the other 143 heads the selected head differs by {fixed(v(a + '/estimate'), 4)} "
        f"{interval_text(v(a + '/ci_low'), v(a + '/ci_high'))} (Holm p = {fixed(v(a + '/p_holm'), 4)}); against the other 11 "
        f"heads of its layer by {fixed(v(b + '/estimate'), 4)} {interval_text(v(b + '/ci_low'), v(b + '/ci_high'))} "
        f"(Holm p = {fixed(v(b + '/p_holm'), 4)}). The two Holm-adjusted values are add-one paired block-bootstrap p-values.",
        [f"{a}/{k}" for k in ("estimate", "ci_low", "ci_high", "p_holm", "p_unadjusted")]
        + [f"{b}/{k}" for k in ("estimate", "ci_low", "ci_high", "p_holm", "p_unadjusted")],
        all_other_interval=zero_position(v(a + "/ci_low"), v(a + "/ci_high")),
        same_layer_interval=zero_position(v(b + "/ci_low"), v(b + "/ci_high"))))
    m = "heads/multiplicity_signflip"
    claims.append(claim(
        "heads.multiplicity", "heads",
        f"Under a {v(m + '/draws'):,}-flip block sign-flip family with maximum absolute studentized statistics over the "
        f"{v('heads/observations/heads')} heads, the selected head's adjusted p is {fixed(v(sel + '/signflip_adjusted_p'), 4)}. "
        f"{v(m + '/heads_with_adjusted_p_le_0.05')} heads have an adjusted p at or below 0.05; the largest observed |t| is "
        f"{fixed(v(m + '/observed_max_abs_t'), 3)} at head {v(m + '/observed_argmax_head')} (null 95th percentile "
        f"{fixed(v(m + '/null_max_abs_t_quantiles/0.95'), 3)}). The p-values are conditional on symmetry about zero of the "
        "block-level effects and are not design-based.",
        [sel + "/signflip_adjusted_p", m + "/draws", m + "/heads_with_adjusted_p_le_0.05", m + "/observed_max_abs_t",
         m + "/observed_argmax_head", m + "/null_max_abs_t_quantiles/0.95"]))
    claims.append(claim(
        "heads.readout_nulls", "heads",
        f"Projecting the cached residual differences through {draws} within-pair label-swapped readouts, the one-sided add-one "
        f"tail fractions are {fixed(v(swap + '/selected_head/tail_fraction'), 4)} for the selected head "
        f"({exceedances(swap, 'selected_head')} of {draws} shuffled readouts at or above the observed "
        f"{fixed(v(swap + '/selected_head/observed'), 4)}), {fixed(v(swap + '/across_head_maximum/tail_fraction'), 4)} for the "
        f"across-head maximum and {fixed(v(swap + '/studentized_maximum/tail_fraction'), 4)} for the studentized maximum. "
        f"The within-chromosome permutation sensitivity null gives {fixed(v(perm + '/selected_head/tail_fraction'), 4)}, "
        f"{fixed(v(perm + '/across_head_maximum/tail_fraction'), 4)} and "
        f"{fixed(v(perm + '/studentized_maximum/tail_fraction'), 4)}. "
        f"Nonconverged fits: {v('heads/readout_nulls/within_pair_swap/nonconverged_fits')} and "
        f"{v('heads/readout_nulls/within_chromosome_permutation/nonconverged_fits')}. The test concerns dependence on learned "
        "label structure, not biological randomization or native binding causality.",
        [f"{prefix}/{key}/{field}" for prefix in (swap, perm)
         for key in ("selected_head", "across_head_maximum", "studentized_maximum") for field in ("tail_fraction",)]
        + [swap + "/selected_head/observed", swap + "/selected_head/draws",
           "heads/readout_nulls/within_pair_swap/nonconverged_fits",
           "heads/readout_nulls/within_chromosome_permutation/nonconverged_fits"]))
    rp = "heads/replay_and_validation"
    claims.append(claim(
        "heads.replay", "heads",
        f"The archived head 5/8 effect replays on CPU: the endpoint differs from the archive by at most "
        f"{tex_plain_sci(v(rp + '/replay/max_abs_e'))} per row and "
        f"{tex_plain_sci(v(rp + '/replay/max_abs_c'))} per edit contrast (hard ceiling "
        f"{tex_plain_sci(v(rp + '/replay/hard_ceiling_abs'))}); the replayed selected-head effect differs from the "
        f"archived primary effect by {tex_plain_sci(v(rp + '/selected_head_effect_abs_difference'))}. The optimized grid "
        f"equals the single-example path on all {v(rp + '/optimized_vs_single/edit_count')} checked edits "
        f"(max difference {tex_plain_sci(v(rp + '/optimized_vs_single/max_abs_e'))}).",
        [rp + "/replay/max_abs_e", rp + "/replay/max_abs_c", rp + "/replay/hard_ceiling_abs",
         rp + "/selected_head_effect_abs_difference", rp + "/optimized_vs_single/edit_count",
         rp + "/optimized_vs_single/max_abs_e"]))
    n = "native/result"
    components = ("repeat_forward", "identity_hook_0_0", "identity_hook_5_8")
    nonzero_counts = {v(f"{n}/floors/components/{c}/nonzero_queries") for c in components}
    at_floor_counts = {v(f"{n}/floors/components/{c}/at_or_above_1e-12_queries") for c in components}
    require(len(nonzero_counts) == 1 and len(at_floor_counts) == 1, "floor components differ; the claim text assumes equality")
    nonzero, at_floor = nonzero_counts.pop(), at_floor_counts.pop()
    claims.append(claim(
        "native.floor", "native",
        f"The numerical floor of the native endpoint, the largest Jensen-Shannon divergence over {v('native/membership/queries')} "
        f"queries of a repeat forward pass or an identity hook, is {tex_plain_sci(v(n + '/floors/value'))} nats "
        f"({nonzero} queries nonzero in each of the three components, {at_floor} at or above 1e-12); the maximum-logit differences "
        f"are all {fixed(max(v(n + '/floors/max_logit_difference/' + k) for k in ('repeat', 'cache_pass', 'identity_0_0', 'identity_5_8')), 1)} "
        f"against the {tex_plain_sci(v(n + '/floors/max_logit_tolerance'))} tolerance. Exceedance counts are reported without ratios.",
        [n + "/floors/value", "native/membership/queries", n + "/floors/max_logit_tolerance",
         *[f"{n}/floors/components/{c}/{f}" for c in components for f in ("nonzero_queries", "at_or_above_1e-12_queries")]]))
    claims.append(claim(
        "native.ablation", "native",
        f"Masking the nearest 2 and 8 context tokens on each side of every query ({fixed(v(n + '/ablation_extent/weak/masked_tokens/mean'), 0)} "
        f"and {fixed(v(n + '/ablation_extent/strong/masked_tokens/mean'), 0)} tokens; {v(n + '/ablation_extent/weak/queries_clipped')} "
        f"and {v(n + '/ablation_extent/strong/queries_clipped')} queries clipped) raises the cluster-level "
        f"mean divergence to {fixed(v(n + '/intervals/weak/estimate'), 3)} and {fixed(v(n + '/intervals/strong/estimate'), 3)} nats "
        f"against {fixed(v(n + '/intervals/archived_sham/estimate'), 4)} for the archived sham. Ablation minus archived sham is "
        f"{fixed(v(n + '/intervals/weak_minus_archived_sham/estimate'), 3)} "
        f"{interval_text(v(n + '/intervals/weak_minus_archived_sham/ci_low'), v(n + '/intervals/weak_minus_archived_sham/ci_high'), 3)} "
        f"(weak) and {fixed(v(n + '/intervals/strong_minus_archived_sham/estimate'), 3)} "
        f"{interval_text(v(n + '/intervals/strong_minus_archived_sham/ci_low'), v(n + '/intervals/strong_minus_archived_sham/ci_high'), 3)} "
        f"(strong) over {v(n + '/clusters')} clusters. A detectable response establishes sensitivity to substantial context "
        "disruption only.",
        [n + "/intervals/" + q + "/" + k for q in ("weak", "strong", "archived_sham", "weak_minus_archived_sham",
                                                      "strong_minus_archived_sham") for k in ("estimate",)]
        + [n + "/intervals/weak_minus_archived_sham/ci_low", n + "/intervals/weak_minus_archived_sham/ci_high",
           n + "/intervals/strong_minus_archived_sham/ci_low", n + "/intervals/strong_minus_archived_sham/ci_high",
           n + "/ablation_extent/weak/masked_tokens/mean", n + "/ablation_extent/strong/masked_tokens/mean",
           n + "/ablation_extent/weak/queries_clipped", n + "/ablation_extent/strong/queries_clipped", n + "/clusters"],
        weak_detectable=bool(v(n + "/detectability/weak/detectable")),
        strong_detectable=bool(v(n + "/detectability/strong/detectable"))))
    d = n + "/dose_ordering"
    claims.append(claim(
        "native.dose_ordering", "native",
        f"Strong minus weak ablation is {fixed(v(n + '/intervals/strong_minus_weak/estimate'), 4)} "
        f"{interval_text(v(n + '/intervals/strong_minus_weak/ci_low'), v(n + '/intervals/strong_minus_weak/ci_high'))}; the "
        f"interval {zero_position(v(n + '/intervals/strong_minus_weak/ci_low'), v(n + '/intervals/strong_minus_weak/ci_high'))}. "
        f"Strong exceeds weak in {v(d + '/queries_strong_above_weak')} of {v('native/membership/queries')} queries and "
        f"{v(d + '/clusters_strong_above_weak')} of {v(n + '/clusters')} clusters (descriptive counts, not tests).",
        [n + "/intervals/strong_minus_weak/estimate", n + "/intervals/strong_minus_weak/ci_low",
         n + "/intervals/strong_minus_weak/ci_high", d + "/queries_strong_above_weak", d + "/clusters_strong_above_weak"],
        verdict=str(v(d + "/verdict"))))
    s = n + "/supplementary_intervals_same_resamples/archived_variant_minus_archived_sham"
    claims.append(claim(
        "native.archived_scale", "native",
        f"On the archived scale the variant divergence minus the sham divergence is {fixed(v(s + '/estimate'), 4)} "
        f"{interval_text(v(s + '/ci_low'), v(s + '/ci_high'))}, much smaller in magnitude than the ablation-minus-sham differences "
        f"({fixed(v(n + '/intervals/weak_minus_archived_sham/estimate'), 3)} and "
        f"{fixed(v(n + '/intervals/strong_minus_archived_sham/estimate'), 3)}). "
        "The previously failed native gate remains closed; this endpoint check is estimation only.",
        [s + "/estimate", s + "/ci_low", s + "/ci_high", n + "/intervals/weak_minus_archived_sham/estimate",
         n + "/intervals/strong_minus_archived_sham/estimate"], interval_position=zero_position(v(s + "/ci_low"), v(s + "/ci_high"))))
    t = "transfer/tokenizer/populations"
    claims.append(claim(
        "transfer.tokenizer", "transfer",
        "Strict nucleotide-interval correspondence under a single-nucleotide substitution: DNABERT-2 "
        f"{v(t + '/promoter_tata_all_pairs/dnabert2/strict_equal_intervals')} of {v(t + '/promoter_tata_all_pairs/dnabert2/pairs')} "
        f"TATA pairs, {v(t + '/splice_donor_all_pairs/dnabert2/strict_equal_intervals'):,} of "
        f"{v(t + '/splice_donor_all_pairs/dnabert2/pairs'):,} splice-donor pairs and "
        f"{v(t + '/promoter_tata_heldout_pairs/dnabert2/strict_equal_intervals')} of "
        f"{v(t + '/promoter_tata_heldout_pairs/dnabert2/pairs')} held-out TATA pairs; the NT tokenizer "
        f"{v(t + '/promoter_tata_all_pairs/nt/strict_equal_intervals')}, {v(t + '/splice_donor_all_pairs/nt/strict_equal_intervals'):,} "
        f"and {v(t + '/promoter_tata_heldout_pairs/nt/strict_equal_intervals')}. No pair changes its token count under either "
        "tokenizer. The NT result follows from its non-overlapping 6-mer tiling and was declared before the run; it is not a "
        "finding about robustness. Populations are never pooled.",
        [f"{t}/{p}/{k}/{f}" for p in ("promoter_tata_all_pairs", "splice_donor_all_pairs", "promoter_tata_heldout_pairs")
         for k in ("dnabert2", "nt") for f in ("strict_equal_intervals", "pairs", "unequal_token_count")]))
    pm = "transfer/prediction/metrics"
    pc = "transfer/prediction/paired_comparisons"
    nb = f"{pc}/nt_baseline_plus_residual__motif_position_composition"
    nd = f"{pc}/nt_baseline_plus_residual__dnabert2_baseline_plus_residual"
    nr = f"{pc}/nt_residual__dnabert2_residual"
    claims.append(claim(
        "transfer.nt_prediction", "transfer",
        f"Held-out AUROC on {v('transfer/prediction/metrics/nt_residual/test_examples')} test examples: NT residual "
        f"{fixed(v(pm + '/nt_residual/auroc'), 3)} {interval_text(v(pm + '/nt_residual/auroc_ci_low'), v(pm + '/nt_residual/auroc_ci_high'), 3)}, "
        f"NT baseline plus residual {fixed(v(pm + '/nt_baseline_plus_residual/auroc'), 3)}, motif/position/composition baseline "
        f"{fixed(v(pm + '/motif_position_composition/auroc'), 3)}, DNABERT-2 residual {fixed(v(pm + '/dnabert2_residual/auroc'), 3)} "
        f"and DNABERT-2 baseline plus residual {fixed(v(pm + '/dnabert2_baseline_plus_residual/auroc'), 3)}. Paired differences "
        f"(95% block intervals): NT combined minus baseline {fixed(v(nb + '/difference'), 3)} "
        f"{interval_text(v(nb + '/ci_low'), v(nb + '/ci_high'), 3)}; NT combined minus DNABERT-2 combined "
        f"{fixed(v(nd + '/difference'), 3)} {interval_text(v(nd + '/ci_low'), v(nd + '/ci_high'), 3)}; NT residual minus "
        f"DNABERT-2 residual {fixed(v(nr + '/difference'), 3)} {interval_text(v(nr + '/ci_low'), v(nr + '/ci_high'), 3)}. "
        "Estimation only: unadjusted intervals, no significance claim.",
        [f"{pm}/{c}/{f}" for c in ("nt_residual", "nt_baseline_plus_residual", "motif_position_composition",
                                    "dnabert2_residual", "dnabert2_baseline_plus_residual") for f in ("auroc",)]
        + [f"{pm}/nt_residual/{f}" for f in ("auroc_ci_low", "auroc_ci_high", "test_examples")]
        + [f"{key}/{f}" for key in (nb, nd, nr) for f in ("difference", "ci_low", "ci_high")],
        nt_combined_minus_baseline=zero_position(v(nb + "/ci_low"), v(nb + "/ci_high")),
        nt_minus_dnabert_combined=zero_position(v(nd + "/ci_low"), v(nd + "/ci_high")),
        nt_minus_dnabert_residual=zero_position(v(nr + "/ci_low"), v(nr + "/ci_high"))))
    rep = "transfer/prediction/representation"
    claims.append(claim(
        "transfer.representation", "transfer",
        f"The NT v2 representation (revision {v(rep + '/revision')}, {v(rep + '/layers')} layers, final hidden state mean-pooled, "
        f"dimension {v(rep + '/dimension')}) is finite for all {v(rep + '/rows'):,} cohort rows with "
        f"{v(rep + '/tokens/max')} tokens each and no truncation; singleton and batched inference differ by at most "
        f"{tex_plain_sci(v('transfer/prediction/singleton_vs_batched/max_abs_singleton_vs_batched'))} against a "
        f"{tex_plain_sci(v('transfer/prediction/singleton_vs_batched/hard_ceiling_abs'))} ceiling. Head intervention evidence "
        "remains DNABERT-2-specific.",
        [rep + "/revision", rep + "/layers", rep + "/dimension", rep + "/rows", rep + "/tokens/max",
         "transfer/prediction/singleton_vs_batched/max_abs_singleton_vs_batched",
         "transfer/prediction/singleton_vs_batched/hard_ceiling_abs"]))
    pd = "prediction/csv/paired/baseline_plus_residual_minus_motif_position_composition"
    claims.append(claim(
        "prediction.elastic_net", "prediction",
        f"With balanced elastic-net logistic regression (C chosen on validation AUROC) the combined classifier's held-out AUROC is "
        f"{fixed(v('prediction/csv/metrics/baseline_plus_residual/elastic_net_selected/test_auroc'), 4)} against "
        f"{fixed(v('prediction/csv/metrics/baseline_plus_residual/archived_l2/test_auroc'), 4)} for the archived L2 model and "
        f"{fixed(v('prediction/csv/metrics/motif_position_composition/elastic_net_selected/test_auroc'), 4)} for the elastic-net "
        f"baseline. Combined minus baseline is {fixed(v(pd + '/elastic_net_selected/estimate'), 4)} "
        f"{interval_text(v(pd + '/elastic_net_selected/ci_low'), v(pd + '/elastic_net_selected/ci_high'))} for elastic net "
        f"(interval {zero_position(v(pd + '/elastic_net_selected/ci_low'), v(pd + '/elastic_net_selected/ci_high'))}) and "
        f"{fixed(v(pd + '/archived_l2/estimate'), 4)} {interval_text(v(pd + '/archived_l2/ci_low'), v(pd + '/archived_l2/ci_high'))} "
        f"for archived L2 (interval {zero_position(v(pd + '/archived_l2/ci_low'), v(pd + '/archived_l2/ci_high'))}). Estimation "
        "only; the grid was not expanded after inspection.",
        [pd + f"/{m}/{f}" for m in ("elastic_net_selected", "archived_l2") for f in ("estimate", "ci_low", "ci_high")]
        + [f"prediction/csv/metrics/{fs}/{m}/test_auroc" for fs, m in (
            ("baseline_plus_residual", "elastic_net_selected"), ("baseline_plus_residual", "archived_l2"),
            ("motif_position_composition", "elastic_net_selected"))],
        sign_unchanged=bool(v(pd + "/elastic_net_selected/estimate") < 0) == bool(v(pd + "/archived_l2/estimate") < 0),
        elastic_interval=zero_position(v(pd + "/elastic_net_selected/ci_low"), v(pd + "/elastic_net_selected/ci_high"))))
    unconverged = sorted(
        key for key, item in values.items()
        if key.startswith("prediction/feature_sets/") and "/scores/" in key and key.endswith("/converged")
        and item["value"] is False
    )
    claims.append(claim(
        "prediction.convergence", "prediction",
        f"{len(unconverged)} elastic-net fit(s) hit the 10,000-iteration limit without converging "
        f"({', '.join(k.split('/')[2] + ' at C=' + k.split('/')[5] for k in unconverged) or 'none'}); the selected model of every "
        "feature set converged.",
        unconverged + [f"prediction/feature_sets/{fs}/elastic_net/selected_converged" for fs in (
            "motif_position_composition", "residual", "baseline_plus_residual")],
        unconverged_fits=len(unconverged)))
    failed = [r for r in runs["heads"] if r["status"] == "failed"]
    claims.append(claim(
        "runs.receipts", "verification",
        f"Package A kept its failed first attempt (stopped at stage {failed[0]['failure']['stage']}, receipt hash "
        f"{failed[0]['failure']['receipt_sha256'][:12]}) and its amended successful run; packages B, C and D each have exactly "
        "one successful run. The committed outputs are the allowlisted files with the hashes recorded in the success "
        "receipts, and the headline estimands were recomputed independently from the per-row outputs.",
        [], runs={p: [{k: r[k] for k in ("run", "status")} for r in rs] for p, rs in runs.items()}))
    require([c["id"] for c in claims] == list(CLAIM_ORDER), "claims differ from the declared claim order")
    return claims


def tex_plain_sci(value: float) -> str:
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa}e{int(exponent)}"


# --------------------------------------------------------------------------- tables

CAPTION_NOTE = (
    "Values are copied from the saved outputs of the frozen analyses; intervals are unadjusted 95\\% intervals."
)


def pretty(name: str) -> str:
    return tex_escape(name.replace("_", " "))


def tex_interval(low: float, high: float, digits: int) -> str:
    return f"[{tex_number(low, digits)}, {tex_number(high, digits)}]"


def booktabs(label: str, caption: str, columns: str, header: Sequence[str], rows: Sequence[Sequence[str]],
             notes: str = "") -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
        f"\\begin{{tabular}}{{{columns}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}}"]
    if notes:
        lines += ["\\par\\smallskip\\parbox{0.95\\linewidth}{\\footnotesize " + notes + "}"]
    lines += ["\\end{table}", ""]
    return "\n".join(lines)


def head_rows(inp: Inputs) -> list[dict[str, str]]:
    rows = inp.csv(f"{package_dir('heads')}/head_effects.csv")
    require(len(rows) == 144, "head_effects.csv does not have 144 heads")
    require(
        [(int(r["layer"]), int(r["head"])) for r in rows] == [(l, h) for l in range(12) for h in range(12)],
        "head_effects.csv is not the 12 x 12 grid in layer-major order",
    )
    selected = [(int(r["layer"]), int(r["head"])) for r in rows if r["selected"] == "1"]
    require(selected == [SELECTED_HEAD], "head_effects.csv does not mark exactly the selected head")
    return rows


def render_tables(inp: Inputs, values: Mapping[str, Mapping[str, Any]]) -> str:
    def val(identifier: str) -> Any:
        return values[identifier]["value"]

    def vf(identifier: str, kind: str) -> str:
        return render_kind(val(identifier), kind)

    parts = [
        "% Generated by tools/build_round3.py from saved Round 3 outputs; do not edit.",
        "% Requires booktabs and graphicx (resizebox). Every cell is a saved value formatted for print.",
        "",
    ]
    # 1. head effects: the ten largest
    heads = head_rows(inp)
    top = sorted(heads, key=lambda r: (int(r["rank_by_effect"]), int(r["layer"]), int(r["head"])))[:10]
    rows = []
    for r in top:
        mark = "$^{\\dagger}$" if r["selected"] == "1" else ""
        rows.append([
            r["rank_by_effect"], f"{r['layer']}/{r['head']}{mark}", tex_number(fnum(r["effect"]), 4),
            tex_interval(fnum(r["ci_low"]), fnum(r["ci_high"]), 4), tex_number(fnum(r["t_cr0"]), 2),
            tex_number(fnum(r["signflip_adjusted_p"]), 3),
        ])
    parts.append(booktabs(
        "tab:r3-heads-effect",
        "Ten largest head effects of the 144 DNABERT-2 heads on the frozen readout (mean motif-minus-sham "
        "contrast of patched minus corrupted). " + CAPTION_NOTE,
        "rcrccc", ["Rank", "Layer/head", "Effect", "95\\% block interval", "$t$ (CR0)", "Adj.\\ $p$ (sign-flip)"], rows,
        "$^{\\dagger}$ The head selected by the archived confirmation analysis (layer 5, head 8). Adjusted $p$-values "
        "are conditional on symmetry about zero of the block-level effects.",
    ))
    # 2. rank summary
    sel = "heads/selected_head"
    rank_rows = [
        ["Selected head effect", f"{vf(sel + '/effect', 'f4')} {tex_interval(val(sel + '/ci_low'), val(sel + '/ci_high'), 4)}"],
        ["Studentized $t$ (CR0)", vf(sel + "/t_cr0", "f2")],
        ["Sign-flip adjusted $p$ (9{,}999 flips)", vf(sel + "/signflip_adjusted_p", "f4")],
        ["Rank of 144 heads (best, worst)", f"{vf(sel + '/rank/best_rank', 'int')}, {vf(sel + '/rank/worst_rank', 'int')}"],
        ["Random head has effect $\\geq$ selected (exact)", vf(sel + "/rank/random_head_prob_effect_ge_selected", "f4")],
        ["Heads with 95\\% interval excluding 0", vf("heads/head_effect_range/heads_with_ci_excluding_zero", "int")],
        ["Head effects: minimum, median, maximum",
         (f"{vf('heads/head_effect_range/min', 'f4')}, {vf('heads/head_effect_range/median', 'f4')}, "
         f"{vf('heads/head_effect_range/max', 'f4')}")],
        ["Largest $|t|$ over heads (head)",
         f"{vf('heads/multiplicity_signflip/observed_max_abs_t', 'f3')} ({vf('heads/multiplicity_signflip/observed_argmax_head', 'text')})"],
        ["Heads with sign-flip adjusted $p\\leq0.05$", vf("heads/multiplicity_signflip/heads_with_adjusted_p_le_0.05", "int")],
    ]
    parts.append(booktabs(
        "tab:r3-heads-rank", "Rank and multiplicity summary of the selected head (layer 5, head 8). " + CAPTION_NOTE,
        "lc", ["Quantity", "Value"], rank_rows,
    ))
    # 3. contrasts
    contrast_rows = []
    for key, text in (("vs_other_143", "Selected minus mean of the other 143 heads"),
                      ("vs_other_11_same_layer", "Selected minus mean of the other 11 heads of layer 5")):
        c = f"heads/specificity_contrasts/{key}"
        contrast_rows.append([
            text, vf(c + "/estimate", "f4"), tex_interval(val(c + "/ci_low"), val(c + "/ci_high"), 4),
            vf(c + "/p_unadjusted", "f4"), vf(c + "/p_holm", "f4"),
        ])
    parts.append(booktabs(
        "tab:r3-heads-contrasts",
        "Specificity contrasts with a paired block bootstrap (10{,}000 draws) and Holm adjustment over the two contrasts.",
        "lcccc", ["Contrast", "Estimate", "95\\% interval", "Add-one $p$", "Holm $p$"], contrast_rows,
    ))
    # 4. readout nulls
    null_rows = []
    for null, null_text in (("within_pair_swap", "pair swap"), ("within_chromosome_permutation", "chromosome permutation")):
        for stat, stat_text in (("selected_head", "selected head"), ("across_head_maximum", "maximum over heads"),
                                ("studentized_maximum", "maximum studentized")):
            base = f"heads/readout_nulls/{null}/statistics/{stat}"
            draws = int(val(base + "/draws"))
            exceed = round(val(base + "/tail_fraction") * (draws + 1)) - 1
            null_rows.append([
                null_text, stat_text, vf(base + "/observed", "f4" if stat != "studentized_maximum" else "f3"),
                vf(base + "/quantiles/0.95", "f4" if stat != "studentized_maximum" else "f3"),
                f"{exceed} / {draws}", vf(base + "/tail_fraction", "f4"),
            ])
    parts.append(booktabs(
        "tab:r3-heads-null",
        "Readout-null tails: statistics recomputed through readouts refit to shuffled labels (999 draws each). The tail "
        "fraction is $(1+\\#\\{\\mathrm{null}\\geq\\mathrm{observed}\\})/(1+\\mathrm{draws})$.",
        "llcccc", ["Null", "Statistic", "Observed", "Null 95th pct.", "Exceed.", "Tail fraction"], null_rows,
        "Both nulls concern dependence on learned label structure, not biological randomization.",
    ))
    # 5. native floor
    floor_rows = []
    for component in ("repeat_forward", "identity_hook_0_0", "identity_hook_5_8"):
        c = f"native/result/floors/components/{component}"
        floor_rows.append([
            component.replace("_hook_", " hook ").replace("_", " ").replace("hook 0 0", "hook 0/0").replace("hook 5 8", "hook 5/8"),
            vf(c + "/n", "int"), vf(c + "/nonzero_queries", "int"),
            vf(c + "/at_or_above_1e-12_queries", "int"), vf(c + "/mean", "sci2"), vf(c + "/max", "sci2"),
        ])
    parts.append(booktabs(
        "tab:r3-native-floor",
        "Numerical floors of the native endpoint (Jensen--Shannon divergence in nats over 438 queries); the maximum "
        "logit differences are 0 against the 2e-4 implementation tolerance. No ratio is formed because the floor is "
        "below 1e-12.",
        "lccccc", ["Component", "Queries", "Nonzero", "$\\geq10^{-12}$", "Mean", "Maximum"], floor_rows,
    ))
    # 6. native ablation
    interval_rows = []
    labels = {
        "weak": "Weak ablation (nearest 2 per side)", "strong": "Strong ablation (nearest 8 per side)",
        "archived_sham": "Archived sham", "archived_variant": "Archived variant",
        "weak_minus_archived_sham": "Weak minus archived sham", "strong_minus_archived_sham": "Strong minus archived sham",
        "strong_minus_weak": "Strong minus weak", "archived_variant_minus_archived_sham": "Archived variant minus sham",
    }
    interval_csv = {r["quantity"]: r for r in inp.csv(f"{package_dir('native')}/intervals.csv")}
    for quantity, text in labels.items():
        r = interval_csv[quantity]
        interval_rows.append([
            text, tex_number(fnum(r["estimate"]), 4), tex_interval(fnum(r["ci_low"]), fnum(r["ci_high"]), 4),
            "primary" if r["role"] == "primary" else "supplementary",
        ])
    parts.append(booktabs(
        "tab:r3-native-ablation",
        "Context-ablation responses of the native endpoint: equal-weight mean over the 60 clusters of the "
        "width-weighted case mean divergence (nats), with a percentile cluster bootstrap (10{,}000 draws, shared "
        "resamples).",
        "lccc", ["Quantity", "Estimate", "95\\% cluster interval", "Role"], interval_rows,
        f"Strong exceeds weak in {vf('native/result/dose_ordering/queries_strong_above_weak', 'int')} of "
        f"{vf('native/membership/queries', 'int')} queries and {vf('native/result/dose_ordering/clusters_strong_above_weak', 'int')} of "
        f"{vf('native/result/clusters', 'int')} clusters (descriptive counts).",
    ))
    # 7. tokenizer transition
    tok_rows = []
    populations = (("promoter_tata_all_pairs", "Promoter TATA"), ("splice_donor_all_pairs", "Splice donor"),
                   ("promoter_tata_heldout_pairs", "Held-out TATA"))
    for population, text in populations:
        for tokenizer, tok_text in (("dnabert2", "DNABERT-2"), ("nt", "NT v2")):
            c = f"transfer/tokenizer/populations/{population}/{tokenizer}"
            pairs = int(val(c + "/pairs"))
            strict = int(val(c + "/strict_equal_intervals"))
            tok_rows.append([
                text, tok_text, tex_int(pairs), tex_int(strict), tex_int(pairs - strict),
                vf(c + "/unequal_token_count", "int"), tex_number(strict / pairs, 3),
            ])
    parts.append(booktabs(
        "tab:r3-tokenizer",
        "Strict nucleotide-interval correspondence of the clean and corrupted token sequences under a "
        "single-nucleotide substitution, by population (never pooled).",
        "llrrrrc", ["Population", "Tokenizer", "Pairs", "Strict", "Interval mismatch", "Unequal count", "Strict fraction"], tok_rows,
        "The NT v2 tokenizer tiles non-overlapping 6-mers, so full correspondence follows by construction; the "
        "expectation was declared before the run.",
    ))
    # 8. NT prediction
    names = {
        "nt_residual": "NT residual", "nt_baseline_plus_residual": "NT baseline + residual",
        "motif_position_composition": "Motif/position/composition baseline", "dnabert2_residual": "DNABERT-2 residual",
        "dnabert2_baseline_plus_residual": "DNABERT-2 baseline + residual",
    }
    metric_rows = []
    for r in inp.csv(f"{package_dir('transfer')}/prediction_metrics.csv"):
        metric_rows.append([
            names[r["classifier"]], tex_number(fnum(r["auroc"]), 3),
            tex_interval(fnum(r["auroc_ci_low"]), fnum(r["auroc_ci_high"]), 3), tex_number(fnum(r["auprc"]), 3),
        ])
    metric_rows.append(["\\multicolumn{4}{l}{\\textit{Paired differences (first minus second), genomic-block bootstrap}}"])
    for r in inp.csv(f"{package_dir('transfer')}/prediction_paired_comparisons.csv"):
        metric_rows.append([
            f"{names[r['first']]} $-$ {names[r['second']]}", tex_number(fnum(r["difference"]), 3),
            tex_interval(fnum(r["ci_low"]), fnum(r["ci_high"]), 3), "",
        ])
    parts.append(booktabs(
        "tab:r3-nt-prediction",
        "Held-out AUROC of the NT v2 and DNABERT-2 representations on the archived CTCF cohort (256 test examples).",
        "lccc", ["Classifier or contrast", "AUROC / difference", "95\\% block interval", "AUPRC"], metric_rows,
        "Estimation only; intervals are unadjusted. Head intervention evidence remains DNABERT-2-specific.",
    ))
    # 9. elastic net
    pnames = {"motif_position_composition": "Motif/position/composition", "residual": "Residual",
              "baseline_plus_residual": "Baseline + residual"}
    model_names = {"archived_l2": "Archived L2", "elastic_net_selected": "Elastic net"}
    elastic_rows = []
    for r in inp.csv(f"{package_dir('prediction')}/test_metrics.csv"):
        if r["model"] not in model_names:
            continue
        elastic_rows.append([
            pnames[r["feature_set"]], model_names[r["model"]], tex_number(fnum(r["c"]), 2), tex_number(fnum(r["test_auroc"]), 4),
            tex_interval(fnum(r["auroc_ci_low"]), fnum(r["auroc_ci_high"]), 4),
        ])
    elastic_rows.append(["\\multicolumn{5}{l}{\\textit{Baseline + residual minus baseline (paired, genomic blocks)}}"])
    for r in inp.csv(f"{package_dir('prediction')}/paired_intervals.csv"):
        if r["model"] not in model_names:
            continue
        elastic_rows.append([
            "Combined $-$ baseline", model_names[r["model"]], "", tex_number(fnum(r["estimate"]), 4),
            tex_interval(fnum(r["ci_low"]), fnum(r["ci_high"]), 4),
        ])
    unconverged = sorted(
        key for key, item in values.items()
        if key.startswith("prediction/feature_sets/") and "/scores/" in key and key.endswith("/converged") and item["value"] is False
    )
    note = ("All selected elastic-net fits converged; " if unconverged else "") + (
        f"{len(unconverged)} grid fit(s) did not converge within 10{{,}}000 iterations "
        f"({', '.join(pretty(k.split('/')[2]) + ' at $C=' + k.split('/')[5] + '$' for k in unconverged)}) and "
        "was not selected." if unconverged else "All fits converged."
    )
    parts.append(booktabs(
        "tab:r3-elastic-net",
        "Regularization sensitivity on the archived CTCF cohort: balanced elastic-net logistic regression ($C$ chosen on "
        "validation AUROC, saga, $\\ell_1$ ratio 0.5) beside the archived L2 classifiers.",
        "llccc", ["Feature set", "Model", "$C$", "Test AUROC / difference", "95\\% block interval"], elastic_rows,
        note + " No new cohort and no biological claim.",
    ))
    return "\n".join(parts)


# --------------------------------------------------------------------------- figure data

FIGURE_COLUMNS = ("panel", "group", "label", "x", "y", "value", "lower", "upper", "count", "flag")
CATEGORY_ORDER = ("strict_correspondence", "equal_count_with_interval_mismatch", "unequal_token_count")
ECDF_SERIES = ("archived_sham", "archived_variant", "weak", "strong")
FOREST_NATIVE = ("weak_minus_archived_sham", "strong_minus_archived_sham", "strong_minus_weak",
                 "archived_variant_minus_archived_sham")


def figure_rows_heads(inp: Inputs) -> list[dict[str, Any]]:
    heads = head_rows(inp)
    rows: list[dict[str, Any]] = []
    for r in heads:
        layer, head = int(r["layer"]), int(r["head"])
        rows.append({"panel": "heatmap", "group": "effect", "label": f"L{layer}H{head}", "x": head, "y": layer,
                     "value": fnum(r["effect"]), "flag": "selected" if r["selected"] == "1" else ""})
    ranked = sorted(heads, key=lambda r: (-fnum(r["effect"]), int(r["layer"]), int(r["head"])))
    for position, r in enumerate(ranked, start=1):
        rows.append({"panel": "ranked", "group": "effect", "label": f"L{r['layer']}H{r['head']}", "x": position,
                     "y": fnum(r["effect"]), "value": fnum(r["effect"]), "lower": fnum(r["ci_low"]),
                     "upper": fnum(r["ci_high"]), "count": int(r["rank_by_effect"]),
                     "flag": "selected" if r["selected"] == "1" else ""})
    return rows


def figure_rows_native(inp: Inputs) -> list[dict[str, Any]]:
    clusters = inp.csv(f"{package_dir('native')}/cluster_scores.csv")
    require(len(clusters) == 60, "cluster_scores.csv does not have 60 clusters")
    rows: list[dict[str, Any]] = []
    for series in ECDF_SERIES:
        ordered = sorted(fnum(r[series]) for r in clusters)
        require(ordered[0] > 0, f"{series} has a non-positive cluster value; the ECDF axis is logarithmic")
        for index, value in enumerate(ordered, start=1):
            rows.append({"panel": "ecdf", "group": series, "label": str(index), "x": value, "y": index / len(ordered),
                         "value": value, "count": index})
    intervals = {r["quantity"]: r for r in inp.csv(f"{package_dir('native')}/intervals.csv")}
    for position, quantity in enumerate(FOREST_NATIVE):
        r = intervals[quantity]
        rows.append({"panel": "forest", "group": r["role"], "label": quantity, "x": fnum(r["estimate"]), "y": position,
                     "value": fnum(r["estimate"]), "lower": fnum(r["ci_low"]), "upper": fnum(r["ci_high"])})
    return rows


def figure_rows_tokenizer(inp: Inputs) -> list[dict[str, Any]]:
    transitions = inp.csv(f"{package_dir('transfer')}/tokenizer_transitions.csv")
    populations = ("promoter_tata_all_pairs", "splice_donor_all_pairs", "promoter_tata_heldout_pairs")
    rows: list[dict[str, Any]] = []
    position = 0
    for population in populations:
        subset = [r for r in transitions if r["population"] == population]
        total = sum(int(r["pairs"]) for r in subset)
        require(total > 0, f"no tokenizer transitions for {population}")
        for tokenizer, key in (("dnabert2", "dnabert2_category"), ("nt", "nt_category")):
            counts: Counter[str] = Counter()
            for r in subset:
                counts[r[key]] += int(r["pairs"])
            extra = set(counts) - set(CATEGORY_ORDER)
            require(not extra, f"unknown tokenizer categories {sorted(extra)}")
            left = 0.0
            for category in CATEGORY_ORDER:
                if counts[category] == 0:
                    continue
                width = counts[category] / total
                rows.append({"panel": "stack", "group": population, "label": f"{tokenizer}:{category}", "x": left,
                             "y": position, "value": width, "count": counts[category], "flag": category})
                left += width
            position += 1
    return rows


def figure_rows_auroc(inp: Inputs) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for position, r in enumerate(inp.csv(f"{package_dir('transfer')}/prediction_metrics.csv")):
        rows.append({"panel": "classifiers", "group": r["source"], "label": r["classifier"], "x": fnum(r["auroc"]),
                     "y": position, "value": fnum(r["auroc"]), "lower": fnum(r["auroc_ci_low"]),
                     "upper": fnum(r["auroc_ci_high"]), "count": int(r["test_examples"])})
    for position, r in enumerate(inp.csv(f"{package_dir('transfer')}/prediction_paired_comparisons.csv")):
        rows.append({"panel": "paired", "group": "nt_prediction", "label": f"{r['first']}__{r['second']}",
                     "x": fnum(r["difference"]), "y": position, "value": fnum(r["difference"]),
                     "lower": fnum(r["ci_low"]), "upper": fnum(r["ci_high"]), "count": int(r["clusters"])})
    position = 0
    for r in inp.csv(f"{package_dir('prediction')}/test_metrics.csv"):
        if r["model"] not in ("archived_l2", "elastic_net_selected"):
            continue
        rows.append({"panel": "elastic", "group": r["model"], "label": f"{r['feature_set']}:{r['model']}",
                     "x": fnum(r["test_auroc"]), "y": position, "value": fnum(r["test_auroc"]),
                     "lower": fnum(r["auroc_ci_low"]), "upper": fnum(r["auroc_ci_high"])})
        position += 1
    position = 0
    for r in inp.csv(f"{package_dir('prediction')}/paired_intervals.csv"):
        if r["model"] not in ("archived_l2", "elastic_net_selected"):
            continue
        rows.append({"panel": "elastic_paired", "group": r["model"], "label": f"combined_minus_baseline:{r['model']}",
                     "x": fnum(r["estimate"]), "y": position, "value": fnum(r["estimate"]),
                     "lower": fnum(r["ci_low"]), "upper": fnum(r["ci_high"])})
        position += 1
    return rows


FIGURE_ROWS = {
    "fig_heads": figure_rows_heads, "fig_native": figure_rows_native,
    "fig_tokenizer": figure_rows_tokenizer, "fig_auroc": figure_rows_auroc,
}


def read_figure_csv(raw: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    require(tuple(reader.fieldnames or ()) == FIGURE_COLUMNS, "figure data columns differ")
    return [dict(row) for row in reader]


def _f(row: Mapping[str, str], key: str) -> float:
    require(row[key] != "", f"figure row {row['panel']}|{row['label']} lacks {key}")
    return float(row[key])


# --------------------------------------------------------------------------- figures

# Okabe-Ito colors; every distinction also differs in marker, hatch, label or position.
BLUE, ORANGE, GREEN, VERMILION, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "0.35"
SERIES_STYLE = {"archived_sham": (GREY, "-"), "archived_variant": (GREEN, "--"), "weak": (ORANGE, "-"), "strong": (VERMILION, "-")}
CATEGORY_STYLE = {
    "strict_correspondence": ("#56B4E9", None), "equal_count_with_interval_mismatch": ("white", "///"),
    "unequal_token_count": ("0.8", "xxx"),
}
FOREST_LABELS = {
    "weak_minus_archived_sham": "weak $-$ archived sham", "strong_minus_archived_sham": "strong $-$ archived sham",
    "strong_minus_weak": "strong $-$ weak", "archived_variant_minus_archived_sham": "archived variant $-$ sham",
}


def _forest(axis: Any, rows: Sequence[Mapping[str, str]], panel: str, labels: Mapping[str, str], *, zero: bool, color: str) -> None:
    """Horizontal point-and-interval rows; artists carry a gid with the row key."""
    for row in rows:
        y = _f(row, "y")
        key = f"{panel}|{row['label']}"
        axis.hlines(y, _f(row, "lower"), _f(row, "upper"), color=color, linewidth=1.2, gid=f"interval|{key}")
        axis.plot([_f(row, "value")], [y], marker="o", color=color, markersize=4, linestyle="none", gid=f"point|{key}")
    if zero:
        axis.axvline(0.0, color="0.25", linestyle="--", linewidth=0.8, gid=f"zero|{panel}")
    axis.set_yticks([_f(r, "y") for r in rows], [labels.get(r["label"], pretty_plain(r["label"])) for r in rows], fontsize=6.5)
    ys = [_f(r, "y") for r in rows]
    axis.set_ylim(max(ys) + 0.6, min(ys) - 0.6)
    axis.tick_params(axis="x", labelsize=7)


AUROC_PANELS = ("classifiers", "paired", "elastic", "elastic_paired")
AUROC_PANEL_STYLE = (
    ("classifiers", "A. Held-out AUROC (NT v2 and DNABERT-2)", "AUROC", False, BLUE),
    ("paired", "B. Paired AUROC differences", "Difference in AUROC", True, VERMILION),
    ("elastic", "C. Archived L2 and elastic net", "AUROC", False, GREEN),
    ("elastic_paired", "D. Combined minus baseline", "Difference in AUROC", True, ORANGE),
)
AUROC_LABELS = {
    "nt_residual": "NT residual",
    "nt_baseline_plus_residual": "NT baseline + residual",
    "motif_position_composition": "Motif/position/composition",
    "dnabert2_residual": "DNABERT-2 residual",
    "dnabert2_baseline_plus_residual": "DNABERT-2 baseline + residual",
    "nt_residual__motif_position_composition": "NT residual $-$ baseline",
    "nt_baseline_plus_residual__motif_position_composition": "NT combined $-$ baseline",
    "nt_residual__dnabert2_residual": "NT $-$ DNABERT-2 residual",
    "nt_baseline_plus_residual__dnabert2_baseline_plus_residual": "NT $-$ DNABERT-2 combined",
    "motif_position_composition:archived_l2": "Baseline, archived L2",
    "motif_position_composition:elastic_net_selected": "Baseline, elastic net",
    "residual:archived_l2": "Residual, archived L2",
    "residual:elastic_net_selected": "Residual, elastic net",
    "baseline_plus_residual:archived_l2": "Combined, archived L2",
    "baseline_plus_residual:elastic_net_selected": "Combined, elastic net",
    "combined_minus_baseline:archived_l2": "Archived L2",
    "combined_minus_baseline:elastic_net_selected": "Elastic net",
}


def pretty_plain(name: str) -> str:
    return name.replace("_", " ").replace(":", ": ")


def build_figure(name: str, rows: Sequence[Mapping[str, str]]) -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    with matplotlib.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}):
        if name == "fig_heads":
            figure = plt.figure(figsize=(7.4, 3.6))
            grid = figure.add_gridspec(1, 2, width_ratios=[1.0, 1.25], left=0.07, right=0.985, top=0.88, bottom=0.17, wspace=0.5)
            left, right = figure.add_subplot(grid[0]), figure.add_subplot(grid[1])
            cells = [r for r in rows if r["panel"] == "heatmap"]
            matrix = np.full((12, 12), np.nan)
            for r in cells:
                matrix[int(_f(r, "y")), int(_f(r, "x"))] = _f(r, "value")
            limit = float(np.nanmax(np.abs(matrix)))
            image = left.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="equal", interpolation="nearest")
            image.set_gid("heatmap|effect")
            for r in cells:
                if r["flag"] == "selected":
                    layer, head = int(_f(r, "y")), int(_f(r, "x"))
                    left.add_patch(Rectangle((head - 0.5, layer - 0.5), 1.0, 1.0, fill=False, edgecolor="black", linewidth=1.6,
                                             gid=f"selected|{layer}|{head}"))
            left.set_xticks(range(12))
            left.set_yticks(range(12))
            left.tick_params(labelsize=6.5)
            left.set_xlabel("Head", fontsize=8)
            left.set_ylabel("Layer", fontsize=8)
            left.set_title("A. Head effect (box: selected head)", fontsize=8)
            colorbar = figure.colorbar(image, ax=left, fraction=0.046, pad=0.04)
            colorbar.ax.tick_params(labelsize=6.5)
            colorbar.set_label("Effect", fontsize=7)
            ranked = [r for r in rows if r["panel"] == "ranked"]
            xs = [_f(r, "x") for r in ranked]
            ys = [_f(r, "y") for r in ranked]
            from matplotlib.collections import LineCollection

            segments = [[(_f(r, "x"), _f(r, "lower")), (_f(r, "x"), _f(r, "upper"))] for r in ranked]
            collection = LineCollection(segments, colors="0.7", linewidths=0.8, gid="ranked|intervals")
            right.add_collection(collection)
            right.plot(xs, ys, marker="o", markersize=2.2, color=BLUE, linestyle="none", gid="ranked|points")
            chosen = [r for r in ranked if r["flag"] == "selected"]
            right.plot([_f(r, "x") for r in chosen], [_f(r, "y") for r in chosen], marker="D", markersize=5,
                       markerfacecolor="none", markeredgecolor="black", linestyle="none", gid="ranked|selected")
            right.axhline(0.0, color="0.25", linestyle="--", linewidth=0.8, gid="zero|ranked")
            right.set_xlim(0, len(ranked) + 1)
            right.autoscale(axis="y")
            right.set_xlabel("Heads ordered by effect", fontsize=8)
            right.set_ylabel("Effect, 95% block interval", fontsize=8)
            right.set_title("B. Ranked effects (diamond: selected head)", fontsize=8)
            right.tick_params(labelsize=7)
        elif name == "fig_native":
            figure = plt.figure(figsize=(7.4, 3.3))
            grid = figure.add_gridspec(1, 2, width_ratios=[1.15, 1.0], left=0.075, right=0.985, top=0.88, bottom=0.2, wspace=0.62)
            left, right = figure.add_subplot(grid[0]), figure.add_subplot(grid[1])
            for series in ECDF_SERIES:
                part = [r for r in rows if r["panel"] == "ecdf" and r["group"] == series]
                color, style = SERIES_STYLE[series]
                left.step([_f(r, "x") for r in part], [_f(r, "y") for r in part], where="post", color=color,
                          linestyle=style, linewidth=1.3, label=pretty_plain(series), gid=f"ecdf|{series}")
            left.set_xscale("log")
            left.set_xlabel("Cluster-level Jensen\u2013Shannon divergence (nats)", fontsize=8)
            left.set_ylabel("Cumulative fraction of 60 clusters", fontsize=8)
            left.set_title("A. Distribution over clusters", fontsize=8)
            left.legend(fontsize=6.5, frameon=False, loc="upper left")
            left.tick_params(labelsize=7)
            forest = [r for r in rows if r["panel"] == "forest"]
            _forest(right, forest, "forest", FOREST_LABELS, zero=True, color=BLUE)
            right.set_xlabel("Difference in cluster mean divergence (nats)", fontsize=8)
            right.set_title("B. Paired differences, 95% intervals", fontsize=8)
        elif name == "fig_tokenizer":
            figure = plt.figure(figsize=(7.4, 3.0))
            axis = figure.add_axes((0.25, 0.27, 0.72, 0.63))
            bars = [r for r in rows if r["panel"] == "stack"]
            for r in bars:
                color, hatch = CATEGORY_STYLE[r["flag"]]
                axis.barh(_f(r, "y"), _f(r, "value"), left=_f(r, "x"), height=0.7, color=color, hatch=hatch,
                          edgecolor="0.25", linewidth=0.7, gid=f"stack|{r['group']}|{r['label']}")
            positions = sorted({_f(r, "y") for r in bars})
            names = {"dnabert2": "DNABERT-2", "nt": "NT v2"}
            texts = {"promoter_tata_all_pairs": "Promoter TATA", "splice_donor_all_pairs": "Splice donor",
                     "promoter_tata_heldout_pairs": "Held-out TATA"}
            ticklabels = []
            for position in positions:
                first = next(r for r in bars if _f(r, "y") == position)
                ticklabels.append(f"{texts[first['group']]}, {names[first['label'].split(':')[0]]}")
            axis.set_yticks(positions, ticklabels, fontsize=7)
            axis.invert_yaxis()
            axis.set_xlim(0, 1)
            axis.set_xlabel("Fraction of pairs", fontsize=8)
            axis.set_title("Tokenization of single-nucleotide substitutions, by population", fontsize=8)
            axis.tick_params(axis="x", labelsize=7)
            from matplotlib.patches import Patch

            handles = [Patch(facecolor=CATEGORY_STYLE[c][0], hatch=CATEGORY_STYLE[c][1], edgecolor="0.25", label=pretty_plain(c))
                       for c in CATEGORY_ORDER if any(r["flag"] == c for r in bars)]
            figure.legend(handles=handles, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.6, 0.0), ncol=3)
        elif name == "fig_auroc":
            figure = plt.figure(figsize=(7.4, 6.6))
            counts = [sum(1 for r in rows if r["panel"] == panel) for panel in AUROC_PANELS]
            grid = figure.add_gridspec(4, 1, height_ratios=counts, left=0.36, right=0.975, top=0.955, bottom=0.07, hspace=0.75)
            for index, (panel, title, xlabel, zero, color) in enumerate(AUROC_PANEL_STYLE):
                axis = figure.add_subplot(grid[index])
                part = [r for r in rows if r["panel"] == panel]
                _forest(axis, part, panel, AUROC_LABELS, zero=zero, color=color)
                axis.set_xlabel(xlabel, fontsize=8)
                axis.set_title(title, fontsize=8, loc="left")
        else:
            raise Round3ReportError(f"unknown figure {name!r}")
    return figure


def render_pdf(name: str, rows: Sequence[Mapping[str, str]]) -> bytes:
    import matplotlib.pyplot as plt

    figure = build_figure(name, rows)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="pdf", metadata={"Creator": "MINTS build_round3", "Producer": "matplotlib", "CreationDate": None})
    plt.close(figure)
    return buffer.getvalue()


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def figure_problems(name: str, rows: Sequence[Mapping[str, str]]) -> list[str]:
    """Compare artist coordinates of the figure built from the rows with the rows."""
    import matplotlib.pyplot as plt

    problems: list[str] = []
    figure = build_figure(name, rows)
    try:
        artists: dict[str, tuple[Any, Any]] = {}
        for axis in figure.axes:
            for artist in [*axis.lines, *axis.collections, *axis.patches, *axis.images]:
                gid = artist.get_gid()
                if gid:
                    artists[gid] = (axis, artist)
        expected: set[str] = set()

        def get(gid: str) -> Any:
            expected.add(gid)
            if gid not in artists:
                problems.append(f"{name}: figure lacks {gid}")
                return None
            return artists[gid][1]

        if name == "fig_heads":
            cells = [r for r in rows if r["panel"] == "heatmap"]
            image = get("heatmap|effect")
            if image is not None:
                data = np.ma.filled(image.get_array(), np.nan)
                for r in cells:
                    if not _close(float(data[int(_f(r, "y")), int(_f(r, "x"))]), _f(r, "value")):
                        problems.append(f"{name}: heatmap cell {r['label']} differs from the data file")
                if data.shape != (12, 12) or len(cells) != 144:
                    problems.append(f"{name}: heatmap is not 12 x 12")
            marked = [r for r in cells if r["flag"] == "selected"]
            if len(marked) != 1:
                problems.append(f"{name}: not exactly one selected head")
            for r in marked:
                layer, head = int(_f(r, "y")), int(_f(r, "x"))
                box = get(f"selected|{layer}|{head}")
                if box is not None and not (_close(box.get_x(), head - 0.5) and _close(box.get_y(), layer - 0.5)):
                    problems.append(f"{name}: the selected-head box is not on layer {layer} head {head}")
                if (layer, head) != SELECTED_HEAD:
                    problems.append(f"{name}: the marked head is not the frozen selected head")
            ranked = [r for r in rows if r["panel"] == "ranked"]
            points = get("ranked|points")
            if points is not None:
                px, py = points.get_xdata(), points.get_ydata()
                if len(px) != len(ranked) or not all(_close(float(a), _f(r, "x")) and _close(float(b), _f(r, "y")) for a, b, r in zip(px, py, ranked, strict=False)):
                    problems.append(f"{name}: ranked points differ from the data file")
            intervals = get("ranked|intervals")
            if intervals is not None:
                segments = intervals.get_segments()
                if len(segments) != len(ranked) or not all(
                    _close(float(s[0][0]), _f(r, "x")) and _close(float(s[0][1]), _f(r, "lower")) and _close(float(s[1][1]), _f(r, "upper"))
                    for s, r in zip(segments, ranked, strict=False)
                ):
                    problems.append(f"{name}: ranked intervals differ from the data file")
            chosen = [r for r in ranked if r["flag"] == "selected"]
            mark = get("ranked|selected")
            if mark is not None and not (
                len(mark.get_xdata()) == len(chosen) == 1
                and _close(float(mark.get_xdata()[0]), _f(chosen[0], "x")) and _close(float(mark.get_ydata()[0]), _f(chosen[0], "y"))
            ):
                problems.append(f"{name}: the selected head is not marked in the ranked panel")
            zero = get("zero|ranked")
            if zero is not None and not _close(float(zero.get_ydata()[0]), 0.0):
                problems.append(f"{name}: the zero line is misplaced")
        elif name == "fig_native":
            for series in ECDF_SERIES:
                part = [r for r in rows if r["panel"] == "ecdf" and r["group"] == series]
                line = get(f"ecdf|{series}")
                if line is not None and not (
                    len(line.get_xdata()) == len(part)
                    and all(_close(float(a), _f(r, "x")) and _close(float(b), _f(r, "y")) for a, b, r in zip(line.get_xdata(), line.get_ydata(), part, strict=False))
                ):
                    problems.append(f"{name}: ECDF of {series} differs from the data file")
            problems += _forest_problems(name, rows, "forest", get, zero=True)
        elif name == "fig_tokenizer":
            for r in (r for r in rows if r["panel"] == "stack"):
                patches = get(f"stack|{r['group']}|{r['label']}")
                if patches is not None:
                    bar = patches.patches[0] if hasattr(patches, "patches") else patches
                    if not (_close(bar.get_x(), _f(r, "x")) and _close(bar.get_width(), _f(r, "value"))
                            and _close(bar.get_y() + bar.get_height() / 2, _f(r, "y"))):
                        problems.append(f"{name}: bar {r['group']}|{r['label']} differs from the data file")
        elif name == "fig_auroc":
            for panel in AUROC_PANELS:
                problems += _forest_problems(name, rows, panel, get, zero=panel in ("paired", "elastic_paired"))
        extra = set(artists) - expected
        if extra:
            problems.append(f"{name}: figure has artists not in the data file: {sorted(extra)[:3]}")
    finally:
        plt.close(figure)
    return problems


def _forest_problems(name: str, rows: Sequence[Mapping[str, str]], panel: str, get: Any, *, zero: bool) -> list[str]:
    problems: list[str] = []
    for r in (r for r in rows if r["panel"] == panel):
        key = f"{panel}|{r['label']}"
        point, interval = get(f"point|{key}"), get(f"interval|{key}")
        if point is not None and not (_close(float(point.get_xdata()[0]), _f(r, "value")) and _close(float(point.get_ydata()[0]), _f(r, "y"))):
            problems.append(f"{name}: point {key} differs from the data file")
        if interval is not None:
            segment = interval.get_segments()[0]
            if not (_close(float(segment[0][0]), _f(r, "lower")) and _close(float(segment[1][0]), _f(r, "upper"))
                    and _close(float(segment[0][1]), _f(r, "y"))):
                problems.append(f"{name}: interval {key} differs from the data file")
    if zero:
        line = get(f"zero|{panel}")
        if line is not None and not _close(float(line.get_xdata()[0]), 0.0):
            problems.append(f"{name}: the zero line of {panel} is misplaced")
    return problems


# --------------------------------------------------------------------------- figures.tex

FIGURE_CAPTIONS = {
    "fig_heads": (
        "fig:r3-heads",
        ("Effect of each of the 144 DNABERT-2 heads on the frozen readout (mean motif-minus-sham contrast). "
        "\\textbf{A}~Heat map by layer and head; the box marks the head selected in the archived confirmation "
        "analysis (layer 5, head 8). \\textbf{B}~Heads ordered by effect with unadjusted 95\\% block intervals; the "
        "diamond marks the selected head (rank \\rIIIHeadsRankBest{} of \\rIIIHeadsNHeads{}, effect "
        "\\rIIIHeadsSelectedEffect{}, sign-flip adjusted $p=\\rIIIHeadsSelectedAdjP$). The plotted coordinates are in "
        "\\texttt{fig\\_heads\\_data.csv}."),
    ),
    "fig_native": (
        "fig:r3-native",
        ("Native endpoint: cluster-level Jensen--Shannon divergence (nats) of the archived variant and sham and of "
        "two context ablations over \\rIIINativeClusters{} clusters. \\textbf{A}~Empirical distributions (logarithmic "
        "axis). \\textbf{B}~Paired differences with 95\\% cluster-bootstrap intervals; the numerical floor is "
        "\\rIIINativeFloorMax{}. Plotted coordinates: \\texttt{fig\\_native\\_data.csv}."),
    ),
    "fig_tokenizer": (
        "fig:r3-tokenizer",
        ("Strict nucleotide-interval correspondence under single-nucleotide substitutions for the DNABERT-2 and NT~v2 "
        "tokenizers, by population (never pooled). The NT~v2 tiling makes full correspondence expected by "
        "construction. Plotted coordinates: \\texttt{fig\\_tokenizer\\_data.csv}."),
    ),
    "fig_auroc": (
        "fig:r3-auroc",
        ("Held-out AUROC with 95\\% genomic-block intervals on the archived CTCF cohort. \\textbf{A}~NT~v2 and "
        "DNABERT-2 classifiers. \\textbf{B}~Paired differences. \\textbf{C}~Archived L2 and elastic-net classifiers. "
        "\\textbf{D}~Combined minus baseline for the archived L2 and elastic-net models. Estimation only; intervals "
        "are unadjusted. Plotted coordinates: \\texttt{fig\\_auroc\\_data.csv}."),
    ),
}


def render_figures_tex() -> str:
    lines = ["% Generated by tools/build_round3.py; do not edit. Requires graphicx and macros.tex.", ""]
    for name in FIGURES:
        label, caption = FIGURE_CAPTIONS[name]
        lines += [
            "\\begin{figure}[t]", "\\centering",
            f"\\includegraphics[width=\\linewidth]{{{TEX_FIGURE_DIR}/{name}.pdf}}",
            f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{figure}", "",
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- derived content


def derive_content(inp: Inputs, runs: Mapping[str, Sequence[Mapping[str, Any]]], comparisons: int) -> tuple[dict[str, bytes], dict[str, list[dict[str, str]]]]:
    """Pure function of the saved outputs and the verified run records; no recomputed float enters it."""
    values = collect_values(inp)
    source_problems = verify_value_sources(inp, values)
    require(not source_problems, "value sources differ from the saved files: " + "; ".join(source_problems[:5]))
    claims = build_claims(values, inp.design, runs)
    macros = {name: {"id": identifier, "kind": kind, "tex": render_kind(values[identifier]["value"], kind)}
              for name, identifier, kind in MACROS}
    payload = {
        "schema_version": 1,
        "scope": SCOPE_TEXT,
        "design": {"path": DESIGN_RELPATH, "sha256": inp.design.sha256},
        "claims": claims,
        "macros": dict(sorted(macros.items())),
        "values": values,
    }
    content: dict[str, bytes] = {
        CLAIMS_NAME: dump_json(payload),
        "macros.tex": render_macros(values).encode("utf-8"),
        "tables.tex": render_tables(inp, values).encode("utf-8"),
        "figures.tex": render_figures_tex().encode("utf-8"),
    }
    figure_rows: dict[str, list[dict[str, str]]] = {}
    for name in FIGURES:
        raw = csv_bytes(FIGURE_COLUMNS, FIGURE_ROWS[name](inp))
        content[f"{name}_data.csv"] = raw
        figure_rows[name] = read_figure_csv(raw)
    require(comparisons > 0, "no recomputation comparisons were made")
    return content, figure_rows


def verify_inputs(inp: Inputs, *, git_checks: bool) -> tuple[dict[str, list[dict[str, Any]]], Comparator]:
    """Receipts, history and independent recomputation; raises with every problem."""
    runs, problems = verify_receipts(inp)
    if git_checks:
        problems += verify_history(inp, runs)
    require(not problems, "receipts or history failed: " + "; ".join(problems[:8]))
    comparator = recompute_all(inp)
    require(not comparator.problems, "recomputation differs from the stored values: " + "; ".join(comparator.problems[:8]))
    return runs, comparator


# --------------------------------------------------------------------------- lineage


def package_versions() -> dict[str, str | None]:
    return r2.package_versions()


def platform_record() -> dict[str, str]:
    return r2.platform_record()


def generator_hashes(code_root: Path = ROOT) -> dict[str, str]:
    return {name: sha256_path(code_root / name) for name in GENERATORS}


def verify_generator_snapshot(revision: str, hashes: Mapping[str, str], root: Path = ROOT) -> None:
    git_ = ["git", "--no-replace-objects"]
    commit = subprocess.run([*git_, "rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=root, capture_output=True,
                            text=True, check=False)
    require(commit.returncode == 0 and commit.stdout.strip() == revision, f"generator revision {revision} does not resolve to a commit")
    for name in GENERATORS:
        blob = subprocess.run([*git_, "cat-file", "blob", f"{revision}:{name}"], cwd=root, capture_output=True, check=False)
        require(blob.returncode == 0, f"generator revision {revision} has no blob for {name}")
        require(sha256_bytes(blob.stdout) == hashes[name], f"committed generator hash differs for {name}")


def generator_revision(hashes: Mapping[str, str], root: Path = ROOT) -> dict[str, Any]:
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=all", "--", *GENERATORS], cwd=root, text=True)
    require(not status, "publishing requires a clean committed generator snapshot")
    verify_generator_snapshot(revision, hashes, root)
    return {"head": revision, "generator_status": []}


def build_lineage(inp: Inputs, runs: Mapping[str, Sequence[Mapping[str, Any]]], comparator: Comparator,
                  content: Mapping[str, bytes], pdfs: Mapping[str, bytes], head: Mapping[str, Any]) -> dict[str, Any]:
    design = inp.design
    return {
        "schema_version": 1,
        "scope": SCOPE_TEXT,
        "design": {"path": DESIGN_RELPATH, "sha256": design.sha256, "design_chain": design_chain(design)},
        "inputs": inp.hashes(),
        "generators": generator_hashes(inp.root),
        "artifacts": {name: sha256_bytes(content[name]) for name in LINEAGE_ARTIFACTS},
        "canonical_commands": list(COMMANDS),
        "source_revision": {"base_sha": design.data["base_sha"], **head},
        "runs": {package: [dict(item) for item in items] for package, items in runs.items()},
        "recompute": {"comparisons": comparator.count, "problems": 0, "rel_tol": REL_TOL, "abs_tol": ABS_TOL},
        "package_versions": package_versions(),
        "platform": platform_record(),
        "numerical_tolerance": {"rel_tol": REL_TOL, "abs_tol": ABS_TOL},
        "pdf_check": {**PDF_CHECK_TEXT, "content_sha256": {f"{name}.pdf": r2.pdf_content_sha256(pdfs[f"{name}.pdf"]) for name in FIGURES}},
    }


def environment_record() -> dict[str, Any]:
    return r2.environment_record()


# --------------------------------------------------------------------------- build


def build_bundle(out: Path, *, root: Path = ROOT, git_checks: bool = True, head: Mapping[str, Any] | None = None,
                 enforce_frozen: bool = True) -> Path:
    """Build into a fresh ``out`` through same-directory staging; publish only after the staged bundle passes ``check``.

    ``git_checks=False`` (tests on copies of the saved outputs without a git history) skips the history, preservation
    and generator-snapshot checks; ``head`` must then be given.
    """
    out = Path(out)
    if os.path.lexists(out):
        raise Round3ReportError(f"refusing to overwrite existing {out}")
    require(out.parent.is_dir(), f"parent directory of {out} does not exist")
    started_utc = datetime.now(UTC)
    started = time.perf_counter()
    inp = load_inputs(root, enforce_frozen=enforce_frozen)
    runs, comparator = verify_inputs(inp, git_checks=git_checks)
    starting = generator_hashes(root)
    if git_checks:
        source_head: Mapping[str, Any] = generator_revision(starting, root)
    else:
        require(head is not None, "head is required without git checks")
        source_head = head or {}
    content, figure_rows = derive_content(inp, runs, comparator.count)
    pdfs = {f"{name}.pdf": render_pdf(name, figure_rows[name]) for name in FIGURES}
    for name in FIGURES:
        problems = figure_problems(name, figure_rows[name])
        require(not problems, "figure check failed: " + "; ".join(problems))
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=out.parent))
    try:
        for name, raw in content.items():
            (staging / name).write_bytes(raw)
        for name, raw in pdfs.items():
            (staging / name).write_bytes(raw)
        lineage = build_lineage(inp, runs, comparator, content, pdfs, source_head)
        (staging / LINEAGE_NAME).write_bytes(dump_json(lineage))
        metadata = {
            "started_utc": started_utc.isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "duration_seconds": {"total": time.perf_counter() - started},
            "head_revision": source_head["head"],
            "note": METADATA_NOTE,
            "environment": environment_record(),
            "pdf_sha256": {name: sha256_bytes(raw) for name, raw in pdfs.items()},
            "recompute_diagnostics": {"largest_differences": dict(sorted(comparator.max_diff.items(), key=lambda kv: -kv[1])[:12])},
        }
        (staging / METADATA_NAME).write_bytes(dump_json(metadata))
        require(generator_hashes(root) == starting, "generator sources changed during the build")
        problems = check_bundle(staging, root=root, git_checks=False, enforce_frozen=enforce_frozen, inputs=(inp, runs, comparator),
                                snapshot=git_checks)
        require(not problems, "staged bundle failed verification: " + "; ".join(problems))
        r2.publish_staging(staging, out)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return out


# --------------------------------------------------------------------------- check


def _read_json(path: Path) -> Any:
    return parse_json(path.read_bytes(), path.name)


def check_bundle(bundle: Path, *, root: Path = ROOT, strict: bool = False, git_checks: bool = True,
                 enforce_frozen: bool = True, inputs: tuple[Inputs, Any, Comparator] | None = None,
                 snapshot: bool | None = None) -> list[str]:
    """Read-only verification; returns the problems, empty on success."""
    try:
        return _check(Path(bundle), root, strict, git_checks, enforce_frozen, inputs, git_checks if snapshot is None else snapshot)
    except (Round3ReportError, r2.Round2Error, contract.Round3Error, OSError, KeyError, TypeError, ValueError, IndexError,
            AttributeError, UnicodeError, subprocess.CalledProcessError) as error:
        return [str(error) if isinstance(error, (Round3ReportError, r2.Round2Error, contract.Round3Error)) else f"verification failed: {error!r}"]


def _check(bundle: Path, root: Path, strict: bool, git_checks: bool, enforce_frozen: bool,
           inputs: tuple[Inputs, Any, Comparator] | None, snapshot: bool) -> list[str]:
    problems: list[str] = []
    require(bundle.is_dir(), f"{bundle} is not a directory")
    present = {p.name for p in bundle.iterdir()}
    if present != BUNDLE_FILES:
        return [f"bundle files differ: missing {sorted(BUNDLE_FILES - present)}, unexpected {sorted(present - BUNDLE_FILES)}"]
    for name in present:
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            return [f"{name} is not a regular file"]

    if inputs is None:
        inp = load_inputs(root, enforce_frozen=enforce_frozen)
        runs, comparator = verify_inputs(inp, git_checks=git_checks)
    else:
        inp, runs, comparator = inputs
    content, figure_rows = derive_content(inp, runs, comparator.count)

    lineage = _read_json(bundle / LINEAGE_NAME)
    if not isinstance(lineage, dict) or set(lineage) != LINEAGE_KEYS:
        return ["lineage keys are not exactly the receipt fields"]
    for name in CONTENT_NAMES:
        if (bundle / name).read_bytes() != content[name]:
            problems.append(f"{name} differs from its derivation from the saved outputs")
    expected_hashes = {name: sha256_bytes(content[name]) for name in LINEAGE_ARTIFACTS}
    checks: list[tuple[str, bool]] = [
        ("schema_version", lineage["schema_version"] == 1 and type(lineage["schema_version"]) is int),
        ("scope", lineage["scope"] == SCOPE_TEXT),
        ("design", lineage["design"] == {"path": DESIGN_RELPATH, "sha256": inp.design.sha256, "design_chain": design_chain(inp.design)}),
        ("inputs", lineage["inputs"] == inp.hashes()),
        ("artifacts", lineage["artifacts"] == expected_hashes),
        ("canonical_commands", lineage["canonical_commands"] == list(COMMANDS)),
        ("runs", lineage["runs"] == {p: [dict(i) for i in items] for p, items in runs.items()}),
        ("recompute", lineage["recompute"] == {"comparisons": comparator.count, "problems": 0, "rel_tol": REL_TOL, "abs_tol": ABS_TOL}),
        ("numerical_tolerance", lineage["numerical_tolerance"] == {"rel_tol": REL_TOL, "abs_tol": ABS_TOL}),
        ("generators", lineage["generators"] == generator_hashes(root)),
    ]
    problems += [f"lineage {key} differs from the files and verified outputs" for key, ok in checks if not ok]
    for name in CONTENT_NAMES:
        if sha256_path(bundle / name) != lineage["artifacts"].get(name) and name in LINEAGE_ARTIFACTS:
            problems.append(f"hash mismatch for artifact {name}")
    source = lineage["source_revision"]
    if (
        not isinstance(source, dict)
        or set(source) != {"base_sha", "head", "generator_status"}
        or source["base_sha"] != inp.design.data["base_sha"]
        or not isinstance(source["head"], str)
        or re.fullmatch(r"[0-9a-f]{40}", source["head"]) is None
        or source["generator_status"] != []
    ):
        return [*problems, "lineage must record a clean committed generator revision"]
    if snapshot:
        verify_generator_snapshot(source["head"], lineage["generators"], root)
    versions = lineage["package_versions"]
    if not isinstance(versions, dict) or set(versions) != {*PACKAGE_VERSIONS, "python"} or not all(isinstance(v, str) and v for v in versions.values()):
        problems.append("lineage package_versions is malformed")
    recorded_platform = lineage["platform"]
    if (
        not isinstance(recorded_platform, dict)
        or set(recorded_platform) != {"python_implementation", "operating_system_and_cpu"}
        or recorded_platform["operating_system_and_cpu"] != PLATFORM_NOTE
        or not isinstance(recorded_platform["python_implementation"], str)
    ):
        problems.append("lineage platform must name only the Python implementation, never the OS or CPU")
    pdfs = {name: (bundle / name).read_bytes() for name in PDF_NAMES}
    pdf_check = lineage["pdf_check"]
    if (
        not isinstance(pdf_check, dict)
        or set(pdf_check) != {*PDF_CHECK_TEXT, "content_sha256"}
        or any(pdf_check[key] != text for key, text in PDF_CHECK_TEXT.items())
        or not isinstance(pdf_check["content_sha256"], dict)
        or set(pdf_check["content_sha256"]) != set(PDF_NAMES)
    ):
        problems.append("lineage pdf_check is not the explicit content-digest receipt")
    else:
        for name, pdf in pdfs.items():
            if not (pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")):
                problems.append(f"{name} is not a complete PDF")
            elif r2.pdf_content_sha256(pdf) != pdf_check["content_sha256"][name]:
                problems.append(f"{name} decoded content differs from the lineage content digest")
    metadata = _read_json(bundle / METADATA_NAME)
    if (
        not isinstance(metadata, dict)
        or set(metadata) != METADATA_KEYS
        or metadata["head_revision"] != source["head"]
        or metadata["note"] != METADATA_NOTE
        or not isinstance(metadata["environment"], dict)
        or not metadata["environment"]
        or not isinstance(metadata["recompute_diagnostics"], dict)
    ):
        problems.append("run_metadata.json fields or source revision disagree with the receipt")
    elif metadata["pdf_sha256"] != {name: sha256_bytes(raw) for name, raw in pdfs.items()}:
        problems.append("a PDF differs from the file SHA-256 recorded in run_metadata.json")
    if strict and (versions != package_versions() or recorded_platform != platform_record()):
        problems.append("strict check needs the pinned package versions and Python implementation in lineage.json")
    for name in FIGURES:
        problems += figure_problems(name, figure_rows[name])
    if strict and not problems:
        for name in FIGURES:
            fresh = r2.pdf_content_sha256(render_pdf(name, figure_rows[name]))
            if fresh != pdf_check["content_sha256"][f"{name}.pdf"]:
                problems.append(f"strict: {name}.pdf decoded content differs from deterministic regeneration")
    return problems


# --------------------------------------------------------------------------- CLI


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the bundle to a fresh directory through temporary staging")
    build.add_argument("--out", type=Path, required=True, help="destination that must not exist")
    check = sub.add_parser("check", help="read-only verification of a bundle")
    check.add_argument("--bundle", type=Path, default=BUNDLE_DIR, help="bundle directory (default paper/round3/report)")
    check.add_argument("--strict", action="store_true", help="regenerate every PDF and compare decoded content; require the pinned package versions")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "build":
            out = build_bundle(args.out)
            print(f"wrote Round 3 bundle to {out}")
            return 0
        problems = check_bundle(args.bundle, strict=args.strict)
    except (Round3ReportError, r2.Round2Error, contract.Round3Error, OSError, subprocess.CalledProcessError) as error:
        print(f"round3 {args.command} FAILED: {error}", file=sys.stderr)
        return 1
    if problems:
        print("round3 check FAILED:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    suffix = ("receipts, history and headline estimands recomputed; PDFs regenerated and compared by decoded content"
              if args.strict else "receipts, history and headline estimands recomputed; PDFs checked by hash and plotted coordinates")
    print(f"round3 check passed ({suffix})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

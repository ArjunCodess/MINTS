"""Round 3 protocol and execution contract (package F of ``docs/IMPROVEMENT_PLAN_R3.md``).

The frozen design lives in ``paper/round3/design.json`` and is written by
``tools/freeze_round3.py``. This module is the single place that interprets it. Every
Round 3 runner calls :func:`verify_run` before it generates any outcome. The check
refuses to continue unless all of the following hold:

* the design on disk has the pinned SHA-256 (over its LF-normalized UTF-8 bytes) and a
  valid structure;
* a named *freeze commit* is a descendant of the design's base commit, an ancestor of
  ``HEAD``, carries byte-identical design bytes, records finished design reviews and
  contains no Round 3 outcome directory;
* the scientific source (``src``, ``tools``, the design, the plan, the pinned
  requirement files) has no uncommitted or untracked change, and the archived
  evidence (``results/``, ``paper/sensitivity/``, ``paper/round2/``) is byte-identical to
  the base commit;
* every input file the package reads still has its recorded SHA-256, the legacy
  modules it imports are unchanged, and the archived memberships recompute to the
  recorded counts;
* the requested package has not already written outputs, and every output path is on
  the package's allowlist.

Nothing in this module produces a scientific outcome. The only model-free numerical
replay is :func:`reconstruct_scorer`, which refits the archived CTCF residual readout
from the archived residual cache and compares the result with the frozen digest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
BASE_SHA = "f81cb89e1f5df5ff4ace48af309c5c78ffbc990f"
SEED = 20261223
DESIGN_RELPATH = "paper/round3/design.json"
PLAN_RELPATH = "docs/IMPROVEMENT_PLAN_R3.md"
REVIEWS_RELPATH = "paper/round3/reviews.md"
PACKAGES: tuple[str, ...] = ("heads", "native", "transfer", "prediction")
PACKAGE_INDEX: Mapping[str, int] = {name: index for index, name in enumerate(PACKAGES)}
PACKAGE_LETTER: Mapping[str, str] = {"heads": "A", "native": "B", "transfer": "C", "prediction": "D"}
# Text files are also hashed after CRLF to LF conversion so a Windows checkout verifies.
TEXT_SUFFIXES = frozenset({".csv", ".tsv", ".json", ".jsonl", ".py", ".md", ".txt", ".tex", ".fai"})
# Paths whose uncommitted state invalidates a run.
SCIENTIFIC_PATHSPECS: tuple[str, ...] = (
    "src",
    "tools",
    DESIGN_RELPATH,
    PLAN_RELPATH,
    "pyproject.toml",
    "requirements.txt",
    "requirements-cpu.txt",
    "requirements-quality.txt",
)
ARCHIVE_PATHSPECS: tuple[str, ...] = ("results", "paper/sensitivity", "paper/round2")
DRAFT_MARKER = "Status: DRAFT"
FROZEN_MARKER = "Status: FROZEN"
TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "round",
        "base_sha",
        "plan_path",
        "plan_sha256_lf",
        "evidence_classes",
        "protocol",
        "environment",
        "inputs",
        "memberships",
        "scorer_reconstruction",
        "packages",
        "verification",
        "amendments",
    }
)
PACKAGE_KEYS = frozenset(
    {
        "letter",
        "title",
        "claim_boundary",
        "evidence_class",
        "inputs",
        "estimands",
        "exclusions",
        "multiplicity",
        "tolerances",
        "grids",
        "fallback",
        "outputs",
        "acceptance_checks",
    }
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_SHA = re.compile(r"[0-9a-f]{40}")
_FIXED_UTC = "timestamps live only in run metadata, never in the design"


class Round3Error(RuntimeError):
    """Raised when the design, an input, the repository state or an output request fails verification."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise Round3Error(message)


# --------------------------------------------------------------------------- hashing


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lf_normalize(data: bytes) -> bytes:
    """Replace CRLF with LF. A lone CR is kept."""
    return data.replace(b"\r\n", b"\n")


def sha256_lf_bytes(data: bytes) -> str:
    return sha256_bytes(lf_normalize(data))


def file_digests(path: Path, *, text: bool | None = None) -> dict[str, Any]:
    """Stream ``path`` once and return its size, raw SHA-256 and, for text files, LF-normalized SHA-256."""
    if text is None:
        text = path.suffix.lower() in TEXT_SUFFIXES
    raw = hashlib.sha256()
    normalized = hashlib.sha256() if text else None
    size = 0
    carry = b""
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            size += len(chunk)
            raw.update(chunk)
            if normalized is not None:
                data = carry + chunk
                # Hold back a trailing CR: it may be the first half of a CRLF split across chunks.
                if data.endswith(b"\r"):
                    data, carry = data[:-1], b"\r"
                else:
                    carry = b""
                normalized.update(lf_normalize(data))
    if normalized is not None:
        normalized.update(carry)
    entry: dict[str, Any] = {"bytes": size, "sha256": raw.hexdigest()}
    if normalized is not None:
        entry["sha256_lf"] = normalized.hexdigest()
    return entry


def sha256_file(path: Path) -> str:
    return str(file_digests(path, text=False)["sha256"])


# --------------------------------------------------------------------------- canonical design bytes


def encode_design(data: Mapping[str, Any]) -> bytes:
    """Deterministic UTF-8 LF encoding: sorted keys, two-space indent, no NaN or Infinity."""
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def design_sha256(raw: bytes) -> str:
    """Design hash: SHA-256 of the exact tracked UTF-8 bytes with CRLF read as LF."""
    return sha256_lf_bytes(raw)


@dataclass(frozen=True)
class Design:
    raw: bytes
    sha256: str
    data: dict[str, Any]

    @property
    def base_sha(self) -> str:
        return str(self.data["base_sha"])

    @property
    def seed(self) -> int:
        return int(self.data["protocol"]["seed"])

    def package(self, name: str) -> dict[str, Any]:
        require(name in PACKAGES, f"unknown package {name!r}; expected one of {PACKAGES}")
        return dict(self.data["packages"][name])


def _reject_constant(token: str) -> Any:
    raise Round3Error(f"design contains the non-finite JSON constant {token}")


def _walk(value: Any, where: str, problems: list[str]) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            problems.append(f"{where}: non-finite float")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                problems.append(f"{where}: non-string key {key!r}")
            _walk(item, f"{where}.{key}", problems)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _walk(item, f"{where}[{index}]", problems)
    elif value is not None and not isinstance(value, bool | int | str):
        problems.append(f"{where}: unsupported JSON type {type(value).__name__}")


def validate_structure(data: Any) -> list[str]:
    """Structural validity of the design; an empty list means the design is well formed."""
    if not isinstance(data, dict):
        return ["design is not a JSON object"]
    problems: list[str] = []
    if set(data) != TOP_LEVEL_KEYS:
        problems.append(f"top-level keys differ: {sorted(set(data) ^ TOP_LEVEL_KEYS)}")
        return problems
    _walk(data, "design", problems)
    if data["schema_version"] != SCHEMA_VERSION or isinstance(data["schema_version"], bool):
        problems.append(f"unsupported schema_version {data['schema_version']!r}")
    if not _GIT_SHA.fullmatch(str(data["base_sha"])):
        problems.append("base_sha is not a full lowercase 40-hex commit")
    if data["plan_path"] != PLAN_RELPATH:
        problems.append(f"plan_path must be {PLAN_RELPATH}")
    if not _SHA256.fullmatch(str(data["plan_sha256_lf"])):
        problems.append("plan_sha256_lf is not a SHA-256")
    protocol = data["protocol"]
    if not isinstance(protocol, dict) or protocol.get("seed") != SEED or isinstance(protocol.get("seed"), bool):
        problems.append(f"protocol.seed must be the integer {SEED}")
    packages = data["packages"]
    if not isinstance(packages, dict) or set(packages) != set(PACKAGES):
        problems.append(f"packages must be exactly {list(PACKAGES)}")
    else:
        for name in PACKAGES:
            package = packages[name]
            if not isinstance(package, dict) or set(package) != PACKAGE_KEYS:
                got = sorted(set(package)) if isinstance(package, dict) else package
                problems.append(f"package {name} keys differ from {sorted(PACKAGE_KEYS)}: {got}")
                continue
            outputs = package["outputs"]
            retained = outputs.get("retained_dir") if isinstance(outputs, dict) else None
            if retained != f"paper/round3/{name}":
                problems.append(f"package {name} retained_dir must be paper/round3/{name}")
    inputs = data["inputs"]
    required_inputs = {"files", "models", "legacy_source", "package_inputs", "hash_policy"}
    if not isinstance(inputs, dict) or not required_inputs <= set(inputs):
        problems.append(f"inputs must contain {sorted(required_inputs)}")
        return problems
    files = inputs["files"]
    if not isinstance(files, dict) or not files:
        problems.append("inputs.files must be a non-empty object")
        return problems
    for path, entry in files.items():
        if _unsafe_relative(path):
            problems.append(f"input path {path!r} is not a safe relative POSIX path")
        if not isinstance(entry, dict) or not _SHA256.fullmatch(str(entry.get("sha256", ""))):
            problems.append(f"input {path} lacks a SHA-256")
    package_inputs = inputs["package_inputs"]
    if not isinstance(package_inputs, dict) or set(package_inputs) != set(PACKAGES):
        problems.append("inputs.package_inputs must cover exactly the four packages")
    else:
        for name, selected in package_inputs.items():
            unknown = sorted(set(selected.get("files", [])) - set(files))
            if unknown:
                problems.append(f"package {name} reads files absent from the inventory: {unknown}")
            known_models = set(inputs["models"]) if isinstance(inputs["models"], dict) else set()
            missing_models = sorted(set(selected.get("models", {})) - known_models)
            if missing_models:
                problems.append(f"package {name} names unknown models: {missing_models}")
    if not isinstance(data["amendments"], list):
        problems.append("amendments must be a list")
    return problems


def _unsafe_relative(path: Any) -> bool:
    if not isinstance(path, str) or not path or "\\" in path:
        return True
    pure = PurePosixPath(path)
    return pure.is_absolute() or ".." in pure.parts or pure.parts[0] in {".git", ".venv-cpu-check"}


def load_design(raw: bytes, *, expected_sha256: str | None = None) -> Design:
    """Parse and validate the design exactly once. ``expected_sha256`` pins the committed design hash."""
    digest = design_sha256(raw)
    if expected_sha256 is not None:
        require(
            digest == expected_sha256,
            f"design SHA-256 {digest} differs from the pinned {expected_sha256}",
        )
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise Round3Error(f"design is not valid UTF-8 JSON: {error}") from error
    problems = validate_structure(data)
    require(not problems, "design is invalid: " + "; ".join(problems))
    return Design(raw=raw, sha256=digest, data=data)


def load_design_path(path: Path | None = None, *, expected_sha256: str | None = None) -> Design:
    return load_design((path or ROOT / DESIGN_RELPATH).read_bytes(), expected_sha256=expected_sha256)


# --------------------------------------------------------------------------- deterministic streams


def stream(design: Design | Mapping[str, Any], package: str, name: str) -> np.random.Generator:
    """Independent PCG64 stream ``name`` of ``package``: SeedSequence(seed, spawn_key=(package_id, stream_id))."""
    data = design.data if isinstance(design, Design) else design
    protocol = data["protocol"]
    streams = protocol["streams"]
    require(package in PACKAGE_INDEX, f"unknown package {package!r}")
    require(name in streams[package], f"package {package} declares no stream {name!r}")
    sequence = np.random.SeedSequence(
        entropy=int(protocol["seed"]),
        spawn_key=(PACKAGE_INDEX[package], int(streams[package][name])),
    )
    return np.random.Generator(np.random.PCG64(sequence))


def fallback_head_sample(
    seed: int, stream_id: int, *, layers: int, heads: int, selected_layer: int, per_layer: int
) -> list[list[int]]:
    """Frozen reduced-grid sample: ``per_layer`` uniform heads (sorted) from every non-selected layer."""
    sequence = np.random.SeedSequence(entropy=seed, spawn_key=(PACKAGE_INDEX["heads"], stream_id))
    generator = np.random.Generator(np.random.PCG64(sequence))
    sample: list[list[int]] = []
    for layer in range(layers):
        if layer == selected_layer:
            continue
        chosen = sorted(int(h) for h in generator.choice(heads, size=per_layer, replace=False))
        sample.extend([layer, head] for head in chosen)
    return sample


# --------------------------------------------------------------------------- inputs


def hf_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Local Hugging Face hub cache. Never downloads."""
    env = os.environ if environ is None else environ
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if env.get(key):
            return Path(env[key])
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def model_snapshot(hf_cache: Path, spec: Mapping[str, Any]) -> Path:
    return hf_cache / str(spec["cache_dir"]) / "snapshots" / str(spec["revision"])


def _compare_entry(label: str, path: Path, entry: Mapping[str, Any], *, allow_lf: bool) -> str | None:
    if not path.is_file():
        return f"{label}: missing"
    size = path.stat().st_size
    digests = file_digests(path, text="sha256_lf" in entry)
    if digests["sha256"] == entry["sha256"] and size == entry["bytes"]:
        return None
    if allow_lf and "sha256_lf" in entry and digests.get("sha256_lf") == entry["sha256_lf"]:
        return None
    return f"{label}: SHA-256 {digests['sha256']} differs from the frozen {entry['sha256']}"


def verify_inputs(
    design: Design,
    root: Path,
    packages: Iterable[str],
    *,
    hf_cache: Path | None = None,
    allow_lf_normalized: bool = True,
    max_bytes: int | None = None,
    include_legacy: bool = True,
) -> list[str]:
    """Re-hash every input the listed packages read and return the problems found.

    ``max_bytes`` skips (and reports as skipped by returning no problem) files larger
    than the bound; it exists only for quick tests and is never used by :func:`verify_run`.
    """
    inputs = design.data["inputs"]
    problems: list[str] = []
    wanted_files: set[str] = set()
    wanted_models: dict[str, list[str]] = {}
    for name in packages:
        selected = inputs["package_inputs"][name]
        wanted_files.update(selected["files"])
        for model, subset in selected["models"].items():
            known = set(inputs["models"][model]["files"])
            names = sorted(known if subset == "all" else subset)
            wanted_models.setdefault(model, [])
            wanted_models[model] = sorted(set(wanted_models[model]) | set(names))
    for relpath in sorted(wanted_files):
        entry = inputs["files"][relpath]
        if max_bytes is not None and entry["bytes"] > max_bytes:
            continue
        problem = _compare_entry(relpath, root / relpath, entry, allow_lf=allow_lf_normalized)
        if problem:
            problems.append(problem)
    cache = hf_cache if hf_cache is not None else hf_cache_dir()
    for model, names in sorted(wanted_models.items()):
        spec = inputs["models"][model]
        snapshot = model_snapshot(cache, spec)
        if not snapshot.is_dir():
            problems.append(f"model {model}: snapshot directory {spec['cache_dir']}/snapshots/{spec['revision']} is absent")
            continue
        for filename in names:
            entry = spec["files"][filename]
            if max_bytes is not None and entry["bytes"] > max_bytes:
                continue
            problem = _compare_entry(f"{model}/{filename}", snapshot / filename, entry, allow_lf=False)
            if problem:
                problems.append(problem)
    if include_legacy:
        for relpath, entry in sorted(inputs["legacy_source"].items()):
            problem = _compare_entry(relpath, root / relpath, entry, allow_lf=True)
            if problem:
                problems.append(problem)
    return problems


# --------------------------------------------------------------------------- memberships


def _read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def _lines_digest(lines: Iterable[str]) -> str:
    return sha256_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def count_data_rows(path: Path) -> int:
    with path.open("rb") as handle:
        return max(0, sum(1 for line in handle if line.strip()) - 1)


def compute_memberships(root: Path) -> dict[str, Any]:
    """Recompute every membership and count the design freezes, from archived files only."""
    result: dict[str, Any] = {}
    ctcf = root / "results/hardened/ctcf"
    cohort = _read_csv(ctcf / "ctcf_case_control.tsv", "\t")
    counts: dict[str, dict[str, int]] = {}
    for row in cohort:
        bucket = counts.setdefault(row["partition"], {})
        bucket[row["label"]] = bucket.get(row["label"], 0) + 1
    result["ctcf_cohort"] = {
        "rows": len(cohort),
        "partition_label_counts": {p: dict(sorted(c.items())) for p, c in sorted(counts.items())},
        "partition_sizes": {p: sum(c.values()) for p, c in sorted(counts.items())},
        "names_sha256": _lines_digest(row["name"] for row in cohort),
        "partition_names_sha256": {
            p: _lines_digest(row["name"] for row in cohort if row["partition"] == p)
            for p in sorted(counts)
        },
    }
    effects = _read_csv(ctcf / "interventions/confirmation_pair_effects.csv")
    primary = [r for r in effects if r["scheme"] == "edit" and r["direction"] == "denoise"]
    edits = {(r["sequence_id"], r["candidate_index"]) for r in primary if r["role"] == "motif"}
    sham_edits = {(r["sequence_id"], r["candidate_index"]) for r in primary if r["role"] == "sham"}
    sequences = sorted({sequence for sequence, _ in edits})
    identity_error = max(
        abs(float(r["absolute_effect"]) - (float(r["patched_score"]) - float(r["corrupted_score"]))) for r in primary
    )
    result["confirmation"] = {
        "denoise_effect_is_patched_minus_corrupted": identity_error <= 1e-12,
        "edits": len(edits),
        "sequences": len(sequences),
        "sham_edits_equal_motif_edits": edits == sham_edits,
        "heads_in_archive": sorted({f"{r['layer']}/{r['head']}" for r in effects}),
        "edits_sha256": _lines_digest(f"{s}#{c}" for s, c in sorted(edits)),
        "sequences_sha256": _lines_digest(sequences),
    }
    result["confirmation"]["blocks"] = _confirmation_blocks(ctcf, sequences)
    mapped = root / "results/mapped_variant"
    cases = json.loads((mapped / "cases.json").read_text(encoding="utf-8"))
    scores = json.loads((mapped / "scores.json").read_text(encoding="utf-8"))
    require(len(cases) == len(scores), "mapped cases and scores differ in length")
    lines: list[str] = []
    queries = 0
    for case, score in zip(cases, scores, strict=True):
        require(case["variant_id"] == score["variant_id"], "mapped cases and scores disagree on variant order")
        require(case["cluster"] == score["cluster"], f"cluster mismatch for {case['variant_id']}")
        spans = [
            f"{q['query']['token_id']}:{q['query']['span'][0]}-{q['query']['span'][1]}"
            for q in score["query_diagnostics"]
        ]
        queries += len(spans)
        lines.append(f"{case['variant_id']}\t{case['cluster']}\t" + ",".join(spans))
    cluster_sizes: dict[int, int] = {}
    for case in cases:
        cluster_sizes[int(case["cluster"])] = cluster_sizes.get(int(case["cluster"]), 0) + 1
    size_histogram: dict[str, int] = {}
    for size in cluster_sizes.values():
        size_histogram[str(size)] = size_histogram.get(str(size), 0) + 1
    result["native"] = {
        "cases": len(cases),
        "queries": queries,
        "clusters": len(cluster_sizes),
        "cluster_size_histogram": dict(sorted(size_histogram.items())),
        "membership_sha256": _lines_digest(lines),
    }
    historical = json.loads((root / "paper/figures/historical_correspondence.json").read_text(encoding="utf-8"))
    pair_files = {
        "promoter_tata_all_pairs": "results/counterfactuals/promoter_tata_batch_activation_patching_pairs.tsv",
        "splice_donor_all_pairs": "results/counterfactuals/splice_sites_donors_batch_activation_patching_pairs.tsv",
        "promoter_tata_heldout_pairs": (
            "results/cross_model/review_tata_heldout/counterfactuals/promoter_tata_batch_activation_patching_pairs.tsv"
        ),
    }
    correspondence: dict[str, Any] = {}
    for key, relpath in pair_files.items():
        archived = historical["results"][key]
        correspondence[key] = {
            "source": relpath,
            "pairs_in_file": count_data_rows(root / relpath),
            "pairs_archived": archived["pairs"],
            "strict_equal_intervals": archived["strict_equal_intervals"],
            "interval_mismatch_any_index": archived["interval_mismatch_any_index"],
            "unequal_token_count": archived["unequal_token_count"],
        }
    result["correspondence"] = correspondence
    return result


def _confirmation_blocks(ctcf: Path, sequences: Sequence[str]) -> dict[str, Any]:
    # Lazy: the module pulls in scikit-learn.
    from .intervention_study import intervention_clusters

    pairs = [
        json.loads(line)
        for line in (ctcf / "interventions/controlled_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    wanted = set(sequences)
    selected = [pair for pair in pairs if pair["motif"]["sequence_id"] in wanted]
    codes = [int(c) for c in intervention_clusters(list(sequences), selected)]
    sizes: dict[int, int] = {}
    for code in codes:
        sizes[code] = sizes.get(code, 0) + 1
    histogram: dict[str, int] = {}
    for size in sizes.values():
        histogram[str(size)] = histogram.get(str(size), 0) + 1
    return {
        "controlled_pairs_used": len(selected),
        "blocks": len(sizes),
        "block_size_histogram": dict(sorted(histogram.items())),
        "assignment_sha256": _lines_digest(f"{s}\t{c}" for s, c in zip(sequences, codes, strict=True)),
    }


def verify_memberships(design: Design, root: Path) -> list[str]:
    """Compare recomputed memberships with the frozen ones. Returns the differences found."""
    expected = design.data["memberships"]
    actual = compute_memberships(root)
    return _diff(expected, actual, "memberships")


def _diff(expected: Any, actual: Any, where: str) -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        problems: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            if key not in expected or key not in actual:
                problems.append(f"{where}.{key}: present on one side only")
            else:
                problems.extend(_diff(expected[key], actual[key], f"{where}.{key}"))
        return problems
    return [] if expected == actual else [f"{where}: frozen {expected!r} differs from recomputed {actual!r}"]


# --------------------------------------------------------------------------- scorer reconstruction


def reconstruct_scorer(root: Path, *, grid: Sequence[float] = (0.01, 0.1, 1.0), seed: int = 1729) -> dict[str, Any]:
    """Refit the archived residual-only CTCF readout in memory from the archived residual cache.

    Uses the original ``select_regularization`` and ``classifier_digest`` with single-threaded
    BLAS. Reads no model, no genome and writes nothing.
    """
    from threadpoolctl import threadpool_limits

    from .incremental_prediction import classifier_digest, select_regularization

    ctcf = root / "results/hardened/ctcf"
    # The cache is hashed by verify_inputs before this runs; its names array is an object array.
    archive = np.load(ctcf / "ctcf_fresh_residuals.npz", allow_pickle=True)
    residual = np.asarray(archive["residual"], dtype=np.float32)
    names = [str(n) for n in archive["names"]]
    cohort = {row["name"]: row for row in _read_csv(ctcf / "ctcf_case_control.tsv", "\t")}
    require(names == list(cohort), "residual cache and cohort table disagree on example order")
    parts: dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {}
    for partition in ("train", "validation"):
        index = [i for i, name in enumerate(names) if cohort[name]["partition"] == partition]
        labels = np.asarray([int(cohort[names[i]]["label"]) for i in index])
        parts[partition] = (residual[index], labels)
    with threadpool_limits(limits=1):
        model, selected_c, history = select_regularization(*parts["train"], *parts["validation"], seed, tuple(grid))
        digest = classifier_digest(model)
    return {"c": selected_c, "validation_scores": history, "classifier_sha256": digest}


def verify_scorer(design: Design, root: Path) -> list[str]:
    frozen = design.data["scorer_reconstruction"]
    actual = reconstruct_scorer(root, grid=frozen["grid"], seed=frozen["seed"])
    problems: list[str] = []
    if actual["classifier_sha256"] != frozen["classifier_sha256"]:
        problems.append(f"scorer digest {actual['classifier_sha256']} differs from {frozen['classifier_sha256']}")
    if actual["c"] != frozen["selected_c"]:
        problems.append(f"selected C {actual['c']} differs from {frozen['selected_c']}")
    for got, want in zip(actual["validation_scores"], frozen["validation_scores"], strict=True):
        if got["c"] != want["c"] or abs(got["validation_auroc"] - want["validation_auroc"]) > frozen["auroc_abs_tol"]:
            problems.append(f"validation score for C={want['c']} differs: {got} vs {want}")
    return problems


# --------------------------------------------------------------------------- git


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    process = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if check and process.returncode != 0:
        raise Round3Error(f"git {' '.join(args)} failed: {process.stderr.strip() or process.stdout.strip()}")
    return process


def resolve_commit(root: Path, revision: str) -> str:
    return git(root, "rev-parse", "--verify", f"{revision}^{{commit}}").stdout.strip()


def is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    return git(root, "merge-base", "--is-ancestor", ancestor, descendant, check=False).returncode == 0


def git_show(root: Path, revision: str, relpath: str) -> bytes:
    process = subprocess.run(
        ["git", "show", f"{revision}:{relpath}"], cwd=root, capture_output=True, check=False
    )
    if process.returncode != 0:
        raise Round3Error(f"{relpath} is absent at {revision}")
    return process.stdout


def verify_git(
    root: Path,
    design: Design,
    freeze_commit: str,
    *,
    pathspecs: Sequence[str] = SCIENTIFIC_PATHSPECS,
    archive_pathspecs: Sequence[str] = ARCHIVE_PATHSPECS,
) -> dict[str, Any]:
    """Check freeze ancestry, committed design bytes, review status, clean source and untouched archive."""
    freeze = resolve_commit(root, freeze_commit)
    head = resolve_commit(root, "HEAD")
    base = design.base_sha
    require(is_ancestor(root, base, freeze), f"base commit {base} is not an ancestor of freeze commit {freeze}")
    require(freeze != base, "the freeze commit must be a new commit after the base")
    require(is_ancestor(root, freeze, head), f"freeze commit {freeze} is not an ancestor of HEAD {head}")
    committed = git_show(root, freeze, DESIGN_RELPATH)
    require(
        design_sha256(committed) == design.sha256,
        f"design at freeze commit {freeze} hashes to {design_sha256(committed)}, not {design.sha256}",
    )
    reviews = git_show(root, freeze, REVIEWS_RELPATH).decode("utf-8")
    require(DRAFT_MARKER not in reviews, "reviews at the freeze commit are still marked DRAFT")
    require(FROZEN_MARKER in reviews, "reviews at the freeze commit lack the FROZEN marker")
    outcome_paths = [f"paper/round3/{name}" for name in PACKAGES]
    present = git(root, "ls-tree", "-r", "--name-only", freeze, "--", *outcome_paths).stdout.split()
    require(not present, f"the freeze commit already contains Round 3 outputs: {present[:5]}")
    dirty = git(root, "status", "--porcelain", "--untracked-files=all", "--", *pathspecs).stdout.strip()
    require(not dirty, "scientific source is not clean:\n" + dirty)
    drift = git(root, "diff", "--name-only", base, "HEAD", "--", *archive_pathspecs).stdout.split()
    require(not drift, f"archived evidence differs from the base commit: {drift[:5]}")
    uncommitted_archive = git(
        root, "status", "--porcelain", "--untracked-files=all", "--", *archive_pathspecs
    ).stdout.strip()
    require(not uncommitted_archive, "archived evidence has uncommitted changes:\n" + uncommitted_archive)
    return {
        "base_commit": base,
        "freeze_commit": freeze,
        "head_commit": head,
        "src_tree": git(root, "rev-parse", "HEAD:src").stdout.strip(),
        "tools_tree": git(root, "rev-parse", "HEAD:tools").stdout.strip(),
        "design_sha256": design.sha256,
        "source_clean": True,
        "archive_unchanged_since_base": True,
    }


# --------------------------------------------------------------------------- outputs


def _under(path: str, directory: str) -> bool:
    pure = PurePosixPath(path)
    return not _unsafe_relative(path) and PurePosixPath(directory) in pure.parents


def check_outputs_allowed(design: Design, package: str, relpaths: Iterable[str]) -> list[str]:
    """Reject any output outside the package's retained or temporary directory or with a disallowed name."""
    spec = design.package(package)["outputs"]
    problems: list[str] = []
    for relpath in relpaths:
        retained = _under(relpath, spec["retained_dir"])
        temporary = _under(relpath, spec["temporary_dir"])
        if not (retained or temporary):
            problems.append(f"{relpath}: outside {spec['retained_dir']} and {spec['temporary_dir']}")
        elif retained and PurePosixPath(relpath).suffix not in spec["retained_suffixes"]:
            problems.append(f"{relpath}: suffix not in {spec['retained_suffixes']}")
    return problems


def assert_no_overwrite(root: Path, relpaths: Iterable[str]) -> None:
    existing = [relpath for relpath in relpaths if (root / relpath).exists()]
    require(not existing, f"refusing to overwrite existing outputs: {existing}")


def write_failure_receipt(root: Path, design: Design, package: str, payload: Mapping[str, Any]) -> Path:
    """Write a new, never-overwritten failure receipt under the package's ``receipts/failed`` directory."""
    directory = root / design.package(package)["outputs"]["retained_dir"] / "receipts" / "failed"
    directory.mkdir(parents=True, exist_ok=True)
    body = (json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    index = 0
    while True:
        path = directory / f"failure_{index:04d}.json"
        try:
            with path.open("xb") as handle:  # exclusive creation: an earlier receipt is never replaced
                handle.write(body)
        except FileExistsError:
            index += 1
            continue
        return path


# --------------------------------------------------------------------------- run gate


def verify_environment(design: Design) -> list[str]:
    """Compare installed package versions with the frozen ones for the packages that are installed."""
    from importlib import metadata

    problems: list[str] = []
    for name, version in sorted(design.data["environment"]["packages"].items()):
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"package {name} is not installed (frozen {version})")
            continue
        if installed != version:
            problems.append(f"package {name} is {installed}, frozen {version}")
    return problems


def verify_run(
    package: str,
    freeze_commit: str,
    *,
    root: Path = ROOT,
    expected_design_sha256: str | None = None,
    hf_cache: Path | None = None,
    check_memberships: bool = True,
    check_scorer: bool = False,
    check_packages: bool = True,
    outputs: Iterable[str] = (),
) -> dict[str, Any]:
    """The gate every Round 3 runner passes before generating outcomes. Returns a receipt fragment."""
    require(package in PACKAGES, f"unknown package {package!r}")
    design = load_design_path(root / DESIGN_RELPATH, expected_sha256=expected_design_sha256)
    plan = (root / PLAN_RELPATH).read_bytes()
    require(
        sha256_lf_bytes(plan) == design.data["plan_sha256_lf"],
        "docs/IMPROVEMENT_PLAN_R3.md differs from the plan hashed in the design",
    )
    receipt = verify_git(root, design, freeze_commit)
    problems = verify_inputs(design, root, [package], hf_cache=hf_cache)
    require(not problems, "input verification failed:\n" + "\n".join(problems))
    if check_memberships:
        member_problems = verify_memberships(design, root)
        require(not member_problems, "membership verification failed:\n" + "\n".join(member_problems))
    if check_scorer:
        scorer_problems = verify_scorer(design, root)
        require(not scorer_problems, "scorer reconstruction failed:\n" + "\n".join(scorer_problems))
    if check_packages:
        env_problems = verify_environment(design)
        require(not env_problems, "environment differs from the design:\n" + "\n".join(env_problems))
    wanted = list(outputs)
    disallowed = check_outputs_allowed(design, package, wanted)
    require(not disallowed, "outputs are not allowlisted:\n" + "\n".join(disallowed))
    assert_no_overwrite(root, wanted)
    retained = root / design.package(package)["outputs"]["retained_dir"]
    stray = [p.name for p in retained.iterdir() if p.name != "receipts"] if retained.is_dir() else []
    require(not stray, f"package {package} already has outputs in {retained}: {stray[:5]}")
    receipt.update({"package": package, "verified_inputs_for": [package], "note": _FIXED_UTC})
    return receipt

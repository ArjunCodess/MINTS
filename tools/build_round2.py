"""Build and check the Round 2 support-and-benchmark bundle.

Package C of ``docs/IMPROVEMENT_PLAN_R2.md``. The frozen design lives in
``paper/round2/design.json``. This module validates it once, projects the archived
numerical evidence into typed rows for ``src.round2_support`` (package A), runs
``src.round2_benchmark`` (package B) on the saved cluster-size multiset, and
writes a reproducible bundle: ``support.json``, ``benchmark.json``,
``benchmark_smoke.json``, ``figure_data.csv``, ``round2.pdf``, ``round2.tex``,
``lineage.json`` and a copy of ``design.json`` (plus non-canonical
``run_metadata.json`` holding timestamps, durations, the observed build
environment and the SHA-256 of the PDF file as written).

``lineage.json`` is platform-neutral: it records no operating system, CPU,
zlib or FreeType fact, and it identifies ``round2.pdf`` by a decoded-content
digest (``pdf_content_sha256``) rather than by its compressed bytes, so a
rebuild from the same commit with the pinned packages reproduces it byte for
byte on any platform. The observed environment and the PDF file hash live in
``run_metadata.json``, which is never compared across builds.

Commands::

    python tools/build_round2.py build --out NEW_DIR
    python tools/build_round2.py check --bundle paper/round2
    python tools/build_round2.py check --bundle paper/round2 --full
    python tools/build_round2.py check --bundle paper/round2 --full --strict

``build`` writes to a fresh destination through temporary staging beside it and
publishes only after the staged bundle passes a stored-artifact self check. It
refuses to overwrite and removes its staging on any failure.

``check`` never writes. It verifies the design (frozen values and optional pinned
hash), the archived inputs and their hashes, the lineage receipt, and recomputes
the support report and the smoke benchmark from the archive. ``--full`` also
recomputes the full benchmark grid. ``--full --strict`` additionally requires the
regenerated reports to equal the stored files byte for byte, regenerates the PDF
and requires its decoded content to equal the recorded content digest, and
requires the pinned package versions recorded in ``lineage.json``; it does not
require any operating system, CPU or zlib build, because PDF stream compression
differs between zlib implementations (zlib-ng in the python.org Windows build,
the system zlib on Linux) while the decoded content does not. Without
``--strict`` the PDF check is hash-only: ``%PDF-`` header, ``%%EOF`` trailer,
the decoded-content digest in ``lineage.json`` and the file SHA-256 in
``run_metadata.json``; the plotted series are separately verified through
artist coordinates. Floats
compare with ``rel_tol=1e-9, abs_tol=1e-12``; keys, integers, booleans, strings,
nulls and list order must match exactly.

Nothing here reads raw logits, FASTA, tokenizers or other ignored resources, and
no number in the outputs is produced anywhere except the two engines and the
archived tables.
"""

from __future__ import annotations

import argparse
import collections.abc
import csv
import ctypes
import dataclasses
import hashlib
import importlib
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import typing
import zlib
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from statistics import NormalDist
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import build_sensitivity

BUNDLE_NAME = "paper/round2"
BUNDLE_DIR = ROOT / BUNDLE_NAME
DESIGN_NAME = "design.json"
DESIGN_PATH = BUNDLE_DIR / DESIGN_NAME
LINEAGE_NAME = "lineage.json"
METADATA_NAME = "run_metadata.json"
ARTIFACTS = (
    "support.json",
    "benchmark.json",
    "benchmark_smoke.json",
    "figure_data.csv",
    "round2.pdf",
    "round2.tex",
)
BUNDLE_FILES = frozenset({DESIGN_NAME, LINEAGE_NAME, METADATA_NAME, *ARTIFACTS})
PDF_NAME = "round2.pdf"
# Byte-hashed in lineage.json; the PDF is identified there by its decoded content instead.
LINEAGE_ARTIFACTS = tuple(sorted({*ARTIFACTS, DESIGN_NAME} - {PDF_NAME}))
GENERATORS = (
    "src/round2_support.py",
    "src/round2_benchmark.py",
    "tools/build_round2.py",
    "tools/build_sensitivity.py",
)
COMMANDS = (
    "python tools/build_round2.py build --out NEW_DIR",
    "python tools/build_round2.py check --bundle paper/round2",
    "python tools/build_round2.py check --bundle paper/round2 --full",
    "python tools/build_round2.py check --bundle paper/round2 --full --strict",
)
TEX_FIGURE_PATH = "round2/round2.pdf"
REL_TOL = 1e-9
ABS_TOL = 1e-12
CHECK_MODES = ("stored", "smoke", "full", "strict")
LINEAGE_KEYS = frozenset(
    {
        "schema_version",
        "inputs",
        "design",
        "generator",
        "artifacts",
        "canonical_commands",
        "source_revision",
        "package_versions",
        "platform",
        "numerical_tolerance",
        "pdf_check",
    }
)
METADATA_KEYS = frozenset(
    {"started_utc", "finished_utc", "duration_seconds", "head_revision", "note", "environment", "pdf_sha256"}
)
PACKAGES = ("matplotlib", "numpy", "scipy")
# Recorded only in run_metadata.json, to diagnose a cross-platform difference; never compared.
ENVIRONMENT_PACKAGES = ("contourpy", "fonttools", "kiwisolver", "matplotlib", "numpy", "pillow", "pyparsing", "scipy")
METADATA_NOTE = (
    "non-canonical run metadata: timestamps, durations, the observed environment and the PDF file hash as written; "
    "excluded from lineage hashes and from numerical and cross-platform comparison"
)
PLATFORM_NOTE = "not part of the receipt; the observed values are in run_metadata.json and are never compared"
PDF_CHECK_TEXT = {
    "default": (
        "hash_only: %PDF- header, %%EOF trailer, the decoded-content SHA-256 recorded here and the file SHA-256 "
        "recorded in run_metadata.json; drawn content is verified through artist coordinates against "
        "figure_data.csv, not by regenerating the PDF"
    ),
    "strict": (
        "regenerated_content: the PDF is regenerated and its decoded content must equal content_sha256; compressed "
        "stream bytes depend on the zlib implementation and are not compared"
    ),
    "content_method": (
        "SHA-256 of the PDF with every FlateDecode stream replaced by the SHA-256 of its decompressed bytes and "
        "with stream lengths, integer length objects, the xref table and the startxref offset blanked"
    ),
}
WILSON_Z = NormalDist().inv_cdf(0.975)
METHOD_STYLE = {
    "cluster_percentile_bootstrap": ("#0072B2", "o"),
    "cluster_sign_flip": ("#D55E00", "s"),
    "cluster_t": ("#009E73", "^"),
    "paired_case_t": ("#CC79A7", "D"),
}
METHOD_LABELS = {
    "cluster_percentile_bootstrap": "Cluster bootstrap",
    "cluster_sign_flip": "Cluster sign flip",
    "cluster_t": "Cluster t",
    "paired_case_t": "Paired case t",
}
REGIME_LABELS = {
    "normal_independent": "Independent",
    "normal_clustered": "Clustered",
    "centered_exponential_clustered": "Skewed",
    "normal_clustered_shared_shock": "Shared shock",
}
FIGURE_COLUMNS = (
    "panel",
    "measure",
    "group",
    "subgroup",
    "delta",
    "series",
    "value",
    "lower",
    "upper",
    "numerator",
    "denominator",
    "status",
    "layout_stress",
    "regime_stress",
)
SCOPE_TEXT = (
    "Round 2 audits where the archived paired endpoint has observed support and benchmarks the statistical "
    "procedures on synthetic paired values. Both studies are retrospective. The support audit uses saved "
    "numerical evidence only, and the synthetic benchmark never uses saved score values to set its parameters. "
    "The mapped positive-sensitivity gate failed and the stopping decision remains in force. The audit "
    "describes the observed matched cases, and the benchmark measures calibration under simulated conditions."
)

# SHA-256 of the exact design bytes approved by packages A and B.
FROZEN_DESIGN_SHA256 = "88d61f4e58a39f9307e974f50502e85b9db2bcc4f1b3f9d4be49f0921f3e304a"

FROZEN: tuple[tuple[tuple[str, ...], Any], ...] = (
    (("schema_version",), 1),
    (("base_sha",), "cdfc58455c98e2bc9332c06746244f93d4e07727"),
    (("round1_baseline_sha",), "7158f8cc712fec00e7fb0c106c9d5e1c64e1f204"),
    (("plan_path",), "docs/IMPROVEMENT_PLAN_R2.md"),
    (("support", "cohort_order"), ["original4096", "expansion"]),
    (
        ("support", "opportunity_bins"),
        [
            {"id": "0", "minimum": 0, "maximum": 0},
            {"id": "1", "minimum": 1, "maximum": 1},
            {"id": "2+", "minimum": 2, "maximum": None},
        ],
    ),
    (("support", "stratum_axes"), ["cohort", "opportunity"]),
    (("support", "marginal_axes"), ["chrom", "substitution_class"]),
    (("support", "expected_counts"), {"eligible": 433, "matched": 61, "unmatched": 372, "distinct_matched_clusters": 60}),
    (("support", "stratum_gate"), {"minimum_distinct_matched_clusters": 5, "minimum_unmatched": 5}),
    (
        ("support", "publication_gate"),
        {
            "minimum_eligible_fraction": 0.5,
            "minimum_matched_fraction": 0.5,
            "minimum_cluster_ess": 20,
            "maximum_cluster_weight": 0.10,
        },
    ),
    (("support", "stratum_failure_order"), ["insufficient_matched_clusters", "insufficient_unmatched"]),
    (
        ("support", "publication_failure_order"),
        [
            "no_retained_strata",
            "insufficient_eligible_fraction",
            "insufficient_matched_fraction",
            "insufficient_cluster_ess",
            "excessive_cluster_weight",
        ],
    ),
    (
        ("support_adapter", "nested_gate_order"),
        ["reference_verified", "motif_eligible", "correspondence_eligible", "matched_control"],
    ),
    (
        ("support_adapter", "diagnostic_gate_map"),
        {
            "reference_verified": "reference_verified",
            "reference_motif": "motif_eligible",
            "query_correspondence": "correspondence_eligible",
        },
    ),
    (("support_adapter", "contrast_abs_tol"), 1e-12),
    (("support_adapter", "cluster_mean_abs_tol"), 1e-12),
    (
        ("benchmark", "layouts"),
        [
            {"id": 0, "name": "archive", "stress": False, "size_counts": [{"size": 1, "count": 59}, {"size": 2, "count": 1}]},
            {"id": 1, "name": "synthetic_equal_size_stress", "stress": True, "size_counts": [{"size": 3, "count": 20}]},
        ],
    ),
    (
        ("benchmark", "regimes"),
        [
            {"id": 0, "name": "normal_independent", "rho": 0.0, "cluster_effect": "normal", "residual_effect": "normal", "shock_sd": 0.0, "stress": False},
            {"id": 1, "name": "normal_clustered", "rho": 0.7, "cluster_effect": "normal", "residual_effect": "normal", "shock_sd": 0.0, "stress": False},
            {"id": 2, "name": "centered_exponential_clustered", "rho": 0.7, "cluster_effect": "centered_exponential", "residual_effect": "normal", "shock_sd": 0.0, "stress": True},
            {"id": 3, "name": "normal_clustered_shared_shock", "rho": 0.7, "cluster_effect": "normal", "residual_effect": "normal", "shock_sd": 0.5, "stress": True},
        ],
    ),
    (
        ("benchmark", "effects"),
        [{"id": 0, "delta": 0.0}, {"id": 1, "delta": 0.25}, {"id": 2, "delta": -0.25}, {"id": 3, "delta": 0.5}, {"id": 4, "delta": -0.5}],
    ),
    (("benchmark", "cell_order"), ["layout_id", "regime_id", "effect_id"]),
    (("benchmark", "alpha"), 0.05),
    (("benchmark", "interval_level"), 0.95),
    (("benchmark", "monte_carlo_interval"), "wilson"),
    (("benchmark", "monte_carlo_level"), 0.95),
    (
        ("benchmark", "methods"),
        [
            {"id": "cluster_percentile_bootstrap", "estimate": "equal_cluster_mean", "interval": "linear_percentile", "rejection": "interval_excludes_zero"},
            {"id": "cluster_sign_flip", "estimate": "equal_cluster_mean", "interval": None, "rejection": "two_sided_add_one_inclusive_sign_flip"},
            {"id": "cluster_t", "estimate": "equal_cluster_mean", "interval": "student_t", "rejection": "two_sided_student_t"},
            {"id": "paired_case_t", "estimate": "case_mean", "interval": "student_t", "rejection": "two_sided_student_t"},
        ],
    ),
    (
        ("benchmark", "profiles"),
        {
            "full": {"replicates_per_cell": 2000, "bootstrap_draws": 999, "sign_flip_draws": 999},
            "smoke": {"replicates_per_cell": 12, "bootstrap_draws": 99, "sign_flip_draws": 99},
        },
    ),
    (("benchmark", "rng", "library"), "numpy"),
    (("benchmark", "rng", "bit_generator"), "PCG64"),
    (("benchmark", "rng", "base_seed"), 2026122202),
    (("benchmark", "rng", "seed_sequence_order"), ["base_seed", "layout_id", "regime_id", "effect_id", "replicate_index", "stream_id"]),
    (("benchmark", "rng", "stream_ids"), {"simulation": 0, "bootstrap": 1, "sign_flip": 2}),
    (("benchmark", "rng", "index_origin"), 0),
    (("benchmark", "rng", "draw_batch_rows"), 64),
    (
        ("benchmark", "calibration"),
        {
            "profile": "full",
            "layout_id": 1,
            "regime_id": 0,
            "effect_id": 0,
            "method": "cluster_t",
            "rejection_rate_inclusive": [0.03, 0.07],
            "coverage_inclusive": [0.93, 0.97],
        },
    ),
    (("bundle_checks", "artifacts"), list(ARTIFACTS) + ["lineage.json"]),
    (("bundle_checks", "cross_platform_float_tolerances"), {"rel_tol": 1e-9, "abs_tol": 1e-12}),
    (("bundle_checks", "figure_nominal_levels"), {"rejection": 0.05, "coverage": 0.95}),
    (("bundle_checks", "preserve_against_base_sha"), ["results/", "paper/sensitivity/"]),
)
TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "base_sha",
        "plan_path",
        "round1_baseline_sha",
        "python_interface",
        "support",
        "support_adapter",
        "support_result",
        "benchmark",
        "benchmark_result",
        "bundle_checks",
    }
)
INPUT_KEYS = (
    "membership",
    "eligibility",
    "diagnostic_membership",
    "diagnostic_cases",
    "case_scores",
    "cluster_scores",
    "summary",
    "execution",
    "protocol",
)
MAPPED_DIR = "results/mapped_variant"
DIAGNOSTIC_DIR = "results/control_diagnostics"
EXTRA_INPUTS = (f"{DIAGNOSTIC_DIR}/execution.json", f"{DIAGNOSTIC_DIR}/protocol.json")
METHOD_IDS = ("cluster_percentile_bootstrap", "cluster_sign_flip", "cluster_t", "paired_case_t")
PRESERVED_PATHS = ("results", "paper/sensitivity")
CRLF_CHECKOUTS = frozenset({
    "results/qk_alignment/ctcf_qk_alignment.csv",
    "results/enrichment/ctcf_qk_alignment_matched_attention_enrichment.csv",
})
# Frozen LF blobs that legacy Windows autocrlf checkouts can convert.
LEGACY_WINDOWS_CRLF = frozenset({
    "results/counterfactuals/promoter_tata_activation_patching_pair.tsv",
    "results/counterfactuals/promoter_tata_batch_activation_patching_pairs.tsv",
    "results/counterfactuals/splice_sites_donors_batch_activation_patching_pairs.tsv",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/enrichment/instadeepai__nucleotide_transformer_v2_100m_multi_species_ctcf_qk_alignment_matched_attention_enrichment.csv",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/circuits_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/instadeepai__nucleotide_transformer_v2_100m_multi_species_ctcf_qk_alignment_qk_alignment_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/instadeepai__nucleotide_transformer_v2_100m_multi_species_ctcf_qk_alignment_token_motif_scores_motif_scores_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/linear_probe_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/promoter_no_tata_test_activations_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/promoter_no_tata_train_activations_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/promoter_tata_test_activations_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/promoter_tata_train_activations_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/qk_enrich_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/splice_sites_acceptors_test_activations_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/splice_sites_acceptors_train_activations_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/splice_sites_donors_test_activations_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/manifests/splice_sites_donors_train_activations_manifest.json",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/qk_alignment/instadeepai__nucleotide_transformer_v2_100m_multi_species_ctcf_qk_alignment.csv",
    "results/cross_model/instadeepai__nucleotide_transformer_v2_100m_multi_species/tables/linear_probe_metrics.csv",
    "results/cross_model/zhihan1996__dnabert_2_117m/enrichment/zhihan1996__dnabert_2_117m_ctcf_qk_alignment_matched_attention_enrichment.csv",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/circuits_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/linear_probe_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/promoter_no_tata_test_activations_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/promoter_no_tata_train_activations_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/promoter_tata_test_activations_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/promoter_tata_train_activations_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/qk_enrich_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/splice_sites_acceptors_test_activations_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/splice_sites_acceptors_train_activations_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/splice_sites_donors_test_activations_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/splice_sites_donors_train_activations_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/zhihan1996__dnabert_2_117m_ctcf_qk_alignment_qk_alignment_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/manifests/zhihan1996__dnabert_2_117m_ctcf_qk_alignment_token_motif_scores_motif_scores_manifest.json",
    "results/cross_model/zhihan1996__dnabert_2_117m/qk_alignment/zhihan1996__dnabert_2_117m_ctcf_qk_alignment.csv",
    "results/cross_model/zhihan1996__dnabert_2_117m/tables/linear_probe_metrics.csv",
    "results/distributed_features/ctcf_distributed_feature_search_summary.json",
    "results/distributed_features/ctcf_mlp_sae_feature_alignment.csv",
    "results/distributed_features/ctcf_mlp_sae_training_history.csv",
    "results/distributed_features/ctcf_residual_sae_feature_alignment.csv",
    "results/distributed_features/ctcf_residual_sae_training_history.csv",
    "results/distributed_features/ctcf_sae_feature_alignment_top10.csv",
    "results/patching/promoter_tata_batch_dnabert_activation_patching.csv",
    "results/patching/promoter_tata_dnabert_activation_patching.csv",
    "results/patching/splice_sites_donors_batch_dnabert_activation_patching.csv",
    "results/pipeline_run.json",
    "results/pipeline_run_cross_model_tokenization_comparison.json",
    "results/tables/cross_model_tokenization_comparison.json",
    "results/tables/downstream_task_performance.csv",
    "results/tables/evidence_ledger.csv",
    "results/tables/linear_probe_controls.csv",
    "results/tables/linear_probe_metrics.csv",
    "results/tables/review_issue_matrix.csv",
    "results/tables/target_alignment_table.csv",
    "results/tables/tata_l2h7_ov_probe_alignment.csv",
    "results/tables/threshold_sensitivity.csv",
})
LN2 = math.log(2.0)
DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
ASCII_INT = re.compile(r"0|[1-9][0-9]*")
HEX40 = re.compile(r"[0-9a-f]{40}")
# A stream object header; the dictionary may span lines but never crosses an ``endobj``.
PDF_STREAM = re.compile(rb"(\d+) 0 obj\r?\n(<<(?:(?!endobj).)*?>>)\r?\nstream\r?\n", re.DOTALL)
PDF_ENDSTREAM = re.compile(rb"\r?\nendstream\b")
PDF_LENGTH = re.compile(rb"/Length \d+(?: 0 R)?")
PDF_INTEGER_OBJECT = re.compile(rb"(?m)^(\d+ 0 obj\r?\n)\d+(\r?\nendobj)")
PDF_XREF = re.compile(rb"(?s)\nxref\r?\n.*?(?=trailer)")
PDF_STARTXREF = re.compile(rb"startxref\r?\n\d+")


class Round2Error(RuntimeError):
    """Raised when the design, archived evidence, engine output or a stored artifact fails verification."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise Round2Error(message)


# --------------------------------------------------------------------------- hashing and JSON


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def pdf_streams(data: bytes) -> list[tuple[int, int, int, bytes, bytes]]:
    """Return (object, body start, body end, encoded, decoded) for each stream, in file order.

    The file is scanned sequentially and each search resumes after the previous stream body, so compressed bytes
    are never parsed as headers. Every stream must be FlateDecode (Matplotlib compresses all of them).
    """
    streams = []
    cursor = 0
    while (match := PDF_STREAM.search(data, cursor)) is not None:
        number = match[1].decode()
        require(b"/FlateDecode" in match[2], f"PDF object {number} is a stream without FlateDecode")
        decoder = zlib.decompressobj()
        decoded = decoder.decompress(data[match.end():])
        require(decoder.eof, f"incomplete Flate stream in PDF object {number}")
        end = len(data) - len(decoder.unused_data)
        require(PDF_ENDSTREAM.match(data, end) is not None, f"PDF object {number} lacks endstream")
        streams.append((int(match[1]), match.end(), end, data[match.end():end], decoded))
        cursor = end
    return streams


def pdf_skeleton(data: bytes) -> bytes:
    """The PDF with each Flate stream replaced by the hash of its decoded bytes and lengths and offsets blanked.

    Everything that depends on the compressor (stream bodies, their lengths and the byte offsets that follow
    from them) is removed; everything else, including fonts, drawing operators and document info, is kept.
    """
    parts, cursor = [], 0
    streams = pdf_streams(data)
    for _, start, end, _, decoded in streams:
        parts += [data[cursor:start], f"<decoded {sha256_bytes(decoded)}>".encode()]
        cursor = end
    parts.append(data[cursor:])
    skeleton = b"".join(parts)
    # Every stream keyword must belong to a parsed stream, so no compressed body survives unrecognized.
    require(
        bool(streams) and skeleton.count(b"endstream") == len(streams),
        "PDF has stream objects the content digest cannot parse",
    )
    skeleton = PDF_LENGTH.sub(b"/Length ?", skeleton)
    skeleton = PDF_INTEGER_OBJECT.sub(rb"\1?\2", skeleton)
    skeleton = PDF_XREF.sub(b"\nxref ?\n", skeleton)
    return PDF_STARTXREF.sub(b"startxref ?", skeleton)


def pdf_content_sha256(data: bytes) -> str:
    """Compressor-independent digest of a Matplotlib PDF (see ``PDF_CHECK_TEXT['content_method']``)."""
    return sha256_bytes(pdf_skeleton(data))


def dump_json(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise Round2Error(f"non-finite JSON constant {name}")


def _finite_float(text: str) -> float:
    value = float(text)
    require(math.isfinite(value), f"non-finite JSON number {text}")
    return value


def parse_json(raw: bytes, where: str) -> Any:
    """Strict JSON: UTF-8 without BOM, LF only, unique keys, finite numbers."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise Round2Error(f"{where}: not UTF-8: {error}") from error
    require(not text.startswith("\ufeff"), f"{where}: has a byte-order mark")
    require("\r" not in text, f"{where}: has CR line endings; LF is required")
    try:
        return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant, parse_float=_finite_float)
    except ValueError as error:
        raise Round2Error(f"{where}: invalid JSON: {error}") from error


def require_json_clean(value: Any, where: str) -> Any:
    """Return only JSON primitives, string-keyed dicts and lists; reject tuples, NaN and numpy scalars."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        require(math.isfinite(value), f"{where}: non-finite float")
        return value
    if type(value) is list:
        return [require_json_clean(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if type(value) is dict:
        for key in value:
            require(type(key) is str, f"{where}: non-string key {key!r}")
        return {key: require_json_clean(item, f"{where}.{key}") for key, item in value.items()}
    raise Round2Error(f"{where}: {type(value).__name__} is not a JSON primitive, dict or list")


def values_match(stored: Any, fresh: Any, where: str, problems: list[str]) -> None:
    """Exact keys, ints, bools, strings, nulls and list order; floats within the published tolerance."""
    if type(stored) is not type(fresh):
        problems.append(f"{where}: {type(stored).__name__} {stored!r} != {type(fresh).__name__} {fresh!r}")
    elif isinstance(stored, float):
        if not math.isclose(stored, fresh, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            problems.append(f"{where}: {stored!r} != {fresh!r}")
    elif isinstance(stored, dict):
        if set(stored) != set(fresh):
            problems.append(f"{where}: keys differ")
            return
        for key in stored:
            values_match(stored[key], fresh[key], f"{where}.{key}", problems)
    elif isinstance(stored, list):
        if len(stored) != len(fresh):
            problems.append(f"{where}: length {len(stored)} != {len(fresh)}")
            return
        for index, (left, right) in enumerate(zip(stored, fresh, strict=True)):
            values_match(left, right, f"{where}[{index}]", problems)
    elif stored != fresh:
        problems.append(f"{where}: {stored!r} != {fresh!r}")


# --------------------------------------------------------------------------- design


@dataclasses.dataclass(frozen=True)
class Design:
    raw: bytes
    sha256: str
    data: dict[str, Any]

    @property
    def support(self) -> dict[str, Any]:
        return typing.cast(dict[str, Any], self.data["support"])

    @property
    def benchmark(self) -> dict[str, Any]:
        return typing.cast(dict[str, Any], self.data["benchmark"])

    @property
    def adapter(self) -> dict[str, Any]:
        return typing.cast(dict[str, Any], self.data["support_adapter"])


def exact_equal(left: Any, right: Any) -> bool:
    """Equality that keeps bool, int and float distinct."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return set(left) == set(right) and all(exact_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(exact_equal(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _get(data: Any, path: Sequence[str]) -> Any:
    for key in path:
        if not isinstance(data, dict) or key not in data:
            raise KeyError("/".join(path))
        data = data[key]
    return data


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item for item in value) and len(set(value)) == len(value)


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def frozen_problems(data: Mapping[str, Any]) -> list[str]:
    """Differences from the plan's frozen contract; empty means the design is unchanged where it matters."""
    problems = []
    for path, expected in FROZEN:
        try:
            actual = _get(data, path)
        except KeyError:
            problems.append(f"frozen value {'/'.join(path)} is missing")
            continue
        if not exact_equal(actual, expected):
            problems.append(f"frozen value {'/'.join(path)} is {actual!r}, expected {expected!r}")
    return problems


def structure_problems(data: Mapping[str, Any]) -> list[str]:
    """Structural validity of the parts of the design this tool consumes."""
    problems: list[str] = []
    if set(data) != TOP_LEVEL_KEYS:
        return [f"design top-level keys differ: {sorted(set(data) ^ TOP_LEVEL_KEYS)}"]
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        problems.append("unsupported schema_version")
    for key in ("base_sha", "round1_baseline_sha"):
        if not (isinstance(data[key], str) and HEX40.fullmatch(data[key])):
            problems.append(f"{key} is not a 40-character lowercase hex SHA")
    for section in ("support", "support_adapter", "support_result", "benchmark", "benchmark_result", "bundle_checks"):
        if not isinstance(data[section], dict):
            problems.append(f"design section {section} is not an object")
    if problems:
        return problems

    support, adapter, benchmark = data["support"], data["support_adapter"], data["benchmark"]
    try:
        inputs = adapter["inputs"]
        if not isinstance(inputs, dict) or set(inputs) != set(INPUT_KEYS):
            problems.append("support_adapter.inputs keys differ from the expected archive inputs")
        else:
            for name, spec in inputs.items():
                path = spec.get("path") if isinstance(spec, dict) else None
                if not (isinstance(path, str) and path.startswith("results/") and ".." not in path.split("/") and "\\" not in path):
                    problems.append(f"input {name} path is not a relative results/ path")
                if "columns" in spec and not _is_str_list(spec["columns"]):
                    problems.append(f"input {name} columns are invalid")
        for key in ("nested_gate_order",):
            if not _is_str_list(adapter[key]):
                problems.append(f"support_adapter.{key} is invalid")
        for key in ("contrast_abs_tol", "cluster_mean_abs_tol"):
            if type(adapter[key]) is not float or not 0 < adapter[key] < 1:
                problems.append(f"support_adapter.{key} is invalid")
        counts = support["expected_counts"]
        if not isinstance(counts, dict) or set(counts) != {"eligible", "matched", "unmatched", "distinct_matched_clusters"}:
            problems.append("support.expected_counts keys are invalid")
        elif not all(type(v) is int and v >= 0 for v in counts.values()) or counts["eligible"] != counts["matched"] + counts["unmatched"]:
            problems.append("support.expected_counts do not reconcile")
        if not _is_str_list(support["cohort_order"]):
            problems.append("support.cohort_order is invalid")
        bins = support["opportunity_bins"]
        if not (isinstance(bins, list) and bins and all(isinstance(b, dict) and isinstance(b.get("id"), str) for b in bins)):
            problems.append("support.opportunity_bins are invalid")
        for key in ("top_level_keys", "count_keys", "stratum_value_keys", "audit_gate_keys", "estimand_keys", "weight_row_keys", "statuses"):
            if not _is_str_list(data["support_result"].get(key)):
                problems.append(f"support_result.{key} is invalid")
        for key in ("top_level_keys", "layout_keys", "row_keys", "rate_keys", "diagnostic_keys", "calibration_keys"):
            if not _is_str_list(data["benchmark_result"].get(key)):
                problems.append(f"benchmark_result.{key} is invalid")
        layouts, regimes, effects, methods = benchmark["layouts"], benchmark["regimes"], benchmark["effects"], benchmark["methods"]
        for label, items in (("layouts", layouts), ("regimes", regimes), ("effects", effects)):
            ids = [item.get("id") if isinstance(item, dict) else None for item in items]
            if not items or ids != list(range(len(items))) or any(type(i) is not int for i in ids):
                problems.append(f"benchmark.{label} ids are not consecutive from zero")
        for layout in layouts:
            sizes = layout.get("size_counts")
            if not (isinstance(sizes, list) and sizes and all(_positive_int(s.get("size")) and _positive_int(s.get("count")) for s in sizes)):
                problems.append(f"layout {layout.get('name')} size_counts are invalid")
        if [m.get("id") for m in methods] != list(METHOD_IDS):
            problems.append("benchmark.methods are not the four declared methods in order")
        profiles = benchmark["profiles"]
        if not isinstance(profiles, dict) or set(profiles) != {"full", "smoke"}:
            problems.append("benchmark.profiles must be exactly full and smoke")
        else:
            for name, spec in profiles.items():
                if not (isinstance(spec, dict) and set(spec) == {"replicates_per_cell", "bootstrap_draws", "sign_flip_draws"}
                        and all(_positive_int(v) for v in spec.values())):
                    problems.append(f"benchmark profile {name} is invalid")
        calibration = benchmark["calibration"]
        if calibration.get("method") not in METHOD_IDS or calibration.get("profile") != "full":
            problems.append("benchmark.calibration targets an undeclared method or profile")
        elif not (calibration["layout_id"] < len(layouts) and calibration["regime_id"] < len(regimes) and calibration["effect_id"] < len(effects)):
            problems.append("benchmark.calibration cell is outside the grid")
        tolerances = data["bundle_checks"]["cross_platform_float_tolerances"]
        if tolerances.get("rel_tol") != REL_TOL or tolerances.get("abs_tol") != ABS_TOL:
            problems.append("bundle_checks tolerances differ from this tool's constants")
    except (KeyError, AttributeError, TypeError) as error:
        problems.append(f"design is missing a required field: {error!r}")
    return problems


def load_design(raw: bytes, *, enforce_frozen: bool = True) -> Design:
    """Parse and validate the design bytes exactly once."""
    data = parse_json(raw, DESIGN_NAME)
    require(isinstance(data, dict), "design is not a JSON object")
    problems = structure_problems(data)
    if enforce_frozen:
        problems += frozen_problems(data)
    digest = sha256_bytes(raw)
    if enforce_frozen and digest != FROZEN_DESIGN_SHA256:
        problems.append(f"design SHA-256 {digest} differs from the pinned {FROZEN_DESIGN_SHA256}")
    require(not problems, "design is invalid: " + "; ".join(problems))
    return Design(raw=raw, sha256=digest, data=data)


# --------------------------------------------------------------------------- typed interface construction


def _tupleize(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tupleize(item) for item in value)
    if isinstance(value, dict):
        return {key: _tupleize(item) for key, item in value.items()}
    return value


def convert(annotation: Any, value: Any, where: str) -> Any:
    """Convert a validated JSON value to an annotated type; bool and int stay distinct."""
    if annotation is Any:
        return _tupleize(value)
    if annotation is None or annotation is type(None):
        require(value is None, f"{where}: expected null, got {value!r}")
        return None
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Union or origin is types.UnionType:
        for member in args:
            try:
                return convert(member, value, where)
            except Round2Error:
                continue
        raise Round2Error(f"{where}: {value!r} fits no member of {annotation}")
    if origin is typing.Literal:
        require(any(type(value) is type(option) and value == option for option in args), f"{where}: {value!r} is not one of {args}")
        return value
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        return construct(annotation, value, where)
    if origin is tuple:
        require(isinstance(value, list), f"{where}: expected an array")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(convert(args[0], item, f"{where}[{i}]") for i, item in enumerate(value))
        require(len(args) == len(value), f"{where}: expected {len(args)} items")
        return tuple(convert(a, item, f"{where}[{i}]") for i, (a, item) in enumerate(zip(args, value, strict=True)))
    if origin in (list, collections.abc.Sequence):
        require(isinstance(value, list), f"{where}: expected an array")
        items = [convert(args[0] if args else Any, item, f"{where}[{i}]") for i, item in enumerate(value)]
        return items if origin is list else tuple(items)
    if origin in (dict, collections.abc.Mapping):
        require(isinstance(value, dict), f"{where}: expected an object")
        value_type = args[1] if len(args) == 2 else Any
        return {key: convert(value_type, item, f"{where}.{key}") for key, item in value.items()}
    if annotation is bool:
        require(type(value) is bool, f"{where}: expected a boolean, got {value!r}")
        return value
    if annotation is int:
        require(type(value) is int, f"{where}: expected an integer, got {value!r}")
        return value
    if annotation is float:
        require(type(value) in (int, float), f"{where}: expected a number, got {value!r}")
        return float(value)
    if annotation is str:
        require(type(value) is str, f"{where}: expected a string, got {value!r}")
        return value
    raise Round2Error(f"{where}: unsupported annotation {annotation!r}")


def construct(cls: Any, data: Any, where: str, extra: Mapping[str, Any] | None = None) -> Any:
    """Build a keyword-only dataclass from a JSON object, rejecting unknown and missing keys."""
    require(dataclasses.is_dataclass(cls), f"{where}: {cls!r} is not a dataclass")
    require(isinstance(data, dict), f"{where}: expected an object")
    hints = typing.get_type_hints(cls)
    names = [field.name for field in dataclasses.fields(cls) if field.init]
    supplied = dict(extra or {})
    unknown = sorted(set(data) - set(names))
    missing = sorted(set(names) - set(data) - set(supplied))
    require(not unknown, f"{where}: keys not in {cls.__name__}: {unknown}")
    require(not missing, f"{where}: {cls.__name__} fields missing from the design: {missing}")
    require(not (set(supplied) - set(names)), f"{where}: {cls.__name__} has no field {sorted(set(supplied) - set(names))}")
    kwargs = {name: convert(hints[name], data[name], f"{where}.{name}") for name in data}
    kwargs.update(supplied)
    return cls(**kwargs)


@dataclasses.dataclass(frozen=True)
class Engines:
    """Surface used from packages A and B: SupportRow, SupportDesign, audit_support, BenchmarkDesign, run_benchmark."""

    support: Any
    benchmark: Any


def load_engines() -> Engines:
    return Engines(importlib.import_module("src.round2_support"), importlib.import_module("src.round2_benchmark"))


# --------------------------------------------------------------------------- archive adapter


@dataclasses.dataclass(frozen=True)
class Archive:
    """Validated projection of the saved evidence; the only input to both engines."""

    rows: tuple[dict[str, Any], ...]
    cluster_sizes: tuple[int, ...]
    counts: dict[str, int]
    matched_contrasts: tuple[float, ...]
    input_sha256: dict[str, str]


def read_table(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    require(path.is_file(), f"missing input {path.name}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        require(len(set(header)) == len(header), f"{path.name}: duplicate column names")
        absent = [name for name in columns if name not in header]
        require(not absent, f"{path.name}: missing columns {absent}")
        rows = []
        for number, row in enumerate(reader, start=2):
            require(None not in row and None not in row.values(), f"{path.name} line {number}: ragged row")
            rows.append({name: row[name] for name in columns})
    return rows


def parse_flag(value: str, where: str) -> bool:
    require(value in ("True", "False"), f"{where}: expected True or False, got {value!r}")
    return value == "True"


def parse_count(value: str, where: str) -> int:
    require(ASCII_INT.fullmatch(value) is not None, f"{where}: expected a nonnegative integer, got {value!r}")
    return int(value)


def parse_float(value: str, where: str) -> float:
    require(DECIMAL.fullmatch(value) is not None, f"{where}: expected a decimal number, got {value!r}")
    number = float(value)
    require(math.isfinite(number), f"{where}: non-finite number {value!r}")
    return number


def verify_execution(directory: Path, names: Sequence[str], label: str) -> None:
    """Frozen execution record: completed, source unchanged, and the used files match their archived digests."""
    execution = parse_json((directory / "execution.json").read_bytes().replace(b"\r\n", b"\n"), f"{label}/execution.json")
    require(execution.get("status") == "completed", f"{label}: execution status is not completed")
    require(execution.get("source_changed_during_run") is False, f"{label}: source changed during the archived run")
    digests = execution.get("artifacts")
    require(isinstance(digests, dict), f"{label}: execution has no artifact digests")
    for name in (*names, "protocol.json"):
        require(name in digests, f"{label}: execution lacks a digest for {name}")
        require(sha256_path(directory / name) == digests[name], f"{label}: digest mismatch for {name}")
    require(execution.get("protocol_sha256") == digests["protocol.json"], f"{label}: protocol digest mismatch")


def input_paths(design: Design) -> dict[str, str]:
    """Repository-relative path of every explicitly used archive input, plus declared extras."""
    paths = {spec["path"] for spec in design.adapter["inputs"].values()}
    paths.update(EXTRA_INPUTS)
    return {path: path for path in sorted(paths)}


def load_archive(root: Path, design: Design, *, audit: Any = None) -> Archive:
    """Validate the archive and joins once; return plain rows for the typed engines.

    ``audit`` defaults to ``tools.build_sensitivity.load_source`` and re-verifies the mapped execution and
    protocol digests, nested gate totals against the summary, matched IDs, contrast arithmetic and cluster
    means. The checks below add the pieces specific to the support projection.
    """
    adapter = design.adapter
    inputs = adapter["inputs"]
    path = {name: root / spec["path"] for name, spec in inputs.items()}
    mapped_dir = path["membership"].parent
    diagnostic_dir = path["diagnostic_cases"].parent
    try:
        mapped_audit = (audit or build_sensitivity.load_source)(mapped_dir)
    except (build_sensitivity.SensitivityError, KeyError, ValueError, OSError) as error:
        raise Round2Error(f"mapped archive audit failed: {error}") from error
    verify_execution(diagnostic_dir, (path["diagnostic_membership"].name, path["diagnostic_cases"].name), "control_diagnostics")

    cohorts = design.support["cohort_order"]
    membership = read_table(path["membership"], inputs["membership"]["columns"])
    eligibility = read_table(path["eligibility"], inputs["eligibility"]["columns"])
    ids = [row["variant_id"] for row in membership]
    require(all(ids) and len(set(ids)) == len(ids), "membership IDs are not unique and nonempty")
    require([row["variant_id"] for row in eligibility] == ids, "eligibility IDs differ from membership IDs or their order")
    for row in membership:
        where = f"membership {row['variant_id']}"
        require(bool(row["chrom"]), f"{where}: empty chromosome")
        require(row["cohort"] in cohorts, f"{where}: cohort {row['cohort']!r} is not declared")
        ref, alt = row["reference"], row["alternate"]
        require(len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT" and ref != alt, f"{where}: invalid alleles {ref!r}>{alt!r}")

    gates = adapter["nested_gate_order"]
    flags = {
        gate: [parse_flag(row[gate], f"eligibility {row['variant_id']} {gate}") for row in eligibility] for gate in gates
    }
    for row_index in range(len(ids)):
        for outer, inner in zip(gates[1:], gates[:-1], strict=True):
            require(not flags[outer][row_index] or flags[inner][row_index], f"{ids[row_index]}: {outer} without {inner}")
    summary = parse_json(path["summary"].read_bytes().replace(b"\r\n", b"\n"), "summary.json")
    for gate in gates:
        key = "matched_controls" if gate == "matched_control" else gate
        require(sum(flags[gate]) == summary[key], f"eligibility {gate} total {sum(flags[gate])} differs from summary {summary[key]}")

    # Diagnostics: one row per scenario, identical membership bytes, agreement with the mapped gates.
    require(path["diagnostic_membership"].read_bytes() == path["membership"].read_bytes(), "diagnostic membership bytes differ from mapped membership")
    diag_rows = read_table(path["diagnostic_cases"], inputs["diagnostic_cases"]["columns"])
    diag_ids = [row["variant_id"] for row in diag_rows]
    require(len(set(diag_ids)) == len(diag_ids), "diagnostic case IDs are not unique")
    require(set(diag_ids) == set(ids), "diagnostic case IDs differ from membership IDs")
    diag = {row["variant_id"]: row for row in diag_rows}

    # Matched scores, joined only on matched IDs.
    scores = read_table(path["case_scores"], inputs["case_scores"]["columns"])
    score_ids = [row["variant_id"] for row in scores]
    require(len(set(score_ids)) == len(score_ids), "case score IDs are not unique")
    matched_ids = [i for i, flag in zip(ids, flags["matched_control"], strict=True) if flag]
    require(sorted(score_ids) == sorted(matched_ids), "case score IDs differ from matched-control IDs")
    chrom = {row["variant_id"]: row["chrom"] for row in membership}
    tolerance = adapter["contrast_abs_tol"]
    score_by_id: dict[str, dict[str, Any]] = {}
    for row in scores:
        where = f"case score {row['variant_id']}"
        require(parse_flag(row["implementation_valid"], f"{where} implementation_valid"), f"{where}: not implementation valid")
        require(row["chrom"] == chrom[row["variant_id"]], f"{where}: chromosome differs from membership")
        variant = parse_float(row["variant_divergence"], f"{where} variant_divergence")
        sham = parse_float(row["sham_divergence"], f"{where} sham_divergence")
        contrast = parse_float(row["contrast"], f"{where} contrast")
        require(0.0 <= variant <= LN2 and 0.0 <= sham <= LN2, f"{where}: component outside [0, ln 2]")
        require(abs(contrast - (variant - sham)) <= tolerance, f"{where}: contrast differs from variant minus sham")
        score_by_id[row["variant_id"]] = {
            "cluster": parse_count(row["cluster"], f"{where} cluster"),
            "variant_divergence": variant,
            "sham_divergence": sham,
            "contrast": contrast,
        }

    # Cluster roster: exact sizes, arithmetic means of the components.
    members: dict[int, list[dict[str, Any]]] = {}
    for item in score_by_id.values():
        members.setdefault(item["cluster"], []).append(item)
    cluster_rows = read_table(path["cluster_scores"], inputs["cluster_scores"]["columns"])
    cluster_ids = [parse_count(row["cluster"], "cluster_scores cluster") for row in cluster_rows]
    require(len(set(cluster_ids)) == len(cluster_ids), "cluster score IDs are not unique")
    require(set(cluster_ids) == set(members), "cluster score IDs differ from the case-score cluster roster")
    mean_tolerance = adapter["cluster_mean_abs_tol"]
    sizes: list[int] = []
    for row, cluster in zip(cluster_rows, cluster_ids, strict=True):
        group = members[cluster]
        require(parse_count(row["cases"], f"cluster {cluster} cases") == len(group), f"cluster {cluster}: size differs from case scores")
        for column, field in (("variant", "variant_divergence"), ("sham", "sham_divergence"), ("contrast", "contrast")):
            mean = math.fsum(item[field] for item in group) / len(group)
            require(abs(parse_float(row[column], f"cluster {cluster} {column}") - mean) <= mean_tolerance, f"cluster {cluster}: {column} mean mismatch")
        sizes.append(len(group))

    # Project correspondence-eligible rows in membership order.
    pairs = adapter["diagnostic_gate_map"]
    rows: list[dict[str, Any]] = []
    for index, source in enumerate(membership):
        if not flags["correspondence_eligible"][index]:
            continue
        identifier = source["variant_id"]
        record = diag[identifier]
        where = f"diagnostic {identifier}"
        require(record["cohort"] == source["cohort"], f"{where}: cohort differs from membership")
        for diag_column, gate in pairs.items():
            expected = flags[gate][index]
            require(parse_flag(record[diag_column], f"{where} {diag_column}") == expected, f"{where}: {diag_column} contradicts mapped {gate}")
        matched = flags["matched_control"][index]
        score = score_by_id.get(identifier)
        rows.append(
            {
                "variant_id": identifier,
                "cohort": source["cohort"],
                "chrom": source["chrom"],
                "reference": source["reference"],
                "alternate": source["alternate"],
                "reference_verified": flags["reference_verified"][index],
                "motif_eligible": flags["motif_eligible"][index],
                "correspondence_eligible": True,
                "matched_control": matched,
                "reason": eligibility[index]["reason"],
                "trinucleotide_candidates": parse_count(record["trinucleotide_candidates"], f"{where} trinucleotide_candidates"),
                "cluster": score["cluster"] if score else None,
                "variant_divergence": score["variant_divergence"] if score else None,
                "sham_divergence": score["sham_divergence"] if score else None,
                "contrast": score["contrast"] if score else None,
            }
        )
    counts = {
        "eligible": len(rows),
        "matched": sum(1 for row in rows if row["matched_control"]),
        "unmatched": sum(1 for row in rows if not row["matched_control"]),
        "distinct_matched_clusters": len(members),
    }
    expected_counts = design.support["expected_counts"]
    require(counts == expected_counts, f"archive counts {counts} differ from the design's {expected_counts}")
    require(counts["eligible"] == summary["correspondence_eligible"], "eligible count differs from summary")
    require(counts["matched"] == counts["eligible"] - counts["unmatched"] == summary["implementation_valid"], "matched count differs from summary")
    require(counts["distinct_matched_clusters"] == summary["genomic_proxy_clusters"], "cluster count differs from summary")
    layout_sizes = sorted(
        item["size"] for item in design.benchmark["layouts"][0]["size_counts"] for _ in range(item["count"])
    )
    require(sorted(sizes) == layout_sizes, "archived cluster sizes differ from the design's archive layout")
    contrasts = tuple(row["contrast"] for row in rows if row["matched_control"])
    used_inputs = set(input_paths(design))
    used_inputs.update(f"{MAPPED_DIR}/{name}" for name in mapped_audit["execution"]["artifacts"])
    hashes = {name: sha256_path(root / name) for name in sorted(used_inputs)}
    return Archive(tuple(rows), tuple(sorted(sizes)), counts, contrasts, hashes)


# --------------------------------------------------------------------------- engines


def normalize_strata(strata: Any, design: Design) -> list[dict[str, Any]]:
    """Accept a list of rows carrying ``cohort`` and ``opportunity`` or a nested cohort -> opportunity object."""
    cohorts = design.support["cohort_order"]
    bins = [item["id"] for item in design.support["opportunity_bins"]]
    if isinstance(strata, dict):
        rows = []
        for cohort in cohorts:
            for opportunity in bins:
                try:
                    rows.append({"cohort": cohort, "opportunity": opportunity, **strata[cohort][opportunity]})
                except (KeyError, TypeError) as error:
                    raise Round2Error(f"strata lack {cohort} x {opportunity}") from error
        require(set(strata) == set(cohorts), "strata cohorts differ from the declared order")
        return rows
    require(isinstance(strata, list), "strata must be a list or an object")
    return [dict(row) for row in strata]


def validate_support_report(report: Mapping[str, Any], design: Design, archive: Archive) -> None:
    spec = design.data["support_result"]
    require(set(report) == set(spec["top_level_keys"]), f"support result keys {sorted(report)} differ from the design")
    require(isinstance(report["scope"], str) and bool(report["scope"]), "support scope must be nonempty text")
    require(exact_equal(report["counts"], archive.counts), "support counts differ from the archive projection")
    strata = normalize_strata(report["strata"], design)
    declared = [(c, b["id"]) for c in design.support["cohort_order"] for b in design.support["opportunity_bins"]]
    require([(row.get("cohort"), row.get("opportunity")) for row in strata] == declared, "strata are not the declared cohort x opportunity order")
    for row in strata:
        where = f"stratum {row['cohort']}/{row['opportunity']}"
        require(set(row) == {"cohort", "opportunity", *spec["stratum_value_keys"]}, f"{where}: keys differ from the design")
        for key in ("eligible", "matched", "unmatched", "distinct_matched_clusters"):
            require(type(row[key]) is int and row[key] >= 0, f"{where}: {key} is not a nonnegative integer")
        require(row["matched"] + row["unmatched"] == row["eligible"], f"{where}: matched plus unmatched differs from eligible")
        require(row["status"] in spec["statuses"], f"{where}: unknown status")
        require(isinstance(row["reasons"], list) and all(isinstance(r, str) for r in row["reasons"]), f"{where}: reasons are not strings")
        if row["eligible"] == 0:
            require(row["match_rate"] is None, f"{where}: empty stratum needs a null match_rate")
        else:
            require(type(row["match_rate"]) is float and math.isclose(row["match_rate"], row["matched"] / row["eligible"], rel_tol=1e-12, abs_tol=1e-15), f"{where}: match_rate differs from matched/eligible")
    require(sum(r["eligible"] for r in strata) == archive.counts["eligible"], "strata eligible totals differ from the archive")
    require(sum(r["matched"] for r in strata) == archive.counts["matched"], "strata matched totals differ from the archive")
    require(report["marginals"] not in (None, {}, []), "support marginals are empty")
    gates = report["audit_gates"]
    require(isinstance(gates, dict) and set(gates) == set(spec["audit_gate_keys"]), "audit gate keys differ from the design")
    require(type(gates["publish"]) is bool and isinstance(gates["reasons"], list), "audit gate publish/reasons are malformed")
    estimands = report["estimands"]
    require(isinstance(estimands, dict) and set(estimands) == set(spec["estimand_keys"]), "estimand keys differ from the design")
    published = [estimands["standardized_mean"], estimands["retained_matched_case_mean"]]
    if gates["publish"]:
        require(all(type(v) is float for v in published), "published gate needs both estimates")
    else:
        require(all(v is None for v in published), "unpublished gate must null both estimates")
    expected_mean = math.fsum(archive.matched_contrasts) / len(archive.matched_contrasts)
    require(
        type(estimands["all_matched_case_mean"]) is float
        and math.isclose(estimands["all_matched_case_mean"], expected_mean, rel_tol=1e-9, abs_tol=1e-12),
        "all_matched_case_mean differs from the archived matched rows",
    )
    weights = report["weights"]
    require(isinstance(weights, list), "weights must be a list")
    matched_rows = {row["variant_id"]: row for row in archive.rows if row["matched_control"]}
    previous = ""
    for entry in weights:
        require(isinstance(entry, dict) and set(entry) == set(spec["weight_row_keys"]), "weight row keys differ from the design")
        identifier = entry["variant_id"]
        require(identifier in matched_rows and identifier > previous, "weights must cover distinct matched IDs sorted by variant_id")
        require(entry["cluster"] == matched_rows[identifier]["cluster"], f"weight {identifier}: cluster differs from the archive")
        require(type(entry["weight"]) is float and entry["weight"] > 0, f"weight {identifier}: not a positive float")
        previous = identifier
    if weights:
        require(math.isclose(math.fsum(w["weight"] for w in weights), 1.0, rel_tol=1e-9, abs_tol=1e-12), "weights do not sum to one")


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    p = successes / trials
    z2 = WILSON_Z**2
    denominator = 1 + z2 / trials
    center = (p + z2 / (2 * trials)) / denominator
    half = WILSON_Z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials**2)) / denominator
    return center - half, center + half


def _check_rate(rate: Any, replicates: int, where: str, keys: Sequence[str]) -> None:
    require(isinstance(rate, dict) and set(rate) == set(keys), f"{where}: rate keys differ from the design")
    successes, denominator = rate["successes"], rate["denominator"]
    require(type(successes) is int and type(denominator) is int and 0 <= successes <= denominator == replicates, f"{where}: inconsistent counts")
    require(type(rate["rate"]) is float and math.isclose(rate["rate"], successes / denominator, rel_tol=1e-12, abs_tol=1e-15), f"{where}: rate differs from successes/denominator")
    interval = rate["mc_interval"]
    require(isinstance(interval, list) and len(interval) == 2 and all(type(v) is float for v in interval), f"{where}: mc_interval is malformed")
    low, high = wilson_interval(successes, denominator)
    require(math.isclose(interval[0], low, rel_tol=1e-9, abs_tol=1e-12) and math.isclose(interval[1], high, rel_tol=1e-9, abs_tol=1e-12), f"{where}: mc_interval is not the Wilson interval")


def validate_benchmark_report(report: Mapping[str, Any], design: Design, profile: str, cluster_sizes: Sequence[int]) -> None:
    spec = design.data["benchmark_result"]
    bench = design.benchmark
    require(set(report) == set(spec["top_level_keys"]), f"benchmark result keys {sorted(report)} differ from the design")
    require(report["profile"] == profile, f"benchmark profile {report['profile']!r} is not {profile!r}")
    layouts = report["layouts"]
    require(isinstance(layouts, list) and len(layouts) == len(bench["layouts"]), "benchmark layouts differ from the design")
    for entry, declared in zip(layouts, bench["layouts"], strict=True):
        require(isinstance(entry, dict) and set(entry) == set(spec["layout_keys"]), "layout keys differ from the design")
        expected_sizes = sorted(s["size"] for s in declared["size_counts"] for _ in range(s["count"]))
        require(exact_equal(entry["id"], declared["id"]) and entry["name"] == declared["name"] and entry["stress"] is declared["stress"], "layout identity or stress label differs")
        require(exact_equal(entry["sizes"], expected_sizes), f"layout {declared['name']}: sizes differ from the design")
    require(sorted(layouts[0]["sizes"]) == sorted(cluster_sizes), "archive layout sizes differ from the archived cluster sizes")
    cells = [(layout["id"], regime["id"], effect["id"]) for layout in bench["layouts"] for regime in bench["regimes"] for effect in bench["effects"]]
    expected_order = [(cell, method) for cell in cells for method in bench["methods"]]
    rows = report["rows"]
    require(isinstance(rows, list) and len(rows) == len(expected_order), f"benchmark has {len(rows) if isinstance(rows, list) else '?'} rows, expected {len(expected_order)}")
    counts = bench["profiles"][profile]
    for row, (cell, method) in zip(rows, expected_order, strict=True):
        where = f"benchmark cell {cell} method {method['id']}"
        require(isinstance(row, dict) and set(row) == set(spec["row_keys"]), f"{where}: row keys differ from the design")
        _, regime_id, effect_id = cell
        delta = bench["effects"][effect_id]["delta"]
        require(exact_equal([row["layout_id"], row["regime_id"], row["effect_id"], row["method"]], [*cell, method["id"]]), f"{where}: order or identity differs")
        require(exact_equal(row["regime"], bench["regimes"][regime_id]), f"{where}: regime differs from the declared regime")
        require(exact_equal(row["target"], delta), f"{where}: target is not delta")
        require(row["rejection_kind"] == ("type_i_error" if delta == 0 else "power"), f"{where}: wrong rejection kind")
        require(exact_equal(row["replicates"], counts["replicates_per_cell"]), f"{where}: replicate count differs from the profile")
        boot = counts["bootstrap_draws"] if method["id"] == "cluster_percentile_bootstrap" else 0
        flip = counts["sign_flip_draws"] if method["id"] == "cluster_sign_flip" else 0
        require(exact_equal([row["bootstrap_draws"], row["sign_flip_draws"]], [boot, flip]), f"{where}: draw counts are wrong for the method")
        _check_rate(row["rejection"], row["replicates"], f"{where} rejection", spec["rate_keys"])
        if method["interval"] is None:
            require(row["coverage"] is None and row["mean_interval_width"] is None, f"{where}: sign flip has no interval")
        else:
            _check_rate(row["coverage"], row["replicates"], f"{where} coverage", spec["rate_keys"])
            require(type(row["mean_interval_width"]) is float and row["mean_interval_width"] >= 0, f"{where}: interval width is malformed")
        for key in ("mean_estimate", "bias", "rmse"):
            require(type(row[key]) is float, f"{where}: {key} is not a float")
    diagnostics = report["diagnostics"]
    require(isinstance(diagnostics, dict) and set(diagnostics) == set(spec["diagnostic_keys"]), "diagnostic keys differ from the design")
    calibration = diagnostics["normal_t_calibration"]
    require(isinstance(calibration, dict) and set(calibration) == set(spec["calibration_keys"]), "calibration keys differ from the design")
    if profile == "smoke":
        require(exact_equal(calibration, {"status": "not_run", "rejection_pass": None, "coverage_pass": None}), "smoke calibration must be not_run with null flags")
        return
    target = bench["calibration"]
    row = next(r for r in rows if (r["layout_id"], r["regime_id"], r["effect_id"], r["method"]) == (target["layout_id"], target["regime_id"], target["effect_id"], target["method"]))
    low, high = target["rejection_rate_inclusive"]
    clow, chigh = target["coverage_inclusive"]
    rejection_pass = bool(low <= row["rejection"]["rate"] <= high)
    coverage_pass = bool(clow <= row["coverage"]["rate"] <= chigh)
    expected = {"status": "pass" if rejection_pass and coverage_pass else "fail", "rejection_pass": rejection_pass, "coverage_pass": coverage_pass}
    require(exact_equal(calibration, expected), f"calibration diagnostic {calibration} differs from the grid ({expected})")


def make_support_report(engines: Engines, design: Design, archive: Archive) -> dict[str, Any]:
    rows = tuple(construct(engines.support.SupportRow, row, f"row {row['variant_id']}") for row in archive.rows)
    support_design = construct(engines.support.SupportDesign, design.support, "support design")
    result = require_json_clean(engines.support.audit_support(rows, support_design), "support result")
    require(isinstance(result, dict), "support result is not an object")
    validate_support_report(result, design, archive)
    return {"schema_version": design.data["schema_version"], "design_sha256": design.sha256, **result}


def make_benchmark_report(engines: Engines, design: Design, archive: Archive, profile: str) -> dict[str, Any]:
    benchmark_design = construct(engines.benchmark.BenchmarkDesign, design.benchmark, "benchmark design", extra={"profile": profile})
    result = require_json_clean(engines.benchmark.run_benchmark(list(archive.cluster_sizes), benchmark_design), f"{profile} benchmark result")
    require(isinstance(result, dict), "benchmark result is not an object")
    validate_benchmark_report(result, design, profile, archive.cluster_sizes)
    return {"schema_version": design.data["schema_version"], "design_sha256": design.sha256, **result}


# --------------------------------------------------------------------------- figure data


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def figure_rows(support: Mapping[str, Any], benchmark: Mapping[str, Any], design: Design) -> list[dict[str, str]]:
    """The only source of plotted values: stored reports in declared order."""
    rows: list[dict[str, str]] = []
    for stratum in normalize_strata(support["strata"], design):
        rows.append(
            {
                "panel": "support",
                "measure": "match_rate",
                "group": stratum["cohort"],
                "subgroup": stratum["opportunity"],
                "delta": "",
                "series": "archive",
                "value": _cell(stratum["match_rate"]),
                "lower": "",
                "upper": "",
                "numerator": _cell(stratum["matched"]),
                "denominator": _cell(stratum["eligible"]),
                "status": stratum["status"],
                "layout_stress": "",
                "regime_stress": "",
            }
        )
    stress = {layout["id"]: layout["stress"] for layout in benchmark["layouts"]}
    names = {layout["id"]: layout["name"] for layout in benchmark["layouts"]}
    for row in benchmark["rows"]:
        regime = row["regime"]
        for measure in ("rejection", "coverage"):
            rate = row[measure]
            if rate is None:
                continue
            rows.append(
                {
                    "panel": "synthetic",
                    "measure": measure,
                    "group": names[row["layout_id"]],
                    "subgroup": regime["name"],
                    "delta": _cell(row["target"]),
                    "series": row["method"],
                    "value": _cell(rate["rate"]),
                    "lower": _cell(rate["mc_interval"][0]),
                    "upper": _cell(rate["mc_interval"][1]),
                    "numerator": _cell(rate["successes"]),
                    "denominator": _cell(rate["denominator"]),
                    "status": "",
                    "layout_stress": _cell(stress[row["layout_id"]]),
                    "regime_stress": _cell(regime["stress"]),
                }
            )
    return rows


def figure_csv(rows: Sequence[Mapping[str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIGURE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def read_figure_csv(raw: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    require(tuple(reader.fieldnames or ()) == FIGURE_COLUMNS, "figure_data.csv columns differ")
    return [dict(row) for row in reader]


def _float(text: str) -> float | None:
    return None if text == "" else float(text)


def _label(name: str) -> str:
    return name.replace("_", " ")


def _synthetic_groups(rows: Sequence[Mapping[str, str]]) -> list[tuple[str, str, bool, bool]]:
    seen: list[tuple[str, str, bool, bool]] = []
    for row in rows:
        key = (row["group"], row["subgroup"], row["layout_stress"] == "true", row["regime_stress"] == "true")
        if row["panel"] == "synthetic" and row["delta"] == "0.0" and key not in seen:
            seen.append(key)
    return seen


def method_offsets(count: int) -> list[float]:
    return [(index - (count - 1) / 2) * 0.16 for index in range(count)]


def build_figure(rows: Sequence[Mapping[str, str]], design: Design) -> Any:
    """Two panels from figure rows. Left: observed archive. Right: simulated delta = 0 cells only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    levels = design.data["bundle_checks"]["figure_nominal_levels"]
    support = [r for r in rows if r["panel"] == "support"]
    synthetic = [r for r in rows if r["panel"] == "synthetic" and r["delta"] == "0.0"]
    groups = _synthetic_groups(rows)
    methods = [m["id"] for m in design.benchmark["methods"]]
    offsets = method_offsets(len(methods))
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}):
        figure = plt.figure(figsize=(7.4, 4.6))
        grid = figure.add_gridspec(2, 2, width_ratios=[1.0, 1.65], left=0.09, right=0.985, top=0.84, bottom=0.23, wspace=0.30, hspace=0.12)
        left = figure.add_subplot(grid[:, 0])
        top = figure.add_subplot(grid[0, 1])
        bottom = figure.add_subplot(grid[1, 1], sharex=top)

        rates = [v for v in (_float(r["value"]) for r in support) if v is not None]
        for position, row in enumerate(support):
            value = _float(row["value"])
            retained = row["status"] == "retained"
            bar = left.bar(position, 0.0 if value is None else value, width=0.7, color="#56B4E9" if retained else "white", edgecolor="#0072B2" if retained else "0.35", hatch=None if retained else "///", linewidth=0.8)
            bar.patches[0].set_gid(f"bar|{row['group']}|{row['subgroup']}")
            note = "no eligible" if value is None else f"{row['numerator']}/{row['denominator']}"
            bar_height = value or 0.0
            if not retained and not bar_height:
                left.plot(position, 0, "x", color="0.35", markersize=4, clip_on=False)
            left.text(position, bar_height + 0.022 * max(rates, default=1.0), note, ha="center", va="bottom", fontsize=6)
        left.set_xticks(range(len(support)), [f"{r['group']}\nopp. {r['subgroup']}" for r in support], fontsize=6, rotation=35, ha="right")
        left.set_ylim(0.0, max(max(rates, default=1.0) * 1.3, 0.05))
        left.set_ylabel("Matched / eligible (archive)", fontsize=8)
        left.set_title("A. Archived support audit (observed)", fontsize=8)
        left.tick_params(axis="y", labelsize=7)
        left.text(0.98, 0.97, "Hatch or ×: unsupported", transform=left.transAxes, ha="right", va="top", fontsize=7)

        for axis, measure in ((top, "rejection"), (bottom, "coverage")):
            values: list[float] = [levels[measure]]
            for method_index, method in enumerate(methods):
                color, marker = METHOD_STYLE[method]
                for group_index, (group, subgroup, _, _) in enumerate(groups):
                    match = [r for r in synthetic if r["measure"] == measure and r["series"] == method and r["group"] == group and r["subgroup"] == subgroup]
                    if not match:
                        continue
                    row = match[0]
                    x = group_index + offsets[method_index]
                    value, low, high = float(row["value"]), float(row["lower"]), float(row["upper"])
                    values += [low, high]
                    gid = f"{measure}|{method}|{group}|{subgroup}"
                    axis.vlines(x, low, high, color=color, linewidth=0.9, gid=f"interval|{gid}")
                    axis.plot([x], [value], marker=marker, color=color, markersize=3, linestyle="none", gid=f"point|{gid}")
            axis.axhline(levels[measure], color="0.25", linestyle="--", linewidth=0.8, gid=f"nominal|{measure}")
            pad = 0.1 * (max(values) - min(values) or 1.0)
            axis.set_ylim(max(0.0, min(values) - pad), min(1.0, max(values) + pad) if measure == "coverage" else max(values) + pad)
            axis.tick_params(axis="y", labelsize=7)
            axis.set_ylabel("Type I error" if measure == "rejection" else "Coverage", fontsize=8)
        for index, (_, _, _, stress) in enumerate(groups):
            if stress:
                for axis in (top, bottom):
                    axis.axvspan(index - 0.5, index + 0.5, color="0.9", zorder=0, gid=f"stress|{index}")
        top.set_xlim(-0.5, len(groups) - 0.5)
        top.set_title("B. Synthetic null (95% Wilson intervals)", fontsize=9, pad=24)
        plt.setp(top.get_xticklabels(), visible=False)
        bottom.set_xticks(range(len(groups)), [REGIME_LABELS[sub] + (" \u2020" if stress else "") for _, sub, _, stress in groups], fontsize=7, rotation=32, ha="right")
        previous = None
        for index, (group, _, stress, _) in enumerate(groups):
            if group != previous:
                layout_label = "Stress layout (20 triples)" if stress else "Archive layout"
                top.text(index + 1.5, 1.02, layout_label, transform=top.get_xaxis_transform(), fontsize=7, ha="center", va="bottom")
                if previous is not None:
                    for axis in (top, bottom):
                        axis.axvline(index - 0.5, color="0.5", linewidth=0.8)
                previous = group
        handles = [Line2D([], [], color=METHOD_STYLE[m][0], marker=METHOD_STYLE[m][1], markersize=4, linewidth=0, label=METHOD_LABELS[m]) for m in methods]
        figure.legend(handles=handles, loc="lower right", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.985, 0.045))
        figure.text(0.09, 0.025, "\u2020 Stress regime. Dashed lines show nominal rates.", fontsize=7, ha="left", va="bottom")
    return figure


def render_pdf(rows: Sequence[Mapping[str, str]], design: Design) -> bytes:
    import matplotlib.pyplot as plt

    figure = build_figure(rows, design)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="pdf", metadata={"Creator": "MINTS build_round2", "Producer": "matplotlib", "CreationDate": None})
    plt.close(figure)
    return buffer.getvalue()


def figure_problems(rows: Sequence[Mapping[str, str]], design: Design) -> list[str]:
    """Compare artist coordinates and axes of the figure built from the rows with the rows themselves."""
    import matplotlib.pyplot as plt

    problems: list[str] = []
    figure = build_figure(rows, design)
    try:
        axes = figure.axes
        left, top, bottom = axes[0], axes[1], axes[2]
        artists: dict[str, Any] = {}
        for axis in axes:
            for artist in [*axis.lines, *axis.collections, *axis.patches]:
                gid = artist.get_gid()
                if gid:
                    artists[gid] = (axis, artist)
        support = [r for r in rows if r["panel"] == "support"]
        synthetic = [r for r in rows if r["panel"] == "synthetic" and r["delta"] == "0.0"]
        close = {"rel_tol": 1e-12, "abs_tol": 1e-12}
        expected_gids = set()
        for index, row in enumerate(support):
            gid = f"bar|{row['group']}|{row['subgroup']}"
            expected_gids.add(gid)
            if gid not in artists:
                problems.append(f"figure lacks {gid}")
                continue
            bar_axis, bar = artists[gid]
            if bar_axis is not left:
                problems.append(f"{gid}: plotted on the wrong axes")
            value = _float(row["value"]) or 0.0
            if not (math.isclose(bar.get_height(), value, **close) and math.isclose(bar.get_x() + bar.get_width() / 2, index, **close)):
                problems.append(f"{gid}: bar coordinates differ from figure_data.csv")
        groups = [(g, s) for g, s, _, _ in _synthetic_groups(rows)]
        methods = [m["id"] for m in design.benchmark["methods"]]
        offsets = method_offsets(len(methods))
        for row in synthetic:
            gid = f"{row['measure']}|{row['series']}|{row['group']}|{row['subgroup']}"
            expected_gids.update({f"point|{gid}", f"interval|{gid}"})
            x = groups.index((row["group"], row["subgroup"])) + offsets[methods.index(row["series"])]
            axis = top if row["measure"] == "rejection" else bottom
            point, interval = artists.get(f"point|{gid}"), artists.get(f"interval|{gid}")
            if point is None or interval is None:
                problems.append(f"figure lacks series {gid}")
                continue
            if point[0] is not axis or interval[0] is not axis:
                problems.append(f"{gid}: plotted on the wrong axes")
            px, py = point[1].get_xdata()[0], point[1].get_ydata()[0]
            segment = interval[1].get_segments()[0]
            if not (math.isclose(px, x, **close) and math.isclose(py, float(row["value"]), **close)):
                problems.append(f"{gid}: point differs from figure_data.csv")
            if not (math.isclose(segment[0][1], float(row["lower"]), **close) and math.isclose(segment[1][1], float(row["upper"]), **close) and math.isclose(segment[0][0], x, **close)):
                problems.append(f"{gid}: interval differs from figure_data.csv")
            low, high = axis.get_ylim()
            if not (low <= float(row["lower"]) <= float(row["upper"]) <= high):
                problems.append(f"{gid}: interval outside the axis limits")
        expected_gids.update({"nominal|rejection", "nominal|coverage"})
        levels = design.data["bundle_checks"]["figure_nominal_levels"]
        for measure, axis in (("rejection", top), ("coverage", bottom)):
            entry = artists.get(f"nominal|{measure}")
            if entry is None or entry[0] is not axis or not math.isclose(entry[1].get_ydata()[0], levels[measure], **close):
                problems.append(f"nominal line for {measure} is missing or misplaced")
        stress_groups = {f"stress|{i}" for i, (_, _, _, stress) in enumerate(_synthetic_groups(rows)) if stress}
        for axis in (top, bottom):
            shaded = {patch.get_gid() for patch in axis.patches if (patch.get_gid() or "").startswith("stress|")}
            if shaded != stress_groups:
                problems.append("regime shading differs from figure_data.csv")
        extra = {gid for gid in artists if gid.split("|")[0] in {"bar", "point", "interval"}} - expected_gids
        if extra:
            problems.append(f"figure has series not in figure_data.csv: {sorted(extra)[:3]}")
        if left.get_ylabel() != "Matched / eligible (archive)" or top.get_ylabel() != "Type I error" or bottom.get_ylabel() != "Coverage":
            problems.append("axis labels differ from the declared panels")
        if len(left.get_xticklabels()) != len(support) or len(bottom.get_xticklabels()) != len(groups):
            problems.append("tick count differs from figure_data.csv")
        if "Archived" not in left.get_title() or "Synthetic" not in top.get_title():
            problems.append("panel titles do not separate archive from simulation")
    finally:
        plt.close(figure)
    return problems


# --------------------------------------------------------------------------- TeX


TEX_SPECIAL = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}


def tex_escape(text: str) -> str:
    return "".join(TEX_SPECIAL.get(char, char) for char in text)


def signed(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}".replace("-", "$-$")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def render_tex(support: Mapping[str, Any], benchmark: Mapping[str, Any], smoke: Mapping[str, Any], design: Design) -> str:
    """Render the insert from stored report fields; every number below is read from a report or the design."""
    counts, gates, estimands = support["counts"], support["audit_gates"], support["estimands"]
    gate = design.support["publication_gate"]
    stratum_gate = design.support["stratum_gate"]
    strata = normalize_strata(support["strata"], design)
    retained = [row for row in strata if row["status"] == "retained"]
    bench = design.benchmark
    profile = bench["profiles"][benchmark["profile"]]
    smoke_profile = bench["profiles"][smoke["profile"]]
    cells = len(bench["layouts"]) * len(bench["regimes"]) * len(bench["effects"])
    calibration = benchmark["diagnostics"]["normal_t_calibration"]
    target = bench["calibration"]
    cal_row = next(
        r for r in benchmark["rows"]
        if (r["layout_id"], r["regime_id"], r["effect_id"], r["method"]) == (target["layout_id"], target["regime_id"], target["effect_id"], target["method"])
    )
    stress_layout = [layout["name"] for layout in benchmark["layouts"] if layout["stress"]]
    stress_regimes = [regime["name"] for regime in bench["regimes"] if regime["stress"]]

    lines = ["% Generated by tools/build_round2.py from paper/round2 reports; do not edit."]
    lines += ["\\paragraph{Scope.}", *wrap(SCOPE_TEXT)]
    lines += ["", "\\paragraph{Archived support audit.}"]
    lines += wrap(
        f"The audit covers {counts['eligible']} correspondence-eligible scenarios: {counts['matched']} have a matched "
        f"control and {counts['unmatched']} do not, and the matched cases fall in {counts['distinct_matched_clusters']} "
        "distinct genomic proxy clusters. Strata are cohort by pre-match opportunity (trinucleotide candidate count, "
        "binned as 0, 1 and 2 or more). A stratum is retained only with at least "
        f"{stratum_gate['minimum_distinct_matched_clusters']} distinct matched clusters and at least "
        f"{stratum_gate['minimum_unmatched']} unmatched scenarios."
    )
    ess = gates["cluster_ess"]
    largest = gates["largest_cluster_weight"]
    lines += wrap(
        f"{len(retained)} of {len(strata)} strata are retained. They hold {gates['retained_eligible']} of "
        f"{counts['eligible']} eligible scenarios (fraction {gates['eligible_fraction']:.4f}) and {gates['retained_matched']} of "
        f"{counts['matched']} matched cases (fraction {gates['matched_fraction']:.4f}). The publication gate requires both "
        f"fractions of at least {gate['minimum_eligible_fraction']}, cluster-weight ESS of at least "
        f"{gate['minimum_cluster_ess']} and no cluster above weight {gate['maximum_cluster_weight']}. "
        + ("No cluster weights exist because no stratum is retained. " if ess is None else
           f"Observed ESS is {ess:.3f} and the largest cluster weight is {largest:.4f}. ")
    )
    if gates["publish"]:
        lines += wrap(
            f"The gate passes. The overlap-standardized descriptive mean of retained matched contrasts is "
            f"{signed(estimands['standardized_mean'])} nats, against {signed(estimands['retained_matched_case_mean'])} nats "
            "for the unweighted mean of the same retained rows. This is a descriptive finite-archive comparison of matched "
            "contrasts under a different composition; it reports no interval or p-value and is not an effect of matching "
            "or a population effect."
        )
    else:
        reasons = ", ".join(f"\\texttt{{{tex_escape(r)}}}" for r in gates["reasons"])
        lines += wrap(
            f"The gate fails ({reasons}), so no standardized estimate is published and the support table is the result."
        )
    lines += wrap(
        f"For reference, the unweighted mean over all {counts['matched']} archived matched cases is "
        f"{signed(estimands['all_matched_case_mean'])} nats; the archived equal-cluster mean stays the primary mapped result."
    )
    lines += ["", "\\begin{table}[h]\\centering\\setlength{\\tabcolsep}{3pt}\\footnotesize"]
    lines += wrap(
        "\\caption{Archived support audit by cohort and opportunity stratum. Match rate is matched over eligible; "
        "a stratum without eligible scenarios has no rate. The failed stratum gates are listed in \\texttt{support.json}.}"
    )
    lines += [
        "\\label{tab:round2-support}",
        "\\begin{tabular}{@{}llrrrrrl@{}}\\toprule",
        "Cohort & Opp. & Eligible & Matched & Unmatched & Clusters & Rate & Status \\\\\\midrule",
    ]
    for row in strata:
        rate = "--" if row["match_rate"] is None else f"{row['match_rate']:.4f}"
        lines.append(
            f"{tex_escape(row['cohort'])} & {tex_escape(row['opportunity'])} & {row['eligible']} & {row['matched']} & "
            f"{row['unmatched']} & {row['distinct_matched_clusters']} & {rate} & {tex_escape(row['status'])} \\\\"
        )
    lines += ["\\bottomrule\\end{tabular}\\end{table}", "", "\\paragraph{Synthetic clustered calibration.}"]
    lines += wrap(
        f"The benchmark crosses {len(bench['layouts'])} cluster layouts, {len(bench['regimes'])} regimes and "
        f"{len(bench['effects'])} effect sizes ({cells} cells) and reports {len(bench['methods'])} methods per cell, with "
        f"{profile['replicates_per_cell']} replicates per cell, {profile['bootstrap_draws']} bootstrap draws and "
        f"{profile['sign_flip_draws']} sign-flip draws per replicate (base seed {bench['rng']['base_seed']}). All values "
        "are simulated; saved scores set no simulation parameter. Rates carry 95\\% Wilson Monte Carlo intervals in "
        "\\texttt{benchmark.json}. Marked stress settings ("
        + ", ".join(tex_escape(_label(n)) for n in [*stress_layout, *stress_regimes])
        + ") deliberately break assumptions: the centered exponential violates sign symmetry, the shared shock violates "
        "between-cluster independence, and the equal-size layout of three-case clusters is a heavy-clustering stress "
        "layout separate from the archive layout. Cluster-$t$ is an exact reference only in the independent Gaussian "
        "equal-size layout. Bootstrap interval exclusion and sign-flip rejection are separate procedures, and the grid "
        "carries no pooled significance claim."
    )
    cal = (
        f"The pre-specified normal-$t$ calibration diagnostic (cluster $t$, layout "
        f"{tex_escape(_label(bench['layouts'][target['layout_id']]['name']))}, independent normal null) is "
        f"\\texttt{{{tex_escape(calibration['status'])}}}"
    )
    if calibration["status"] == "not_run":
        cal += "."
    else:
        cal += (
            f": rejection {cal_row['rejection']['rate']:.4f} against "
            f"[{target['rejection_rate_inclusive'][0]}, {target['rejection_rate_inclusive'][1]}] and coverage "
            f"{cal_row['coverage']['rate']:.4f} against [{target['coverage_inclusive'][0]}, {target['coverage_inclusive'][1]}]. "
            "No threshold, seed or method was tuned after inspection."
        )
    lines += wrap(cal)
    lines += wrap(
        f"A smoke fixture with {smoke_profile['replicates_per_cell']} replicates and {smoke_profile['sign_flip_draws']} draws "
        "per cell is stored for platform-neutral CI checks and supports no scientific statement."
    )
    lines += ["", "\\begin{table}[h]\\centering\\setlength{\\tabcolsep}{3pt}\\footnotesize"]
    lines += wrap(
        "\\caption{Synthetic $\\delta=0$ cells: rejection rate (type I error) / interval coverage. Sign flip has no "
        "interval. The stress layout uses 20 triples, and $^\\dagger$ identifies a stress regime. "
        "Nominal values are 0.05 and 0.95.}"
    )
    lines += [
        "\\label{tab:round2-calibration}",
        "\\begin{tabular}{@{}ll" + "c" * len(bench["methods"]) + "@{}}\\toprule",
        (
            "Layout & Regime & \\shortstack{Cluster\\\\bootstrap} & \\shortstack{Cluster\\\\sign flip} & "
            "\\shortstack{Cluster\\\\$t$} & \\shortstack{Paired\\\\case $t$} \\\\\\midrule"
        ),
    ]
    layout_by_id = {layout["id"]: layout for layout in benchmark["layouts"]}
    per_cell: dict[tuple[int, int], list[str]] = {}
    for row in benchmark["rows"]:
        if row["target"] != 0:
            continue
        cover = "--" if row["coverage"] is None else f"{row['coverage']['rate']:.3f}"
        per_cell.setdefault((row["layout_id"], row["regime_id"]), []).append(f"{row['rejection']['rate']:.3f} / {cover}")
    for (layout_id, regime_id), cells_text in per_cell.items():
        regime = bench["regimes"][regime_id]
        mark = "$^\\dagger$" if regime["stress"] else ""
        layout_label = "Stress layout" if layout_by_id[layout_id]["stress"] else "Archive"
        lines.append(
            f"{layout_label} & {REGIME_LABELS[regime['name']]}{mark} & "
            + " & ".join(cells_text) + " \\\\"
        )
    lines += ["\\bottomrule\\end{tabular}\\end{table}", ""]
    lines += [f"\\begin{{figure}}[h]\\centering\\includegraphics[width=\\linewidth]{{{TEX_FIGURE_PATH}}}"]
    lines += wrap(
        "\\caption{Left: observed archive. Match fraction (matched over eligible) by cohort and opportunity stratum, "
        "with unsupported strata hatched or marked with $\\times$ at zero, and counts above each bar. "
        "Right: simulated values for $\\delta=0$ cells. "
        "Rejection rate (top) and coverage (bottom) for each method with 95\\% Wilson Monte Carlo intervals; "
        "dashed lines mark nominal 0.05 and 0.95, shading and daggers mark stress regimes, and the stress layout is "
        "labeled. Power cells appear in \\texttt{benchmark.json} and \\texttt{figure\\_data.csv}.}"
    )
    lines += ["\\label{fig:round2}\\end{figure}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- lineage and bundle


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    versions["python"] = platform.python_version()
    return dict(sorted(versions.items()))


def platform_record() -> dict[str, str]:
    """The platform part of the receipt: the interpreter implementation only, never the OS or CPU."""
    return {"python_implementation": platform.python_implementation(), "operating_system_and_cpu": PLATFORM_NOTE}


def environment_record() -> dict[str, Any]:
    """Observed build environment for ``run_metadata.json``; informative, never compared."""
    from matplotlib import ft2font

    packages: dict[str, str | None] = {}
    for name in ENVIRONMENT_PACKAGES:
        try:
            packages[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "libc": " ".join(platform.libc_ver()).strip(),
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "python_build": " ".join(platform.python_build()),
        "python_compiler": platform.python_compiler(),
        "zlib_version": zlib.ZLIB_VERSION,
        "zlib_runtime_version": zlib.ZLIB_RUNTIME_VERSION,
        "freetype_version": ft2font.__freetype_version__,
        "packages": packages,
    }


def generator_hashes(code_root: Path = ROOT) -> dict[str, str]:
    return {name: sha256_path(code_root / name) for name in GENERATORS}


def build_lineage(design: Design, archive: Archive, bundle: Path, source: dict[str, Any]) -> dict[str, Any]:
    pdf = (bundle / "round2.pdf").read_bytes()
    return {
        "schema_version": design.data["schema_version"],
        "inputs": dict(sorted(archive.input_sha256.items())),
        "design": {
            "path": DESIGN_NAME,
            "sha256": design.sha256,
            "profiles": sorted(design.benchmark["profiles"]),
        },
        "generator": generator_hashes(),
        "artifacts": {name: sha256_path(bundle / name) for name in LINEAGE_ARTIFACTS},
        "canonical_commands": list(COMMANDS),
        "source_revision": {
            "base_sha": design.data["base_sha"],
            "round1_baseline_sha": design.data["round1_baseline_sha"],
            **source,
        },
        "package_versions": package_versions(),
        "platform": platform_record(),
        "numerical_tolerance": {"rel_tol": REL_TOL, "abs_tol": ABS_TOL},
        "pdf_check": {**PDF_CHECK_TEXT, "content_sha256": pdf_content_sha256(pdf)},
    }


def verify_generator_snapshot(revision: str, hashes: dict[str, str]) -> None:
    git = ["git", "--no-replace-objects"]
    commit = subprocess.run(
        [*git, "rev-parse", "--verify", f"{revision}^{{commit}}"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    require(
        commit.returncode == 0 and commit.stdout.strip() == revision,
        f"generator revision {revision} does not resolve to a commit",
    )
    for name in GENERATORS:
        blob = subprocess.run(
            [*git, "cat-file", "blob", f"{revision}:{name}"],
            cwd=ROOT, capture_output=True, check=False,
        )
        require(blob.returncode == 0, f"generator revision {revision} has no blob for {name}")
        require(sha256_bytes(blob.stdout) == hashes[name], f"committed generator hash differs for {name}")


def generator_revision(hashes: dict[str, str]) -> dict[str, Any]:
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all", "--", *GENERATORS],
        cwd=ROOT,
        text=True,
    )
    require(not status, "publishing requires a clean committed generator snapshot")
    verify_generator_snapshot(revision, hashes)
    return {"head": revision, "generator_status": []}


def write_bundle(
    staging: Path, design: Design, archive: Archive, engines: Engines, *, source: dict[str, Any], started: float
) -> None:
    """Write every artifact into ``staging`` (already created and empty)."""
    started_utc = datetime.now(UTC)
    durations: dict[str, float] = {}

    def timed(label: str, since: float) -> float:
        now = time.perf_counter()
        durations[label] = now - since
        return now

    mark = time.perf_counter()
    support = make_support_report(engines, design, archive)
    mark = timed("support", mark)
    full = make_benchmark_report(engines, design, archive, "full")
    mark = timed("benchmark_full", mark)
    smoke = make_benchmark_report(engines, design, archive, "smoke")
    mark = timed("benchmark_smoke", mark)
    rows = figure_rows(support, full, design)
    (staging / DESIGN_NAME).write_bytes(design.raw)
    (staging / "support.json").write_bytes(dump_json(support))
    (staging / "benchmark.json").write_bytes(dump_json(full))
    (staging / "benchmark_smoke.json").write_bytes(dump_json(smoke))
    (staging / "figure_data.csv").write_bytes(figure_csv(rows))
    (staging / "round2.tex").write_bytes(render_tex(support, full, smoke, design).encode("utf-8"))
    (staging / "round2.pdf").write_bytes(render_pdf(read_figure_csv((staging / "figure_data.csv").read_bytes()), design))
    timed("figure_and_tex", mark)
    (staging / LINEAGE_NAME).write_bytes(dump_json(build_lineage(design, archive, staging, source)))
    metadata = {
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "duration_seconds": {**durations, "total": time.perf_counter() - started},
        "head_revision": source["head"],
        "environment": environment_record(),
        "pdf_sha256": {PDF_NAME: sha256_path(staging / PDF_NAME)},
        "note": METADATA_NOTE,
    }
    (staging / METADATA_NAME).write_bytes(dump_json(metadata))


def publish_staging(staging: Path, out: Path) -> None:
    """Rename atomically with the platform's no-replace behavior."""
    system = platform.system()
    if system == "Linux":
        rename = ctypes.CDLL(None, use_errno=True).renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        at_fdcwd, rename_noreplace = -100, 1
        result = rename(at_fdcwd, os.fsencode(staging), at_fdcwd, os.fsencode(out), rename_noreplace)
    elif system == "Darwin":
        rename = ctypes.CDLL(None, use_errno=True).renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename_excl = 4
        result = rename(os.fsencode(staging), os.fsencode(out), rename_excl)
    else:
        os.rename(staging, out)
        return
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), out)


def build_bundle(
    out: Path,
    *,
    root: Path = ROOT,
    design_path: Path | None = None,
    enforce_frozen: bool = True,
    engines: Engines | None = None,
    verify_preservation: bool = True,
) -> Path:
    """Build into a fresh ``out`` via same-directory staging; publish only after a stored-artifact self check."""
    out = Path(out)
    if os.path.lexists(out):
        raise Round2Error(f"refusing to overwrite existing {out}")
    require(out.parent.is_dir(), f"parent directory of {out} does not exist")
    design = load_design((design_path or DESIGN_PATH).read_bytes(), enforce_frozen=enforce_frozen)
    if verify_preservation:
        problems = check_preservation(root, design.data["base_sha"])
        require(not problems, "archive differs from the frozen base: " + "; ".join(problems))
    starting_generators = generator_hashes()
    source = generator_revision(starting_generators)
    started = time.perf_counter()
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=out.parent))
    try:
        archive = load_archive(root, design)
        write_bundle(staging, design, archive, engines or load_engines(), source=source, started=started)
        require(generator_hashes() == starting_generators, "generator sources changed during the build")
        problems = check_bundle(staging, root=root, mode="stored", verify_preservation=verify_preservation, enforce_frozen=enforce_frozen, engines=engines, tracked_design=design_path)
        require(not problems, "staged bundle failed verification: " + "; ".join(problems))
        publish_staging(staging, out)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return out


# --------------------------------------------------------------------------- preservation


def check_preservation(root: Path, base_sha: str, paths: Sequence[str] = PRESERVED_PATHS) -> list[str]:
    """Preserve frozen Git blobs and the checkout's allowed line endings."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)

    try:
        if git("rev-parse", "--verify", f"{base_sha}^{{commit}}").returncode != 0:
            return [f"frozen base {base_sha} is not available in this checkout"]
        changed = git("diff", "--name-status", "--no-renames", base_sha, "--", *paths)
        untracked = git("ls-files", "--others", "--exclude-standard", "--", *paths)
        roster = git("ls-tree", "-rz", base_sha, "--", *paths)
    except OSError as error:
        return [f"cannot run git to verify preservation: {error}"]
    for command in (changed, untracked, roster):
        if command.returncode != 0:
            return [f"git could not compare against {base_sha}: {command.stderr.strip()}"]
    problems = [f"differs from frozen base: {line}" for line in changed.stdout.splitlines()]
    problems += [f"untracked and not in frozen base: {line}" for line in untracked.stdout.splitlines()]
    if problems:
        return problems
    for entry in roster.stdout.split("\0"):
        if not entry:
            continue
        descriptor, name = entry.split("\t", 1)
        _, kind, digest = descriptor.split()
        path = root / name
        if kind != "blob" or path.is_symlink() or not path.is_file():
            problems.append(f"frozen path is not a regular file: {name}")
            continue
        raw = path.read_bytes()
        if name in CRLF_CHECKOUTS or (os.name == "nt" and name in LEGACY_WINDOWS_CRLF and b"\r\n" in raw):
            normalized = raw.replace(b"\r\n", b"\n")
            if raw != normalized.replace(b"\n", b"\r\n"):
                problems.append(f"frozen path has unexpected line endings: {name}")
                continue
            raw = normalized
        blob = f"blob {len(raw)}\0".encode("ascii") + raw
        if hashlib.sha1(blob, usedforsecurity=False).hexdigest() != digest:
            problems.append(f"frozen path bytes differ from base: {name}")
    return problems


# --------------------------------------------------------------------------- check


def _read_json(path: Path) -> Any:
    return parse_json(path.read_bytes(), path.name)


def check_bundle(
    bundle: Path,
    *,
    root: Path = ROOT,
    mode: str = "smoke",
    verify_preservation: bool = True,
    enforce_frozen: bool = True,
    engines: Engines | None = None,
    tracked_design: Path | None = None,
) -> list[str]:
    """Read-only verification; returns problems, empty on success.

    Modes: ``stored`` (no engine recomputation; used for the build self check), ``smoke`` (default CLI:
    recompute support and smoke benchmark), ``full`` (also recompute the full grid), ``strict`` (full plus
    byte-identical reports, PDF regeneration compared by decoded content and the pinned package versions).
    """
    require(mode in CHECK_MODES, f"unknown check mode {mode!r}")
    try:
        return _check(Path(bundle), root, mode, verify_preservation, enforce_frozen, engines, tracked_design)
    except (Round2Error, OSError, KeyError, TypeError, ValueError, IndexError, AttributeError, UnicodeError) as error:
        return [f"verification failed: {error!r}" if not isinstance(error, Round2Error) else str(error)]


def _check(
    bundle: Path, root: Path, mode: str, verify_preservation: bool, enforce_frozen: bool, engines: Engines | None, tracked_design: Path | None
) -> list[str]:
    problems: list[str] = []
    require(bundle.is_dir(), f"{bundle} is not a directory")
    present = {p.name for p in bundle.iterdir()}
    if present != BUNDLE_FILES:
        return [f"bundle files differ: missing {sorted(BUNDLE_FILES - present)}, unexpected {sorted(present - BUNDLE_FILES)}"]
    for name in present:
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            return [f"{name} is not a regular file"]

    design = load_design((bundle / DESIGN_NAME).read_bytes(), enforce_frozen=enforce_frozen)
    tracked = tracked_design or DESIGN_PATH
    if tracked.is_file() and tracked.resolve() != (bundle / DESIGN_NAME).resolve() and tracked.read_bytes() != design.raw:
        problems.append("bundle design.json differs from the tracked design")

    lineage = _read_json(bundle / LINEAGE_NAME)
    if not isinstance(lineage, dict) or set(lineage) != LINEAGE_KEYS:
        return [*problems, "lineage keys are not exactly the receipt fields"]
    if lineage["schema_version"] != 1 or type(lineage["schema_version"]) is not int:
        problems.append("lineage schema_version is not 1")
    if lineage["design"] != {"path": DESIGN_NAME, "sha256": design.sha256, "profiles": sorted(design.benchmark["profiles"])}:
        problems.append("lineage design record differs from design.json")
    if lineage["canonical_commands"] != list(COMMANDS):
        problems.append("lineage commands differ from the canonical commands")
    if lineage["numerical_tolerance"] != {"rel_tol": REL_TOL, "abs_tol": ABS_TOL}:
        problems.append("lineage numerical tolerance differs")
    source = lineage["source_revision"]
    if (
        not isinstance(source, dict)
        or set(source) != {"base_sha", "round1_baseline_sha", "head", "generator_status"}
        or source["base_sha"] != design.data["base_sha"]
        or source["round1_baseline_sha"] != design.data["round1_baseline_sha"]
        or not isinstance(source["head"], str)
        or HEX40.fullmatch(source["head"]) is None
        or source["generator_status"] != []
    ):
        return [*problems, "lineage must record a clean committed generator revision"]
    artifacts = lineage["artifacts"]
    if not isinstance(artifacts, dict) or set(artifacts) != set(LINEAGE_ARTIFACTS):
        return [*problems, "lineage artifacts are not exactly the bundle artifacts and design (the PDF is in pdf_check)"]
    for name in LINEAGE_ARTIFACTS:
        if sha256_path(bundle / name) != artifacts[name]:
            problems.append(f"hash mismatch for artifact {name}")
    pdf = (bundle / PDF_NAME).read_bytes()
    pdf_check = lineage["pdf_check"]
    if not (pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")):
        problems.append("round2.pdf is not a complete PDF")
    elif (
        not isinstance(pdf_check, dict)
        or set(pdf_check) != {*PDF_CHECK_TEXT, "content_sha256"}
        or any(pdf_check[key] != text for key, text in PDF_CHECK_TEXT.items())
    ):
        problems.append("lineage pdf_check is not the explicit content-digest receipt")
    elif pdf_content_sha256(pdf) != pdf_check["content_sha256"]:
        problems.append("round2.pdf decoded content differs from the lineage content digest")
    current_generators = generator_hashes()
    require(lineage["generator"] == current_generators, "generator hashes differ from the current sources")
    verify_generator_snapshot(source["head"], current_generators)
    versions = lineage["package_versions"]
    if not isinstance(versions, dict) or set(versions) != {*PACKAGES, "python"} or not all(
        isinstance(value, str) and value for value in versions.values()
    ):
        problems.append("lineage package_versions is malformed")
    recorded_platform = lineage["platform"]
    if (
        not isinstance(recorded_platform, dict)
        or set(recorded_platform) != {"python_implementation", "operating_system_and_cpu"}
        or recorded_platform["operating_system_and_cpu"] != PLATFORM_NOTE
        or not isinstance(recorded_platform["python_implementation"], str)
    ):
        problems.append("lineage platform must name only the Python implementation, never the OS or CPU")
    metadata = _read_json(bundle / METADATA_NAME)
    if (
        not isinstance(metadata, dict)
        or set(metadata) != METADATA_KEYS
        or not isinstance(source, dict)
        or metadata["head_revision"] != source.get("head")
        or metadata["note"] != METADATA_NOTE
        or not isinstance(metadata["environment"], dict)
        or not metadata["environment"]
    ):
        problems.append("run_metadata.json fields or source revision disagree with the receipt")
    elif metadata["pdf_sha256"] != {PDF_NAME: sha256_bytes(pdf)}:
        problems.append("round2.pdf differs from the file SHA-256 recorded in run_metadata.json")
    if mode == "strict" and (versions != package_versions() or recorded_platform != platform_record()):
        problems.append("strict check needs the pinned package versions and Python implementation in lineage.json")
    if problems:
        return problems

    archive = load_archive(root, design)
    if lineage["inputs"] != dict(sorted(archive.input_sha256.items())):
        problems.append("recorded input hashes differ from the archived inputs")

    stored = {name: _read_json(bundle / name) for name in ("support.json", "benchmark.json", "benchmark_smoke.json")}
    for name, report in stored.items():
        if not isinstance(report, dict) or not exact_equal(report.get("schema_version"), 1) or report.get("design_sha256") != design.sha256:
            problems.append(f"{name} lacks the schema version or design hash of this design")
    if problems:
        return problems
    body = {name: {k: v for k, v in report.items() if k not in ("schema_version", "design_sha256")} for name, report in stored.items()}
    validate_support_report(body["support.json"], design, archive)
    validate_benchmark_report(body["benchmark.json"], design, "full", archive.cluster_sizes)
    validate_benchmark_report(body["benchmark_smoke.json"], design, "smoke", archive.cluster_sizes)

    if mode != "stored":
        engine = engines or load_engines()
        fresh = {
            "support.json": make_support_report(engine, design, archive),
            "benchmark_smoke.json": make_benchmark_report(engine, design, archive, "smoke"),
        }
        if mode in ("full", "strict"):
            fresh["benchmark.json"] = make_benchmark_report(engine, design, archive, "full")
        for name, report in fresh.items():
            if mode == "strict":
                if (bundle / name).read_bytes() != dump_json(report):
                    problems.append(f"strict: {name} differs from deterministic regeneration")
            else:
                values_match(stored[name], report, name, problems)
        if problems:
            return problems

    rows = figure_rows(stored["support.json"], stored["benchmark.json"], design)
    csv_bytes = (bundle / "figure_data.csv").read_bytes()
    if csv_bytes != figure_csv(rows):
        problems.append("figure_data.csv differs from the stored reports")
    else:
        problems += [f"figure: {p}" for p in figure_problems(read_figure_csv(csv_bytes), design)]
    expected_tex = render_tex(stored["support.json"], stored["benchmark.json"], stored["benchmark_smoke.json"], design).encode("utf-8")
    if (bundle / "round2.tex").read_bytes() != expected_tex:
        problems.append("round2.tex differs from the rendering of the stored reports")
    if mode == "strict" and pdf_content_sha256(render_pdf(rows, design)) != pdf_check["content_sha256"]:
        problems.append("strict: round2.pdf decoded content differs from deterministic regeneration")
    if verify_preservation:
        problems += check_preservation(root, design.data["base_sha"])
    return problems


# --------------------------------------------------------------------------- CLI


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the full bundle to a fresh directory through temporary staging")
    build.add_argument("--out", type=Path, required=True, help="destination that must not exist")
    check = sub.add_parser("check", help="read-only verification of a bundle")
    check.add_argument("--bundle", type=Path, default=BUNDLE_DIR, help="bundle directory (default paper/round2)")
    check.add_argument("--full", action="store_true", help="also recompute the full benchmark grid")
    check.add_argument("--strict", action="store_true", help="with --full, require byte-identical reports, PDF regeneration with identical decoded content and the "
                       "pinned package versions (any OS, CPU or zlib build)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "check" and args.strict and not args.full:
        parser.error("--strict requires --full")
    try:
        if args.command == "build":
            out = build_bundle(args.out)
            print(f"wrote Round 2 bundle to {out}")
            return 0
        mode = "strict" if args.strict else "full" if args.full else "smoke"
        problems = check_bundle(args.bundle, mode=mode)
    except (Round2Error, OSError, subprocess.CalledProcessError) as error:
        print(f"round2 {args.command} FAILED: {error}", file=sys.stderr)
        return 1
    if problems:
        print("round2 check FAILED:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    suffix = {"smoke": "support and smoke benchmark recomputed; PDF hash-only", "full": "support and full grid recomputed; PDF hash-only", "strict": "support and full grid recomputed byte for byte; PDF regenerated and compared by decoded content"}[mode]
    print(f"round2 check passed ({suffix})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

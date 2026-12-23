"""Round 3 package C: second tokenizer (Nucleotide Transformer v2 100M) and second checkpoint.

Two analyses on known populations, both frozen in ``paper/round3/design.json`` (``packages.transfer``):

1. Tokenizer correspondence. The archived DNABERT-2 equal-index correspondence counts are reproduced first
   (stage zero; any difference stops the package). The cached NT tokenizer is then run on the same clean and
   corrupted pairs. NT is a slow tokenizer without offset mappings, so nucleotide intervals are reconstructed
   from the tokens it actually emitted and verified against the sequence.
2. Prediction transfer. Final-layer (``hidden_states[-1]``), attention-mask mean-pooled NT representations of the
   1,536 archived CTCF cohort rows feed the original validation-grid procedure (residual-only and
   baseline-plus-residual). Held-out AUROC differences against the motif/composition baseline and against the
   archived DNABERT-2 predictions use genomic-block bootstrap intervals.

Nothing here opens a new intervention outcome. The runner (``tools/run_round3_transfer.py``) calls the
``src.round3_contract`` gate before any of this runs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import round3_contract as contract

PACKAGE = "transfer"
SEED_ORIGINAL_SCORER = 1729
GRID = (0.01, 0.1, 1.0)
CATEGORY_UNEQUAL = "unequal_token_count"
CATEGORY_MISMATCH = "equal_count_with_interval_mismatch"
CATEGORY_STRICT = "strict_correspondence"
CATEGORY_UNAVAILABLE = "unavailable"
CATEGORIES = (CATEGORY_UNEQUAL, CATEGORY_MISMATCH, CATEGORY_STRICT, CATEGORY_UNAVAILABLE)
POPULATION_SOURCES: Mapping[str, str] = {
    "promoter_tata_all_pairs": "results/counterfactuals/promoter_tata_batch_activation_patching_pairs.tsv",
    "splice_donor_all_pairs": "results/counterfactuals/splice_sites_donors_batch_activation_patching_pairs.tsv",
    "promoter_tata_heldout_pairs": (
        "results/cross_model/review_tata_heldout/counterfactuals/promoter_tata_batch_activation_patching_pairs.tsv"
    ),
}
ARCHIVED_COUNT_KEYS = (
    "pairs",
    "unequal_token_count",
    "shape_compatible",
    "interval_mismatch_any_index",
    "interval_mismatch_at_edit_tokens",
    "strict_equal_intervals",
)
HISTORICAL_PATH = "paper/figures/historical_correspondence.json"
CTCF_DIR = "results/hardened/ctcf"
JASPAR_PATH = "data/20260412145746_JASPAR2026_individual_matrices_2313119_jaspar/MA0139.1.jaspar"
NT_KMER = 6
NT_NUCLEOTIDES = frozenset("ACGTN")
SINGLETON_BATCHED_CEILING = 2e-4
FROZEN_EXAMPLE_STRIDE = 96  # rows 0, 96, ..., 1440 of the archived cohort order: fixed before any representation exists
EMBED_BATCH_SIZE = 32
AUROC_REPLAY_TOL = 1e-12


class TransferStop(RuntimeError):
    """A frozen stopping rule fired; the message is recorded in the receipt."""


# --------------------------------------------------------------------------- small helpers


def jsonable(value: Any) -> Any:
    """Convert numpy scalars and containers to plain JSON types; reject non-finite floats."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite float in output")
    return value


def dumps(payload: Any) -> str:
    return json.dumps(jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"


def repo_id_from_cache_dir(cache_dir: str) -> str:
    """``models--Org--Name`` -> ``Org/Name``."""
    parts = cache_dir.split("--")
    if len(parts) != 3 or parts[0] != "models":
        raise ValueError(f"unexpected cache directory name {cache_dir!r}")
    return f"{parts[1]}/{parts[2]}"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


# --------------------------------------------------------------------------- tokenization


@dataclass
class Encoded:
    """One tokenized sequence: token ids and reconstructed half-open nucleotide intervals (None if unavailable)."""

    ids: list[int]
    intervals: list[tuple[int, int]] | None
    reason: str | None = None
    audit: dict[str, Any] = field(default_factory=dict)


def nt_reconstruct(sequence: str, tokens: Sequence[str], special: frozenset[str], unk: str = "<unk>") -> Encoded:
    """Rebuild nucleotide intervals from the tokens an NT tokenizer emitted, and audit the reconstruction.

    Special tokens get zero-width intervals at the running position. A nucleotide token must be a string over
    ``ACGTN`` that equals the sequence at the running position. Coverage is complete only when every token matched
    and the final position equals the sequence length. An ``<unk>`` token, a mismatching token or a gap marks the
    reconstruction as failed with an explicit reason (no guessed widths).
    """
    cursor = 0
    intervals: list[tuple[int, int]] = []
    reason: str | None = None
    specials = 0
    unknown = 0
    widths: list[int] = []
    for position, token in enumerate(tokens):
        if token in special and token != unk:
            intervals.append((cursor, cursor))
            specials += 1
            widths.append(0)
            continue
        if token == unk:
            unknown += 1
            reason = reason or f"unk_token_at_index_{position}"
            break
        if not token or not set(token) <= NT_NUCLEOTIDES:
            reason = reason or f"non_nucleotide_token_{token!r}_at_index_{position}"
            break
        if sequence[cursor : cursor + len(token)] != token:
            reason = reason or f"token_{token!r}_does_not_match_sequence_at_{cursor}"
            break
        intervals.append((cursor, cursor + len(token)))
        widths.append(len(token))
        cursor += len(token)
    complete = reason is None and cursor == len(sequence)
    if reason is None and not complete:
        reason = f"tokens_end_at_{cursor}_of_{len(sequence)}"
    nonspecial_widths = [w for w, token in zip(widths, tokens, strict=False) if w > 0]
    ambiguous_tokens = sum(1 for token in tokens if token != unk and token not in special and "N" in token)
    fragments = [
        i
        for i, token in enumerate(tokens[: len(widths)])
        if token not in special and token != unk and 0 < widths[i] < NT_KMER and "N" not in token
    ]
    trailing = 0
    for i in range(len(widths) - 1, -1, -1):
        if tokens[i] in special:
            continue
        if i in set(fragments):
            trailing += 1
        else:
            break
    other_characters = sum(1 for base in sequence if base not in "ACGT")
    audit = {
        "complete_coverage": complete,
        "tokens": len(tokens),
        "special_tokens": specials,
        "unk_tokens": unknown,
        "ambiguous_tokens": ambiguous_tokens,
        "sequence_ambiguous_bases": sum(1 for base in sequence if base == "N"),
        "sequence_non_acgt_bases": other_characters,
        "fragment_tokens": len(fragments),
        "terminal_fragment_tokens": trailing,
        "interior_fragment_tokens": len(fragments) - trailing,
        "max_width": max(nonspecial_widths, default=0),
    }
    return Encoded(ids=[], intervals=intervals if complete else None, reason=reason, audit=audit)


def encode_nt(tokenizer: Any, sequence: str) -> Encoded:
    """Tokenize with the NT tokenizer (no truncation) and reconstruct nucleotide intervals from emitted tokens."""
    encoded = tokenizer(sequence, add_special_tokens=True, truncation=False)
    ids = [int(i) for i in encoded["input_ids"]]
    limit = int(getattr(tokenizer, "model_max_length", 0) or 0)
    if limit and len(ids) > limit:
        raise TransferStop(f"sequence of {len(ids)} tokens exceeds the model context {limit}; truncation is forbidden")
    tokens = [str(t) for t in tokenizer.convert_ids_to_tokens(ids)]
    special = frozenset(str(t) for t in tokenizer.all_special_tokens)
    result = nt_reconstruct(sequence, tokens, special, unk=str(tokenizer.unk_token))
    result.ids = ids
    return result


def encode_dnabert2(tokenizer: Any, sequence: str, offsets: Callable[[Any, str], list[tuple[int, int]]]) -> Encoded:
    """DNABERT-2 encoding with the exact offsets of the original pipeline (``src.assay_alignment.exact_offsets``)."""
    ids = [int(i) for i in tokenizer(sequence, add_special_tokens=True, truncation=False)["input_ids"]]
    try:
        intervals = offsets(tokenizer, sequence)
    except ValueError as error:
        return Encoded(ids=ids, intervals=None, reason=f"offsets_unavailable: {error}")
    return Encoded(ids=ids, intervals=[(int(a), int(b)) for a, b in intervals])


def edit_tokens(intervals: Sequence[tuple[int, int]], start: int, end: int) -> list[int]:
    """Indices of tokens whose nucleotide interval overlaps the edit span (the rule of the pinned historical count)."""
    return [i for i, (s, e) in enumerate(intervals) if e > s and s < end and e > start]


def classify_pair(clean: Encoded, corrupted: Encoded, start: int, end: int) -> dict[str, Any]:
    """Category and edit-local statistics of one clean/corrupted pair (semantics of the pinned historical count)."""
    row: dict[str, Any] = {
        "category": CATEGORY_UNAVAILABLE,
        "reason": "",
        "n_clean": len(clean.intervals) if clean.intervals is not None else None,
        "n_corrupted": len(corrupted.intervals) if corrupted.intervals is not None else None,
        "edit_width_clean": None,
        "edit_width_corrupted": None,
        "mismatch_indices": None,
        "edit_local_mismatch": None,
        "mismatch_outside_edit": None,
        "token_id_changes": None,
    }
    if clean.intervals is None or corrupted.intervals is None:
        row["reason"] = "; ".join(r for r in (clean.reason, corrupted.reason) if r)
        return row
    clean_edit = edit_tokens(clean.intervals, start, end)
    corrupted_edit = edit_tokens(corrupted.intervals, start, end)
    row["edit_width_clean"] = len(clean_edit)
    row["edit_width_corrupted"] = len(corrupted_edit)
    if len(clean.intervals) != len(corrupted.intervals):
        row["category"] = CATEGORY_UNEQUAL
        return row
    if not clean_edit:
        row["reason"] = "edit_span_without_token_support"
        return row
    differs = [i for i, (x, y) in enumerate(zip(clean.intervals, corrupted.intervals, strict=True)) if x != y]
    edit_set = set(clean_edit)
    row["mismatch_indices"] = len(differs)
    row["edit_local_mismatch"] = int(any(i in edit_set for i in differs))
    row["mismatch_outside_edit"] = int(any(i not in edit_set for i in differs))
    if len(clean.ids) == len(corrupted.ids):
        row["token_id_changes"] = sum(1 for a, b in zip(clean.ids, corrupted.ids, strict=True) if a != b)
    row["category"] = CATEGORY_MISMATCH if differs else CATEGORY_STRICT
    return row


def compare_population(
    rows: Sequence[Mapping[str, str]],
    population: str,
    tokenizers: Mapping[str, Callable[[str], Encoded]],
) -> list[dict[str, Any]]:
    """Per-pair records for every tokenizer in ``tokenizers`` (name -> sequence encoder), cached per sequence."""
    caches: dict[str, dict[str, Encoded]] = {name: {} for name in tokenizers}

    def encode(name: str, sequence: str) -> Encoded:
        cache = caches[name]
        if sequence not in cache:
            cache[sequence] = tokenizers[name](sequence)
        return cache[sequence]

    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        clean, corrupted = row["clean_sequence"], row["corrupted_sequence"]
        if len(clean) != len(corrupted):
            raise ValueError("pairs must have equal nucleotide length: " + row["sequence_id"])
        start, end = int(row["start"]), int(row["end"])
        record: dict[str, Any] = {
            "population": population,
            "row": index,
            "sequence_id": row["sequence_id"],
            "task": row["task"],
            "start": start,
            "end": end,
            "nucleotides": len(clean),
        }
        for name in tokenizers:
            result = classify_pair(encode(name, clean), encode(name, corrupted), start, end)
            for key, value in result.items():
                record[f"{name}_{key}"] = value
            record[f"{name}_clean_audit"] = encode(name, clean).audit
            record[f"{name}_corrupted_audit"] = encode(name, corrupted).audit
        records.append(record)
    return records


def _stats(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None, "histogram": {}}
    ordered = sorted(values)
    histogram = Counter(ordered)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": median,
        "mean": sum(ordered) / len(ordered),
        "max": ordered[-1],
        "histogram": {str(k): histogram[k] for k in sorted(histogram)},
    }


def summarize_tokenizer(records: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    """Counts with the archived key names plus availability, edit-local and reconstruction audits."""
    categories = Counter(r[f"{name}_category"] for r in records)
    available = [r for r in records if r[f"{name}_category"] != CATEGORY_UNAVAILABLE]
    equal = [r for r in available if r[f"{name}_category"] in (CATEGORY_MISMATCH, CATEGORY_STRICT)]
    reasons = Counter(str(r[f"{name}_reason"]) for r in records if r[f"{name}_category"] == CATEGORY_UNAVAILABLE)
    audits = [r[f"{name}_{side}_audit"] for r in records for side in ("clean", "corrupted")]
    audited = [a for a in audits if a]
    summary: dict[str, Any] = {
        "pairs": len(records),
        "available_pairs": len(available),
        "unavailable_pairs": categories[CATEGORY_UNAVAILABLE],
        "unavailable_reasons": dict(sorted(reasons.items())),
        "unequal_token_count": categories[CATEGORY_UNEQUAL],
        "shape_compatible": len(equal),
        "interval_mismatch_any_index": categories[CATEGORY_MISMATCH],
        "interval_mismatch_at_edit_tokens": sum(int(r[f"{name}_edit_local_mismatch"]) for r in equal),
        "strict_equal_intervals": categories[CATEGORY_STRICT],
        "mismatch_outside_edit_pairs": sum(int(r[f"{name}_mismatch_outside_edit"]) for r in equal),
        "edit_width_clean": _stats([int(r[f"{name}_edit_width_clean"]) for r in available]),
        "edit_width_corrupted": _stats([int(r[f"{name}_edit_width_corrupted"]) for r in available]),
        "token_id_changes_equal_count_pairs": _stats(
            [int(r[f"{name}_token_id_changes"]) for r in equal if r[f"{name}_token_id_changes"] is not None]
        ),
        "tokens_per_sequence": _stats([int(a["tokens"]) for a in audited]),
    }
    if audited:
        summary["reconstruction_audit"] = {
            "encoded_sequences": len(audited),
            "complete_coverage": sum(1 for a in audited if a["complete_coverage"]),
            "incomplete_coverage": sum(1 for a in audited if not a["complete_coverage"]),
            "with_unk_token": sum(1 for a in audited if a["unk_tokens"]),
            "with_ambiguous_base": sum(1 for a in audited if a["sequence_ambiguous_bases"]),
            "with_non_acgt_base": sum(1 for a in audited if a["sequence_non_acgt_bases"]),
            "with_terminal_fragment": sum(1 for a in audited if a["terminal_fragment_tokens"]),
            "with_interior_fragment": sum(1 for a in audited if a["interior_fragment_tokens"]),
            "special_tokens_total": sum(int(a["special_tokens"]) for a in audited),
            "max_nucleotides_per_token": max(int(a["max_width"]) for a in audited),
        }
    return summary


def transitions(records: Sequence[Mapping[str, Any]], first: str, second: str) -> dict[str, dict[str, int]]:
    """Cross-tabulation of each pair's category under ``first`` versus ``second`` (rows first, columns second)."""
    table = Counter((r[f"{first}_category"], r[f"{second}_category"]) for r in records)
    return {
        a: {b: table[(a, b)] for b in CATEGORIES if table[(a, b)]}
        for a in CATEGORIES
        if any(table[(a, b)] for b in CATEGORIES)
    }


def stage_zero_problems(summary: Mapping[str, Any], archived: Mapping[str, Any], label: str) -> list[str]:
    """Differences between a recomputed DNABERT-2 summary and the archived counts. Empty means exact."""
    problems = []
    for key in ARCHIVED_COUNT_KEYS:
        if summary[key] != archived[key]:
            problems.append(f"{label}.{key}: recomputed {summary[key]} differs from archived {archived[key]}")
    if summary["unavailable_pairs"]:
        problems.append(f"{label}: {summary['unavailable_pairs']} pairs unavailable under DNABERT-2")
    return problems


# --------------------------------------------------------------------------- prediction


@dataclass
class Cohort:
    names: np.ndarray[Any, Any]
    sequences: np.ndarray[Any, Any]
    labels: np.ndarray[Any, Any]
    partitions: np.ndarray[Any, Any]

    def index(self, partition: str) -> np.ndarray[Any, Any]:
        return np.flatnonzero(self.partitions == partition)


def load_cohort(path: Path) -> Cohort:
    rows = read_tsv(path)
    return Cohort(
        names=np.asarray([r["name"] for r in rows]),
        sequences=np.asarray([r["sequence"] for r in rows]),
        labels=np.asarray([int(r["label"]) for r in rows]),
        partitions=np.asarray([r["partition"] for r in rows]),
    )


def load_motif(path: Path) -> Any:
    """The archived CTCF motif definition: JASPAR MA0139.1, log-odds PSSM with 0.5 pseudocounts."""
    from .controlled_edits import MotifDefinition
    from .motif_scoring import load_jaspar_ctcf_motif, motif_pssm

    return MotifDefinition("CTCF", pssm=motif_pssm(load_jaspar_ctcf_motif(path=path)))


def method_features(
    cohort: Cohort, representation: np.ndarray[Any, Any], baseline: np.ndarray[Any, Any]
) -> dict[str, np.ndarray[Any, Any]]:
    """Feature matrices (all 1,536 rows) of the original residual-only and baseline-plus-residual procedures."""
    # The original pipeline fitted the float32 residual array as is and stacked it next to float64 baselines.
    return {
        "residual": np.asarray(representation, dtype=np.float32),
        "baseline_plus_residual": np.column_stack([baseline, representation]),
    }


def fit_method(
    features: np.ndarray[Any, Any], cohort: Cohort, seed: int = SEED_ORIGINAL_SCORER, grid: Sequence[float] = GRID
) -> dict[str, Any]:
    """The original ``select_regularization`` on train, selection on validation, test probabilities of the winner."""
    from threadpoolctl import threadpool_limits

    from .incremental_prediction import classifier_digest, select_regularization

    train, validation, test = (cohort.index(p) for p in ("train", "validation", "test"))
    with threadpool_limits(limits=1):
        model, selected_c, history = select_regularization(
            features[train], cohort.labels[train], features[validation], cohort.labels[validation], seed, tuple(grid)
        )
        probability = model.predict_proba(features[test])[:, 1]
        digest = classifier_digest(model)
    return {"c": selected_c, "history": history, "test_probability": probability, "classifier_sha256": digest}


def auroc_auprc(labels: np.ndarray[Any, Any], probability: np.ndarray[Any, Any]) -> tuple[float, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return float(roc_auc_score(labels, probability)), float(average_precision_score(labels, probability))


def block_bootstrap_auroc(
    labels: np.ndarray[Any, Any],
    probability: np.ndarray[Any, Any],
    clusters: np.ndarray[Any, Any],
    rng: np.random.Generator,
    draws: int,
) -> dict[str, Any]:
    """Percentile 95% interval of one classifier's held-out AUROC under genomic-block resampling."""
    from sklearn.metrics import roc_auc_score

    from .assay_stats import cluster_draws

    values = []
    for index in cluster_draws(clusters, rng, draws):
        if np.unique(labels[index]).size == 2:
            values.append(roc_auc_score(labels[index], probability[index]))
    if len(values) < max(2, draws // 2):
        raise TransferStop("too few valid two-class block bootstrap draws")
    low, high = np.quantile(values, [0.025, 0.975])
    return {"auroc_ci_low": float(low), "auroc_ci_high": float(high), "valid_draws": len(values)}


def replay_dnabert2(
    cohort: Cohort,
    residual: np.ndarray[Any, Any],
    baseline: np.ndarray[Any, Any],
    archived: Mapping[str, np.ndarray[Any, Any]],
    archived_names: Sequence[str],
) -> dict[str, Any]:
    """Refit the archived DNABERT-2 classifiers in memory and compare with the archived test predictions.

    ``archived`` maps method -> archived test probability, ordered as ``archived_names``. Reads no model. A replay
    AUROC outside ``AUROC_REPLAY_TOL`` of the archived predictions is reported as ``all_within_tolerance=False``.
    """
    test = cohort.index("test")
    names = [str(n) for n in cohort.names[test]]
    if sorted(names) != sorted(archived_names):
        raise TransferStop("archived prediction names differ from the cohort test partition")
    position = {n: i for i, n in enumerate(archived_names)}
    order = [position[n] for n in names]
    features = {
        "motif_position_composition": baseline,
        "residual": residual,
        "baseline_plus_residual": np.column_stack([baseline, residual]),
    }
    labels = cohort.labels[test]
    report: dict[str, Any] = {}
    for method, matrix in features.items():
        fit = fit_method(matrix, cohort)
        reference = np.asarray(archived[method])[order]
        auroc, auprc = auroc_auprc(labels, fit["test_probability"])
        reference_auroc, _ = auroc_auprc(labels, reference)
        difference = abs(auroc - reference_auroc)
        report[method] = {
            "replay_auroc": auroc,
            "archived_auroc": reference_auroc,
            "abs_auroc_difference": difference,
            "max_abs_probability_difference": float(np.max(np.abs(fit["test_probability"] - reference))),
            "selected_c": fit["c"],
            "classifier_sha256": fit["classifier_sha256"],
            "auprc": auprc,
        }
    report["all_within_tolerance"] = all(
        report[m]["abs_auroc_difference"] <= AUROC_REPLAY_TOL for m in features
    )
    return report


def representation_digest(array: np.ndarray[Any, Any]) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def frozen_example_indices(n: int, stride: int = FROZEN_EXAMPLE_STRIDE) -> list[int]:
    return list(range(0, n, stride))


def mean_pool(hidden: np.ndarray[Any, Any], mask: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Attention-mask mean over tokens: (batch, tokens, dim) and (batch, tokens) -> (batch, dim)."""
    weights = mask.astype(np.float64)[..., None]
    return np.asarray((hidden.astype(np.float64) * weights).sum(axis=1) / weights.sum(axis=1), dtype=np.float32)


def embed_sequences(
    forward: Callable[[Sequence[str]], tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]],
    sequences: Sequence[str],
    batch_size: int,
) -> np.ndarray[Any, Any]:
    """Mean-pooled final-layer representations in input order; ``forward`` returns (hidden, attention mask)."""
    pieces = []
    for start in range(0, len(sequences), batch_size):
        hidden, mask = forward(sequences[start : start + batch_size])
        if not np.isfinite(hidden).all():
            raise TransferStop(f"non-finite hidden states in the batch starting at row {start}")
        pieces.append(mean_pool(hidden, mask))
    result = np.concatenate(pieces)
    if not np.isfinite(result).all():
        raise TransferStop("non-finite pooled representation")
    return result


def paired_contrasts(
    labels: np.ndarray[Any, Any],
    probabilities: Mapping[str, np.ndarray[Any, Any]],
    clusters: np.ndarray[Any, Any],
    contrasts: Sequence[tuple[str, str]],
    stream_factory: Callable[[], np.random.Generator],
    draws: int,
) -> list[dict[str, Any]]:
    """Paired held-out AUROC differences with genomic-block bootstrap intervals; same draws for every contrast."""
    from .assay_stats import paired_auc_difference

    rows = []
    for first, second in contrasts:
        result = paired_auc_difference(
            labels, probabilities[first], probabilities[second], clusters=clusters, repetitions=draws,
            seed=stream_factory(),  # type: ignore[arg-type]  # a Generator is accepted by numpy.random.default_rng
        )
        rows.append({"first": first, "second": second, "resampling_unit": "genomic_block", **result})
    return rows


# --------------------------------------------------------------------------- inference lock


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil

        return bool(psutil.pid_exists(pid))
    except ImportError:
        pass
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_lock(path: Path) -> dict[str, Any]:
    """Lock content: JSON written by this package, or free text naming the owner (``pid`` digits are extracted)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"pid\D{0,3}(\d+)", text, re.IGNORECASE)
    return {"raw": text.strip()[:200], "pid": int(match.group(1)) if match else None}


def lock_is_stale(path: Path, *, now: float, stale_seconds: float = 6 * 3600) -> bool:
    """Stale only when older than ``stale_seconds`` AND the owner pid is known and no longer running."""
    try:
        age = now - path.stat().st_mtime
        owner = read_lock(path).get("pid")
    except OSError:
        return False
    return age > stale_seconds and isinstance(owner, int) and not _pid_alive(owner)


@contextmanager
def inference_lock(
    path: Path,
    package: str = PACKAGE,
    *,
    poll_seconds: float = 30.0,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = lambda message: print(message, flush=True),
) -> Iterator[dict[str, Any]]:
    """Exclusive heavy-inference lock: ``O_CREAT|O_EXCL`` on ``path``, polled every ``poll_seconds``.

    Yields ``{"waited_seconds": ...}``. The lock file is removed on exit, also on failure, but only if it is still
    the one this context created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{package}-{os.getpid()}-{clock():.6f}"
    payload = json.dumps({"package": package, "pid": os.getpid(), "token": token, "created_unix": clock()})
    waited_from = clock()
    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if lock_is_stale(path, now=clock()):
                owner = read_lock(path)
                log(f"removing stale inference lock of {owner}")
                try:
                    if read_lock(path) == owner:
                        path.unlink()
                except OSError:
                    pass
                continue
            log(f"inference lock held by {read_lock(path)}; polling in {poll_seconds:g} s")
            sleep(poll_seconds)
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
        break
    try:
        yield {"waited_seconds": clock() - waited_from}
    finally:
        try:
            if read_lock(path).get("token") == token:
                path.unlink()
        except OSError:
            pass


# --------------------------------------------------------------------------- model


def load_nt_model(design: contract.Design, hf_cache: Path | None = None) -> dict[str, Any]:
    """Load the pinned NT v2 100M masked-LM from the offline cache and validate the checkpoint loading.

    Requires an empty ``missing_keys``, ``unexpected_keys``, ``mismatched_keys`` and ``error_msgs``, the pinned
    revision, float32 weights, and the final-layer norm that ``hidden_states[-1]`` includes.
    """
    import torch
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

    from .modeling import (
        _patch_esm_config_defaults,
        _patch_remote_masked_lm_class,
        _patch_runtime_compat_methods,
        _patch_transformers_pruning_helper,
    )

    spec = design.data["inputs"]["models"]["nt_v2_100m"]
    name = repo_id_from_cache_dir(str(spec["cache_dir"]))
    revision = str(spec["revision"])
    kwargs: dict[str, Any] = {"revision": revision, "trust_remote_code": True, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    config = AutoConfig.from_pretrained(name, **kwargs)
    if getattr(config, "_commit_hash", None) != revision:
        raise TransferStop("resolved NT checkpoint does not match the frozen revision")
    _patch_esm_config_defaults(config)
    _patch_transformers_pruning_helper()
    _patch_remote_masked_lm_class(name, config, revision)
    model, info = AutoModelForMaskedLM.from_pretrained(name, config=config, output_loading_info=True, **kwargs)
    info = {key: sorted(value) if isinstance(value, set) else list(value) for key, value in info.items()}
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise TransferStop(f"NT checkpoint loading reported {key}: {info[key][:5]}")
    _patch_runtime_compat_methods(model)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    dtypes = {str(p.dtype) for p in model.parameters()}
    if dtypes != {"torch.float32"}:
        raise TransferStop(f"NT parameters are not float32: {sorted(dtypes)}")
    if not hasattr(model, "esm") or not hasattr(model.esm.encoder, "emb_layer_norm_after"):
        raise TransferStop("NT encoder lacks the final emb_layer_norm_after that hidden_states[-1] includes")
    layers = int(config.num_hidden_layers)
    limit = int(config.max_position_embeddings) - 2

    def forward(sequences: Sequence[str]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        encoded = tokenizer(list(sequences), return_tensors="pt", padding=True, truncation=False)
        if encoded["input_ids"].shape[1] > limit:
            raise TransferStop(f"{encoded['input_ids'].shape[1]} tokens exceed the NT context {limit}")
        with torch.no_grad():
            output = model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                output_hidden_states=True,
                return_dict=True,
            )
        hidden_states = output.hidden_states
        if len(hidden_states) != layers + 1:
            raise TransferStop(f"expected {layers + 1} hidden states, got {len(hidden_states)}")
        return hidden_states[-1].detach().numpy(), encoded["attention_mask"].numpy()

    return {
        "forward": forward,
        "tokenizer": tokenizer,
        "loading_info": info,
        "model_name": name,
        "revision": revision,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "hidden_size": int(config.hidden_size),
        "layers": layers,
    }


def load_tokenizers(design: contract.Design) -> tuple[Any, Any]:
    """The pinned DNABERT-2 and NT tokenizers from the offline cache (no model weights)."""
    from transformers import AutoTokenizer

    models = design.data["inputs"]["models"]
    loaded = []
    for key in ("dnabert2", "nt_v2_100m"):
        spec = models[key]
        loaded.append(
            AutoTokenizer.from_pretrained(
                repo_id_from_cache_dir(str(spec["cache_dir"])),
                revision=str(spec["revision"]),
                trust_remote_code=True,
                local_files_only=True,
            )
        )
    return loaded[0], loaded[1]


# --------------------------------------------------------------------------- outputs


def write_new(path: Path, text: str) -> str:
    """Write a new file (never overwriting) and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def csv_text(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], delimiter: str = ",") -> str:
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n", delimiter=delimiter)
    writer.writeheader()
    for row in rows:
        writer.writerow({c: ("" if row.get(c) is None else jsonable(row.get(c))) for c in columns})
    return buffer.getvalue()


PAIR_COLUMNS = [
    "population", "row", "sequence_id", "task", "start", "end", "nucleotides",
    *[
        f"{tok}_{key}"
        for tok in ("dnabert2", "nt")
        for key in (
            "category", "reason", "n_clean", "n_corrupted", "edit_width_clean", "edit_width_corrupted",
            "mismatch_indices", "edit_local_mismatch", "mismatch_outside_edit", "token_id_changes",
        )
    ],
]


def transition_rows(per_population: Mapping[str, Mapping[str, Mapping[str, int]]]) -> list[dict[str, Any]]:
    return [
        {"population": population, "dnabert2_category": a, "nt_category": b, "pairs": n}
        for population, table in per_population.items()
        for a, columns in table.items()
        for b, n in columns.items()
    ]


def summary_markdown(results: Mapping[str, Any]) -> str:
    """Plain restatement of the computed numbers; no values are typed in by hand."""
    lines = ["# Package C: second tokenizer and checkpoint", "", f"Status: {results['status']}", ""]
    lines.append("## Tokenizer correspondence (pairs; populations are never pooled)")
    lines += ["", "| population | tokenizer | pairs | unavailable | unequal count | equal count, interval mismatch | strict |",
              "|---|---|---|---|---|---|---|"]
    for population, block in results["tokenizer"]["populations"].items():
        for tok in ("dnabert2", "nt"):
            s = block[tok]
            lines.append(
                f"| {population} | {tok} | {s['pairs']} | {s['unavailable_pairs']} | {s['unequal_token_count']} | "
                f"{s['interval_mismatch_any_index']} | {s['strict_equal_intervals']} |"
            )
    lines += ["", "Declared expectation: " + results["tokenizer"]["declared_expectation"], ""]
    prediction = results["prediction"]
    lines.append("## Prediction transfer")
    if prediction["status"] != "run":
        lines += ["", f"Not run: {prediction['reason']}", ""]
        return "\n".join(lines) + "\n"
    lines += ["", "| classifier | test AUROC | 95% block interval | test AUPRC | selected C |", "|---|---|---|---|---|"]
    for row in prediction["metrics"]:
        lines.append(
            f"| {row['classifier']} | {row['auroc']:.6f} | [{row['auroc_ci_low']:.6f}, {row['auroc_ci_high']:.6f}] | "
            f"{row['auprc']:.6f} | {row['c']} |"
        )
    lines += ["", "| contrast | AUROC difference | 95% block interval |", "|---|---|---|"]
    for row in prediction["paired_comparisons"]:
        lines.append(
            f"| {row['first']} minus {row['second']} | {row['difference']:.6f} | "
            f"[{row['ci_low']:.6f}, {row['ci_high']:.6f}] |"
        )
    lines += ["", "Estimation only: unadjusted intervals, no hypothesis test, no significance claim.", ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- orchestration


def make_encoders(dnabert2_tokenizer: Any, nt_tokenizer: Any) -> dict[str, Callable[[str], Encoded]]:
    from .assay_alignment import exact_offsets

    return {
        "dnabert2": lambda sequence: encode_dnabert2(dnabert2_tokenizer, sequence, exact_offsets),
        "nt": lambda sequence: encode_nt(nt_tokenizer, sequence),
    }


def _rss_mb() -> float | None:
    try:
        import psutil

        info = psutil.Process().memory_info()
        return float(getattr(info, "peak_wset", info.rss)) / 2**20
    except Exception:  # noqa: BLE001 - metadata only
        return None


def tokenizer_stage(
    root: Path,
    design: contract.Design,
    out_dir: Path,
    encoders: Mapping[str, Callable[[str], Encoded]],
    files: dict[str, str],
) -> dict[str, Any]:
    """Stage zero (reproduce archived DNABERT-2 counts) and the NT comparison. Writes outputs only after stage zero."""
    historical = json.loads((root / HISTORICAL_PATH).read_text(encoding="utf-8"))["results"]
    expected_rows = design.data["memberships"]["correspondence"]
    all_records: list[dict[str, Any]] = []
    populations: dict[str, Any] = {}
    problems: list[str] = []
    for population, relative in POPULATION_SOURCES.items():
        rows = read_tsv(root / relative)
        if len(rows) != expected_rows[population]["pairs_in_file"]:
            raise TransferStop(f"{population}: {len(rows)} pairs differ from the frozen {expected_rows[population]['pairs_in_file']}")
        records = compare_population(rows, population, encoders)
        dn, nt = summarize_tokenizer(records, "dnabert2"), summarize_tokenizer(records, "nt")
        problems += stage_zero_problems(dn, historical[population], population)
        populations[population] = {
            "source": relative,
            "dnabert2": dn,
            "nt": nt,
            "transitions_dnabert2_to_nt": transitions(records, "dnabert2", "nt"),
        }
        all_records += records
    if problems:
        raise TransferStop("stage zero: archived DNABERT-2 counts not reproduced exactly: " + "; ".join(problems))
    spec = design.data["packages"]["transfer"]["estimands"]["tokenizer_correspondence"]
    tokenizer_result = {
        "stage_zero": {"exact": True, "archived_source": HISTORICAL_PATH, "keys": list(ARCHIVED_COUNT_KEYS)},
        "populations": populations,
        "declared_expectation": spec["expectation"],
        "held_out_policy": spec["held_out"],
        "interval_definition": (
            "half-open nucleotide intervals; special tokens have zero-width intervals and are compared too; edit tokens "
            "are the clean-sequence tokens of nonzero width overlapping the edit span"
        ),
        "nt_interval_source": "reconstructed from emitted tokens (the slow NT tokenizer has no offset mapping)",
    }
    files["tokenizer_pairs.csv"] = write_new(out_dir / "tokenizer_pairs.csv", csv_text(all_records, PAIR_COLUMNS))
    files["tokenizer_transitions.csv"] = write_new(
        out_dir / "tokenizer_transitions.csv",
        csv_text(
            transition_rows({p: b["transitions_dnabert2_to_nt"] for p, b in populations.items()}),
            ["population", "dnabert2_category", "nt_category", "pairs"],
        ),
    )
    files["tokenizer_summary.json"] = write_new(out_dir / "tokenizer_summary.json", dumps(tokenizer_result))
    return tokenizer_result


def read_archived_predictions(path: Path) -> tuple[list[str], dict[str, np.ndarray[Any, Any]], np.ndarray[Any, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    methods = ("motif_position_composition", "residual", "baseline_plus_residual")
    return (
        [r["name"] for r in rows],
        {m: np.asarray([float(r[m]) for r in rows]) for m in methods},
        np.asarray([int(r["label"]) for r in rows]),
    )


def prediction_stage(
    root: Path,
    design: contract.Design,
    out_dir: Path,
    tmp_dir: Path,
    encoders: Mapping[str, Callable[[str], Encoded]],
    model_loader: Callable[[], dict[str, Any]],
    lock_path: Path | None,
    files: dict[str, str],
    metadata: dict[str, Any],
    draws: int,
) -> dict[str, Any]:
    """Replay the archived DNABERT-2 classifiers, extract NT representations, fit and compare. Raises TransferStop."""
    started = time.perf_counter()
    ctcf = root / CTCF_DIR
    cohort = load_cohort(ctcf / "ctcf_case_control.tsv")
    archive = np.load(ctcf / "ctcf_fresh_residuals.npz", allow_pickle=True)
    dn_residual = np.asarray(archive["residual"], dtype=np.float32)
    if [str(n) for n in archive["names"]] != [str(n) for n in cohort.names]:
        raise TransferStop("archived residual cache and cohort table disagree on example order")
    motif = load_motif(root / JASPAR_PATH)
    from .incremental_prediction import baseline_features

    baseline = baseline_features(cohort.sequences, cohort.names, motif)
    archived_names, archived, archived_labels = read_archived_predictions(ctcf / "ctcf_accessible_peak_overlap_predictions.csv")
    replay = replay_dnabert2(cohort, dn_residual, baseline, archived, archived_names)
    files["replay_dnabert2.json"] = write_new(out_dir / "replay_dnabert2.json", dumps(replay))
    metadata["timings_seconds"]["replay"] = time.perf_counter() - started
    if not replay["all_within_tolerance"]:
        raise TransferStop("archived DNABERT-2 classifiers do not replay within the frozen AUROC tolerance")
    test = cohort.index("test")
    labels = cohort.labels[test]
    names_test = [str(n) for n in cohort.names[test]]
    position = {n: i for i, n in enumerate(archived_names)}
    order = [position[n] for n in names_test]
    if not np.array_equal(archived_labels[order], labels):
        raise TransferStop("archived prediction labels differ from the cohort")

    # NT inference: heavy, serialized by the lock.
    sequences = [str(s) for s in cohort.sequences]
    nt_encoder = encoders["nt"]
    from contextlib import nullcontext

    lock = inference_lock(lock_path) if lock_path is not None else nullcontext({"waited_seconds": 0.0})
    with lock as lock_info:
        metadata["lock_wait_seconds"] = lock_info["waited_seconds"]
        run_started = time.perf_counter()
        try:
            model = model_loader()
        except TransferStop:
            raise
        except Exception as error:
            raise TransferStop(f"model_load_failure: {type(error).__name__}: {error}") from error
        metadata["timings_seconds"]["model_load"] = time.perf_counter() - run_started
        cohort_audit = [nt_encoder(s) for s in sequences]
        incomplete = [i for i, e in enumerate(cohort_audit) if e.intervals is None]
        if incomplete:
            raise TransferStop(
                f"NT nucleotide coverage is incomplete for {len(incomplete)} of {len(sequences)} cohort rows "
                f"(first {incomplete[:5]}); no silent truncation or imputation"
            )
        forward = model["forward"]
        embed_started = time.perf_counter()
        representation = embed_sequences(forward, sequences, EMBED_BATCH_SIZE)
        metadata["timings_seconds"]["embed_batched"] = time.perf_counter() - embed_started
        if representation.shape != (len(sequences), model["hidden_size"]):
            raise TransferStop(f"unexpected representation shape {representation.shape}")
        frozen = frozen_example_indices(len(sequences))
        sub = [sequences[i] for i in frozen]
        singleton_started = time.perf_counter()
        singleton = embed_sequences(forward, sub, 1)
        regrouped = embed_sequences(forward, sub, len(sub))
        metadata["timings_seconds"]["singleton_and_regrouped_check"] = time.perf_counter() - singleton_started
    batched_rows = representation[frozen]
    check: dict[str, Any] = {
        "frozen_example_rows": frozen,
        "rule": f"every {FROZEN_EXAMPLE_STRIDE}th row of the archived cohort order, fixed before any representation existed",
        "batch_size_main": EMBED_BATCH_SIZE,
        "max_abs_singleton_vs_batched": float(np.max(np.abs(singleton - batched_rows))),
        "max_abs_regrouped_vs_batched": float(np.max(np.abs(regrouped - batched_rows))),
        "mean_abs_singleton_vs_batched": float(np.mean(np.abs(singleton - batched_rows))),
        "hard_ceiling_abs": SINGLETON_BATCHED_CEILING,
        "padding_in_main_batches": bool(len({len(e.ids) for e in cohort_audit}) > 1),
        "token_counts": _stats([len(e.ids) for e in cohort_audit]),
    }
    check["within_ceiling"] = bool(
        max(check["max_abs_singleton_vs_batched"], check["max_abs_regrouped_vs_batched"]) <= SINGLETON_BATCHED_CEILING
    )
    files["singleton_vs_batched.json"] = write_new(out_dir / "singleton_vs_batched.json", dumps(check))
    digest = representation_digest(representation)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp_dir / "nt_hidden_last_meanpool.npz", representation=representation, names=cohort.names)
    audit = {
        "rows": len(sequences),
        "dimension": int(representation.shape[1]),
        "representation_sha256_float32": digest,
        "all_finite": True,
        "tokens": _stats([len(e.ids) for e in cohort_audit]),
        "reconstruction_complete_rows": len(sequences) - len(incomplete),
        "reconstruction_audit_totals": {
            key: sum(int(e.audit[key]) for e in cohort_audit)
            for key in ("special_tokens", "unk_tokens", "ambiguous_tokens", "fragment_tokens", "terminal_fragment_tokens")
        },
        "model_name": model["model_name"],
        "revision": model["revision"],
        "loading_info": model["loading_info"],
        "parameters": model["parameters"],
        "layers": model["layers"],
        "hidden_state_used": "outputs.hidden_states[-1] (includes emb_layer_norm_after), mean over attention_mask tokens",
        "precision": "float32, gradients disabled",
    }
    files["representation_audit.json"] = write_new(out_dir / "representation_audit.json", dumps(audit))
    if not check["within_ceiling"]:
        raise TransferStop(
            "singleton vs batched representations differ by more than the frozen ceiling "
            f"({check['max_abs_singleton_vs_batched']:.3e}, {check['max_abs_regrouped_vs_batched']:.3e} > {SINGLETON_BATCHED_CEILING})"
        )

    # Fits: original procedure, train only, selection on validation.
    fit_started = time.perf_counter()
    features = method_features(cohort, representation, baseline)
    fits = {name: fit_method(matrix, cohort) for name, matrix in features.items()}
    again = {name: fit_method(matrix, cohort) for name, matrix in features.items()}
    deterministic = all(
        fits[n]["classifier_sha256"] == again[n]["classifier_sha256"]
        and np.array_equal(fits[n]["test_probability"], again[n]["test_probability"])
        for n in fits
    )
    if not deterministic:
        raise TransferStop("repeated classifier fits are not identical")
    probabilities: dict[str, np.ndarray[Any, Any]] = {
        "nt_residual": fits["residual"]["test_probability"],
        "nt_baseline_plus_residual": fits["baseline_plus_residual"]["test_probability"],
        "motif_position_composition": archived["motif_position_composition"][order],
        "dnabert2_residual": archived["residual"][order],
        "dnabert2_baseline_plus_residual": archived["baseline_plus_residual"][order],
    }
    if not all(np.isfinite(p).all() for p in probabilities.values()):
        raise TransferStop("non-finite test probabilities")
    from .assay_stats import genomic_clusters

    clusters = genomic_clusters(names_test, cohort.sequences[test][:, None])
    stream_factory = lambda: contract.stream(design, PACKAGE, "block_bootstrap")
    selection_source = {"nt_residual": fits["residual"], "nt_baseline_plus_residual": fits["baseline_plus_residual"]}
    metrics = []
    for name, probability in probabilities.items():
        auroc, auprc = auroc_auprc(labels, probability)
        interval = block_bootstrap_auroc(labels, probability, clusters, stream_factory(), draws)
        row: dict[str, Any] = {"classifier": name, "auroc": auroc, "auprc": auprc, **interval}
        if name in selection_source:
            row["c"] = selection_source[name]["c"]
            row["validation_auroc"] = max(h["validation_auroc"] for h in selection_source[name]["history"])
            row["source"] = "fitted_in_this_package"
        else:
            row["c"] = None
            row["validation_auroc"] = None
            row["source"] = "archived_test_predictions_unchanged"
        row["test_examples"] = len(labels)
        metrics.append(row)
    contrasts = [
        ("nt_residual", "motif_position_composition"),
        ("nt_baseline_plus_residual", "motif_position_composition"),
        ("nt_residual", "dnabert2_residual"),
        ("nt_baseline_plus_residual", "dnabert2_baseline_plus_residual"),
    ]
    comparisons = paired_contrasts(labels, probabilities, clusters, contrasts, stream_factory, draws)
    metadata["timings_seconds"]["fit_and_inference_statistics"] = time.perf_counter() - fit_started
    predictions = [
        {"name": names_test[i], "label": int(labels[i]), **{k: float(v[i]) for k, v in probabilities.items()}}
        for i in range(len(labels))
    ]
    files["prediction_test_predictions.csv"] = write_new(
        out_dir / "prediction_test_predictions.csv", csv_text(predictions, ["name", "label", *probabilities])
    )
    files["prediction_metrics.csv"] = write_new(
        out_dir / "prediction_metrics.csv",
        csv_text(metrics, ["classifier", "source", "test_examples", "auroc", "auprc", "auroc_ci_low", "auroc_ci_high",
                           "valid_draws", "c", "validation_auroc"]),
    )
    files["prediction_paired_comparisons.csv"] = write_new(
        out_dir / "prediction_paired_comparisons.csv",
        csv_text(comparisons, ["first", "second", "resampling_unit", "difference", "ci_low", "ci_high", "valid_draws",
                               "clusters", "estimand"]),
    )
    selection = {
        name: {"c": fit["c"], "validation_scores": fit["history"], "classifier_sha256": fit["classifier_sha256"]}
        for name, fit in selection_source.items()
    }
    selection["fit_repeat_identical"] = {"value": deterministic}  # type: ignore[dict-item]
    files["prediction_selection.json"] = write_new(out_dir / "prediction_selection.json", dumps(selection))
    return {
        "status": "run",
        "metrics": metrics,
        "paired_comparisons": comparisons,
        "selection": selection,
        "replay_dnabert2": replay,
        "singleton_vs_batched": check,
        "representation": audit,
        "blocks": int(np.unique(clusters).size),
        "bootstrap_draws": draws,
        "interval": design.data["packages"]["transfer"]["estimands"]["prediction_transfer"]["interval"],
        "claim_boundary": design.data["packages"]["transfer"]["claim_boundary"],
        "multiplicity": design.data["packages"]["transfer"]["multiplicity"]["note"],
    }


def run_package(
    root: Path,
    design: contract.Design,
    out_dir: Path,
    tmp_dir: Path,
    *,
    encoder_factory: Callable[[], Mapping[str, Callable[[str], Encoded]]],
    model_loader: Callable[[], dict[str, Any]],
    lock_path: Path | None,
    draws: int | None = None,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Run both analyses. Returns (results, output file digests, run metadata).

    Stage zero failing raises ``TransferStop`` before any output exists. Once the tokenizer comparison is written,
    a failure of the prediction stage is recorded as ``prediction: not_run`` and the tokenizer outputs are kept.
    """
    draws = int(design.data["protocol"]["bootstrap_draws"]) if draws is None else draws
    files: dict[str, str] = {}
    metadata: dict[str, Any] = {"timings_seconds": {}}
    started = time.perf_counter()
    encoders = encoder_factory()
    metadata["timings_seconds"]["tokenizer_load"] = time.perf_counter() - started
    stage = time.perf_counter()
    tokenizer_result = tokenizer_stage(root, design, out_dir, encoders, files)
    metadata["timings_seconds"]["tokenizer_comparison"] = time.perf_counter() - stage
    prediction: dict[str, Any]
    try:
        prediction = prediction_stage(root, design, out_dir, tmp_dir, encoders, model_loader, lock_path, files, metadata, draws)
    except TransferStop as stop:
        prediction = {"status": "not_run", "reason": str(stop)}
    except Exception as error:  # noqa: BLE001 - recorded, the tokenizer comparison is retained
        prediction = {"status": "not_run", "reason": f"unexpected {type(error).__name__}: {error}"}
    results = {
        "package": PACKAGE,
        "design_sha256": design.sha256,
        "seed": design.seed,
        "status": "complete" if prediction["status"] == "run" else "tokenizer_only",
        "evidence_class": design.data["packages"]["transfer"]["evidence_class"],
        "claim_boundary": design.data["packages"]["transfer"]["claim_boundary"],
        "tokenizer": tokenizer_result,
        "prediction": prediction,
    }
    files["results.json"] = write_new(out_dir / "results.json", dumps(results))
    files["summary.md"] = write_new(out_dir / "summary.md", summary_markdown(results))
    metadata["peak_memory_mb"] = _rss_mb()
    metadata["total_seconds"] = time.perf_counter() - started
    return results, files, metadata


# --------------------------------------------------------------------------- synthetic smoke fixtures


def _fake_dnabert2(sequence: str) -> Encoded:
    """Content-dependent toy tokenizer: a token ends after every ``GC``; one zero-width ``[CLS]`` and ``[SEP]``."""
    intervals = [(0, 0)]
    ids = [1]
    previous = 0
    for position in range(1, len(sequence)):
        if sequence[position - 1 : position + 1] == "GC":
            intervals.append((previous, position + 1))
            ids.append(10 + hash_text(sequence[previous : position + 1]) % 500)
            previous = position + 1
    if previous < len(sequence):
        intervals.append((previous, len(sequence)))
        ids.append(10 + hash_text(sequence[previous:]) % 500)
    intervals.append((len(sequence), len(sequence)))
    ids.append(2)
    return Encoded(ids=ids, intervals=intervals)


def hash_text(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def _fake_nt(sequence: str) -> Encoded:
    """Toy NT tokenizer: ``<cls>``, 6-mers, single-base terminal fragments, ``N`` and ``<unk>`` as the real one does."""
    tokens = ["<cls>"]
    cursor = 0
    while cursor < len(sequence):
        chunk = sequence[cursor : cursor + NT_KMER]
        if len(chunk) == NT_KMER and set(chunk) <= set("ACGT"):
            tokens.append(chunk)
            cursor += NT_KMER
        else:
            base = sequence[cursor]
            tokens.append(base if base in NT_NUCLEOTIDES else "<unk>")
            cursor += 1
    result = nt_reconstruct(sequence, tokens, frozenset({"<cls>", "<unk>", "<pad>"}))
    result.ids = [3 if t == "<cls>" else 10 + hash_text(t) % 4000 for t in tokens]
    return result


def fake_encoders() -> dict[str, Callable[[str], Encoded]]:
    return {"dnabert2": _fake_dnabert2, "nt": _fake_nt}


def fake_model_loader(hidden_size: int = 8) -> Callable[[], dict[str, Any]]:
    """A deterministic stand-in with the real loader's interface: token id -> fixed vector, padded batches."""
    table = np.random.default_rng(0).normal(size=(4200, hidden_size)).astype(np.float32)

    def forward(sequences: Sequence[str]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        encoded = [_fake_nt(s).ids for s in sequences]
        width = max(len(ids) for ids in encoded)
        hidden = np.zeros((len(encoded), width, hidden_size), dtype=np.float32)
        mask = np.zeros((len(encoded), width), dtype=np.int64)
        for row, ids in enumerate(encoded):
            hidden[row, : len(ids)] = table[ids]
            mask[row, : len(ids)] = 1
        return hidden, mask

    def load() -> dict[str, Any]:
        return {
            "forward": forward, "tokenizer": None, "loading_info": {"missing_keys": []}, "model_name": "synthetic",
            "revision": "synthetic", "parameters": 0, "hidden_size": hidden_size, "layers": 1,
        }

    return load


def build_smoke_root(dest: Path, jaspar_source: Path, design: contract.Design) -> contract.Design:
    """Write a tiny synthetic tree with the archived layout and return a design whose counts match it."""
    import copy

    rng = np.random.default_rng(20261223)
    bases = np.asarray(list("ACGT"))

    def random_sequence(length: int) -> str:
        return "".join(bases[rng.integers(0, 4, size=length)])

    populations = {"promoter_tata_all_pairs": 9, "splice_donor_all_pairs": 12, "promoter_tata_heldout_pairs": 4}
    historical: dict[str, Any] = {"results": {}}
    data = copy.deepcopy(design.data)
    for population, count in populations.items():
        rows = []
        for i in range(count):
            clean = random_sequence(60 + (i % 2))
            start = int(rng.integers(3, 30))
            swap = "GC" if i % 3 == 0 else "".join("A" if b != "A" else "C" for b in clean[start : start + 2])
            corrupted = clean[:start] + swap + clean[start + 2 :]
            rows.append({"sequence_id": f"s{i}", "task": population, "clean_sequence": clean, "corrupted_sequence": corrupted,
                         "motif_name": "m", "start": str(start), "end": str(start + 2), "clean_subsequence": "", "corrupted_subsequence": "", "strategy": "t"})
        path = dest / POPULATION_SOURCES[population]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(csv_text(rows, list(rows[0]), "\t"), encoding="utf-8", newline="\n")
        records = compare_population(rows, population, {"dnabert2": _fake_dnabert2})
        summary = summarize_tokenizer(records, "dnabert2")
        historical["results"][population] = {k: summary[k] for k in ARCHIVED_COUNT_KEYS}
        data["memberships"]["correspondence"][population]["pairs_in_file"] = count
    hist_path = dest / HISTORICAL_PATH
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(historical), encoding="utf-8")
    motif_path = dest / JASPAR_PATH
    motif_path.parent.mkdir(parents=True, exist_ok=True)
    motif_path.write_bytes(jaspar_source.read_bytes())
    plan = [("train", [1, 2, 3, 4, 5, 6], 48), ("validation", [18, 19], 24), ("test", [20, 21], 24)]
    cohort_rows = []
    residual = []
    for partition, chromosomes, count in plan:
        for i in range(count):
            label = i % 2
            chrom = chromosomes[i % len(chromosomes)]
            start = 5_000_000 * (i // len(chromosomes)) + 1000 * i
            sequence = random_sequence(61 if i % 3 == 0 else 60)
            cohort_rows.append({"name": f"chr{chrom}:{start}-{start + len(sequence)}", "sequence": sequence, "label": label,
                                "partition": partition})
            residual.append(rng.normal(size=6) + label * 0.8)
    ctcf = dest / CTCF_DIR
    ctcf.mkdir(parents=True, exist_ok=True)
    (ctcf / "ctcf_case_control.tsv").write_text(
        csv_text(cohort_rows, ["name", "sequence", "label", "partition"], "\t"), encoding="utf-8", newline="\n")
    residual_array = np.asarray(residual, dtype=np.float32)
    np.savez(ctcf / "ctcf_fresh_residuals.npz", residual=residual_array, names=np.asarray([r["name"] for r in cohort_rows], dtype=object))
    cohort = load_cohort(ctcf / "ctcf_case_control.tsv")
    baseline = _smoke_baseline(dest, cohort)
    test = cohort.index("test")
    columns: dict[str, Any] = {"name": [str(n) for n in cohort.names[test]], "label": cohort.labels[test]}
    for method, matrix in {
        "motif_position_composition": baseline,
        "residual": residual_array,
        "baseline_plus_residual": np.column_stack([baseline, residual_array]),
    }.items():
        columns[method] = fit_method(matrix, cohort)["test_probability"]
    lines = ["name,label,gc,motif_position_composition,residual,baseline_plus_residual,kmer"]
    for i in range(len(test)):
        lines.append(
            f"{columns['name'][i]},{columns['label'][i]},0.5,{float(columns['motif_position_composition'][i])!r},"
            f"{float(columns['residual'][i])!r},{float(columns['baseline_plus_residual'][i])!r},0.5"
        )
    (ctcf / "ctcf_accessible_peak_overlap_predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return contract.Design(raw=design.raw, sha256=design.sha256, data=data)


def _smoke_baseline(root: Path, cohort: Cohort) -> np.ndarray[Any, Any]:
    from .incremental_prediction import baseline_features

    return np.asarray(baseline_features(cohort.sequences, cohort.names, load_motif(root / JASPAR_PATH)))


def run_smoke(
    work: Path, design: contract.Design, jaspar_source: Path, *, lock_path: Path | None = None, draws: int = 200
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Whole pipeline on a synthetic tree with toy tokenizers and a toy model; needs no checkpoint and no gate."""
    smoke_design = build_smoke_root(work / "root", jaspar_source, design)
    return run_package(
        work / "root", smoke_design, work / "out", work / "tmp",
        encoder_factory=fake_encoders, model_loader=fake_model_loader(), lock_path=lock_path, draws=draws,
    )

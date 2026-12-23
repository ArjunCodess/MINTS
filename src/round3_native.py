"""Round 3 package B: native endpoint noise floor and responsiveness.

The frozen recipe lives in ``paper/round3/design.json`` (``packages.native``). This module holds
every computation of the package so that the runner ``tools/run_round3_native.py`` only handles
the execution gate, the inference lock, receipts and file output.

Per mapped query (all 438 queries of the 61 archived cases) the input is the archived reference
sequence with the query position masked, exactly as in the archive. The following quantities are
Jensen-Shannon divergences (nats, float64) between the masked-position next-token distributions:

* ``repeat``: two independent forward passes of the unperturbed masked input;
* ``identity_0_0`` and ``identity_5_8``: an unhooked pass against a pass whose hook replays the
  pass's own cached head output (the archived identity control uses head 0/0);
* ``weak`` and ``strong``: the unperturbed pass against the same input with the nearest 2 or the
  nearest 8 non-special context tokens on each side of the query replaced by the mask token;
* ``variant_replay`` and ``sham_replay``: reference against alternate or sham masked inputs,
  replayed from the archive within the frozen tolerance rule.

Everything here is estimation. Nothing in this module tests a hypothesis, and a response to
context disruption says nothing about CTCF binding or single-nucleotide sensitivity.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import numpy as np

from .round3_contract import Round3Error

PACKAGE = "native"
IDENTITY_HEADS: tuple[tuple[int, int], ...] = ((0, 0), (5, 8))
ABLATION_STRENGTHS: Mapping[str, int] = {"weak": 2, "strong": 8}
EXPECTED_CASES = 61
EXPECTED_CLUSTERS = 60
EXPECTED_QUERIES = 438
REPLAY_ABS = 1e-6
REPLAY_REL = 1e-3
WEAK_CHECK_BELOW = 1e-5
JS_RECOMPUTE_ABS = 1e-12
LOGIT_TOLERANCE = 2e-4
RATIO_DENOMINATOR_MIN = 1e-12
BOOTSTRAP_DRAWS = 10000
INTERVAL_PERCENTILES = (2.5, 97.5)
TIMING_SEQUENCES = 16
TIMING_LENGTH = 204
TIMING_TRIGGER_HOURS = 3.0
TIMING_FORWARDS_PER_QUERY = 7
MASK_ROLES = ("repeat", "identity_0_0", "identity_5_8", "weak", "strong")


class ReplayError(Round3Error):
    """The archived divergences were not reproduced within the frozen rule."""


# --------------------------------------------------------------------------- Jensen-Shannon


def js_independent(first: Sequence[float] | np.ndarray, second: Sequence[float] | np.ndarray) -> float:
    """Jensen-Shannon divergence in nats from two logit vectors, written independently of the archive code.

    NumPy float64, max-shifted softmax and explicit mixture, as opposed to the torch ``log_softmax`` and
    ``logaddexp`` route of ``src.variant_assay.js_divergence``.
    """
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("finite same-vocabulary logit vectors required")

    def softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    p, q = softmax(a), softmax(b)
    m = 0.5 * (p + q)

    def kl(x: np.ndarray) -> float:
        keep = x > 0
        return float(np.sum(x[keep] * (np.log(x[keep]) - np.log(m[keep]))))

    return max(0.5 * kl(p) + 0.5 * kl(q), 0.0)


def replay_ratio(replayed: float, archived: float) -> float:
    """``|replay - archived| / (1e-6 + 1e-3 * archived)``: the frozen rule passes iff this is at most 1."""
    return abs(replayed - archived) / (REPLAY_ABS + REPLAY_REL * archived)


def safe_ratio(numerator: float, denominator: float) -> float | None:
    """Ratio that refuses a near-zero denominator (below 1e-12) instead of dividing."""
    if not math.isfinite(denominator) or abs(denominator) < RATIO_DENOMINATOR_MIN:
        return None
    return numerator / denominator


# --------------------------------------------------------------------------- ablation


def ablation_positions(
    ids: Sequence[int], query_index: int, tokens_each_side: int, special_ids: Iterable[int]
) -> dict[str, Any]:
    """Positions of the nearest ``tokens_each_side`` non-special context tokens on each side of the query.

    Special tokens (including the mask token, hence the already masked query) are skipped, never selected and
    never counted. Selection stops at the sequence ends: ``clipped_*`` is the shortfall against the request.
    """
    if tokens_each_side < 1:
        raise ValueError("tokens_each_side must be positive")
    if not 0 <= query_index < len(ids):
        raise ValueError("query position outside the sequence")
    specials = {int(s) for s in special_ids}

    def side(step: int) -> list[int]:
        chosen: list[int] = []
        position = query_index + step
        while 0 <= position < len(ids) and len(chosen) < tokens_each_side:
            if int(ids[position]) not in specials:
                chosen.append(position)
            position += step
        return chosen

    left = sorted(side(-1))
    right = sorted(side(1))
    return {
        "left": left,
        "right": right,
        "masked": len(left) + len(right),
        "requested": 2 * tokens_each_side,
        "clipped_left": tokens_each_side - len(left),
        "clipped_right": tokens_each_side - len(right),
    }


def apply_ablation(ids: Sequence[int], positions: Mapping[str, Any], mask_id: int) -> list[int]:
    """Replace the token id at every selected position by ``mask_id``; positions and length are preserved."""
    out = [int(x) for x in ids]
    for position in [*positions["left"], *positions["right"]]:
        out[position] = int(mask_id)
    return out


# --------------------------------------------------------------------------- aggregation and intervals


def case_values(values: np.ndarray, case_index: np.ndarray, widths: np.ndarray, n_cases: int) -> np.ndarray:
    """Width-weighted mean over each case's queries."""
    out = np.full(n_cases, np.nan)
    for case in range(n_cases):
        mask = case_index == case
        if not mask.any():
            raise ValueError(f"case {case} has no queries")
        out[case] = np.average(values[mask], weights=widths[mask])
    return out


def cluster_values(values: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the case values in each cluster; clusters in ascending id."""
    ids = np.unique(clusters)
    return ids, np.array([values[clusters == c].mean() for c in ids])


def bootstrap_indices(rng: np.random.Generator, n_clusters: int, draws: int = BOOTSTRAP_DRAWS) -> np.ndarray:
    """The single resample array of the frozen recipe: ``rng.integers(0, n, size=(draws, n))``."""
    return rng.integers(0, n_clusters, size=(draws, n_clusters))


def interval(values: np.ndarray, idx: np.ndarray) -> dict[str, float]:
    """Observed equal-cluster mean and the two-sided 95% percentile interval of the resampled means."""
    draws = values[idx].mean(axis=1)
    low, high = np.percentile(draws, INTERVAL_PERCENTILES)
    return {"estimate": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}


def describe(values: np.ndarray) -> dict[str, float | int]:
    q = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "n": int(values.size),
        "min": float(values.min()),
        "p05": float(q[0]),
        "p25": float(q[1]),
        "median": float(q[2]),
        "p75": float(q[3]),
        "p95": float(q[4]),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def exceedance(values: np.ndarray, floor: float) -> int:
    """Number of observations strictly above the floor (counts only; no ratio is formed)."""
    return int((values > floor).sum())


def dose_verdict(low: float, high: float) -> str:
    if low > 0:
        return "consistent: strong-minus-weak interval lies above 0"
    if high < 0:
        return "reversed: strong-minus-weak interval lies below 0"
    return "absent: strong-minus-weak interval includes 0"


# --------------------------------------------------------------------------- archive


def load_archive(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base = root / "results" / "mapped_variant"
    cases = json.loads((base / "cases.json").read_text(encoding="utf-8"))
    archived = json.loads((base / "scores.json").read_text(encoding="utf-8"))
    return cases, archived


def validate_membership(
    cases: Sequence[Mapping[str, Any]],
    archived: Sequence[Mapping[str, Any]],
    expected: tuple[int, int, int] | None = (EXPECTED_CASES, EXPECTED_QUERIES, EXPECTED_CLUSTERS),
) -> dict[str, Any]:
    """Counts and alignment of the case list with the archived scores; any difference stops the run.

    ``expected`` is (cases, queries, clusters); ``None`` skips the count check (synthetic data only).
    """
    queries = sum(len(c["queries"]) for c in cases)
    clusters = sorted({int(c["cluster"]) for c in cases})
    if expected is not None:
        want_cases, want_queries, want_clusters = expected
        if len(cases) != want_cases or len(archived) != want_cases:
            raise Round3Error(f"expected {want_cases} cases, found {len(cases)} and {len(archived)}")
        if queries != want_queries:
            raise Round3Error(f"expected {want_queries} queries, found {queries}")
        if len(clusters) != want_clusters:
            raise Round3Error(f"expected {want_clusters} clusters, found {len(clusters)}")
    if len(cases) != len(archived):
        raise Round3Error("case and archived score counts differ")
    for case, score in zip(cases, archived, strict=True):
        if case["variant_id"] != score["variant_id"] or int(case["cluster"]) != int(score["cluster"]):
            raise Round3Error(f"archived score order differs from the case order at {case['variant_id']}")
        diagnostics = score["query_diagnostics"]
        if len(diagnostics) != len(case["queries"]):
            raise Round3Error(f"query count differs from the archive for {case['variant_id']}")
        for query, diag in zip(case["queries"], diagnostics, strict=True):
            if diag["query"] != query:
                raise Round3Error(f"archived query differs from the case query for {case['variant_id']}")
    sizes: dict[str, int] = {}
    for cluster in clusters:
        size = str(sum(1 for c in cases if int(c["cluster"]) == cluster))
        sizes[size] = sizes.get(size, 0) + 1
    return {"cases": len(cases), "clusters": len(clusters), "queries": queries, "cluster_size_histogram": sizes}


def validate_query_identity(
    case: Mapping[str, Any], query: Mapping[str, Any], special_ids: Iterable[int], mask_id: int
) -> None:
    """Query identity and special-token exclusion for one mapped query (no tokenizer needed)."""
    specials = {int(s) for s in special_ids} | {int(mask_id)}
    ids = case["ids"]
    if len(ids) != 3 or len(query["indices"]) != 3:
        raise Round3Error("a case holds one reference, alternate and sham triplet")
    a, b = query["span"]
    if query["width"] != b - a or b <= a:
        raise Round3Error("query width differs from its span")
    if int(query["token_id"]) in specials:
        raise Round3Error("a query token is special")
    masked = []
    for role, (row, position) in enumerate(zip(ids, query["indices"], strict=True)):
        if not 0 < position < len(row) - 1:
            raise Round3Error("a query sits on a sequence end")
        if int(row[position]) != int(query["token_id"]):
            raise Round3Error(f"query token identity differs from the saved ids for role {role}")
        if int(row[0]) not in specials or int(row[-1]) not in specials:
            raise Round3Error("sequence ends are not special tokens")
        copy = [int(x) for x in row]
        copy[position] = int(mask_id)
        masked.append(tuple(copy))
    if len(set(masked)) != 3:
        raise Round3Error("masking erased an allele or sham difference")


# --------------------------------------------------------------------------- forward passes


def plain_logits(bundle: Any, ids: Sequence[int], query_index: int) -> Any:
    """Unhooked forward pass; returns the float32 logit vector at the query on the CPU."""
    import torch

    with torch.no_grad():
        encoded = torch.tensor([list(ids)], dtype=torch.long, device=bundle.device)
        logits = bundle.hf_model(input_ids=encoded, attention_mask=torch.ones_like(encoded), return_dict=True).logits
    if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, len(ids)):
        raise Round3Error("native logits must preserve token positions")
    values = logits[0, query_index].detach().float().cpu()
    if not bool(torch.isfinite(values).all()):
        raise Round3Error("nonfinite native logits")
    return values


def _max_abs(first: Any, second: Any) -> float:
    return float((first - second).abs().max())


LOGIT_KEYS = (
    "base",
    "repeat",
    "cache_pass",
    "identity_0_0",
    "identity_5_8",
    "weak",
    "strong",
    "alternate",
    "sham",
)


def score_query(bundle: Any, case: Mapping[str, Any], query: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """All forward passes for one query. Returns the scalar record and the logit vectors that produced it."""
    from .mapped_variant import mapped_logits
    from .variant_assay import js_divergence

    tokenizer = bundle.tokenizer
    mask_id = int(tokenizer.mask_token_id)
    specials = [*tokenizer.all_special_ids, mask_id]
    validate_query_identity(case, query, specials, mask_id)
    masked = []
    for row, position in zip(case["ids"], query["indices"], strict=True):
        copy = [int(x) for x in row]
        copy[position] = mask_id
        masked.append(copy)
    position = int(query["indices"][0])
    reference = masked[0]
    logits: dict[str, Any] = {"base": plain_logits(bundle, reference, position)}
    logits["repeat"] = plain_logits(bundle, reference, position)
    cached, cache = mapped_logits(bundle, reference, position, cache=True)
    logits["cache_pass"] = cached.detach().float().cpu()
    for layer, head in IDENTITY_HEADS:
        hooked, _ = mapped_logits(bundle, reference, position, donor=cache, head=(layer, head))
        logits[f"identity_{layer}_{head}"] = hooked.detach().float().cpu()
    record: dict[str, Any] = {}
    for name, tokens in ABLATION_STRENGTHS.items():
        selected = ablation_positions(reference, position, tokens, specials)
        ablated = apply_ablation(reference, selected, mask_id)
        if ablated[position] != mask_id or any(
            (a != b) != (i in {*selected["left"], *selected["right"]}) for i, (a, b) in enumerate(zip(reference, ablated))
        ):
            raise Round3Error("ablation changed positions other than the selected context tokens")
        logits[name] = plain_logits(bundle, ablated, position)
        record[f"{name}_left"] = len(selected["left"])
        record[f"{name}_right"] = len(selected["right"])
        record[f"{name}_masked"] = selected["masked"]
        record[f"{name}_clipped"] = selected["clipped_left"] + selected["clipped_right"]
        record[f"{name}_positions"] = ";".join(str(p) for p in [*selected["left"], *selected["right"]])
    logits["alternate"] = plain_logits(bundle, masked[1], int(query["indices"][1]))
    logits["sham"] = plain_logits(bundle, masked[2], int(query["indices"][2]))
    base = logits["base"]
    errors = {name: _max_abs(logits[name], base) for name in ("repeat", "cache_pass", "identity_0_0", "identity_5_8")}
    worst = max(errors.values())
    if worst > LOGIT_TOLERANCE:
        raise Round3Error(f"maximum-logit implementation check failed ({worst}) for {case['variant_id']}")
    record.update(
        {
            "js_repeat": js_divergence(base, logits["repeat"]),
            "js_identity_0_0": js_divergence(base, logits["identity_0_0"]),
            "js_identity_5_8": js_divergence(base, logits["identity_5_8"]),
            "js_weak": js_divergence(base, logits["weak"]),
            "js_strong": js_divergence(base, logits["strong"]),
            "js_variant_replay": js_divergence(base, logits["alternate"]),
            "js_sham_replay": js_divergence(base, logits["sham"]),
            "maxlogit_repeat": errors["repeat"],
            "maxlogit_cache_pass": errors["cache_pass"],
            "maxlogit_identity_0_0": errors["identity_0_0"],
            "maxlogit_identity_5_8": errors["identity_5_8"],
        }
    )
    return record, logits


def score_cases(
    bundle: Any, cases: Sequence[Mapping[str, Any]], log: Callable[[str], None] | None = None
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Score every query of every case in archived order. Returns records and stacked logits (float32)."""
    records: list[dict[str, Any]] = []
    stacks: dict[str, list[np.ndarray]] = {key: [] for key in LOGIT_KEYS}
    for case_index, case in enumerate(cases):
        for query_index, query in enumerate(case["queries"]):
            record, logits = score_query(bundle, case, query)
            record.update(
                case_index=case_index,
                variant_id=case["variant_id"],
                cluster=int(case["cluster"]),
                query_index=query_index,
                span_start=int(query["span"][0]),
                span_end=int(query["span"][1]),
                width=int(query["width"]),
                token_id=int(query["token_id"]),
                position=int(query["indices"][0]),
            )
            records.append(record)
            for key in LOGIT_KEYS:
                stacks[key].append(logits[key].numpy())
        if log is not None:
            log(f"scored case {case_index + 1}/{len(cases)}")
    return records, {key: np.stack(value) for key, value in stacks.items()}


# --------------------------------------------------------------------------- checks


def archived_query_values(archived: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Archived per-query variant and sham JS in case and query order."""
    variant = [d["variant_js"] for s in archived for d in s["query_diagnostics"]]
    sham = [d["sham_js"] for s in archived for d in s["query_diagnostics"]]
    return np.asarray(variant, dtype=float), np.asarray(sham, dtype=float)


def replay_summary(records: Sequence[Mapping[str, Any]], archived_variant: np.ndarray, archived_sham: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"rule": "|JS_replay - JS_archived| <= 1e-6 + 1e-3 * JS_archived", "queries": len(records)}
    passed = True
    for name, replayed, archive in (
        ("variant", np.array([r["js_variant_replay"] for r in records]), archived_variant),
        ("sham", np.array([r["js_sham_replay"] for r in records]), archived_sham),
    ):
        ratios = np.abs(replayed - archive) / (REPLAY_ABS + REPLAY_REL * archive)
        diffs = np.abs(replayed - archive)
        out[name] = {
            "max_ratio": float(ratios.max()),
            "max_abs_difference": float(diffs.max()),
            "max_relative_difference": float(np.max(diffs / np.maximum(archive, 1e-300))),
            "weakly_checked_below_1e-5": int((archive < WEAK_CHECK_BELOW).sum()),
            "violations": int((ratios > 1).sum()),
        }
        passed = passed and bool(ratios.max() <= 1)
    out["passed"] = passed
    return out


def require_replay(summary: Mapping[str, Any]) -> None:
    if not summary["passed"]:
        raise ReplayError(f"archived divergences were not replayed within the frozen rule: {json.dumps(summary, sort_keys=True)}")


PAIRS = {
    "repeat": ("base", "repeat"),
    "identity_0_0": ("base", "identity_0_0"),
    "identity_5_8": ("base", "identity_5_8"),
    "weak": ("base", "weak"),
    "strong": ("base", "strong"),
    "variant_replay": ("base", "alternate"),
    "sham_replay": ("base", "sham"),
}


def independent_recompute(records: Sequence[Mapping[str, Any]], logits: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Recompute every JS of every query from the stored logits with :func:`js_independent`."""
    worst = 0.0
    count = 0
    per_name: dict[str, float] = {}
    for name, (first, second) in PAIRS.items():
        diffs = [
            abs(js_independent(logits[first][i], logits[second][i]) - float(records[i][f"js_{name}"]))
            for i in range(len(records))
        ]
        per_name[name] = float(max(diffs))
        worst = max(worst, per_name[name])
        count += len(diffs)
    return {
        "tolerance_abs": JS_RECOMPUTE_ABS,
        "values_recomputed": count,
        "max_abs_difference": worst,
        "max_abs_difference_by_quantity": per_name,
        "passed": worst <= JS_RECOMPUTE_ABS,
    }


def archive_from_records(cases: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Archive-layout scores built from replayed values. Synthetic data only (tests and smoke mode)."""
    out = []
    for case_index, case in enumerate(cases):
        mine = [r for r in records if r["case_index"] == case_index]
        weights = np.array([r["width"] for r in mine], dtype=float)
        variant = [r["js_variant_replay"] for r in mine]
        sham = [r["js_sham_replay"] for r in mine]
        out.append(
            {
                "variant_id": case["variant_id"],
                "cluster": int(case["cluster"]),
                "variant_divergence": float(np.average(variant, weights=weights)),
                "sham_divergence": float(np.average(sham, weights=weights)),
                "query_diagnostics": [
                    {"query": q, "variant_js": v, "sham_js": s} for q, v, s in zip(case["queries"], variant, sham, strict=True)
                ],
            }
        )
    return out


def archived_aggregates(
    cases: Sequence[Mapping[str, Any]], archived: Sequence[Mapping[str, Any]], cluster_scores_path: Path | None
) -> dict[str, Any]:
    """Archived case and cluster values; recomputed from the archived queries and cross-checked with the archive."""
    widths = np.array([d["query"]["width"] for s in archived for d in s["query_diagnostics"]], dtype=float)
    index = np.array([i for i, s in enumerate(archived) for _ in s["query_diagnostics"]])
    variant_q, sham_q = archived_query_values(archived)
    case_variant = case_values(variant_q, index, widths, len(archived))
    case_sham = case_values(sham_q, index, widths, len(archived))
    stored_variant = np.array([s["variant_divergence"] for s in archived])
    stored_sham = np.array([s["sham_divergence"] for s in archived])
    clusters = np.array([int(c["cluster"]) for c in cases])
    ids, cluster_variant = cluster_values(case_variant, clusters)
    _, cluster_sham = cluster_values(case_sham, clusters)
    check: dict[str, Any] = {
        "case_value_max_abs_difference": float(
            max(np.abs(case_variant - stored_variant).max(), np.abs(case_sham - stored_sham).max())
        )
    }
    if cluster_scores_path is not None:
        import pandas as pd

        frame = pd.read_csv(cluster_scores_path).sort_values("cluster")
        if list(frame["cluster"]) != [int(c) for c in ids]:
            raise Round3Error("archived cluster ids differ from the case clusters")
        check["cluster_value_max_abs_difference"] = float(
            max(
                np.abs(frame["variant"].to_numpy() - cluster_variant).max(),
                np.abs(frame["sham"].to_numpy() - cluster_sham).max(),
            )
        )
    if max(check.values()) > 1e-12:
        raise Round3Error(f"archived aggregates do not recompute: {check}")
    return {
        "query_variant": variant_q,
        "query_sham": sham_q,
        "case_variant": stored_variant,
        "case_sham": stored_sham,
        "cluster_ids": ids,
        "cluster_variant": cluster_variant,
        "cluster_sham": cluster_sham,
        "check": check,
    }


# --------------------------------------------------------------------------- analysis


def analyze(
    records: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    aggregates: Mapping[str, Any],
    bootstrap_rng: np.random.Generator,
) -> dict[str, Any]:
    """Frozen estimands: floors, distributions, paired cluster intervals, exceedance counts, verdicts."""
    n_cases = len(cases)
    q = {key: np.array([r[key] for r in records], dtype=float) for key in (
        "js_repeat", "js_identity_0_0", "js_identity_5_8", "js_weak", "js_strong", "js_variant_replay", "js_sham_replay", "width")}
    case_index = np.array([r["case_index"] for r in records])
    clusters = np.array([int(c["cluster"]) for c in cases])
    cluster_ids = np.asarray(aggregates["cluster_ids"])
    n_clusters = len(cluster_ids)
    case_vals = {
        name: case_values(q[f"js_{name}"], case_index, q["width"], n_cases)
        for name in ("repeat", "identity_0_0", "identity_5_8", "weak", "strong")
    }
    cluster_vals = {name: cluster_values(values, clusters)[1] for name, values in case_vals.items()}
    cluster_vals["archived_variant"] = np.asarray(aggregates["cluster_variant"])
    cluster_vals["archived_sham"] = np.asarray(aggregates["cluster_sham"])
    idx = bootstrap_indices(bootstrap_rng, n_clusters)
    cv = cluster_vals
    contrasts = {
        "weak": cv["weak"],
        "strong": cv["strong"],
        "archived_sham": cv["archived_sham"],
        "strong_minus_weak": cv["strong"] - cv["weak"],
        "weak_minus_archived_sham": cv["weak"] - cv["archived_sham"],
        "strong_minus_archived_sham": cv["strong"] - cv["archived_sham"],
    }
    intervals = {name: interval(values, idx) for name, values in contrasts.items()}
    supplementary = {
        "archived_variant": interval(cv["archived_variant"], idx),
        "archived_variant_minus_archived_sham": interval(cv["archived_variant"] - cv["archived_sham"], idx),
        "repeat_forward": interval(cv["repeat"], idx),
        "identity_hook_0_0": interval(cv["identity_0_0"], idx),
        "identity_hook_5_8": interval(cv["identity_5_8"], idx),
    }
    floor_components = {
        "repeat_forward": q["js_repeat"],
        "identity_hook_0_0": q["js_identity_0_0"],
        "identity_hook_5_8": q["js_identity_5_8"],
    }
    floor = float(max(v.max() for v in floor_components.values()))
    floors = {
        "definition": "maximum over all queries of max(repeat_forward JS, identity_hook JS for heads 0/0 and 5/8)",
        "value": floor,
        "components": {
            name: {
                **describe(values),
                "nonzero_queries": int((values > 0).sum()),
                "at_or_above_1e-12_queries": int((values >= RATIO_DENOMINATOR_MIN).sum()),
            }
            for name, values in floor_components.items()
        },
        "max_logit_difference": {
            key: float(max(r[f"maxlogit_{key}"] for r in records))
            for key in ("repeat", "cache_pass", "identity_0_0", "identity_5_8")
        },
        "max_logit_tolerance": LOGIT_TOLERANCE,
        "ratios": "not formed when the floor is below 1e-12" if floor < RATIO_DENOMINATOR_MIN else "see floor_ratios",
    }
    subjects: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "weak": (q["js_weak"], case_vals["weak"]),
        "strong": (q["js_strong"], case_vals["strong"]),
        "archived_variant": (np.asarray(aggregates["query_variant"]), np.asarray(aggregates["case_variant"])),
        "archived_sham": (np.asarray(aggregates["query_sham"]), np.asarray(aggregates["case_sham"])),
    }
    exceed = {
        name: {
            "queries_above_floor": exceedance(per_query, floor),
            "queries": int(per_query.size),
            "cases_above_floor": exceedance(per_case, floor),
            "cases": int(per_case.size),
            "median_minus_floor_query": float(np.median(per_query) - floor),
            "median_to_floor_ratio": safe_ratio(float(np.median(per_query)), floor),
        }
        for name, (per_query, per_case) in subjects.items()
    }
    distributions = {
        "query_level": {name: describe(per_query) for name, (per_query, _) in subjects.items()},
        "case_level": {name: describe(per_case) for name, (_, per_case) in subjects.items()},
        "cluster_level": {name: describe(cv[name]) for name in ("weak", "strong", "archived_variant", "archived_sham")},
    }
    strong_q, weak_q = q["js_strong"], q["js_weak"]
    strong_c, weak_c = cv["strong"], cv["weak"]
    dose = {
        "queries_strong_above_weak": int((strong_q > weak_q).sum()),
        "queries_equal": int((strong_q == weak_q).sum()),
        "queries_strong_below_weak": int((strong_q < weak_q).sum()),
        "clusters_strong_above_weak": int((strong_c > weak_c).sum()),
        "clusters_equal": int((strong_c == weak_c).sum()),
        "clusters_strong_below_weak": int((strong_c < weak_c).sum()),
        "median_query_strong_minus_weak": float(np.median(strong_q - weak_q)),
        "descriptive_only": "counts are descriptive and not tests",
        "verdict": dose_verdict(intervals["strong_minus_weak"]["ci_low"], intervals["strong_minus_weak"]["ci_high"]),
    }
    masked = {
        name: {
            "masked_tokens": describe(np.array([r[f"{name}_masked"] for r in records], dtype=float)),
            "queries_clipped": int(sum(1 for r in records if r[f"{name}_clipped"] > 0)),
            "total_clipped_tokens": int(sum(r[f"{name}_clipped"] for r in records)),
        }
        for name in ABLATION_STRENGTHS
    }
    detect = {
        name: {
            "ci_low_of_ablation_minus_archived_sham": intervals[f"{name}_minus_archived_sham"]["ci_low"],
            "detectable": bool(intervals[f"{name}_minus_archived_sham"]["ci_low"] > 0),
        }
        for name in ABLATION_STRENGTHS
    }
    return {
        "clusters": n_clusters,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "clusters_resampled": n_clusters, "stream": "native/block_bootstrap"},
        "intervals": intervals,
        "supplementary_intervals_same_resamples": supplementary,
        "floors": floors,
        "floor_exceedance": exceed,
        "distributions": distributions,
        "ablation_extent": masked,
        "detectability": detect,
        "dose_ordering": dose,
        "arrays": {"case": case_vals, "cluster": cluster_vals, "cluster_ids": [int(c) for c in cluster_ids]},
    }


def verdict_text(result: Mapping[str, Any]) -> str:
    det = result["detectability"]
    parts = []
    for name in ("weak", "strong"):
        iv = result["intervals"][f"{name}_minus_archived_sham"]
        state = "detectable" if det[name]["detectable"] else "not detectable"
        parts.append(
            f"{name} ablation {state} (ablation minus archived sham: {iv['estimate']:.6g}, "
            f"95% interval [{iv['ci_low']:.6g}, {iv['ci_high']:.6g}])"
        )
    dose = result["dose_ordering"]["verdict"]
    return "; ".join(parts) + f"; dose ordering {dose}"


# --------------------------------------------------------------------------- output

QUERY_COLUMNS = (
    "case_index", "variant_id", "cluster", "query_index", "position", "span_start", "span_end", "width", "token_id",
    "js_repeat", "js_identity_0_0", "js_identity_5_8", "js_weak", "js_strong", "js_variant_replay", "js_sham_replay",
    "archived_variant_js", "archived_sham_js",
    "maxlogit_repeat", "maxlogit_cache_pass", "maxlogit_identity_0_0", "maxlogit_identity_5_8",
    "weak_left", "weak_right", "weak_masked", "weak_clipped", "weak_positions",
    "strong_left", "strong_right", "strong_masked", "strong_clipped", "strong_positions",
)


def _csv_bytes(columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in row])
    return buffer.getvalue().encode("utf-8")


def json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def query_csv(records: Sequence[Mapping[str, Any]], archived_variant: np.ndarray, archived_sham: np.ndarray) -> bytes:
    rows = []
    for i, r in enumerate(records):
        merged = {**r, "archived_variant_js": float(archived_variant[i]), "archived_sham_js": float(archived_sham[i])}
        rows.append([merged[c] for c in QUERY_COLUMNS])
    return _csv_bytes(QUERY_COLUMNS, rows)


def case_csv(cases: Sequence[Mapping[str, Any]], result: Mapping[str, Any], aggregates: Mapping[str, Any]) -> bytes:
    arrays = result["arrays"]["case"]
    columns = ("case_index", "variant_id", "cluster", "queries", "repeat", "identity_0_0", "identity_5_8", "weak", "strong",
               "archived_variant", "archived_sham")
    rows = [
        [i, c["variant_id"], int(c["cluster"]), len(c["queries"]), arrays["repeat"][i], arrays["identity_0_0"][i],
         arrays["identity_5_8"][i], arrays["weak"][i], arrays["strong"][i], aggregates["case_variant"][i], aggregates["case_sham"][i]]
        for i, c in enumerate(cases)
    ]
    return _csv_bytes(columns, rows)


def cluster_csv(result: Mapping[str, Any]) -> bytes:
    arrays = result["arrays"]["cluster"]
    columns = ("cluster", "repeat", "identity_0_0", "identity_5_8", "weak", "strong", "archived_variant", "archived_sham")
    rows = [
        [cid, *(arrays[name][i] for name in columns[1:])]
        for i, cid in enumerate(result["arrays"]["cluster_ids"])
    ]
    return _csv_bytes(columns, rows)


def intervals_csv(result: Mapping[str, Any]) -> bytes:
    rows = [[name, "primary", v["estimate"], v["ci_low"], v["ci_high"]] for name, v in result["intervals"].items()]
    rows += [
        [name, "supplementary", v["estimate"], v["ci_low"], v["ci_high"]]
        for name, v in result["supplementary_intervals_same_resamples"].items()
    ]
    return _csv_bytes(("quantity", "role", "estimate", "ci_low", "ci_high"), rows)


def report_markdown(summary: Mapping[str, Any]) -> bytes:
    r = summary["result"]
    iv = r["intervals"]
    sup = r["supplementary_intervals_same_resamples"]
    floors = r["floors"]
    lines = [
        "# Round 3 package B: native endpoint noise floor and responsiveness",
        "",
        "Evidence class: newly frozen analysis on a known population (the 61 archived mapped cases); not independent replication.",
        "Estimation only: no hypothesis test, no significance claim. The previously failed native gate remains closed.",
        "",
        f"Design SHA-256: `{summary['design_sha256']}`.",
        "",
        "## Verdict",
        "",
        summary["verdict"],
        "",
        (
            "A detectable context-ablation response would establish sensitivity to substantial context disruption only. "
            "It cannot validate real CTCF binding or single-nucleotide sensitivity."
        ),
        "",
        "## Intervals (equal-cluster means over 60 clusters, JS in nats, 95% percentile intervals, 10,000 resamples)",
        "",
        "| quantity | estimate | 2.5% | 97.5% |",
        "|---|---|---|---|",
    ]
    for name, v in {**iv, **sup}.items():
        lines.append(f"| {name} | {v['estimate']:.6g} | {v['ci_low']:.6g} | {v['ci_high']:.6g} |")
    lines += [
        "",
        "## Numerical floors",
        "",
        f"Floor (max over queries of repeat and both identity hooks): {floors['value']!r}.",
        "",
        "| component | max | mean | queries with JS > 0 |",
        "|---|---|---|---|",
    ]
    for name, v in floors["components"].items():
        lines.append(f"| {name} | {v['max']!r} | {v['mean']!r} | {v['nonzero_queries']} |")
    lines += [
        "",
        (
            f"Maximum absolute logit differences: {json.dumps(floors['max_logit_difference'], sort_keys=True)}"
            f" (tolerance {floors['max_logit_tolerance']})."
        ),
        "",
        "## Exceedance of the floor (counts; no ratio is formed for a floor below 1e-12)",
        "",
        "| subject | queries above floor | cases above floor |",
        "|---|---|---|",
    ]
    for name, v in r["floor_exceedance"].items():
        lines.append(f"| {name} | {v['queries_above_floor']} / {v['queries']} | {v['cases_above_floor']} / {v['cases']} |")
    dose = r["dose_ordering"]
    lines += [
        "",
        "## Dose ordering",
        "",
        f"Verdict: {dose['verdict']}.",
        (
            f"Queries strong above / equal / below weak: {dose['queries_strong_above_weak']} / {dose['queries_equal']} / "
            f"{dose['queries_strong_below_weak']}. Clusters: {dose['clusters_strong_above_weak']} / "
            f"{dose['clusters_equal']} / {dose['clusters_strong_below_weak']}."
        ),
        "",
        "## Ablation extent",
        "",
    ]
    for name, v in r["ablation_extent"].items():
        lines.append(
            f"- {name}: masked tokens per query min {v['masked_tokens']['min']:g}, mean {v['masked_tokens']['mean']:.4g}, "
            f"max {v['masked_tokens']['max']:g}; queries clipped: {v['queries_clipped']}."
        )
    rep = summary["replay"]
    ind = summary["independent_recompute"]
    lines += [
        "",
        "## Acceptance checks",
        "",
        (
            f"- Archived replay ({rep['rule']}): passed={rep['passed']}; max ratio variant {rep['variant']['max_ratio']:.6g}, "
            f"sham {rep['sham']['max_ratio']:.6g}; weakly checked (archived JS < 1e-5): variant "
            f"{rep['variant']['weakly_checked_below_1e-5']}, sham {rep['sham']['weakly_checked_below_1e-5']}."
        ),
        (
            f"- Independent JS recomputation from logits: passed={ind['passed']}; max absolute difference "
            f"{ind['max_abs_difference']!r} over {ind['values_recomputed']} values (tolerance {ind['tolerance_abs']})."
        ),
        f"- Query identity and special-token exclusion validated for {summary['membership']['queries']} queries.",
        "",
    ]
    return ("\n".join(lines)).encode("utf-8")


CLAIM_BOUNDARY = (
    "A detectable context-ablation response establishes sensitivity to substantial context disruption only. "
    "It cannot validate real CTCF binding or single-nucleotide sensitivity. The previously failed native gate "
    "remains closed. Estimation only: no hypothesis test and no significance claim."
)


def evaluate(
    cases: Sequence[Mapping[str, Any]],
    archived: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    logits: Mapping[str, np.ndarray],
    bootstrap_rng: np.random.Generator,
    *,
    design_sha256: str,
    cluster_scores: Path | None,
    expected_counts: tuple[int, int, int] | None = (EXPECTED_CASES, EXPECTED_QUERIES, EXPECTED_CLUSTERS),
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Replay check, independent JS recomputation, estimands and output bytes (deterministic content only)."""
    membership = validate_membership(cases, archived, expected_counts)
    aggregates = archived_aggregates(cases, archived, cluster_scores)
    replay = replay_summary(records, aggregates["query_variant"], aggregates["query_sham"])
    require_replay(replay)
    recompute = independent_recompute(records, logits)
    if not recompute["passed"]:
        raise Round3Error(f"independent JS recomputation differs: {json.dumps(recompute, sort_keys=True)}")
    result = analyze(records, cases, aggregates, bootstrap_rng)
    summary: dict[str, Any] = {
        "package": PACKAGE,
        "design_sha256": design_sha256,
        "evidence_class": "newly_frozen_analysis_on_known_population",
        "claim_boundary": CLAIM_BOUNDARY,
        "membership": membership,
        "replay": replay,
        "independent_recompute": recompute,
        "archived_aggregate_check": aggregates["check"],
        "result": {key: value for key, value in result.items() if key != "arrays"},
        "verdict": verdict_text(result),
        "unit": "Jensen-Shannon divergence in nats, float64 JS of float32 logits",
    }
    files = {
        "query_scores.csv": query_csv(records, aggregates["query_variant"], aggregates["query_sham"]),
        "case_scores.csv": case_csv(cases, result, aggregates),
        "cluster_scores.csv": cluster_csv(result),
        "intervals.csv": intervals_csv(result),
        "summary.json": json_bytes(summary),
        "report.md": report_markdown(summary),
    }
    return summary, files


# --------------------------------------------------------------------------- inference lock


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class InferenceLock:
    """Exclusive heavy-inference lock: ``.round3-tmp/inference.lock`` created with O_CREAT|O_EXCL.

    Polls while the file exists. A lock older than ``stale_seconds`` whose owner process is gone (or whose
    owner cannot be identified from its content) is stale and is removed.
    """

    def __init__(
        self,
        path: Path,
        package_id: str,
        *,
        poll_seconds: float = 30.0,
        stale_seconds: float = 6 * 3600.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        alive: Callable[[int], bool] = pid_alive,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.path = Path(path)
        self.package_id = package_id
        self.poll_seconds = poll_seconds
        self.stale_seconds = stale_seconds
        self.sleep = sleep
        self.clock = clock
        self.alive = alive
        self.log = log or (lambda message: None)
        self.token = f"{os.getpid()}-{time.time_ns()}"
        self.held = False

    def _stale(self) -> bool:
        try:
            age = self.clock() - self.path.stat().st_mtime
        except FileNotFoundError:
            return False
        if age <= self.stale_seconds:
            return False
        try:
            owner = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(owner["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            return True
        return not self.alive(pid)

    def acquire(self, timeout: float | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        waited = 0.0
        while True:
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self._stale():
                    self.log(f"removing stale inference lock {self.path}")
                    graveyard = self.path.with_name(f"{self.path.name}.stale-{self.token}")
                    try:
                        os.replace(self.path, graveyard)
                        graveyard.unlink()
                    except OSError:
                        pass
                    continue
                if timeout is not None and waited >= timeout:
                    raise TimeoutError(f"inference lock {self.path} is held")
                self.log(f"inference lock held; waiting {self.poll_seconds:g} s")
                self.sleep(self.poll_seconds)
                waited += self.poll_seconds
                continue
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"package": self.package_id, "pid": os.getpid(), "token": self.token, "created_unix": self.clock()})
                )
            self.held = True
            return

    def release(self) -> None:
        if not self.held:
            return
        try:
            owner = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            owner = {}
        if owner.get("token") == self.token:
            self.path.unlink(missing_ok=True)
        self.held = False

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


# --------------------------------------------------------------------------- readiness before the gate


def package_finished(root: Path, package: str) -> bool:
    """True once ``package`` has written any finished receipt (a success or a recorded failure)."""
    directory = root / "paper" / "round3" / package / "receipts"
    return directory.is_dir() and any(directory.glob("finished_[0-9][0-9][0-9][0-9].json"))


def dirty_source(root: Path) -> list[str]:
    """Uncommitted or untracked entries under ``src`` and ``tools`` (the gate refuses a run while any exist)."""
    done = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "src", "tools"],
        cwd=root, capture_output=True, text=True, check=True,
    )
    return [line for line in done.stdout.splitlines() if line.strip()]


def wait_until_ready(
    root: Path,
    after: Sequence[str],
    *,
    poll_seconds: float = 30.0,
    max_wait_seconds: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
) -> None:
    """Block until every package in ``after`` has finished and the scientific source is clean.

    This only delays the start. It neither relaxes nor replaces the execution gate, which is verified again
    after the inference lock is held.
    """
    waited = 0.0
    while True:
        pending = [name for name in after if not package_finished(root, name)]
        dirty = dirty_source(root)
        if not pending and not dirty:
            return
        if max_wait_seconds is not None and waited >= max_wait_seconds:
            raise TimeoutError(f"not ready after {waited:g} s: waiting for {pending}, dirty source {dirty[:5]}")
        if log is not None:
            log(f"waiting {poll_seconds:g} s: packages not finished {pending}; dirty source entries {len(dirty)}")
        sleep(poll_seconds)
        waited += poll_seconds


# --------------------------------------------------------------------------- run metadata and timing


def peak_memory_bytes() -> int | None:
    """Peak working set of this process in bytes (Windows) or maximum resident set (POSIX)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined,unused-ignore]
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
        return None
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024  # type: ignore[attr-defined,unused-ignore]
    except ImportError:
        return None


def timing_sequences(rng: np.random.Generator) -> list[str]:
    """The 16 synthetic 204 nt sequences of the frozen timing protocol."""
    draws = rng.integers(0, 4, size=(TIMING_SEQUENCES, TIMING_LENGTH))
    return ["".join("ACGT"[int(v)] for v in row) for row in draws]


def time_forward(bundle: Any, sequences: Sequence[str], clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """Frozen timing: one untimed warm-up pass over the sequences, three timed passes, median per-sequence time."""
    tokenizer = bundle.tokenizer
    mask_id = int(tokenizer.mask_token_id)
    specials = {int(s) for s in tokenizer.all_special_ids} | {mask_id}
    prepared = []
    for sequence in sequences:
        ids = [int(x) for x in tokenizer(sequence, add_special_tokens=True, truncation=False)["input_ids"]]
        real = [i for i, token in enumerate(ids) if token not in specials]
        position = real[len(real) // 2]
        ids[position] = mask_id
        prepared.append((ids, position))
    for ids, position in prepared:
        plain_logits(bundle, ids, position)
    times = []
    for _ in range(3):
        for ids, position in prepared:
            start = clock()
            plain_logits(bundle, ids, position)
            times.append(clock() - start)
    median = float(np.median(times))
    projected = median * EXPECTED_QUERIES * TIMING_FORWARDS_PER_QUERY / 3600.0
    return {
        "median_seconds_per_forward": median,
        "timed_forwards": len(times),
        "projected_hours": projected,
        "trigger_hours": TIMING_TRIGGER_HOURS,
        "fallback_triggered": projected > TIMING_TRIGGER_HOURS,
        "formula": "median_seconds_per_forward * 438 * 7 / 3600",
    }


# --------------------------------------------------------------------------- synthetic model (tests and smoke mode)


def _synthetic_modules(vocab: int, hidden: int, heads: int, layers: int, seed: int) -> Any:
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_attention_heads = heads
            self.attention_head_size = hidden // heads
            self.wq, self.wk, self.wv = (nn.Linear(hidden, hidden) for _ in range(3))

        def forward(self, h: Any) -> Any:
            n, d = h.shape[0], self.attention_head_size
            q, k, v = (w(h).reshape(n, heads, d).permute(1, 0, 2) for w in (self.wq, self.wk, self.wv))
            weights = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d), dim=-1)
            return (weights @ v).permute(1, 0, 2).reshape(n, heads * d)

    class Wrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self = Attention()

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = Wrap()
            self.out = nn.Linear(hidden, hidden)

        def forward(self, h: Any) -> Any:
            return h + torch.tanh(self.out(self.attention.self(h)))

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.ModuleList(Layer() for _ in range(layers))

    class Bert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = Encoder()

    class MLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bert = Bert()
            self.embed = nn.Embedding(vocab, hidden)
            self.head = nn.Linear(hidden, vocab)

        def forward(self, input_ids: Any, attention_mask: Any = None, return_dict: bool = True) -> Any:
            h = self.embed(input_ids[0])
            for layer in self.bert.encoder.layer:
                h = layer(h)
            return SimpleNamespace(logits=self.head(h)[None])

    model = MLM().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


SYNTHETIC_SPECIALS = (0, 1, 2, 3)
SYNTHETIC_MASK = 3


def synthetic_bundle(seed: int = 0, vocab: int = 40) -> Any:
    """A tiny random MLM with the structure ``mapped_logits`` needs (6 layers of 9 heads) and a stub tokenizer."""
    tokenizer = SimpleNamespace(mask_token_id=SYNTHETIC_MASK, all_special_ids=list(SYNTHETIC_SPECIALS))
    return SimpleNamespace(hf_model=_synthetic_modules(vocab, 18, 9, 6, seed), tokenizer=tokenizer, device="cpu")


def synthetic_cases(seed: int = 0, n_cases: int = 7, vocab: int = 40) -> list[dict[str, Any]]:
    """Synthetic cases in the archive layout (ids for reference, alternate and sham; queries; clusters)."""
    rng = np.random.default_rng(seed)
    cases = []
    for number in range(n_cases):
        length = int(rng.integers(24, 40))
        reference = [1] + [int(x) for x in rng.integers(4, vocab, size=length)] + [2]
        alternate, sham = list(reference), list(reference)
        edit, other = 5, length - 4
        alternate[edit] = 4 + (reference[edit] - 4 + 1) % (vocab - 4)
        sham[other] = 4 + (reference[other] - 4 + 1) % (vocab - 4)
        queries = []
        for position in sorted({int(p) for p in rng.integers(8, length - 8, size=3)}):
            queries.append(
                {"indices": [position] * 3, "span": [3 * position, 3 * position + 3], "token_id": reference[position], "width": 3}
            )
        cases.append(
            {"variant_id": f"synthetic:{number}", "cluster": number // 2, "ids": [reference, alternate, sham], "queries": queries}
        )
    return cases

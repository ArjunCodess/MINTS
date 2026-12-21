"""Build retrospective sensitivity diagnostics for the archived mapped contrast.

Reads only tracked evidence in ``results/mapped_variant`` and writes a separate,
hashed lineage under ``paper/sensitivity``. The outputs are exploratory
descriptive stress tests: they leave the frozen hypothesis, gates and stopping
decision unchanged and cannot establish transport, causation or replication.

``--check`` is read-only and enforces the published constants, not whatever the
stored files claim: seed 20261221, 10,000 draws, the exact command list and the
exact scope text must appear in both ``lineage.json`` and ``sensitivity.json``.
It re-verifies source digests, identities and arithmetic, recomputes the report
with those constants and compares it with ``sensitivity.json``. Floats pass if
``math.isclose(stored, fresh, rel_tol=1e-9, abs_tol=1e-12)``; integers, booleans,
``null``, strings, key sets and list lengths must match exactly. ``sensitivity.tex``
must equal the rendering of the stored report byte for byte. Every file must also
match its SHA-256 in ``lineage.json``. By itself that is hash-only for the
figure: the default check confirms the PDF has a ``%PDF-`` header and ``%%EOF``
trailer and the recorded hash, but not that its drawn content matches the report.

``--check --strict`` additionally regenerates all four outputs in a temporary
directory and requires byte equality with the stored files, including the PDF
drawing. It is meant for the publication platform: byte identity of the PDF
(fonts, matplotlib and numpy builds) is not expected across operating systems,
so the default check, which CI runs, does not require it.

Every build and passing check prints the sign-flip exceedance counts, the
add-one p-values and the Monte Carlo floor 1/(draws + 1).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import mapped_robustness, selection_bounds

SOURCE_NAME = "results/mapped_variant"
SOURCE_DIR = ROOT / SOURCE_NAME
OUTPUT_DIR = ROOT / "paper/sensitivity"
SEED = 20261221
REPETITIONS = 10000
OUTPUT_FILES = ("sensitivity.json", "sensitivity.tex", "sensitivity.pdf")
INPUT_FILES = ("case_scores.csv", "cluster_scores.csv", "eligibility.csv", "execution.json", "membership.csv", "summary.json")
GENERATORS = ("src/mapped_robustness.py", "src/selection_bounds.py", "tools/build_sensitivity.py")
COMMANDS = (
    "python tools/build_sensitivity.py",
    "python tools/build_sensitivity.py --check",
    "python tools/build_sensitivity.py --check --strict",
)
LINEAGE_KEYS = {"commands", "generators", "inputs", "outputs", "repetitions", "scope", "seed"}
SIGN_FLIP_CAVEAT = (
    "valid only if clusters are independent and jointly sign-symmetric about zero, which these data cannot "
    "establish; not corrected for multiplicity or selection"
)
SCOPE = (
    "Exploratory retrospective sensitivity diagnostics of the archived mapped contrast. "
    "They do not change the frozen hypothesis, selection gates or stopping decision, are not corrected "
    "p-values, and cannot establish transport beyond selected cases, independent donors, causation or replication."
)
EQUALITY_TOLERANCE = 1e-12
CHECK_RELATIVE_TOLERANCE = 1e-9
CHECK_ABSOLUTE_TOLERANCE = 1e-12
SUMMARY_FIELDS = (
    ("estimate", "estimate"),
    ("bootstrap_ci_low", "bootstrap low"),
    ("bootstrap_ci_high", "bootstrap high"),
)
ESTIMATOR_LABELS = {
    "case_mean": "Case-weighted mean",
    "equal_cluster_mean": "Equal-cluster mean",
    "median_cluster_mean": "Median cluster mean",
}
DENOMINATORS = (
    ("correspondence_eligible", "Correspondence-eligible"),
    ("full_screen", "Full screen"),
)


class SensitivityError(RuntimeError):
    """Raised when evidence, arithmetic or stored outputs fail verification."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SensitivityError(message)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_bool(value: str, where: str) -> bool:
    require(value in ("True", "False"), f"{where}: expected True or False, got {value!r}")
    return value == "True"


def load_source(source_dir: Path) -> dict[str, Any]:
    """Verify archived digests, identities and arithmetic; return the checked tables."""
    execution = json.loads((source_dir / "execution.json").read_text(encoding="utf-8"))
    summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))

    require(execution.get("status") == "completed", "execution.json status is not completed")
    require(execution.get("source_changed_during_run") is False, "source changed during the archived run")
    digests = execution["artifacts"]
    for name in ("case_scores.csv", "cluster_scores.csv", "eligibility.csv", "membership.csv", "summary.json"):
        require(name in digests, f"execution.json lacks a digest for {name}")
    for name, expected in digests.items():
        require(sha256_path(source_dir / name) == expected, f"digest mismatch for {name}")
    require(
        execution["protocol_sha256"] == digests["protocol.json"] == sha256_path(source_dir / "protocol.json"),
        "protocol digest mismatch",
    )

    membership = read_rows(source_dir / "membership.csv")
    eligibility = read_rows(source_dir / "eligibility.csv")
    cases = read_rows(source_dir / "case_scores.csv")
    clusters = read_rows(source_dir / "cluster_scores.csv")

    member_ids = [row["variant_id"] for row in membership]
    eligible_ids = [row["variant_id"] for row in eligibility]
    require(len(set(member_ids)) == len(member_ids), "membership IDs are not unique")
    require(eligible_ids == member_ids, "eligibility IDs differ from membership IDs or their order")
    require(len(member_ids) == summary["selected"], "membership count differs from summary selected")

    flags = {
        key: [parse_bool(row[key], f"eligibility {key}") for row in eligibility]
        for key in ("reference_verified", "motif_eligible", "correspondence_eligible", "matched_control")
    }
    totals = {key: sum(values) for key, values in flags.items()}
    for key, total in totals.items():
        archived_key = "matched_controls" if key == "matched_control" else key
        require(total == summary[archived_key], f"eligibility {key} count {total} differs from summary {summary[archived_key]}")
    for row_index in range(len(eligibility)):
        if flags["matched_control"][row_index]:
            require(flags["correspondence_eligible"][row_index], "matched control outside correspondence eligibility")
        if flags["correspondence_eligible"][row_index]:
            require(flags["motif_eligible"][row_index], "correspondence-eligible case outside motif eligibility")
        if flags["motif_eligible"][row_index]:
            require(flags["reference_verified"][row_index], "motif-eligible case without verified reference")
    reasons: dict[str, int] = {}
    for row in eligibility:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    matched_ids = [
        row["variant_id"] for row, matched in zip(eligibility, flags["matched_control"], strict=True) if matched
    ]
    require(reasons.get("matched sequence control") == len(matched_ids), "matched-control reason count mismatch")

    case_ids = [row["variant_id"] for row in cases]
    require(len(set(case_ids)) == len(case_ids), "case IDs are not unique")
    require(sorted(case_ids) == sorted(matched_ids), "case IDs differ from eligibility matched controls")
    require(
        all(parse_bool(row["implementation_valid"], "case implementation_valid") for row in cases),
        "a case is not implementation valid",
    )
    require(len(cases) == summary["implementation_valid"] == summary["matched_controls"], "case count mismatch")

    values = [float(row["contrast"]) for row in cases]
    labels = [int(row["cluster"]) for row in cases]
    for row, value in zip(cases, values, strict=True):
        difference = float(row["variant_divergence"]) - float(row["sham_divergence"])
        require(abs(value - difference) <= EQUALITY_TOLERANCE, f"contrast arithmetic fails for {row['variant_id']}")

    by_cluster: dict[int, list[float]] = {}
    for label, value in zip(labels, values, strict=True):
        by_cluster.setdefault(label, []).append(value)
    require(len(by_cluster) == len(clusters) == summary["genomic_proxy_clusters"], "cluster count mismatch")
    archived_clusters = {int(row["cluster"]): row for row in clusters}
    require(set(archived_clusters) == set(by_cluster), "cluster IDs differ from case scores")
    for label, members in by_cluster.items():
        archived = archived_clusters[label]
        require(int(archived["cases"]) == len(members), f"cluster {label} case count mismatch")
        require(
            abs(float(archived["contrast"]) - math.fsum(members) / len(members)) <= EQUALITY_TOLERANCE,
            f"cluster {label} mean mismatch",
        )
    equal_cluster_mean = math.fsum(math.fsum(m) / len(m) for m in by_cluster.values()) / len(by_cluster)
    primary = summary["primary"]
    require(primary["clusters"] == len(by_cluster), "summary primary cluster count mismatch")
    require(abs(equal_cluster_mean - primary["mean"]) <= EQUALITY_TOLERANCE, "archived primary mean mismatch")

    return {
        "execution": execution,
        "summary": summary,
        "values": values,
        "labels": labels,
        "cluster_sizes": sorted((len(m) for m in by_cluster.values()), reverse=True),
        "totals": totals,
        "reasons": dict(sorted(reasons.items())),
        "selected": len(member_ids),
        "equal_cluster_mean": equal_cluster_mean,
        "case_mean": math.fsum(values) / len(values),
    }


def sign_flip_summary(robustness: Mapping[str, Any]) -> dict[str, Any]:
    """Exceedance counts behind the add-one sign-flip p-values, recovered exactly from p = (1 + k) / (R + 1)."""
    draws = robustness["repetitions"]
    estimators: dict[str, Any] = {}
    for key in ESTIMATOR_LABELS:
        p = robustness["estimators"][key]["sign_flip_p"]
        exact = p * (draws + 1) - 1
        count = round(exact)
        require(0 <= count <= draws and abs(exact - count) <= 1e-6, f"{key} sign-flip p is not an add-one value")
        estimators[key] = {"exceedances": count, "draws": draws, "add_one_p": p, "at_monte_carlo_floor": count == 0}
    return {
        "statistic": "two-sided: whole-cluster sign flips whose absolute statistic is at least the observed absolute "
        "estimate (src/mapped_robustness.py decides comparisons within its binary64 error bound in exact arithmetic)",
        "add_one_p": "(1 + exceedances) / (draws + 1)",
        "draws": draws,
        "monte_carlo_floor": 1 / (draws + 1),
        "floor_meaning": "p cannot fall below the floor; a value at the floor means no exceedance in the draws, not p = 0",
        "symmetry_caveat": SIGN_FLIP_CAVEAT,
        "estimators": estimators,
    }


def format_sign_flip_lines(report: Mapping[str, Any]) -> list[str]:
    summary = report["sign_flip"]
    draws = summary["draws"]
    lines = [
        (f"sign-flip exceedances ({draws} whole-cluster flips; add-one p = (1 + k) / (R + 1); "
         f"Monte Carlo floor 1/(R + 1) = {summary['monte_carlo_floor']:.6f})")
    ]
    for key, label in ESTIMATOR_LABELS.items():
        item = summary["estimators"][key]
        floor_note = "  [at floor]" if item["at_monte_carlo_floor"] else ""
        lines.append(f"  {label}: k={item['exceedances']} of {item['draws']}, p={item['add_one_p']:.6f}{floor_note}")
    lines.append(f"  caveat: {summary['symmetry_caveat']}")
    return lines


def build_report(source_dir: Path = SOURCE_DIR, *, seed: int = SEED, repetitions: int = REPETITIONS) -> dict[str, Any]:
    """Compute the deterministic sensitivity report from verified archived evidence."""
    source = load_source(source_dir)
    summary = source["summary"]
    values = source["values"]
    primary = summary["primary"]

    robustness = mapped_robustness.analyze(values, source["labels"], seed=seed, repetitions=repetitions)
    equal = robustness["estimators"]["equal_cluster_mean"]
    require(abs(equal["estimate"] - primary["mean"]) <= EQUALITY_TOLERANCE, "robustness equal-cluster mean mismatch")
    require(
        abs(robustness["estimators"]["case_mean"]["estimate"] - source["case_mean"]) <= EQUALITY_TOLERANCE,
        "robustness case mean mismatch",
    )

    populations = {
        "correspondence_eligible": source["totals"]["correspondence_eligible"],
        "full_screen": source["selected"],
    }
    limit = selection_bounds.JS_LIMIT
    bounds: dict[str, Any] = {}
    for key, total in populations.items():
        result = selection_bounds.analyze(values, total)
        p = len(values) / total
        full = result["sensitivity"][-1]
        require(result["observed"] == len(values) and result["total"] == total, f"{key} bounds count mismatch")
        require(
            abs(result["observed_mean"] - source["case_mean"]) <= EQUALITY_TOLERANCE
            and abs(full["lower"] - (p * source["case_mean"] - (1 - p) * limit)) <= EQUALITY_TOLERANCE
            and abs(full["upper"] - (p * source["case_mean"] + (1 - p) * limit)) <= EQUALITY_TOLERANCE,
            f"{key} bounds arithmetic mismatch",
        )
        bounds[key] = {
            **result,
            "undefined_endpoint_scenarios": result["missing"],
            "hypothetical_extension_label": "hypothetical case-weighted extension; endpoints undefined outside "
            "the observed matched-control scenarios under the frozen protocol",
        }

    return {
        "status": "exploratory retrospective sensitivity; no gate or stopping-decision change",
        "scope": SCOPE,
        "commands": list(COMMANDS),
        "seed": seed,
        "repetitions": repetitions,
        "source": {
            "directory": SOURCE_NAME,
            "execution_git_commit": source["execution"]["git_commit"],
            "execution_status": source["execution"]["status"],
            "protocol_sha256": source["execution"]["protocol_sha256"],
            "input_sha256": {
                f"{SOURCE_NAME}/{name}": sha256_path(source_dir / name) for name in INPUT_FILES
            },
        },
        "verification": {
            "execution_digests_checked": len(source["execution"]["artifacts"]),
            "selected": source["selected"],
            "reference_verified": source["totals"]["reference_verified"],
            "motif_eligible": source["totals"]["motif_eligible"],
            "correspondence_eligible": source["totals"]["correspondence_eligible"],
            "matched_controls": source["totals"]["matched_control"],
            "cases": len(values),
            "clusters": robustness["clusters"],
            "largest_cluster_cases": robustness["largest_cluster_cases"],
            "ineligible_reasons": source["reasons"],
            "contrast_equals_variant_minus_sham": True,
            "case_ids_equal_matched_controls": True,
            "cluster_means_match_cluster_scores": True,
            "equal_cluster_mean_matches_archived_primary": True,
        },
        "archived_primary": {
            "definition": "equal-cluster mean of case contrasts (variant minus sham JS, nats)",
            "mean": primary["mean"],
            "ci_low": primary["ci_low"],
            "ci_high": primary["ci_high"],
            "clusters": primary["clusters"],
        },
        "case_weighted": {
            "definition": "unweighted mean over matched-control cases; the estimand bounded below",
            "mean": source["case_mean"],
            "minus_archived_primary": source["case_mean"] - primary["mean"],
        },
        "robustness": robustness,
        "sign_flip": sign_flip_summary(robustness),
        "selection_bounds": bounds,
        "js_limit_nats": limit,
    }


# ---------------------------------------------------------------- rendering


def signed(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}".replace("-", "$-$")


def p_text(value: float) -> str:
    return f"{value:.4f}"


def render_tex(report: Mapping[str, Any]) -> str:
    """Render the supplement insert from stored report numbers only."""
    verification = report["verification"]
    archived = report["archived_primary"]
    robust = report["robustness"]
    bounds = report["selection_bounds"]
    estimators = robust["estimators"]
    case = report["case_weighted"]
    flips = report["sign_flip"]
    exceedance_text = ", ".join(
        f"{flips['estimators'][key]['exceedances']} ({label.lower()})" for key, label in ESTIMATOR_LABELS.items()
    )

    rows = []
    for key, label in ESTIMATOR_LABELS.items():
        item = estimators[key]
        minimum = item["minimum_clusters_to_erase_sign"]
        rows.append(
            f"{label} & {signed(item['estimate'])} & [{signed(item['bootstrap_ci_low'])}, "
            f"{signed(item['bootstrap_ci_high'])}] & {p_text(item['sign_flip_p'])} & "
            f"[{signed(item['leave_one_cluster_out_min'])}, {signed(item['leave_one_cluster_out_max'])}] & "
            f"{'none' if minimum is None else minimum} \\\\"
        )
    bound_rows = []
    for key, label in DENOMINATORS:
        item = bounds[key]
        tipping = item["tipping_missing_mean"]
        bound_rows.append(
            f"{label} & {item['observed']}/{item['total']} & {item['coverage']:.6f} & "
            f"[{signed(item['lower'])}, {signed(item['upper'])}] & "
            f"{'undefined' if tipping is None else signed(tipping)} & "
            f"{'--' if item['tipping_feasible'] is None else ('yes' if item['tipping_feasible'] else 'no')} \\\\"
        )
    reasons = verification["ineligible_reasons"]
    reason_text = ", ".join(f"{count:,} {name}" for name, count in reasons.items())
    lines = [
        "% Generated by tools/build_sensitivity.py from archived mapped-variant evidence; do not edit.",
        ("\\paragraph{Scope.} These retrospective computations are exploratory, descriptive stress tests of the "
        "archived mapped contrast. They leave the frozen hypothesis, selection gates and stopping decision "
        "unchanged, are not corrected p-values, and cannot establish transport beyond the selected cases, "
        "independent donors, causation or replication. A new cohort or checkpoint would require separate "
        "prospective evidence."),
        (f"\\paragraph{{Cluster influence.}} The {verification['cases']} archived cases lie in "
        f"{verification['clusters']} genomic proxy clusters (largest: {verification['largest_cluster_cases']} cases). "
        f"The archived equal-cluster primary contrast is {signed(archived['mean'])} nats (archived interval "
        f"[{signed(archived['ci_low'])}, {signed(archived['ci_high'])}]); the case-weighted mean is "
        f"{signed(case['mean'])}, differing by {signed(case['minus_archived_primary'], 7)}. "
        f"Table~\\ref{{tab:sensitivity-influence}} uses seed {report['seed']} and {report['repetitions']:,} "
        "whole-cluster bootstrap resamples and sign flips. The sign-flip p-value assumes independent, "
        "sign-symmetric clusters that these data cannot establish. "
        f"Sign-flip exceedances out of {flips['draws']:,} draws were {exceedance_text}; the add-one value "
        f"$(1+k)/(R+1)$ cannot fall below its Monte Carlo floor $1/(R+1)={flips['monte_carlo_floor']:.6f}$, "
        "and a value at the floor means no exceedance in the draws, not $p=0$."),
        "\\begin{table}[h]\\centering\\setlength{\\tabcolsep}{3pt}\\footnotesize",
        ("\\caption{Cluster influence of the mapped contrast (nats). Intervals are 95\\% percentile cluster-bootstrap "
        "limits; sign-flip $p$ is an add-one Monte Carlo value whose minimum is $1/(R+1)$ for $R$ draws; the last column is the minimum number of whole clusters whose removal erases the observed sign.}"),
        "\\label{tab:sensitivity-influence}",
        "\\begin{tabular}{@{}lccccc@{}}\\toprule",
        "Estimator & Estimate & Bootstrap interval & Sign-flip $p$ & Leave-one-cluster-out range & Clusters to erase sign \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{table}",
        ("\\paragraph{Selection bounds.} The hypothetical extension of the case-weighted mean assumes only that every "
        f"paired Jensen--Shannon difference lies in $[-\\ln 2, \\ln 2]$ nats ($\\ln 2={report['js_limit_nats']:.6f}$). "
        "Endpoints are undefined outside the observed matched-control scenarios, so each interval below is an "
        "explicitly hypothetical finite-population bound, not imputation or transport. The correspondence-eligible "
        f"denominator ({verification['correspondence_eligible']}) and full screen ({verification['selected']:,}) "
        f"are both hypothetical. Screen outcomes were {reason_text}; the {reasons.get('no matched sham', 0):,} "
        "scenarios with no matched sham are correspondence eligible but have no defined endpoint. "
        "The tipping value is the mean over unobserved scenarios that would bring the population mean to zero."),
        "\\begin{table}[h]\\centering\\setlength{\\tabcolsep}{3pt}\\footnotesize",
        ("\\caption{Hypothetical case-weighted selection bounds (nats) at the extreme missing-mean limit "
        "$\\pm\\ln 2$, with the tipping missing mean and whether it lies within $[-\\ln 2, \\ln 2]$.}"),
        "\\label{tab:sensitivity-bounds}",
        "\\begin{tabular}{@{}lccccc@{}}\\toprule",
        "Denominator & Observed/total & Coverage & Sharp bounds & Tipping missing mean & Feasible \\\\\\midrule",
        *bound_rows,
        "\\bottomrule\\end{tabular}\\end{table}",
        "\\begin{figure}[h]\\centering\\includegraphics[width=\\linewidth]{sensitivity/sensitivity.pdf}",
        ("\\caption{Left: location estimates with 95\\% cluster-bootstrap intervals. Right: hypothetical case-weighted "
        "population-mean bounds as the unobserved-scenario mean is restricted to $[-L, L]$ nats. "
        "Dashed lines mark zero. Both panels are exploratory.}"),
        "\\label{fig:sensitivity}\\end{figure}",
        "",
    ]
    return "\n".join(lines)


def render_figure(report: Mapping[str, Any], path: Path) -> None:
    """Draw the compact two-panel figure with deterministic PDF metadata."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    estimators = report["robustness"]["estimators"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.6), constrained_layout=True)
    names = list(ESTIMATOR_LABELS)
    for position, key in enumerate(names):
        item = estimators[key]
        left.errorbar(
            item["estimate"],
            position,
            xerr=[[item["estimate"] - item["bootstrap_ci_low"]], [item["bootstrap_ci_high"] - item["estimate"]]],
            fmt="o",
            color="#0072B2",
            capsize=3,
        )
    left.axvline(0, color="0.3", linestyle="--", linewidth=0.8)
    left.set_yticks(range(len(names)), [ESTIMATOR_LABELS[k].replace(" mean", "") for k in names], fontsize=8)
    left.invert_yaxis()
    left.set_xlabel("Contrast, variant minus sham (nats)", fontsize=8)
    left.set_title("Location estimates", fontsize=9)
    left.tick_params(axis="x", labelsize=8)

    colors = {"correspondence_eligible": "#D55E00", "full_screen": "#009E73"}
    for key, label in DENOMINATORS:
        points = report["selection_bounds"][key]["sensitivity"]
        limits = [p["missing_mean_limit"] for p in points]
        lower = [p["lower"] for p in points]
        upper = [p["upper"] for p in points]
        right.fill_between(limits, lower, upper, color=colors[key], alpha=0.3, linewidth=0)
        right.plot(limits, lower, color=colors[key], linewidth=1, label=f"{label} ({report['selection_bounds'][key]['total']:,})")
        right.plot(limits, upper, color=colors[key], linewidth=1)
    right.axhline(0, color="0.3", linestyle="--", linewidth=0.8)
    right.set_xlabel("Missing-mean limit $L$ (nats)", fontsize=8)
    right.set_ylabel("Hypothetical population mean (nats)", fontsize=8)
    right.set_title("Selection bounds", fontsize=9)
    right.tick_params(labelsize=8)
    right.legend(fontsize=7, frameon=False, loc="lower left")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="pdf", metadata={"Creator": "MINTS build_sensitivity", "Producer": "matplotlib", "CreationDate": None})
    plt.close(figure)


# ------------------------------------------------------------------ outputs


def dump_json(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def generator_hashes() -> dict[str, str]:
    return {name: sha256_path(ROOT / name) for name in GENERATORS}


def build_lineage(report: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    return {
        "commands": list(COMMANDS),
        "seed": report["seed"],
        "repetitions": report["repetitions"],
        "scope": SCOPE,
        "inputs": dict(sorted(report["source"]["input_sha256"].items())),
        "generators": generator_hashes(),
        "outputs": {f"paper/sensitivity/{name}": sha256_path(output_dir / name) for name in OUTPUT_FILES},
    }


def write_outputs(output_dir: Path, source_dir: Path = SOURCE_DIR) -> dict[str, Any]:
    report = build_report(source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sensitivity.json").write_bytes(dump_json(report))
    (output_dir / "sensitivity.tex").write_bytes(render_tex(report).encode("utf-8"))
    render_figure(report, output_dir / "sensitivity.pdf")
    (output_dir / "lineage.json").write_bytes(dump_json(build_lineage(report, output_dir)))
    return report


def numbers_match(stored: Any, fresh: Any, where: str, problems: list[str]) -> None:
    """Exact structure and discrete values; tolerant floats."""
    if isinstance(stored, bool) or isinstance(fresh, bool) or stored is None or fresh is None:
        if stored is not fresh:
            problems.append(f"{where}: {stored!r} != {fresh!r}")
    elif isinstance(stored, float) or isinstance(fresh, float):
        if not (
            isinstance(stored, (int, float))
            and isinstance(fresh, (int, float))
            and math.isclose(stored, fresh, rel_tol=CHECK_RELATIVE_TOLERANCE, abs_tol=CHECK_ABSOLUTE_TOLERANCE)
        ):
            problems.append(f"{where}: {stored!r} != {fresh!r}")
    elif isinstance(stored, Mapping) and isinstance(fresh, Mapping):
        if set(stored) != set(fresh):
            problems.append(f"{where}: keys differ")
            return
        for key in stored:
            numbers_match(stored[key], fresh[key], f"{where}.{key}", problems)
    elif isinstance(stored, list) and isinstance(fresh, list):
        if len(stored) != len(fresh):
            problems.append(f"{where}: length differs")
            return
        for index, (a, b) in enumerate(zip(stored, fresh, strict=True)):
            numbers_match(a, b, f"{where}[{index}]", problems)
    elif stored != fresh:
        problems.append(f"{where}: {stored!r} != {fresh!r}")


def _is_int(value: Any, expected: int) -> bool:
    return type(value) is int and value == expected


def check(output_dir: Path = OUTPUT_DIR, source_dir: Path = SOURCE_DIR, *, strict: bool = False) -> list[str]:
    """Read-only integrity check. Returns problems; empty means success.

    Published constants (seed, draws, commands, scope) are enforced against the module, so a
    stored file with consistent but different values fails even when its hashes were refreshed.
    ``strict`` also requires byte-identical deterministic regeneration of every output.
    """
    problems: list[str] = []
    try:
        lineage = json.loads((output_dir / "lineage.json").read_text(encoding="utf-8"))
        stored = json.loads((output_dir / "sensitivity.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"cannot read stored outputs: {error}"]
    if not isinstance(lineage, dict) or not isinstance(stored, dict):
        return ["stored outputs are not JSON objects"]

    for label, document in (("lineage", lineage), ("report", stored)):
        if not _is_int(document.get("seed"), SEED):
            problems.append(f"{label} seed {document.get('seed')!r} differs from published seed {SEED}")
        if not _is_int(document.get("repetitions"), REPETITIONS):
            problems.append(f"{label} repetitions {document.get('repetitions')!r} differ from published {REPETITIONS}")
        if document.get("commands") != list(COMMANDS):
            problems.append(f"{label} commands differ from the published command list")
        if document.get("scope") != SCOPE:
            problems.append(f"{label} scope differs from the published scope text")
    if set(lineage) != LINEAGE_KEYS:
        problems.append("lineage keys are not exactly " + ", ".join(sorted(LINEAGE_KEYS)))
    expected_names = {
        "inputs": {f"{SOURCE_NAME}/{name}": source_dir / name for name in INPUT_FILES},
        "generators": {name: ROOT / name for name in GENERATORS},
        "outputs": {f"paper/sensitivity/{name}": output_dir / name for name in OUTPUT_FILES},
    }
    for category, expected in expected_names.items():
        recorded = lineage.get(category)
        if not isinstance(recorded, dict) or set(recorded) != set(expected):
            problems.append(f"lineage {category} are not exactly the published files")
            continue
        for name, path in expected.items():
            if not path.is_file():
                problems.append(f"missing {category[:-1]} {name}")
            elif sha256_path(path) != recorded[name]:
                problems.append(f"hash mismatch for {category[:-1]} {name}")
    if problems:
        return problems

    try:
        fresh = build_report(source_dir, seed=SEED, repetitions=REPETITIONS)
    except (SensitivityError, KeyError, ValueError, OSError) as error:
        return [f"verification failed: {error}"]
    numbers_match(stored, fresh, "report", problems)
    try:
        rendered = render_tex(stored).encode("utf-8")
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        problems.append(f"stored report cannot be rendered: {error!r}")
    else:
        if rendered != (output_dir / "sensitivity.tex").read_bytes():
            problems.append("sensitivity.tex differs from the stored report")
    pdf = (output_dir / "sensitivity.pdf").read_bytes()
    if not (pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")):
        problems.append("sensitivity.pdf is not a complete PDF")

    if strict:
        with tempfile.TemporaryDirectory(prefix="sensitivity-strict-") as scratch:
            regenerated = Path(scratch)
            try:
                write_outputs(regenerated, source_dir)
            except (SensitivityError, KeyError, ValueError, OSError) as error:
                problems.append(f"strict regeneration failed: {error}")
            else:
                for name in (*OUTPUT_FILES, "lineage.json"):
                    if (regenerated / name).read_bytes() != (output_dir / name).read_bytes():
                        problems.append(f"strict: {name} differs from deterministic regeneration")
    return problems


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify inputs and stored outputs without writing")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="with --check, also require byte-identical deterministic regeneration of all outputs, including the "
        "PDF drawing (publication platform; not expected to hold across operating systems)",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="directory for generated outputs")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR, help="archived mapped-variant evidence")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.strict and not args.check:
        parser.error("--strict requires --check")
    try:
        if args.check:
            problems = check(args.output_dir, args.source_dir, strict=args.strict)
            if problems:
                print("sensitivity check FAILED:", *problems, sep="\n  ", file=sys.stderr)
                return 1
            print("sensitivity check passed" + (" (strict: byte-identical regeneration)" if args.strict else ""))
            stored = json.loads((args.output_dir / "sensitivity.json").read_text(encoding="utf-8"))
            print(*format_sign_flip_lines(stored), sep="\n")
            return 0
        report = write_outputs(args.output_dir, args.source_dir)
    except SensitivityError as error:
        print(f"sensitivity build FAILED: {error}", file=sys.stderr)
        return 1
    print(f"wrote {', '.join(OUTPUT_FILES)} and lineage.json to {args.output_dir} (seed {report['seed']})")
    print(*format_sign_flip_lines(report), sep="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

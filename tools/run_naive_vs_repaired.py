"""Freeze, run once, or check the CPU-only X1 archive reanalysis."""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import traceback
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import naive_vs_repaired as x1
from src import round3_heads as heads

BUNDLE = ROOT / "paper/naive_vs_repaired"
CODE = ("src/naive_vs_repaired.py", "src/round3_heads.py", "src/inference.py",
        "tools/run_naive_vs_repaired.py")
TABLES = ("mapped", "heads", "head_family", "layouts", "simulation",
          "correspondence", "selection", "planted_models", "planted_calibration")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload: Any, mode: str = "w") -> None:
    with path.open(mode, encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_table(out: Path, name: str, records: list[x1.Row]) -> None:
    with (out / f"{name}.csv").open("x", encoding="utf-8", newline="") as file:
        columns = list(records[0])
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def frozen_manifest(design: x1.Row) -> x1.Row:
    return {
        "design_sha256": digest(BUNDLE / "design.json"),
        "inputs_sha256": {name: digest(ROOT / name) for name in design["inputs"]},
        "code_sha256": {name: digest(ROOT / name) for name in CODE},
        "normalization": "CRLF normalized to LF",
    }


def mapped_input() -> tuple[np.ndarray, x1.Layout, list[x1.Row]]:
    source = ROOT / "results/mapped_variant"
    cases = rows(source / "case_scores.csv")
    replay = rows(ROOT / "paper/round3/native/case_scores.csv")
    eligibility = rows(source / "eligibility.csv")
    ids = [row["variant_id"] for row in cases]
    require(len(set(ids)) == len(ids) == 61, "Mapped case count or identity changed")
    replay_by_id = {row["variant_id"]: row for row in replay}
    require(set(ids) == set(replay_by_id), "Round 3 replay membership differs")
    values = np.array([float(row["contrast"]) for row in cases])
    require(all(row["implementation_valid"] == "True" for row in cases),
            "Mapped implementation validity failed")
    for row in cases:
        reread = replay_by_id[row["variant_id"]]
        require(row["cluster"] == reread["cluster"] and np.allclose(
            [float(row["variant_divergence"]), float(row["sham_divergence"]), float(row["contrast"])],
            [float(reread["archived_variant"]), float(reread["archived_sham"]),
             float(row["variant_divergence"]) - float(row["sham_divergence"])],
            atol=1e-12, rtol=0,
        ), "Mapped pair or replay disagrees")
    codes = np.array([int(row["cluster"]) for row in cases])
    layout = x1.Layout.from_codes(codes, False)
    archived = {int(row["cluster"]): row for row in rows(source / "cluster_scores.csv")}
    require(len(archived) == len(layout.sizes) == 60, "Mapped cluster count differs")
    require(all(int(archived[int(code)]["cases"]) == size and np.isclose(
        float(archived[int(code)]["contrast"]), mean, atol=1e-12, rtol=0,
    ) for code, size, mean in zip(
        np.unique(codes), layout.sizes, layout.sums(values) / layout.sizes, strict=True
    )), "Mapped cluster means differ")
    eligible = [row for row in eligibility if row["correspondence_eligible"] == "True"]
    require({row["variant_id"] for row in eligible if row["matched_control"] == "True"} == set(ids),
            "Eligibility ledger and scored matches differ")
    support = load(ROOT / "paper/round2/support.json")
    require(len(eligible) == support["counts"]["eligible"], "Round 2 eligibility count differs")
    selection = [{
        "eligible": len(eligible), "matched": len(ids), "observed_sum": float(values.sum()),
        "support_matched": support["audit_gates"]["retained_matched"],
        "support_eligible": support["audit_gates"]["retained_eligible"],
        "support_ess": support["audit_gates"]["cluster_ess"],
        "support_standardized_mean": support["estimands"]["standardized_mean"],
        "support_same_cases_mean": support["estimands"]["retained_matched_case_mean"],
        "width_matched": sum(row["edit_width_matched"] == "True" for row in cases),
        "full_boundary_stable": sum(row["full_boundary_stable"] == "True" for row in cases),
        "variant_token_count_changed": sum(int(row["alternate_token_change"]) != 0 for row in cases),
        "sham_token_count_changed": sum(int(row["sham_token_change"]) != 0 for row in cases),
    }]
    return values, layout, selection


def heads_input() -> tuple[dict[str, np.ndarray], x1.Layout, np.ndarray]:
    source = ROOT / "paper/round3/heads"
    by_head: dict[tuple[int, int], dict[str, float]] = {}
    block: dict[str, int] = {}
    for row in rows(source / "sequence_values.csv"):
        name = row["sequence_id"]
        code = int(row["block_code"])
        require(block.setdefault(name, code) == code, "Inconsistent sequence block")
        key = int(row["layer"]), int(row["head"])
        values = by_head.setdefault(key, {})
        require(name not in values, "Duplicate head/sequence row")
        values[name] = float(row["value"])
    grid = sorted(by_head)
    require(grid == [(layer, head) for layer in range(12) for head in range(12)], "Head grid differs")
    require(len(block) == 64 and all(values.keys() == block.keys() for values in by_head.values()),
            "Head matrices must cover the same 64 sequences")
    names = sorted(block)
    layout = x1.Layout.from_codes(np.array([block[name] for name in names]), True)
    require(len(layout.sizes) == 45, "Head block count differs")
    matrix = np.array([[by_head[key][name] for name in names] for key in grid])
    selected = grid.index(heads.SELECTED_HEAD)
    contrasts = {
        "Head 5/8": matrix[selected],
        "Head 5/8 vs other 143": heads.contrast_values(matrix, selected, [
            i for i in range(len(grid)) if i != selected
        ]),
        "Head 5/8 vs same-layer 11": heads.contrast_values(matrix, selected, [
            i for i, key in enumerate(grid) if key[0] == heads.SELECTED_HEAD[0] and i != selected
        ]),
    }
    archive = load(source / "results.json")
    targets = [archive["selected_head"]["effect"],
               archive["specificity_contrasts"]["vs_other_143"]["estimate"],
               archive["specificity_contrasts"]["vs_other_11_same_layer"]["estimate"]]
    require(bool(np.allclose([v.mean() for v in contrasts.values()], targets, atol=1e-12, rtol=0)),
            "Saved Round 3 point estimates disagree")
    return contrasts, layout, matrix


def correspondence_input() -> list[x1.Row]:
    categories: dict[str, Counter[str]] = {}
    columns = ("strict_correspondence", "equal_count_with_interval_mismatch",
               "unequal_token_count", "unavailable")
    for row in rows(ROOT / "paper/round3/transfer/tokenizer_pairs.csv"):
        category = row["dnabert2_category"]
        require(category in columns, f"Unknown correspondence category {category}")
        categories.setdefault(row["population"], Counter())[category] += 1
    return [{"population": name, **{category: counts[category] for category in columns}}
            for name, counts in sorted(categories.items())]


def planted_input(alpha: float) -> tuple[list[x1.Row], list[x1.Row]]:
    source = ROOT / "paper/planted"
    archive = load(source / "design.json")
    seeds = rows(source / "per_seed.csv")
    grid: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows(source / "head_effects.csv"):
        grid.setdefault((row["condition"], row["seed"]), []).append(row)
    params = archive["params"]
    expected_heads = params["n_layers"] * params["n_heads"]
    models = []
    for row in seeds:
        key = row["condition"], row["seed"]
        family = grid[key]
        count = sum(float(head["adjusted_p"]) <= alpha for head in family)
        require(len({(head["layer"], head["head"]) for head in family}) == len(family) == expected_heads,
                f"Incomplete head grid for {key}")
        require(count == int(row["n_flagged"]) and bool(count) == (row["any_flagged"] == "1"),
                f"Planted head and model flags disagree for {key}")
        models.append({"condition": key[0], "seed": int(key[1]), "role": row["role"],
                       "repaired_flag": int(bool(count)), "repaired_flagged_heads": count})
    calibration: list[x1.Row] = []
    seen: set[tuple[str, str, str]] = set()
    known_nulls = {(row["condition"], str(row["seed"])) for row in models if row["role"] == "null"}
    for row in rows(source / "calibration.csv"):
        key3 = row["condition"], row["seed"], row["layout"]
        require(key3 not in seen and key3[:2] in known_nulls, "Invalid planted calibration key")
        seen.add(key3)
        for metric, denom, naive, repaired in (
            ("familywise sign-flip", "replicates", "case_fw_rejections", "cluster_fw_rejections"),
            ("per-head t", "tests", "case_t_rejections", "cluster_t_rejections"),
        ):
            total, n, r = (int(row[col]) for col in (denom, naive, repaired))
            require(0 <= n <= total and 0 <= r <= total, "Invalid calibration counts")
            lo, hi = x1.discordance_bounds(n, r, total)
            calibration.append({
                "condition": key3[0], "seed": int(key3[1]), "layout": key3[2], "metric": metric,
                "total": total, "naive": n, "repaired": r, "flips_min": lo, "flips_max": hi,
            })
    require(seen == {(cond, seed, design) for cond, seed in known_nulls
                     for design in ("tight", "loose")}, "Missing calibration pair")
    return models, calibration


def collect(out: Path, design: x1.Row) -> None:
    values, mapped, selection = mapped_input()
    contrasts, head_layout, matrix = heads_input()
    models, calibration = planted_input(design["alpha"])
    native = {"Mapped variant minus sham": values}
    mapped_rows, _ = x1.observed(native, mapped, design, "mapped_layout")
    head_rows, family = x1.observed(contrasts, head_layout, design, "heads_layout", matrix)
    layouts = []
    simulated: list[x1.Row] = []
    for key, effects, layout in (
        ("mapped_layout", native, mapped), ("heads_layout", contrasts, head_layout),
    ):
        for i, (name, effect) in enumerate(effects.items()):
            details = x1.describe_layout(effect, layout)
            layouts.append({"contrast": name, "layout": key, **details,
                            "size_histogram": json.dumps(details["size_histogram"], sort_keys=True)})
            if i == 0:
                simulated.extend(x1.simulate(layout, details["icc"], design, key))
    for name, records in zip(TABLES, (
        mapped_rows, head_rows, family, layouts, simulated, correspondence_input(),
        selection, models, calibration,
    ), strict=True):
        write_table(out, name, records)


def summarize(out: Path, design: x1.Row) -> x1.Row:
    alpha = design["alpha"]
    observed: dict[str, x1.Row] = {}
    for row in rows(out / "mapped.csv") + rows(out / "heads.csv"):
        result = {key: float(value) for key, value in row.items()
                  if key not in ("contrast", "method") and value}
        result["width"] = result["high"] - result["low"]
        result["t_width"] = result["t_high"] - result["t_low"]
        result["ci_excludes_zero"] = result["low"] > 0 or result["high"] < 0
        result["positive_gate"] = result["low"] > 0
        observed.setdefault(row["contrast"], {})[row["method"]] = result
    for entry in observed.values():
        n, r = entry["naive"], entry["repaired"]
        n["primary_p"] = n.get("p_t_holm", n["p_t"])
        r["primary_p"] = r.get("p_signflip_holm", r["p_signflip"])
        entry.update({
            "width_ratio": n["width"] / r["width"],
            "t_width_ratio": n["t_width"] / r["t_width"],
            "estimate_difference": n["estimate"] - r["estimate"],
            "p_difference": n["primary_p"] - r["primary_p"],
            "test_flip": (n["primary_p"] <= alpha) != (r["primary_p"] <= alpha),
            "interval_flip": n["ci_excludes_zero"] != r["ci_excludes_zero"],
            "positive_gate_flip": n["positive_gate"] != r["positive_gate"],
        })

    family: dict[str, dict[int, float]] = {}
    for row in rows(out / "head_family.csv"):
        family.setdefault(row["method"], {})[int(row["head_index"])] = float(row["p_adjusted"])
    selected_index = 12 * heads.SELECTED_HEAD[0] + heads.SELECTED_HEAD[1]
    n_flags = {i for i, p in family["naive"].items() if p <= alpha}
    r_flags = {i for i, p in family["repaired"].items() if p <= alpha}
    family_summary = {
        "naive_selected_p": family["naive"][selected_index],
        "repaired_selected_p": family["repaired"][selected_index],
        "naive_flags": len(n_flags), "repaired_flags": len(r_flags),
        "naive_only_heads": [list(divmod(i, 12)) for i in sorted(n_flags - r_flags)],
        "repaired_only_heads": [list(divmod(i, 12)) for i in sorted(r_flags - n_flags)],
    }
    layouts = {}
    for row in rows(out / "layouts.csv"):
        layouts[row["contrast"]] = {
            key: json.loads(value) if key == "size_histogram" else
            value if key == "layout" else float(value)
            for key, value in row.items() if key != "contrast"
        }
    simulation_rows: dict[str, list[dict[str, str]]] = {}
    for row in rows(out / "simulation.csv"):
        simulation_rows.setdefault(row["layout"], []).append(row)
    simulation = {}
    for layout, records in simulation_rows.items():
        require([int(row["replicate"]) for row in records] == list(range(design["simulation_replicates"])),
                "Incomplete simulation replicates")
        scenarios = {}
        for effect in ("null", "planted"):
            comparisons = {}
            for metric, naive, repaired in (
                ("primary_rejection", "t_reject", "flip_reject"),
                ("bootstrap_coverage", "boot_cover", "boot_cover"),
                ("t_rejection", "t_reject", "t_reject"),
                ("t_coverage", "t_cover", "t_cover"),
                ("signflip_rejection", "flip_reject", "flip_reject"),
                ("bootstrap_rejection", "boot_reject", "boot_reject"),
            ):
                a = np.array([int(row[f"{effect}_naive_{naive}"]) for row in records])
                b = np.array([int(row[f"{effect}_repaired_{repaired}"]) for row in records])
                comparisons[metric] = x1.paired_rates(a, b)
            scenarios[effect] = comparisons
        simulation[layout] = scenarios

    correspondence = {}
    for row in rows(out / "correspondence.csv"):
        strict = int(row["strict_correspondence"])
        mismatched = int(row["equal_count_with_interval_mismatch"])
        unequal = int(row["unequal_token_count"])
        unavailable = int(row["unavailable"])
        correspondence[row["population"]] = {
            "total": strict + mismatched + unequal + unavailable, "shape_accepted": strict + mismatched,
            "strict_accepted": strict, "false_accepts": mismatched, "unequal": unequal,
            "unavailable": unavailable,
        }
    selection: x1.Row = {key: float(value) for key, value in rows(out / "selection.csv")[0].items()}
    selection.update({
        "unmatched": int(selection["eligible"] - selection["matched"]),
        "matched_fraction": selection["matched"] / selection["eligible"],
        "hypothetical_bounds": x1.mapped_bounds(
            selection["observed_sum"], int(selection["matched"]), int(selection["eligible"])),
    })
    planted: dict[str, x1.Row] = {}
    for row in rows(out / "planted_models.csv"):
        condition = planted.setdefault(row["condition"], {"models": 0, "flagged": 0, "role": row["role"]})
        condition["models"] += 1
        condition["flagged"] += int(row["repaired_flag"])
    for model_flags in planted.values():
        model_flags["ci"] = x1.wilson(model_flags["flagged"], model_flags["models"])
    calibration_rows: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows(out / "planted_calibration.csv"):
        key = row["condition"], row["layout"], row["metric"]
        calibration_rows.setdefault(key, []).append(row)
    calibration = {}
    for key, records in sorted(calibration_rows.items()):
        totals = np.array([int(row["total"]) for row in records])
        naive_hits = np.array([int(row["naive"]) for row in records])
        repaired_hits = np.array([int(row["repaired"]) for row in records])
        rates: x1.Row = {}
        for name, counts in (
            ("naive", naive_hits), ("repaired", repaired_hits), ("difference", naive_hits - repaired_hits),
        ):
            rate, lo, hi, _ = x1.t_statistics(counts / totals, np.ones(len(records)), alpha)
            rates[name] = {"count": int(counts.sum()), "rate": float(rate),
                           "ci": [max(-1 if name == "difference" else 0, float(lo)), min(1, float(hi))]}
        rates.update({
            "n_models": len(records), "total": int(totals.sum()),
            "flip_bounds": [sum(int(row[field]) for row in records) for field in ("flips_min", "flips_max")],
        })
        calibration[" / ".join(key)] = rates
    return {
        "observed": observed, "layouts": layouts, "head_family": family_summary,
        "simulation": simulation, "correspondence": correspondence, "selection": selection,
        "planted_models": planted, "planted_calibration": calibration,
    }


def render(summary: x1.Row, design: x1.Row, design_hash: str) -> str:
    lines = [
        "# Practical cost of the inference and correspondence errors", "",
        ("The comparison uses saved model scores. The 95% percentile intervals condition on the "
        "archived cohorts. All differences are naive minus repaired."), "",
        ("| Observed contrast | Naive estimate [95% CI] | Repaired estimate [95% CI] | "
        "Estimate difference | CI width ratio | Naive p | Repaired p | p difference | Decision flip |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, entry in summary["observed"].items():
        n, r = entry["naive"], entry["repaired"]
        lines.append(
            f"| {name} | {n['estimate']:.8f} [{n['low']:.8f}, {n['high']:.8f}] "
            f"| {r['estimate']:.8f} [{r['low']:.8f}, {r['high']:.8f}] "
            f"| {entry['estimate_difference']:+.8f} | {entry['width_ratio']:.5f} "
            f"| {n['primary_p']:.8g} | {r['primary_p']:.8g} | {entry['p_difference']:+.8g} "
            f"| {'yes' if entry['test_flip'] else 'no'} |"
        )
    family = summary["head_family"]
    native = summary["observed"]["Mapped variant minus sham"]
    n_gate, r_gate = (native[arm]["positive_gate"] for arm in ("naive", "repaired"))
    n_heads, r_heads = family["naive_flags"], family["repaired_flags"]
    lines.extend([
        "",
        ("The primary p-values use a naive paired t and repaired sign flip, with Holm adjustment for "
        "the two head-versus-reference contrasts. The width ratio compares percentile intervals. "
        "The CSVs also contain same-method diagnostics and the block-bootstrap-tail p-values "
        "used for the archive's two Holm contrasts. Sign flips assume independent sign-symmetric units."),
        "",
        (f"The mapped positive gate {'passed' if n_gate else 'failed'} with case inference and "
        f"{'passed' if r_gate else 'failed'} with cluster inference. The 144-head max-|t| test "
        f"flagged {n_heads} sequence-level and {r_heads} block-level heads. For head 5/8 the "
        f"adjusted p-values were {family['naive_selected_p']:.5f} and {family['repaired_selected_p']:.5f}. "
        f"Sequence-only flags were {family['naive_only_heads']} and block-only flags were "
        f"{family['repaired_only_heads']}, in layer/head order."),
        "",
        ("| Layout/contrast | Rows | Blocks | Raw ICC | Row-weighted Kish clusters | "
        "Repaired Kish clusters | Repaired equivalent iid rows | Design effect |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, row in summary["layouts"].items():
        lines.append(f"| {name} | {row['rows']:.0f} | {row['groups']:.0f} | {row['raw_icc']:.5f} "
                     f"| {row['row_weighted_kish_clusters']:.5f} | {row['repaired_kish_clusters']:.5f} "
                     f"| {row['repaired_ess']:.5f} | {row['repaired_design_effect']:.5f} |")
    lines.extend([
        "",
        ("Kish counts describe weight concentration across blocks. Equivalent iid rows use a "
        "Gaussian random-intercept variance model with ICC clipped to [0, 1]. The mapped layout "
        "has one within-cluster degree of freedom, so its fitted ICC is weakly informed."),
        "",
        f"## Simulations ({design['simulation_replicates']:,} per layout and effect)", "",
        "| Layout and metric | Naive [95% CI] | Repaired [95% CI] | Difference [95% paired CI] |",
        "|---|---:|---:|---:|",
    ])
    for layout, scenarios in summary["simulation"].items():
        label = {"mapped_layout": "Mapped", "heads_layout": "Heads"}[layout]
        for effect, metrics in scenarios.items():
            name = "false-positive rate" if effect == "null" else "power"
            for metric, label_suffix in (("primary_rejection", name), ("bootstrap_coverage", f"{effect} coverage")):
                row = metrics[metric]
                lines.append(f"| {label} {label_suffix} | {rate_cell(row['naive'])} | "
                             f"{rate_cell(row['repaired'])} | "
                             f"{rate_cell({'rate': row['difference'], 'ci': row['difference_ci']})} |")
    lines.append("")
    for key, label in (("mapped_layout", "mapped"), ("heads_layout", "head")):
        metrics = summary["simulation"][key]["null"]
        reject = metrics["primary_rejection"]
        cover = metrics["bootstrap_coverage"]
        lines.append(f"In the {label} simulation, treating rows as independent changed the null "
                     f"rejection rate by {100 * reject['difference']:+.2f} percentage points and "
                     f"percentile coverage by {100 * cover['difference']:+.2f} percentage points.")
    lines.extend([
        "",
        (f"Rejection compares naive paired t with repaired sign flip. Coverage compares percentile "
        f"intervals. Each layout uses its observed sizes and fitted ICC with a planted shift of "
        f"{design['planted_effect_sd']} marginal SD. Monte Carlo intervals use Wilson marginals "
        f"and paired differences. They condition on a Gaussian model and the fitted ICC."),
        "",
        "## Correspondence and selection support", "",
        "| Historical DNABERT-2 pairs | Equal counts | Strict correspondence | Excess accepted | Unequal counts |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, row in summary["correspondence"].items():
        lines.append(f"| {name} | {row['shape_accepted']}/{row['total']} | "
                     f"{row['strict_accepted']}/{row['total']} | {row['false_accepts']} | {row['unequal']} |")
    s = summary["selection"]
    lo, hi = s["hypothetical_bounds"]
    lines.extend([
        "",
        (f"The mapped mean describes {s['matched']:.0f}/{s['eligible']:.0f} eligible scenarios "
        f"({s['matched_fraction']:.2%}). The {s['unmatched']} unmatched scenarios have an undefined "
        f"paired endpoint. Applying the matched mean to every eligible scenario would give "
        f"{s['observed_sum'] / s['matched']:.8f} nats. A hypothetical extension bounded by ±ln(2) "
        f"instead spans [{lo:.8f}, {hi:.8f}] nats, leaving the sign unresolved. "
        f"The Round 2 overlap audit retains {s['support_matched']:.0f} matches in strata covering "
        f"{s['support_eligible']:.0f} eligible scenarios with weighted cluster ESS {s['support_ess']:.5f}. "
        f"Its standardized mean is {s['support_standardized_mean']:.8f} nats versus "
        f"{s['support_same_cases_mean']:.8f} nats for the same cases unweighted."),
        "",
        (f"Mapped variant and sham token counts changed in {s['variant_token_count_changed']:.0f} "
        f"and {s['sham_token_count_changed']:.0f} of the scored cases. The archived edited-width "
        f"and full-boundary checks passed in {s['width_matched']:.0f} and {s['full_boundary_stable']:.0f} "
        "cases, respectively. The native score uses mapped query correspondence and the historical "
        "strict rule concerns equal-index patching. The pair ledger measures eligibility and has "
        "no paired unaligned/aligned intervention outcomes. The held-out TATA rows are reported separately."),
        "",
        "## Planted controls", "",
        ("| Centered-null calibration | Naive [95% CI] | Repaired [95% CI] | "
        "Difference [95% paired CI] | Discordant decisions, bounds |"),
        "|---|---:|---:|---:|---:|",
    ])
    for name, row in summary["planted_calibration"].items():
        lo, hi = row["flip_bounds"]
        lines.append(f"| {name} | {rate_cell(row['naive'])} | {rate_cell(row['repaired'])} "
                     f"| {rate_cell(row['difference'])} | {lo}–{hi} / {row['total']} |")
    lines.extend([
        "",
        ("Calibration intervals use trained-model seed means, with paired differences within seed. "
        "The saved marginal counts identify the net number of flags and bound the number of "
        "discordant decisions. Exact discordance requires joint flags per replicate."),
        "",
    ])
    for name, row in summary["planted_models"].items():
        if row["role"] == "null":
            lo, hi = row["ci"]
            lines.append(f"The actual block-level audit flagged {row['flagged']}/{row['models']} "
                         f"{name} models (Wilson 95% CI [{lo:.4f}, {hi:.4f}]).")
    lines.extend([
        ("The per-model files save block-level flags and lack sequence-level scores, leaving "
        "actual-model naive flags unidentified. The centered-null replay gives the controlled "
        "paired comparison, with a different denominator from the actual-model audit."),
        "",
        (f"Design SHA-256 `{design_hash}`. PCG64 seed `{design['seed']}`. "
        "Commands, dependencies and elapsed time are in `run_metadata.json`."), "",
    ])
    return "\n".join(lines)


def rate_cell(row: x1.Row) -> str:
    lo, hi = row["ci"]
    return f"{row['rate']:.5f} [{lo:.5f}, {hi:.5f}]"


def artifact_hashes() -> dict[str, str]:
    paths = [f"{name}.csv" for name in TABLES] + ["summary.json", "report.md", "run_metadata.json"]
    return {name: digest(BUNDLE / name) for name in paths}


def smoke(design: x1.Row) -> None:
    profile = {**design, **design["smoke"]}
    values = np.array([0.1, 0.2, -0.1, 0.4, -0.3, 0.6, 0.5])
    for key, weighted in (("mapped_layout", False), ("heads_layout", True)):
        layout = x1.Layout.from_codes(np.array([0, 0, 1, 2, 2, 3, 4]), weighted)
        observed, _ = x1.observed({"smoke": values}, layout, profile, key)
        simulated = list(x1.simulate(layout, x1.describe_layout(values, layout)["icc"], profile, key))
        require(len(observed) == 2 and len(simulated) == profile["simulation_replicates"],
                "Synthetic smoke output is incomplete")
    print("X1 synthetic smoke passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "check"), nargs="?")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke == bool(args.action):
        parser.error("select freeze, run, check, or --smoke")
    design = load(BUNDLE / "design.json")
    if args.smoke:
        smoke(design)
        return
    receipts = BUNDLE / "receipts"
    manifest = frozen_manifest(design)
    if args.action == "freeze":
        receipts.mkdir(exist_ok=True)
        dump(receipts / "design_frozen.json", {**manifest, "frozen_utc": timestamp()}, mode="x")
        print(manifest["design_sha256"])
        return

    frozen = load(receipts / "design_frozen.json")
    require(all(frozen[key] == value for key, value in manifest.items()),
            "Frozen design, inputs or analysis code changed")
    if args.action == "check":
        finished = load(receipts / "run_finished.json")
        require(finished["artifacts_sha256"] == artifact_hashes(), "Artifact hashes changed")
        require(load(receipts / "run_started.json")["design_sha256"] == manifest["design_sha256"],
                "Run start receipt design hash differs")
        summary = summarize(BUNDLE, design)
        require(summary == load(BUNDLE / "summary.json"), "CSV-derived summary differs")
        require(render(summary, design, manifest["design_sha256"]) ==
                (BUNDLE / "report.md").read_text(encoding="utf-8"), "CSV-derived report differs")
        print("X1 CSV summaries, report and receipts verified.")
        return

    command = [str(Path(sys.executable).relative_to(ROOT)), *sys.argv]
    start = time.perf_counter()
    begun = {"started_utc": timestamp(), "design_sha256": manifest["design_sha256"],
             "command": command, "seed": design["seed"]}
    dump(receipts / "run_started.json", begun, mode="x")
    try:
        collect(BUNDLE, design)
        summary = summarize(BUNDLE, design)
        dump(BUNDLE / "summary.json", summary, mode="x")
        with (BUNDLE / "report.md").open("x", encoding="utf-8", newline="\n") as file:
            file.write(render(summary, design, manifest["design_sha256"]))
        finished_utc = timestamp()
        elapsed = time.perf_counter() - start
        dump(BUNDLE / "run_metadata.json", {
            **begun, "finished_utc": finished_utc, "elapsed_seconds": elapsed,
            "platform": platform.platform(), "python": sys.version,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "base_revision": design["base_revision"], "streams": design["streams"],
            "simulation_replicates": design["simulation_replicates"],
            "simulation_resamples": design["simulation_resamples"],
            "observed_bootstrap_draws": design["observed_bootstrap_draws"],
            "observed_signflip_draws": design["observed_signflip_draws"],
        }, mode="x")
        dump(receipts / "run_finished.json", {
            "finished_utc": finished_utc, "artifacts_sha256": artifact_hashes(),
        }, mode="x")
    except BaseException:
        dump(receipts / "run_failed.json", {
            "failed_utc": timestamp(), "error": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - start,
        }, mode="x")
        raise
    print(f"X1 full run finished in {elapsed:.3f} s.")


if __name__ == "__main__":
    main()

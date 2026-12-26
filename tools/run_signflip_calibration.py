"""Replay, analyze, and verify the pre-specified head calibration comparison."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/signflip"
PLANTED = ROOT / "paper/planted"
REAL = ROOT / "paper/round3/heads"

sys.path.insert(0, str(ROOT))
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import scipy
from scipy import stats

from src import planted_control as pc
from src import round3_contract as rc
from src import round3_heads as rh
from src import signflip_calibration as sc


def write(path: Path, payload: Any) -> None:
    path.write_bytes((json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def load_design() -> tuple[dict[str, Any], str]:
    sha = digest(OUT / "design.json")
    if sha != (OUT / "design.sha256").read_text().strip():
        raise ValueError("Frozen design checksum mismatch")
    design = json.loads((OUT / "design.json").read_text())
    if digest(PLANTED / "design.json") != design["sources"]["planted_design_sha256"]:
        raise ValueError("Frozen planted design checksum mismatch")
    return design, sha


def replay_models(workers: int) -> None:
    design, sha = load_design()
    frozen = json.loads((PLANTED / "design.json").read_text())
    spec = design["replay"]
    jobs = [
        (condition, seed, frozen["params"])
        for condition in frozen["conditions"]
        if condition["name"] in spec["conditions"]
        for seed in spec["seed_indices"]
    ]
    receipts = OUT / "receipts"
    start = time.perf_counter()
    started = {
        "design_sha256": sha,
        "started_utc": datetime.now(UTC).isoformat(),
        "argv": sys.argv,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": pc.torch.__version__,
        "workers": workers,
        "threads_per_worker": 1,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "jobs": [[job[0]["name"], job[1]] for job in jobs],
    }
    with (receipts / "replay_started.json").open("x", encoding="utf-8") as handle:
        json.dump(started, handle, indent=2)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(sc.replay, job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                elapsed = time.perf_counter() - start
                name, seed = result["condition"], result["seed"]
                rows = [
                    {
                        "block": block,
                        "count": int(count),
                        **{f"h{h}": value for h, value in enumerate(sums)},
                    }
                    for block, (count, sums) in enumerate(zip(result["counts"], result["sums"], strict=True))
                ]
                filename = f"{result['arm']}_{name}_{seed}.csv"
                path = receipts / filename
                path.write_bytes(pc.csv_text(tuple(rows[0]), rows).encode())
                print(f"{name}/{seed}: {elapsed:.1f}s", flush=True)
        write(
            receipts / "replay_finished.json",
            {
                **started,
                "finished_utc": datetime.now(UTC).isoformat(),
                "elapsed_seconds": time.perf_counter() - start,
                "block_csv_sha256": {path.name: digest(path) for path in sorted(receipts.glob("*.csv"))},
            },
        )
    except BaseException:
        write(receipts / "replay_failed.json", {"traceback": traceback.format_exc()})
        raise


def read_csv(path: Path) -> list[dict[str, str]]:
    return pc.parse_csv(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes(pc.csv_text(tuple(rows[0]), rows).encode())


def head_flags(p: np.ndarray, effects: np.ndarray, method: str, alpha: float, threshold: float) -> np.ndarray:
    flags = p <= alpha
    if method == "material_signflip":
        flags &= np.abs(effects) >= threshold
    return flags


def replay_outputs(
    design: dict[str, Any],
    archive: list[dict[str, str]],
    archive_heads: list[dict[str, str]],
    threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    spec = design["replay"]
    receipts = OUT / "receipts"
    finished = json.loads((receipts / "replay_finished.json").read_text())
    if finished["design_sha256"] != digest(OUT / "design.json"):
        raise ValueError("Replay receipt design mismatch")
    frozen = json.loads((PLANTED / "design.json").read_text())
    params = pc.design_params(frozen)
    alpha = design["alpha"]
    calibration: list[dict[str, Any]] = []
    planted: list[dict[str, Any]] = []
    for condition_id, name in enumerate(spec["conditions"]):
        condition = next(c for c in frozen["conditions"] if c["name"] == name)
        motif = pc.motif_index(condition["motif"])
        is_null = condition["role"] == "null"
        arm = "pool" if is_null else "audit"
        for seed in spec["seed_indices"]:
            path = receipts / f"{arm}_{name}_{seed}.csv"
            if digest(path) != finished["block_csv_sha256"][path.name]:
                raise ValueError(f"Replay checksum mismatch: {path.name}")
            rows = read_csv(path)
            counts = pc.numeric(rows, "count")
            sums = np.array([[float(row[f"h{h}"]) for h in range(len(params.grid()))] for row in rows])
            expected_blocks = params.pool_blocks if is_null else params.audit_blocks
            if counts.size != expected_blocks or not np.all(counts == params.audit_per_block):
                raise ValueError(f"Frozen replay dimensions changed: {path.name}")
            if not is_null:
                rng = pc.make_rng("signflip", seed + params.seed_offset, motif)
                signs = rng.integers(0, 2, size=(spec["audit_draws"], counts.size)) * 2 - 1
                p, effects = sc.method_pvalues(
                    sums,
                    counts,
                    signs,
                    sc.alternative_rng(condition_id, seed, 1, 0, 0),
                    sc.alternative_rng(condition_id, seed, 1, 0, 1),
                    frozen_flips=True,
                )
                old = [r for r in archive_heads if r["condition"] == name and int(r["seed"]) == seed]
                if not np.allclose(effects, pc.numeric(old, "effect"), atol=2e-7, rtol=1e-5):
                    raise ValueError(f"Planted head effects differ from archive: {path.name}")
                if not np.array_equal(p["signflip"], pc.numeric(old, "adjusted_p")):
                    raise ValueError(f"Planted baseline adjusted p differs from archive: {path.name}")
                for method, adjusted in p.items():
                    flags = head_flags(adjusted, effects, method, alpha, threshold)
                    planted.append(
                        {
                            "condition": name,
                            "seed": seed,
                            "method": method,
                            "selected_effect": effects[0],
                            "selected_p": adjusted[0],
                            "selected_flagged": int(flags[0]),
                            "heads_flagged": int(flags.sum()),
                        }
                    )
                continue

            rng = pc.make_rng("calibration", seed + params.seed_offset, motif)
            centered = sums - counts[:, None] * (sums.sum(axis=0) / counts.sum())
            first = len(calibration)
            for rep in range(spec["replicates"]):
                chosen = rng.integers(0, counts.size, size=params.audit_blocks)
                signs = rng.integers(0, 2, size=(spec["null_draws"], params.audit_blocks)) * 2 - 1
                # The subsequent frozen replicate starts after the original case-level sign draws.
                rng.integers(
                    0,
                    2,
                    size=(
                        spec["null_draws"],
                        params.audit_blocks * params.audit_per_block,
                    ),
                )
                p, effects = sc.method_pvalues(
                    centered[chosen],
                    counts[chosen],
                    signs,
                    sc.alternative_rng(condition_id, seed, 0, rep, 0),
                    sc.alternative_rng(condition_id, seed, 0, rep, 1),
                )
                calibration.append(
                    {
                        "condition": name,
                        "seed": seed,
                        "replicate": rep,
                        **{
                            method: int(head_flags(adj, effects, method, alpha, threshold).sum())
                            for method, adj in p.items()
                        },
                    }
                )
            expected = next(
                int(r["cluster_fw_rejections"])
                for r in archive
                if r["condition"] == name and int(r["seed"]) == seed and r["layout"] == spec["layout"]
            )
            current = sum(row["signflip"] > 0 for row in calibration[first:])
            if current != expected:
                raise ValueError(f"Baseline family-wise count for {path.name}: replay {current}, archive {expected}")
            print(
                f"{name}/{seed}: baseline {current}/{spec['replicates']} matches archive",
                flush=True,
            )
    return calibration, planted


def round3_outputs(
    design: dict[str, Any],
    planted_scale: float,
    planted_total: float,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    spec = design["round3"]
    frozen = rc.load_design_path(expected_sha256=design["sources"]["round3_design_sha256"])
    rows = read_csv(REAL / "sequence_values.csv")
    grid = rh.head_grid()
    cache = {(int(r["layer"]), int(r["head"]), r["sequence_id"]): float(r["value"]) for r in rows}
    sequences = {r["sequence_id"]: int(r["block_code"]) for r in rows if r["layer"] == "0" and r["head"] == "0"}
    if len(rows) != len(cache) or len(cache) != len(grid) * len(sequences):
        raise ValueError("Archived sequence rows do not form a complete head grid")
    values = np.array([[cache[layer, head, ident] for ident in sequences] for layer, head in grid])
    block_index, counts, blocks = rh.block_layout(np.array(list(sequences.values())))
    sums = rh.block_sums(values, block_index, blocks)

    edits = read_csv(REAL / "edit_baselines.csv")
    lookup = {
        (r["sequence_id"], int(r["candidate_index"]), r["role"]): (
            float(r["clean_score"]),
            float(r["corrupted_score"]),
        )
        for r in edits
    }
    edit_ids = list(dict.fromkeys((ident, index) for ident, index, _ in lookup))
    if len(edits) != len(lookup) or len(lookup) != 2 * len(edit_ids):
        raise ValueError("Archived baselines do not form complete motif/sham pairs")
    full = np.array([[lookup[ident, index, role] for role in ("motif", "sham")] for ident, index in edit_ids])
    positions = {ident: i for i, ident in enumerate(sequences)}
    mapping = np.array([positions[ident] for ident, _ in edit_ids])
    total = float(
        rh.sequence_values(rh.edit_effects(full[None, :, :, 0], full[:, :, 1]), mapping, len(sequences)).mean()
    )
    floor = design["materiality"]["fraction"] * planted_scale / planted_total * abs(total)

    rng = rc.stream(frozen, "heads", "sign_flip")
    signs = rng.integers(0, 2, size=(spec["draws"], blocks)) * 2 - 1
    p, effects = sc.method_pvalues(
        sums,
        counts,
        signs,
        sc.alternative_rng(0, 0, 2, 0, 0),
        sc.alternative_rng(0, 0, 2, 0, 1),
        frozen_flips=True,
    )
    original = read_csv(REAL / "head_effects.csv")
    if grid != [(int(row["layer"]), int(row["head"])) for row in original]:
        raise ValueError("Archived head order changed")
    if not np.array_equal(p["signflip"], pc.numeric(original, "signflip_adjusted_p")):
        raise ValueError("Round 3 baseline adjusted p differs from the archive")
    if not np.allclose(effects, pc.numeric(original, "effect"), atol=1e-12, rtol=0):
        raise ValueError("Round 3 effects differ from the archive")
    result = []
    for method, adjusted in p.items():
        flags = head_flags(adjusted, effects, method, design["alpha"], floor)
        for i, (layer, head) in enumerate(grid):
            result.append(
                {
                    "method": method,
                    "layer": layer,
                    "head": head,
                    "effect": effects[i],
                    "adjusted_p": adjusted[i],
                    "flagged": int(flags[i]),
                    "original_ci_excludes_zero": int(
                        float(original[i]["ci_low"]) > 0 or float(original[i]["ci_high"]) < 0
                    ),
                }
            )
    return result, {"round3_full_contrast": total, "round3_threshold": floor}


def archive_diagnosis(
    archive: list[dict[str, str]],
    seeds: list[dict[str, str]],
    heads: list[dict[str, str]],
    threshold: float,
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for layout in ("tight", "loose"):
        for name in ("null_decoy", "null_noise", "pooled"):
            rows = [r for r in archive if r["layout"] == layout and (name == "pooled" or r["condition"] == name)]
            replicates = int(pc.numeric(rows, "replicates").sum())
            tests = int(pc.numeric(rows, "tests").sum())
            family_probability = pc.numeric(rows, "cluster_fw_rejections") / pc.numeric(rows, "replicates")
            shape = ("mean_icc", "mean_abs_skew", "mean_excess_kurtosis")
            diagnostics[f"{name}/{layout}"] = {
                "models": len(rows),
                **{metric: float(pc.numeric(rows, metric).mean()) for metric in shape},
                "block_familywise": pc.rate(int(pc.numeric(rows, "cluster_fw_rejections").sum()), replicates),
                "sequence_familywise": pc.rate(int(pc.numeric(rows, "case_fw_rejections").sum()), replicates),
                "block_marginal": pc.rate(int(pc.numeric(rows, "cluster_t_rejections").sum()), tests),
                "sequence_marginal": pc.rate(int(pc.numeric(rows, "case_t_rejections").sum()), tests),
                "model_spearman_with_block_familywise": {
                    metric: float(stats.spearmanr(family_probability, pc.numeric(rows, metric)).statistic)
                    for metric in shape
                },
            }
    direct = {}
    for name in ("null_decoy", "null_noise", "planted", "planted_rep"):
        rows = [r for r in seeds if r["condition"] == name]
        cell = [r for r in heads if r["condition"] == name]
        material = {
            int(r["seed"]) for r in cell if float(r["adjusted_p"]) <= 0.05 and abs(float(r["effect"])) >= threshold
        }
        direct[name] = {
            "any_flagged": pc.rate(sum(int(r["any_flagged"]) for r in rows), len(rows)),
            "any_material_flagged": pc.rate(len(material), len(rows)),
            "mean_max_abs_effect": float(pc.numeric(rows, "max_abs_effect").mean()),
            "head00_flagged": pc.rate(sum(float(r["selected_adjusted_p"]) <= 0.05 for r in rows), len(rows)),
        }
    return {"archived_calibration": diagnostics, "archived_direct_audit": direct}


def summarize(
    out: Path,
    design: dict[str, Any],
    sha: str,
    scales: dict[str, float],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    calibration = read_csv(out / "calibration.csv")
    planted = read_csv(out / "planted.csv")
    real = read_csv(out / "round3.csv")
    selected = tuple(design["round3"]["selected_head"])
    null_names = ("null_decoy", "null_noise")
    planted_names = ("planted", "planted_rep")
    methods: dict[str, Any] = {}
    for method in design["methods"]:
        false_flags = {}
        for name in (*null_names, "pooled"):
            rows = [row for row in calibration if row["condition"] == name or name == "pooled"]
            false_flags[name] = pc.rate(sum(int(row[method]) > 0 for row in rows), len(rows))
        power = {}
        for name in (*planted_names, "pooled"):
            rows = [
                row for row in planted if row["method"] == method and (row["condition"] == name or name == "pooled")
            ]
            power[name] = pc.rate(sum(int(row["selected_flagged"]) for row in rows), len(rows))
        real_heads = [row for row in real if row["method"] == method]
        target = next(r for r in real_heads if (int(r["layer"]), int(r["head"])) == selected)
        methods[method] = {
            "false_flags": false_flags,
            "power": power,
            "round3": {
                "adjusted_p": float(target["adjusted_p"]),
                "selected_effect": float(target["effect"]),
                "selected_flagged": bool(int(target["flagged"])),
                "n_flagged": sum(int(r["flagged"]) for r in real_heads),
                "n_original_ci_excludes_zero": sum(int(r["original_ci_excludes_zero"]) for r in real_heads),
            },
            "by_null_model": {
                f"{name}/{seed}": pc.rate(
                    sum(int(r[method]) > 0 for r in calibration if r["condition"] == name and int(r["seed"]) == seed),
                    sum(r["condition"] == name and int(r["seed"]) == seed for r in calibration),
                )
                for name in null_names
                for seed in design["replay"]["seed_indices"]
            },
        }
    nominal = [
        method
        for method, row in methods.items()
        if method not in ("median_sign_holm", "material_signflip")
        and all(row["false_flags"][name]["rate"] <= design["false_flag_bar"] for name in null_names)
    ]
    qualified = [
        method
        for method in nominal
        if all(methods[method]["power"][name]["rate"] >= design["power_bar"] for name in planted_names)
    ]
    result = {
        "design_sha256": sha,
        "scales": scales,
        "methods": methods,
        "mean_methods_meeting_rate_bar": nominal,
        "mean_methods_meeting_both_bars": qualified,
    }
    if not smoke:
        result.update(
            archive_diagnosis(
                read_csv(PLANTED / "calibration.csv"),
                read_csv(PLANTED / "per_seed.csv"),
                read_csv(PLANTED / "head_effects.csv"),
                scales["synthetic_threshold"],
            )
        )
    return result


def format_rate(result: dict[str, Any]) -> str:
    low, high = result["wilson95"]
    return f"{result['successes']}/{result['n']} ({result['rate']:.4f}, {low:.4f}-{high:.4f})"


def render_report(summary: dict[str, Any], design: dict[str, Any]) -> str:
    methods = summary["methods"]
    diagnosis = summary["archived_calibration"]
    direct = summary["archived_direct_audit"]
    nominal = ", ".join(summary["mean_methods_meeting_rate_bar"]) or "none"
    qualified = ", ".join(summary["mean_methods_meeting_both_bars"]) or "none"
    data = methods["signflip"]["round3"]
    lines = [
        "# Block sign-flip calibration",
        "",
        (
            f"Mean-null methods meeting the {design['false_flag_bar']} false-flag bar in both replayed null conditions "
            f"and the {design['power_bar']} power bar in both planted conditions: {qualified}. "
            f"Mean-null methods meeting the false-flag bar alone: {nominal}. The results are conditional on the replayed models."
        ),
        "",
        f"Frozen design SHA-256 {summary['design_sha256']}.",
        "",
        "## What failed in the archive",
        "",
        "| Condition/layout | Models | Mean ICC | Mean abs. skew | Mean excess kurtosis | Block max-t | Sequence max-t |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in diagnosis.items():
        lines.append(
            f"| {key} | {row['models']} | {row['mean_icc']:.4f} | {row['mean_abs_skew']:.4f} | "
            f"{row['mean_excess_kurtosis']:.4f} | {format_rate(row['block_familywise'])} | "
            f"{format_rate(row['sequence_familywise'])} |"
        )
    decoy = diagnosis["null_decoy/tight"]["model_spearman_with_block_familywise"]
    noise = diagnosis["null_noise/tight"]["model_spearman_with_block_familywise"]
    lines.extend(
        [
            "",
            (
                "The tight decoy pools combine within-block dependence with asymmetric, heavy-tailed block means. "
                "Centering forces the population mean to zero and leaves the skew intact. Sign flips symmetrize the reference "
                "distribution, so a zero-mean null can fail the flip test's symmetry assumption. Loose blocks still show decoy "
                "inflation. Tight noise-label pools have higher ICC and much lower rejection, so ICC alone does not explain the decoy result."
            ),
            "",
            (
                "Within the tight decoy models, Spearman associations between block family-wise rejection and ICC, absolute skew, "
                f"and excess kurtosis are {decoy['mean_icc']:.3f}, {decoy['mean_abs_skew']:.3f}, and "
                f"{decoy['mean_excess_kurtosis']:.3f}. The corresponding noise values are {noise['mean_icc']:.3f}, "
                f"{noise['mean_abs_skew']:.3f}, and {noise['mean_excess_kurtosis']:.3f}. These model-level associations "
                "describe the archive and cannot isolate the cause of inflation."
            ),
            "",
            (
                "The original uncentered audits of motif-null architectures allow genuine small mean patch effects. Across all "
                f"archived seeds, any-head flags occurred in {format_rate(direct['null_decoy']['any_flagged'])} for decoy "
                f"and {format_rate(direct['null_noise']['any_flagged'])} for noise. The corresponding material flag rates "
                f"were {format_rate(direct['null_decoy']['any_material_flagged'])} and "
                f"{format_rate(direct['null_noise']['any_material_flagged'])}. These architecture-level flags and the "
                "centered-pool false flags answer different questions."
            ),
            "",
            "## Replay and Round 3 comparison",
            "",
            (
                "Rates show numerator/denominator, proportion and descriptive 95% Wilson interval. The centered null replay "
                "reproduced the archived baseline rejection count for each replayed model. All original adjusted p-values "
                "matched for the replayed planted audits and Round 3."
            ),
            "",
            (
                "| Method | Decoy false flags | Noise false flags | Pooled false flags | Planted power | Replication power | "
                "Round 3 5/8 adjusted p | Round 3 heads flagged |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method, row in methods.items():
        fpr, power, result = row["false_flags"], row["power"], row["round3"]
        lines.append(
            f"| {method} | {format_rate(fpr['null_decoy'])} | {format_rate(fpr['null_noise'])} | "
            f"{format_rate(fpr['pooled'])} | {format_rate(power['planted'])} | {format_rate(power['planted_rep'])} | "
            f"{result['adjusted_p']:.4f} | {result['n_flagged']} |"
        )
    changed = [method for method, row in methods.items() if row["round3"]["selected_flagged"]]
    other_flags = [method for method, row in methods.items() if row["round3"]["n_flagged"]]
    selected_text = (
        ("Methods flagging the selected head include " + ", ".join(changed))
        if changed
        else ("Head 5/8 stays above the decision threshold under every method")
    )
    family_text = (
        ("Methods flagging at least one head include " + ", ".join(other_flags))
        if other_flags
        else ("Every alternative yields zero flags")
    )
    scales = summary["scales"]
    lines.extend(
        [
            "",
            (
                f"The archived Round 3 head 5/8 effect is {data['selected_effect']:.8f}, with adjusted p "
                f"{data['adjusted_p']:.4f} and {data['n_flagged']} family-wise flags. "
                f"The original pointwise intervals exclude zero for {data['n_original_ci_excludes_zero']} heads. "
                f"{selected_text}. {family_text}."
            ),
            "",
            "## Assumptions and scope",
            "",
        ]
    )
    lines.extend(f"- **{method}**. {assumption}" for method, assumption in design["methods"].items())
    lines.extend(
        [
            "",
            (
                "The sign-count test uses the signs of block means as its permutation statistic. A zero mean can coexist with an "
                "imbalanced sign distribution, so its centered-pool rejection rate measures how often it flags a mean-null family "
                "with a potentially non-null sign balance. Role swaps would require motif/sham exchangeability under a sharp null. "
                "The assay fixes the motif edit and draws constrained sham positions, so the design supplies no randomized role assignment."
            ),
            "",
            (
                f"The absolute synthetic material floor is {scales['synthetic_threshold']:.8f}. Round 3 uses a floor of "
                f"{scales['round3_threshold']:.8f} from its full-score contrast of {scales['round3_full_contrast']:.8f}. "
                "This transports a recovery fraction across score scales and is a descriptive sensitivity choice."
            ),
            "",
            (
                "Resamples within a model share a fitted network and empirical block pool. Wilson intervals describe the counts "
                "and omit model-to-model uncertainty. Only the first two seeds per condition and the tight layout were replayed. "
                "Power counts whether head (0,0) is flagged and has a coarse denominator. Across the full frozen archive, the "
                f"baseline flags head (0,0) in {format_rate(direct['planted']['head00_flagged'])} primary and "
                f"{format_rate(direct['planted_rep']['head00_flagged'])} replication models under this power definition. "
                "Round 3 applies the methods to archived data from one fitted model."
            ),
            "",
            (
                "Replay used the frozen planted master seed 20261224 with indices 0 and 1. The Round 3 baseline uses its frozen "
                "master seed 20261223. The bootstrap streams use master seed 20261226 and the spawn keys in the frozen design."
            ),
            "",
            "Run from the repository root with Python in .venv-cpu-check/Scripts/.",
            "",
            "    python tools/run_signflip_calibration.py replay --workers 8",
            "    python tools/run_signflip_calibration.py run",
            "    python tools/run_signflip_calibration.py check",
            "",
        ]
    )
    return "\n".join(lines)


def run(design: dict[str, Any], sha: str) -> None:
    receipts = OUT / "receipts"
    if not (receipts / "replay_finished.json").is_file():
        raise ValueError("Frozen replay has not completed")
    started = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    inputs = [PLANTED / f"{name}.csv" for name in ("per_seed", "head_effects", "calibration")] + [
        REAL / f"{name}.csv" for name in ("sequence_values", "head_effects", "edit_baselines")
    ]
    lineage = {
        "argv": sys.argv,
        "design_sha256": sha,
        "started_utc": started,
        "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        "code_sha256": {
            path: digest(ROOT / path)
            for path in (
                "src/signflip_calibration.py",
                "tools/run_signflip_calibration.py",
            )
        },
    }
    with (receipts / "analysis_started.json").open("x", encoding="utf-8") as handle:
        json.dump(lineage, handle, indent=2)
    try:
        per_seed, heads, archive, *_ = (read_csv(path) for path in inputs)
        primary = [row for row in per_seed if row["condition"] == "planted"]
        scale = float(np.median(np.abs(pc.numeric(primary, "selected_effect"))))
        total = float(np.median(np.abs(pc.numeric(primary, "total_contrast"))))
        threshold = design["materiality"]["fraction"] * scale
        calibration, planted = replay_outputs(design, archive, heads, threshold)
        write_csv(OUT / "calibration.csv", calibration)
        write_csv(OUT / "planted.csv", planted)
        real, scales = round3_outputs(design, scale, total)
        write_csv(OUT / "round3.csv", real)
        scales.update(
            synthetic_plant_effect=scale,
            synthetic_plant_full_contrast=total,
            synthetic_threshold=threshold,
        )
        write_csv(OUT / "scales.csv", [scales])
        summary = summarize(OUT, design, sha, scales)
        write(OUT / "summary.json", summary)
        (OUT / "report.md").write_bytes(render_report(summary, design).encode())
        replay = json.loads((receipts / "replay_finished.json").read_text())
        ended = datetime.now(UTC).isoformat()
        metadata = {
            **lineage,
            "finished_utc": ended,
            "analysis_seconds": time.perf_counter() - start,
            "replay_seconds": replay["elapsed_seconds"],
            "replay_workers": replay["workers"],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": pc.torch.__version__,
            "analysis_threads": 1,
            "scipy": scipy.__version__,
            "seeds": {
                "planted": design["replay"]["planted_master_seed"],
                "round3": design["round3"]["master_seed"],
                "alternatives": 20261226,
                "replayed_model_indices": design["replay"]["seed_indices"],
            },
            "output_sha256": {
                name: digest(OUT / name)
                for name in (
                    "calibration.csv",
                    "planted.csv",
                    "round3.csv",
                    "scales.csv",
                    "summary.json",
                    "report.md",
                )
            },
        }
        write(OUT / "run_metadata.json", metadata)
        write(
            receipts / "analysis_finished.json",
            {"finished_utc": ended, "design_sha256": sha},
        )
    except BaseException:
        write(receipts / "analysis_failed.json", {"traceback": traceback.format_exc()})
        raise


def check(design: dict[str, Any], sha: str) -> None:
    metadata = json.loads((OUT / "run_metadata.json").read_text())
    replay = json.loads((OUT / "receipts/replay_finished.json").read_text())
    if sha != metadata["design_sha256"] or sha != replay["design_sha256"]:
        raise ValueError("Design hashes disagree")
    sources = {ROOT / name: value for name, value in metadata["source_sha256"].items()}
    outputs = {OUT / name: value for name, value in metadata["output_sha256"].items()}
    blocks = {OUT / "receipts" / name: value for name, value in replay["block_csv_sha256"].items()}
    for path, expected in (sources | outputs | blocks).items():
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")
    scales = {key: float(value) for key, value in read_csv(OUT / "scales.csv")[0].items()}
    summary = summarize(OUT, design, sha, scales)
    if summary != json.loads((OUT / "summary.json").read_text()):
        raise ValueError("Recomputed CSV summary disagrees with summary.json")
    if render_report(summary, design) != (OUT / "report.md").read_text():
        raise ValueError("Recomputed report disagrees with report.md")
    print(f"check ok: {sha}", flush=True)


def smoke(design: dict[str, Any], sha: str) -> None:
    rng = np.random.default_rng(17)
    calibration: list[dict[str, Any]] = []
    planted: list[dict[str, Any]] = []
    real: list[dict[str, Any]] = []
    selected_layer, selected_head = design["round3"]["selected_head"]
    for condition_id, name in enumerate(design["replay"]["conditions"]):
        for seed in design["replay"]["seed_indices"]:
            counts = np.array([2, 1, 2, 3, 1, 1, 2, 2])
            sums = rng.standard_normal((counts.size, 3))
            if name.startswith("planted"):
                sums[:, 0] += 2 * counts
            signs = rng.choice([-1, 1], size=(127, counts.size))
            p, effects = sc.method_pvalues(
                sums,
                counts,
                signs,
                sc.alternative_rng(condition_id, seed, 0, 0, 0),
                sc.alternative_rng(condition_id, seed, 0, 0, 1),
            )
            flags = {method: head_flags(adj, effects, method, 0.05, 0.1) for method, adj in p.items()}
            if name.startswith("null"):
                calibration.append(
                    {
                        "condition": name,
                        "seed": seed,
                        "replicate": 0,
                        **{method: int(mask.sum()) for method, mask in flags.items()},
                    }
                )
            else:
                planted.extend(
                    {
                        "condition": name,
                        "seed": seed,
                        "method": method,
                        "selected_flagged": int(mask[0]),
                    }
                    for method, mask in flags.items()
                )
    for method, adj in p.items():
        real.append(
            {
                "method": method,
                "layer": selected_layer,
                "head": selected_head,
                "adjusted_p": adj[0],
                "effect": effects[0],
                "flagged": int(flags[method][0]),
                "original_ci_excludes_zero": 0,
            }
        )
    with tempfile.TemporaryDirectory() as name:
        out = Path(name)
        for stem, rows in (
            ("calibration", calibration),
            ("planted", planted),
            ("round3", real),
        ):
            write_csv(out / f"{stem}.csv", rows)
        result = summarize(out, design, sha, {}, smoke=True)
    if result["methods"]["signflip"]["false_flags"]["pooled"]["n"] != len(calibration):
        raise ValueError("Smoke test lost calibration rows")
    print("smoke ok: synthetic inputs, seed 17", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("replay", "run", "check"), nargs="?")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="synthetic comparison without inference or artifact writes",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    if bool(args.command) == args.smoke:
        parser.error("Use exactly one of replay, run, check, or --smoke")
    if args.command == "replay":
        replay_models(args.workers)
        return
    design, sha = load_design()
    if args.command == "run":
        run(design, sha)
    elif args.command == "check":
        check(design, sha)
    else:
        smoke(design, sha)


if __name__ == "__main__":
    main()

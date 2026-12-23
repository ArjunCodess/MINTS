"""Round 3 package A runner: CTCF head specificity and shuffled-readout nulls.

Modes
-----
``--smoke``      synthetic data, no model, no gate, writes nothing unless ``--out`` is given.
``--gate-only``  run the frozen-design gate (``src.round3_contract.verify_run``) and print its receipt.
``--run``        the full, run-once execution: inference lock, gate, started receipt, timing, replay,
                 validation, the 144-head grid, statistics, allowlisted outputs, finished receipt.

A failed run writes a failure receipt under ``paper/round3/heads/receipts/failed/`` and a finished receipt
with status ``failed`` or ``crashed``; nothing is ever overwritten and a failed run is never retried inside
this script. Outcomes are generated only after the gate has passed.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src import round3_contract as contract
from src import round3_heads as rh

PACKAGE = "heads"
DESIGN_PIN = "f6634c88f9aae47f12e9db7270b76da77b351529e4ec5c1ba2329a5ef9340ccc"
ENTRY_POINTS = ["tools/run_round3_heads.py", "src/round3_heads.py"]
RETAINED = "paper/round3/heads"
TEMPORARY = ".round3-tmp/heads"
RETAINED_NAMES = [
    "results.json", "summary.md", "head_effects.csv", "effect_matrix.csv", "sequence_values.csv", "edit_baselines.csv",
    "edit_scores.csv", "signflip_max_abs_t.csv", "readout_null_draws.csv", "replay_and_validation.json", "run_metadata.json",
]
TEMPORARY_NAMES = ["grid_arrays.npz"]
TORCH_THREADS = 8
TRIGGER_HOURS = 12.0


def log(message: str) -> None:
    print(f"[round3-heads {time.strftime('%H:%M:%S')}] {message}", flush=True)


def planned_outputs() -> list[str]:
    return [f"{RETAINED}/{name}" for name in RETAINED_NAMES] + [f"{TEMPORARY}/{name}" for name in TEMPORARY_NAMES]


def sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:  # never overwrites
        handle.write(text)


# --------------------------------------------------------------------------- smoke


def smoke_inputs(seed: int = 21) -> rh.AnalysisInputs:
    """Small synthetic problem with the real data layout (heads x edits x roles) and a consistent readout."""
    rng = np.random.default_rng(seed)
    pairs, features, heads, edits, sequences = 24, 6, 6, 9, 5
    chroms = ["chr1", "chr10", "chr2", "chrX"]
    x_rows, labels, pair_ids, chrom = [], [], [], []
    for pair in range(pairs):
        base = rng.normal(size=features)
        x_rows += [base + 0.3, base - 0.3]
        labels += [1, 0]
        pair_ids += [f"train:{pair}"] * 2
        chrom += [chroms[pair % 4]] * 2
    x, y = np.asarray(x_rows), np.asarray(labels)
    model, _ = rh.fit_readout(x, y)
    readout = rh.ArchivedReadout(model, 0.01, [], "synthetic", x, y, pair_ids, chrom)
    edit_sequence = np.array([0, 0, 1, 2, 2, 2, 3, 4, 4])[:edits]
    corrupted = rng.normal(size=(edits, 2))
    pooled = rng.normal(size=(heads, edits, 2, features)).astype(np.float32)
    patched = corrupted[None] + pooled.astype(np.float64) @ rh.readout_direction(model)
    return rh.AnalysisInputs(
        grid=[(i // 3, i % 3) for i in range(heads)], patched=patched, corrupted=corrupted, clean=rng.normal(size=edits),
        pooled_difference=pooled, edit_keys=[(f"synthetic{edit_sequence[e]}", e) for e in range(edits)],
        sequences=[f"synthetic{i}" for i in range(sequences)], edit_sequence=edit_sequence,
        block_codes=np.array([0, 0, 1, 2, 2]), readout=readout, selected=(1, 0),
    )


def run_smoke(out: Path | None = None) -> dict[str, Any]:
    """Model-free end-to-end run of the statistics on synthetic data with reduced draw counts."""
    design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH)
    results, files = rh.analysis_bundle(smoke_inputs(), *rh.package_streams(design), bootstrap_draws=500, signflip_draws=199, permutations=9)
    files["results.json"] = rh.json_text(results)
    files["summary.md"] = rh.summary_markdown(results, {"mode": "smoke (synthetic data, reduced draws; not an outcome)"})
    if out is not None:
        retained = (ROOT / RETAINED).resolve()
        if out.resolve() == retained or retained in out.resolve().parents:
            raise SystemExit("smoke output must not be written under the package's retained directory")
        for name, text in files.items():
            write_exclusive(out / name, text)
    return results


# --------------------------------------------------------------------------- full run


def read_archived_summary_effect(root: Path) -> float:
    path = root / "results/hardened/ctcf/interventions/confirmation_summary.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["scheme"] == "edit" and row["direction"] == "denoise":
                return float(row["mean_absolute_motif_minus_sham"])
    raise rh.HeadsError("archived primary summary row not found")


def ours_by_key(rows: list[dict[str, Any]]) -> dict[tuple[str, int, str], dict[str, float]]:
    out: dict[tuple[str, int, str], dict[str, float]] = {}
    for row in rows:
        key = (str(row["sequence_id"]), int(row["candidate_index"]), str(row["role"]))
        out[key] = {name: float(row[name]) for name in ("clean_score", "corrupted_score", "patched_score", "absolute_effect")}
    return out


def execute(root: Path, design: contract.Design, stages: dict[str, float], state: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    """The scientific run. Returns (retained files, results, replay/validation record)."""
    from dataclasses import replace

    import torch
    from threadpoolctl import threadpool_limits

    from src.config import DEFAULT_CONFIG
    from src.intervention_study import evaluate_pair
    from src.modeling import load_hooked_encoder

    def stage(name: str) -> None:
        state["stage"] = name
        stages[f"start:{name}"] = time.perf_counter()
        log(f"stage {name}")

    def done(name: str) -> None:
        stages[name] = time.perf_counter() - stages.pop(f"start:{name}")

    torch.set_num_threads(TORCH_THREADS)
    config = replace(
        DEFAULT_CONFIG,
        model=replace(DEFAULT_CONFIG.model, device="cpu", local_files_only=True),
        data=replace(DEFAULT_CONFIG.data, seed=design.data["protocol"]["original_scorer_seed"]),
    )
    frozen_scorer = design.data["scorer_reconstruction"]

    stage("load_inputs")
    readout = rh.load_archived_readout(root, grid=frozen_scorer["grid"], seed=frozen_scorer["seed"])
    rh.require(readout.digest == frozen_scorer["classifier_sha256"], "reconstructed scorer digest differs from the frozen digest")
    confirmation = rh.load_confirmation(root)
    frozen_members = design.data["memberships"]["confirmation"]
    rh.require(
        (confirmation.n_edits, confirmation.n_sequences, len(set(confirmation.block_codes.tolist()))) == (frozen_members["edits"], frozen_members["sequences"], frozen_members["blocks"]["blocks"]),
        "confirmation membership differs from the frozen counts",
    )
    bundle = load_hooked_encoder(config.model)
    bundle.hf_model.eval()
    done("load_inputs")

    stage("timing")
    edits = rh.synthetic_timing_edits(contract.stream(design, PACKAGE, "timing_sequences"))
    timing_pairs, substituted = rh.timing_pairs(edits, bundle.tokenizer)
    for pair in timing_pairs:  # one untimed warm-up pass
        evaluate_pair(bundle, pair, readout.model, config, [rh.SELECTED_HEAD])
    seconds: list[float] = []
    for _ in range(3):
        for pair in timing_pairs:
            start = time.perf_counter()
            evaluate_pair(bundle, pair, readout.model, config, [rh.SELECTED_HEAD])
            seconds.append(time.perf_counter() - start)
    median = float(np.median(seconds))
    projected = rh.timing_projection(median)
    timing = {
        "median_seconds_per_edit_pair": median, "timed_passes": len(seconds), "projected_hours_full_grid": projected,
        "trigger_hours": TRIGGER_HOURS, "fallback_triggered": projected > TRIGGER_HOURS, "roles_with_identity_substitute": substituted,
        "note": "synthetic sequences only; the frozen complement and transition edits fail the original alignment check, so the clean sequence stands in as its own corrupted sequence for the roles counted above (same forwards, no outcome)",
    }
    done("timing")
    state["timing"] = timing
    rh.require(not timing["fallback_triggered"], f"timing projects {projected:.2f} h, above the {TRIGGER_HOURS} h trigger: the reduced 45-head grid needs a dated design amendment before any result is opened")

    pairs = confirmation.pairs
    stage("replay_5_8")
    single_rows = rh.single_example_rows(bundle, readout.model, config, pairs, [rh.SELECTED_HEAD], progress=log)
    rh.check_role_pairing([(str(r["sequence_id"]), int(r["candidate_index"]), str(r["role"])) for r in single_rows])
    archived = rh.archived_primary_rows(root)
    token_counts = rh.corrupted_token_counts(bundle.tokenizer, pairs)
    replay = rh.compare_replay(ours_by_key(single_rows), archived, token_counts)
    replay["device"] = "cpu"
    replay["archived_primary_mean_effect"] = read_archived_summary_effect(root)
    state["replay"] = replay  # the full record (every row) is stored before any stop, so a failure receipt holds it
    rh.check_replay(replay)  # amended rule: stops on e or c above the hard ceiling, non-finite values or differing keys
    tolerance = rh.working_tolerance(replay["max_abs_e"])
    replay["working_tolerance"] = tolerance
    done("replay_5_8")

    stage("validate_optimized")
    extra_rows = rh.single_example_rows(bundle, readout.model, config, pairs, [h for h in rh.VALIDATION_HEADS if h != rh.SELECTED_HEAD], progress=log)
    validation_grid = rh.optimized_grid(bundle, readout.model, config, pairs, list(rh.VALIDATION_HEADS))
    validation = rh.compare_optimized_to_single(
        rh.grid_score_table(validation_grid, pairs, rh.VALIDATION_HEADS),
        rh.single_score_table(single_rows + extra_rows, rh.VALIDATION_HEADS),
        tolerance, token_counts,
    )
    done("validate_optimized")
    state["validation"] = validation
    rh.require(validation["passed"], "optimized path differs from the single-example path: " + "; ".join(validation["failures"]))

    stage("grid")
    grid_heads = rh.head_grid()
    grid = rh.optimized_grid(bundle, readout.model, config, pairs, grid_heads, progress=log)
    done("grid")
    for name in ("patched_score", "corrupted_score", "clean_score", "pooled_difference"):
        rh.require(bool(np.isfinite(getattr(grid, name)).all()), f"non-finite values in {name}")
    rh.require(grid.patched_score.shape == (144, 135, 2), f"unexpected grid shape {grid.patched_score.shape}")
    slots = {head: i for i, head in enumerate(grid.heads)}
    consistency = max(
        float(np.abs(grid.patched_score[slots[head]] - validation_grid.patched_score[i]).max())
        for i, head in enumerate(validation_grid.heads)
    )
    temporary = root / TEMPORARY
    temporary.mkdir(parents=True, exist_ok=True)
    np.savez(temporary / "grid_arrays.npz", patched=grid.patched_score, corrupted=grid.corrupted_score, clean=grid.clean_score, pooled_difference=grid.pooled_difference)

    stage("statistics")
    keys = [(pair["motif"]["sequence_id"], int(pair["candidate_index"])) for pair in pairs]
    data = rh.AnalysisInputs(
        grid=grid_heads, patched=grid.patched_score, corrupted=grid.corrupted_score, clean=grid.clean_score,
        pooled_difference=grid.pooled_difference, edit_keys=keys, sequences=confirmation.sequences,
        edit_sequence=confirmation.edit_sequence, block_codes=confirmation.block_codes, readout=readout,
    )
    with threadpool_limits(limits=1):
        results, files = rh.analysis_bundle(data, *rh.package_streams(design), progress=log)
    done("statistics")

    selected_effect = results["selected_head"]["effect"]
    record = {
        "timing": timing, "replay": replay, "optimized_vs_single": validation,
        "grid_vs_validation_batch_max_abs": consistency,
        "selected_head_effect_grid": selected_effect,
        "selected_head_effect_archived": replay["archived_primary_mean_effect"],
        "selected_head_effect_abs_difference": abs(selected_effect - replay["archived_primary_mean_effect"]),
        "device": "cpu", "precision": "float32",
        "sequence_tokenization_positions": "edit scheme, positions from the clean tokenization as in the original code path",
    }
    files["results.json"] = rh.json_text(results)
    files["replay_and_validation.json"] = rh.json_text(record)
    extra = {
        "replay max abs difference of e = patched - corrupted vs archive": f"{replay['max_abs_e']:.3e} (working tolerance {tolerance:.0e})",
        "replay max abs difference of the edit contrast c vs archive": f"{replay['max_abs_c']:.3e}",
        "replay max abs raw score difference (descriptive)": f"{replay['raw']['max_abs']:.3e}; rows above 2e-4: {len(replay['raw']['rows_above_ceiling'])}",
        "optimized vs single-example max abs difference of e and c": f"{validation['max_abs_e']:.3e} and {validation['max_abs_c']:.3e}",
        "projected full-grid hours from synthetic timing": f"{projected:.2f}",
    }
    files["summary.md"] = rh.summary_markdown(results, extra)
    return files, results, record


def run_full(args: argparse.Namespace) -> int:
    root = ROOT
    design = contract.load_design_path(root / contract.DESIGN_RELPATH, expected_sha256=DESIGN_PIN)
    outputs = planned_outputs()
    wall_start = time.perf_counter()
    lock_root = (args.lock_root or root).resolve()
    lock = rh.acquire_inference_lock(lock_root, "A (heads)", poll_seconds=args.poll_seconds, log=log)
    lock_wait = time.perf_counter() - wall_start
    try:
        gate = contract.verify_run(PACKAGE, expected_design_sha256=DESIGN_PIN, root=root, outputs=outputs, entry_points=ENTRY_POINTS)
        log(f"gate passed; freeze commit {gate.get('freeze_commit')}")
        run_start = time.perf_counter()
        index = contract.begin_run(root, design, PACKAGE, {
            "argv": sys.argv, "head": git_head(), "design_sha256": DESIGN_PIN, "gate": gate, "pid": os.getpid(),
            "seed": design.seed, "streams": design.data["protocol"]["streams"][PACKAGE], "started_unix": time.time(),
        })
        stages: dict[str, float] = {}
        state: dict[str, Any] = {"stage": "begin"}
        try:
            files, results, _record = execute(root, design, stages, state)
            elapsed = time.perf_counter() - run_start
            from importlib import metadata

            import torch
            metadata_payload = {
                "elapsed_seconds": elapsed, "stage_seconds": {k: v for k, v in stages.items() if not k.startswith("start:")},
                "lock_wait_seconds": lock_wait, "lock_root": str(lock_root), "run_root": str(root), "peak_memory_bytes": rh.peak_memory_bytes(),
                "temporary_bytes": rh.directory_bytes(root / TEMPORARY), "python": sys.version, "platform": platform.platform(),
                "processor": platform.processor(), "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                "versions": {name: metadata.version(name) for name in sorted(design.data["environment"]["packages"])},
                "head": git_head(), "design_sha256": DESIGN_PIN, "argv": sys.argv, "seed": design.seed,
                "note": "timing, memory and disk are metadata and are not part of the deterministic content",
            }
            retained = root / RETAINED
            hashes: dict[str, str] = {}
            for name, text in files.items():
                write_exclusive(retained / name, text)
                hashes[name] = sha256_path(retained / name)
            metadata_payload["retained_bytes"] = rh.directory_bytes(retained)
            write_exclusive(retained / "run_metadata.json", rh.json_text(metadata_payload))
            hashes["run_metadata.json"] = sha256_path(retained / "run_metadata.json")
            contract.finish_run(root, design, PACKAGE, index, "success", {"outputs_sha256": hashes, "elapsed_seconds": elapsed})
            log(f"success in {elapsed / 60:.1f} min; selected head effect {results['selected_head']['effect']:.6f}")
            return 0
        except BaseException as error:
            status = "failed" if isinstance(error, Exception) else "crashed"
            payload = {
                "run": index, "stage": state.get("stage"), "error_type": type(error).__name__, "message": str(error),
                "traceback": traceback.format_exc(), "argv": sys.argv, "head": git_head(), "timing": state.get("timing"),
                "replay": state.get("replay"), "optimized_vs_single": state.get("validation"),
                "elapsed_seconds": time.perf_counter() - run_start,
            }
            receipt = contract.write_failure_receipt(root, design, PACKAGE, json.loads(rh.json_text(payload)))
            contract.finish_run(root, design, PACKAGE, index, status, {"failure_receipt": str(receipt.relative_to(root)), "stage": state.get("stage")})
            log(f"{status} at stage {state.get('stage')}: {error}; receipt {receipt.relative_to(root)}")
            if isinstance(error, Exception):
                return 1
            raise
    finally:
        rh.release_inference_lock(lock)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="synthetic, model-free end-to-end check")
    mode.add_argument("--gate-only", action="store_true", help="run only the frozen-design gate")
    mode.add_argument("--run", action="store_true", help="the full run-once execution")
    parser.add_argument("--out", type=Path, default=None, help="smoke only: directory for the synthetic files")
    parser.add_argument("--poll-seconds", type=float, default=30.0, help="inference lock polling interval")
    parser.add_argument(
        "--lock-root", type=Path, default=None,
        help="repository whose .round3-tmp/inference.lock serializes heavy inference (default: this checkout)",
    )
    args = parser.parse_args(argv)
    if args.smoke:
        results = run_smoke(args.out)
        print(rh.json_text({"observations": results["observations"], "selected_head": results["selected_head"]["effect"]}))
        return 0
    if args.gate_only:
        receipt = contract.verify_run(PACKAGE, expected_design_sha256=DESIGN_PIN, root=ROOT, outputs=planned_outputs(), entry_points=ENTRY_POINTS)
        print(json.dumps(receipt, indent=2, sort_keys=True, default=str))
        return 0
    return run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Run, freeze and check the synthetic planted-mechanism control (see ``src/planted_control.py``).

Commands::

    python tools/run_planted_control.py freeze            # write paper/planted/design.json + design.sha256, once
    python tools/run_planted_control.py run               # the single final run against the frozen design
    python tools/run_planted_control.py check             # recompute summary.json and report.md from the per-seed CSVs
    python tools/run_planted_control.py pilot --seeds 2   # development runs on disjoint seeds (offset 1000)
    python tools/run_planted_control.py smoke             # freeze + run + check on tiny settings in a temp directory

``run`` refuses to start unless the design file has the recorded SHA-256 and the code has the recorded hashes, and refuses
to start twice (``receipts/run_started.json``). A failed run writes ``receipts/run_failed.json`` and keeps whatever finished.
``check`` never trains anything and never writes: it verifies the stored files against the design and recomputes every
reported number from the per-seed CSVs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent import futures
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import planted_control as pc

DEFAULT_OUT = ROOT / "paper" / "planted"
CODE_FILES = ("src/planted_control.py", "tools/run_planted_control.py", "src/round3_heads.py")
OUTPUT_FILES = (
    "per_seed.csv", "head_effects.csv", "calibration.csv", "anchor.csv", "summary.json", "report.md", "run_metadata.json",
)


class RunnerError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def lf_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def file_sha256_lf(path: Path) -> str:
    return pc.sha256_text(lf_text(path))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def code_hashes() -> dict[str, str]:
    return {name: file_sha256_lf(ROOT / name) for name in CODE_FILES}


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()

    return {"head": run("rev-parse", "HEAD"), "dirty_paths": run("status", "--porcelain").splitlines()}


def environment() -> dict[str, Any]:
    import numpy
    import scipy
    import torch

    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "torch": torch.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
        "torch_threads_per_job": 1, "logical_cpus": multiprocessing.cpu_count(),
    }


def load_design(out: Path) -> tuple[dict[str, Any], str]:
    design_path, sha_path = out / "design.json", out / "design.sha256"
    if not design_path.exists() or not sha_path.exists():
        raise RunnerError("design.json / design.sha256 missing: run `freeze` first")
    digest = file_sha256_lf(design_path)
    recorded = sha_path.read_text(encoding="utf-8").split()[0]
    if digest != recorded:
        raise RunnerError(f"design.json hash {digest} differs from recorded {recorded}")
    return json.loads(lf_text(design_path)), digest


# --------------------------------------------------------------------------- freeze


def command_freeze(out: Path, smoke: bool) -> None:
    if (out / "design.json").exists():
        raise RunnerError("design.json already exists; the design is frozen once")
    params = pc.Params()
    if smoke:
        params = pc.smoke_params(params)
    pilot = out / "receipts" / "pilot" / "pilot_summary.json"
    pilot_hash = file_sha256_lf(pilot) if pilot.exists() else None
    design = pc.build_design(params, code_hashes(), smoke=smoke, pilot_receipt=pilot_hash)
    text = pc.canonical_json(design)
    write_text(out / "design.json", text)
    digest = pc.sha256_text(text)
    write_text(out / "design.sha256", f"{digest}  design.json (SHA-256 of the LF-normalised bytes)\n")
    print(f"froze {out / 'design.json'} sha256={digest}")


# --------------------------------------------------------------------------- execution


def job_list(design: dict[str, Any]) -> list[tuple[dict[str, Any], int, bool]]:
    jobs = [
        (cond, seed, cond["role"] == "null")
        for cond in design["conditions"] for seed in range(int(design["params"]["n_seeds"]))
    ]
    # Longest first: null models also run the calibration arm.
    return sorted(jobs, key=lambda j: (not j[2], j[0]["name"], j[1]))


def execute(design: dict[str, Any], out: Path, workers: int, receipts: Path) -> dict[str, Any]:
    params_dict = design["params"]
    jobs = job_list(design)
    results: dict[tuple[str, int], dict[str, Any]] = {}
    started = time.perf_counter()
    try:
        context = multiprocessing.get_context("spawn")
        with futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            pending = {
                pool.submit(pc.job_entry, (cond, seed, params_dict, calibrate)): (cond["name"], seed)
                for cond, seed, calibrate in jobs
            }
            for future in futures.as_completed(pending):
                key = pending[future]
                results[key] = future.result()
                print(f"[{len(results)}/{len(jobs)}] {key[0]} seed {key[1]} done in {results[key]['seconds']:.1f}s", flush=True)
    except BaseException as exc:
        receipts.mkdir(parents=True, exist_ok=True)
        write_text(receipts / "run_failed.json", pc.canonical_json({
            "failed_utc": now(), "error": repr(exc), "traceback": traceback.format_exc(),
            "completed_jobs": sorted(f"{k[0]}/{k[1]}" for k in results),
        }))
        if results:
            write_outputs_partial(results, receipts)
        raise
    wall = time.perf_counter() - started
    order = {c["name"]: i for i, c in enumerate(design["conditions"])}
    keys = sorted(results, key=lambda k: (order[k[0]], k[1]))
    per_seed = pc.csv_text(pc.JOB_COLUMNS, [results[k]["row"] for k in keys])
    head_rows = [h for k in keys for h in results[k]["heads"]]
    heads = pc.csv_text(pc.HEAD_COLUMNS, head_rows)
    calibration = pc.csv_text(pc.CALIBRATION_COLUMNS, [row for k in keys for row in results[k]["calibration"]])
    write_text(out / "per_seed.csv", per_seed)
    write_text(out / "head_effects.csv", heads)
    write_text(out / "calibration.csv", calibration)
    write_text(out / "anchor.csv", pc.csv_text(pc.ANCHOR_COLUMNS, [pc.anchor_arm(pc.Params(**params_dict))]))
    seconds = [results[k]["seconds"] for k in keys]
    peaks = [results[k]["peak_memory_bytes"] for k in keys if results[k]["peak_memory_bytes"]]
    return {
        "wall_seconds": round(wall, 1), "workers": workers, "jobs": len(jobs), "sum_job_seconds": round(sum(seconds), 1),
        "max_job_seconds": round(max(seconds), 1),
        "job_seconds": {f"{k[0]}/{k[1]}": round(results[k]["seconds"], 1) for k in keys},
        "peak_worker_memory_mib": round(max(peaks) / 2**20, 1) if peaks else None,
    }


def write_outputs_partial(results: dict[tuple[str, int], dict[str, Any]], receipts: Path) -> None:
    keys = sorted(results)
    write_text(receipts / "partial_per_seed.csv", pc.csv_text(pc.JOB_COLUMNS, [results[k]["row"] for k in keys]))


def finish_outputs(design: dict[str, Any], digest: str, out: Path, timing: dict[str, Any], started: str, argv: list[str]) -> None:
    summary_text = pc.canonical_json(pc.summarise(lf_text(out / "per_seed.csv"), lf_text(out / "head_effects.csv"), lf_text(out / "calibration.csv"), design, lf_text(out / "anchor.csv")))
    summary = json.loads(summary_text)
    write_text(out / "summary.json", summary_text)
    write_text(out / "report.md", pc.render_report(summary, design, digest))
    metadata = {
        "design_sha256": digest, "started_utc": started, "finished_utc": now(), "argv": argv, "timing": timing,
        "environment": environment(), "code_sha256_lf": code_hashes(), "git": git_state(),
        "note": "run_metadata.json records time, memory and environment; it is never compared across builds",
    }
    write_text(out / "run_metadata.json", pc.canonical_json(metadata))
    hashes = {name: file_sha256_lf(out / name) for name in OUTPUT_FILES}
    write_text(out / "receipts" / "output_hashes.json", pc.canonical_json({"sha256_lf": hashes, "design_sha256": digest}))


def command_run(out: Path, workers: int, smoke: bool) -> None:
    design, digest = load_design(out)
    marker = out / "receipts" / "run_started.json"
    if marker.exists():
        raise RunnerError("receipts/run_started.json exists: the final run is a single run; see run_failed.json or `check`")
    current = code_hashes()
    if design["code_sha256_lf"] != current:
        raise RunnerError(f"code differs from the frozen design: {design['code_sha256_lf']} vs {current}")
    started = now()
    write_text(marker, pc.canonical_json({
        "design_sha256": digest, "started_utc": started, "argv": sys.argv, "git": git_state(), "smoke": smoke,
        "code_sha256_lf": current,
    }))
    timing = execute(design, out, workers, out / "receipts")
    finish_outputs(design, digest, out, timing, started, sys.argv)
    print(f"finished in {timing['wall_seconds']}s; wrote {out}")
    command_check(out)


# --------------------------------------------------------------------------- check


def command_check(out: Path) -> None:
    design, digest = load_design(out)
    problems: list[str] = []
    failed = out / "receipts" / "run_failed.json"
    if failed.exists():
        problems.append("receipts/run_failed.json exists: the run failed (preserved, not rerun)")
    for name in OUTPUT_FILES:
        if not (out / name).exists():
            problems.append(f"missing output {name}")
    if problems:
        raise RunnerError("; ".join(problems))
    metadata = json.loads(lf_text(out / "run_metadata.json"))
    if metadata["design_sha256"] != digest:
        problems.append("run_metadata design hash differs from the design file")
    if metadata["code_sha256_lf"] != design["code_sha256_lf"]:
        problems.append("code hashes at run time differ from the frozen design")
    recorded = json.loads(lf_text(out / "receipts" / "output_hashes.json"))
    for name in OUTPUT_FILES:
        if recorded["sha256_lf"][name] != file_sha256_lf(out / name):
            problems.append(f"{name} hash differs from receipts/output_hashes.json")
    per_seed = lf_text(out / "per_seed.csv")
    heads = lf_text(out / "head_effects.csv")
    calibration = lf_text(out / "calibration.csv")
    rows = pc.parse_csv(per_seed)
    n_seeds = int(design["params"]["n_seeds"])
    names = [c["name"] for c in design["conditions"]]
    expected = {(n, s) for n in names for s in range(n_seeds)}
    seen = {(r["condition"], int(r["seed"])) for r in rows}
    if seen != expected or len(rows) != len(expected):
        problems.append("per_seed.csv does not hold exactly one row per (condition, seed)")
    n_heads = int(design["params"]["n_layers"]) * int(design["params"]["n_heads"])
    if len(pc.parse_csv(heads)) != len(expected) * n_heads:
        problems.append("head_effects.csv row count disagrees with the design")
    null_rows = sum(1 for c in design["conditions"] if c["role"] == "null") * n_seeds * len(design["params"]["calibration_layouts"])
    if len(pc.parse_csv(calibration)) != null_rows:
        problems.append("calibration.csv row count disagrees with the design")
    summary_text = pc.canonical_json(pc.summarise(per_seed, heads, calibration, design, lf_text(out / "anchor.csv")))
    if summary_text != lf_text(out / "summary.json"):
        problems.append("summary.json differs from the summary recomputed from the per-seed CSVs")
    summary = json.loads(summary_text)
    if pc.render_report(summary, design, digest) != lf_text(out / "report.md"):
        problems.append("report.md differs from the report regenerated from summary.json")
    live = code_hashes()
    if live != design["code_sha256_lf"]:
        print("note: the working-tree code no longer matches the frozen code hashes (outputs were produced by the frozen code)")
    if problems:
        raise RunnerError("check failed: " + "; ".join(problems))
    print(f"check ok: {len(rows)} per-seed rows, design {digest[:12]}, "
          f"criteria met {sum(1 for c in summary['criteria'] if c['met'])}/{len(summary['criteria'])}")


# --------------------------------------------------------------------------- pilot and smoke


def command_pilot(out: Path, seeds: int, workers: int, conditions: list[str] | None) -> None:
    """Development runs on disjoint seeds (offset 1000). Never used for the final numbers."""
    params = replace(pc.Params(), n_seeds=seeds, seed_offset=1000)
    design = pc.build_design(params, code_hashes(), smoke=False)
    if conditions:
        design["conditions"] = [c for c in design["conditions"] if c["name"] in conditions]
    pilot_dir = out / "receipts" / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    started = now()
    timing = execute(design, pilot_dir, workers, pilot_dir)
    summary = pc.summarise(
        lf_text(pilot_dir / "per_seed.csv"), lf_text(pilot_dir / "head_effects.csv"), lf_text(pilot_dir / "calibration.csv"),
        design, lf_text(pilot_dir / "anchor.csv"),
    )
    write_text(pilot_dir / "pilot_summary.json", pc.canonical_json({
        "purpose": "development pilot on seeds 1000+ (disjoint from the final seeds 0-19); informs the frozen design, not reported as a result",
        "started_utc": started, "timing": timing, "seeds": seeds, "params": design["params"], "summary": summary,
    }))
    print(f"pilot written to {pilot_dir}")


def command_smoke(workers: int) -> None:
    with tempfile.TemporaryDirectory(prefix="planted-smoke-", dir=ROOT / ".test-tmp") as raw:
        out = Path(raw)
        command_freeze(out, smoke=True)
        command_run(out, workers, smoke=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=["freeze", "run", "check", "pilot", "smoke"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=2, help="pilot only")
    parser.add_argument("--conditions", nargs="*", default=None, help="pilot only")
    parser.add_argument("--smoke", action="store_true", help="alone: freeze+run+check on tiny settings in a temp directory")
    args = parser.parse_args()
    if args.command is None:
        if not args.smoke:
            parser.error("a command is required (or --smoke)")
        args.command = "smoke"
    try:
        if args.command == "freeze":
            command_freeze(args.out, args.smoke)
        elif args.command == "run":
            command_run(args.out, args.workers, args.smoke)
        elif args.command == "check":
            command_check(args.out)
        elif args.command == "pilot":
            command_pilot(args.out, args.seeds, args.workers, args.conditions)
        else:
            (ROOT / ".test-tmp").mkdir(exist_ok=True)
            command_smoke(args.workers)
    except RunnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Round 3 package B runner: native endpoint noise floor and responsiveness.

Modes (exactly one):

``--smoke``       synthetic model and data in a throwaway directory; no gate, no real outcome.
``--gate-only``   run the Round 3 execution gate and print its receipt; generates nothing.
``--timing-only`` frozen synthetic timing of the real model (holds the inference lock); generates nothing.
``--run``         the full, run-once execution: lock, gate, started receipt, inference, outputs, finished receipt.

The full run uses ``src.round3_contract.verify_run`` and the run receipts of that module, writes only the
allowlisted outputs and never overwrites anything. Use the CPU environment whose package versions the design
froze (``.venv-cpu-check``); the design check refuses any other versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src import round3_contract as contract
from src import round3_native as native

DESIGN_SHA256 = "5b0c0cc568a754ed0ae3dda409609328769fc3e24f731585f9530fb14027545f"
PACKAGE = "native"
PACKAGE_ID = "B"
ENTRY_POINTS = ("tools/run_round3_native.py", "src/round3_native.py")
RETAINED = "paper/round3/native"
TEMPORARY = ".round3-tmp/native"
LOCK_PATH = ".round3-tmp/inference.lock"
LOGITS_NAME = "logits.npz"
RETAINED_OUTPUTS = (
    "query_scores.csv",
    "case_scores.csv",
    "cluster_scores.csv",
    "intervals.csv",
    "summary.json",
    "report.md",
    "run_metadata.json",
)
TORCH_THREADS = 8


def output_paths() -> list[str]:
    return [f"{RETAINED}/{name}" for name in RETAINED_OUTPUTS] + [f"{TEMPORARY}/{LOGITS_NAME}"]


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def log(message: str) -> None:
    print(f"[{datetime.now(UTC):%H:%M:%S}] {message}", flush=True)


def gate(root: Path = ROOT) -> dict[str, Any]:
    return contract.verify_run(
        PACKAGE,
        root=root,
        expected_design_sha256=DESIGN_SHA256,
        outputs=output_paths(),
        entry_points=list(ENTRY_POINTS),
    )


def load_bundle() -> tuple[Any, dict[str, Any]]:
    """The pinned pretrained MLM on the CPU (offline, no fallback encoder)."""
    from dataclasses import replace

    import torch

    from src.config import DEFAULT_CONFIG
    from src.native_endpoint import load_native_mlm

    torch.set_num_threads(TORCH_THREADS)
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    return load_native_mlm(replace(DEFAULT_CONFIG.model, device="cpu", local_files_only=True))


def environment_info() -> dict[str, Any]:
    from importlib import metadata

    names = ("torch", "transformers", "tokenizers", "numpy", "pandas", "scipy", "scikit-learn", "safetensors")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_threads": TORCH_THREADS,
        "packages": {name: metadata.version(name) for name in names},
    }


def directory_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exclusive_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:  # never overwrites
        handle.write(data)


# --------------------------------------------------------------------------- smoke


def run_smoke(directory: Path) -> dict[str, Any]:
    """Whole pipeline on a tiny random synthetic MLM. Not a scientific outcome; touches no archived data."""
    design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
    bundle = native.synthetic_bundle(seed=3)
    cases = native.synthetic_cases(seed=3)
    records, logits = native.score_cases(bundle, cases)
    archived = native.archive_from_records(cases, records)
    rng = contract.stream(design, PACKAGE, "block_bootstrap")
    summary, files = native.evaluate(
        cases, archived, records, logits, rng, design_sha256=design.sha256, cluster_scores=None, expected_counts=None
    )
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        exclusive_write(directory / name, data)
    log(f"smoke complete: {len(records)} queries, {summary['result']['clusters']} clusters; {summary['verdict']}")
    return {"summary": summary, "files": sorted(files)}


# --------------------------------------------------------------------------- real runs


def run_timing_only() -> int:
    design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
    with native.InferenceLock(ROOT / LOCK_PATH, PACKAGE_ID, log=log):
        bundle, _ = load_bundle()
        sequences = native.timing_sequences(contract.stream(design, PACKAGE, "timing_sequences"))
        print(json.dumps(native.time_forward(bundle, sequences), indent=2, sort_keys=True))
    return 0


def run_full(after: list[str], poll_seconds: float, max_wait_hours: float | None) -> int:
    design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
    native.wait_until_ready(
        ROOT, after, poll_seconds=poll_seconds,
        max_wait_seconds=None if max_wait_hours is None else max_wait_hours * 3600.0, log=log,
    )
    started_wall = time.time()
    started_utc = now_utc()
    with native.InferenceLock(ROOT / LOCK_PATH, PACKAGE_ID, log=log):
        log("inference lock acquired; verifying the execution gate")
        try:
            receipt = gate()
        except Exception as exc:  # noqa: BLE001 - any gate refusal is recorded; no outcome was generated
            path = contract.write_failure_receipt(
                ROOT,
                design,
                PACKAGE,
                {"stage": "gate", "error": f"{type(exc).__name__}: {exc}", "started_utc": started_utc, "command": sys.argv},
            )
            log(f"gate refused; failure receipt {path}")
            return 2
        index = contract.begin_run(
            ROOT, design, PACKAGE, {"gate": receipt, "started_utc": started_utc, "command": sys.argv, "design_sha256": DESIGN_SHA256}
        )
        _STAGE["value"] = "load"
        try:
            run_metadata = _execute(design, receipt, index, started_wall, started_utc, _set_stage)
        except BaseException as exc:  # noqa: BLE001 - every failure, including interrupts, leaves a receipt
            stage = _STAGE["value"]
            status = "crashed" if isinstance(exc, KeyboardInterrupt) else "failed"
            payload = {
                "stage": stage,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "elapsed_seconds": time.time() - started_wall,
                "ended_utc": now_utc(),
            }
            contract.finish_run(ROOT, design, PACKAGE, index, status, payload)
            contract.write_failure_receipt(ROOT, design, PACKAGE, {**payload, "run": index})
            log(f"run failed at stage {stage}: {exc}")
            return 1
        log(f"run complete in {run_metadata['elapsed_seconds']:.1f} s")
    return 0


_STAGE = {"value": "load"}


def _set_stage(value: str) -> None:
    _STAGE["value"] = value
    log(f"stage: {value}")


def _execute(design: Any, receipt: dict[str, Any], index: int, started_wall: float, started_utc: str, stage: Any) -> dict[str, Any]:
    import numpy as np
    from threadpoolctl import threadpool_limits

    from src.mapped_variant import validate_case

    stage("load archive")
    cases, archived = native.load_archive(ROOT)
    native.validate_membership(cases, archived)
    stage("load model")
    bundle, audit = load_bundle()
    stage("validate cases")
    for case in cases:
        validate_case(bundle, case)
    stage("timing")
    timing = native.time_forward(bundle, native.timing_sequences(contract.stream(design, PACKAGE, "timing_sequences")))
    log(f"timing: {timing}")
    if timing["fallback_triggered"]:
        raise contract.Round3Error(f"frozen timing projection exceeds the trigger: {timing}; a dated amendment is required")
    stage("inference")
    infer_start = time.time()
    records, logits = native.score_cases(bundle, cases, log=log)
    infer_seconds = time.time() - infer_start
    stage("cache logits")
    temp_path = ROOT / TEMPORARY / LOGITS_NAME
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    with temp_path.open("xb") as handle:
        arrays: dict[str, Any] = dict(logits)
        np.savez_compressed(handle, **arrays)
    with np.load(temp_path) as stored:
        reloaded = {key: stored[key] for key in stored.files}
    stage("evaluate")
    with threadpool_limits(limits=1, user_api="blas"):
        summary, files = native.evaluate(
            cases,
            archived,
            records,
            reloaded,
            contract.stream(design, PACKAGE, "block_bootstrap"),
            design_sha256=design.sha256,
            cluster_scores=ROOT / "results/mapped_variant/cluster_scores.csv",
        )
    stage("write outputs")
    ended_utc = now_utc()
    elapsed = time.time() - started_wall
    metadata = {
        "note": "timing, memory and disk are metadata only and are not part of the deterministic content",
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "elapsed_seconds": elapsed,
        "inference_seconds": infer_seconds,
        "timing_protocol": timing,
        "peak_memory_bytes": native.peak_memory_bytes(),
        "temporary_bytes": directory_bytes(ROOT / TEMPORARY),
        "device": "cpu",
        "environment": environment_info(),
        "model_loading": audit,
        "gate_receipt": receipt,
        "command": sys.argv,
        "forward_passes": len(records) * len(native.LOGIT_KEYS),
    }
    files["run_metadata.json"] = native.json_bytes(metadata)
    hashes = {}
    for name, data in files.items():
        exclusive_write(ROOT / RETAINED / name, data)
        hashes[name] = sha256_of(data)
    contract.finish_run(
        ROOT, design, PACKAGE, index, "success",
        {"artifacts_sha256": hashes, "elapsed_seconds": elapsed, "ended_utc": ended_utc, "verdict": summary["verdict"]},
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--gate-only", action="store_true")
    group.add_argument("--timing-only", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--after", action="append", default=[], choices=["heads", "transfer", "prediction"],
                        help="with --run: wait until this package has a finished receipt (repeatable); the order is A, B, C")
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--max-wait-hours", type=float, default=None)
    parser.add_argument("--smoke-dir", type=Path, default=None, help="directory for smoke outputs (default: a temporary one)")
    args = parser.parse_args(argv)
    if args.smoke:
        directory = args.smoke_dir or Path(tempfile.mkdtemp(prefix="round3-native-smoke-"))
        run_smoke(directory)
        return 0
    if args.gate_only:
        print(json.dumps(gate(), indent=2, sort_keys=True, default=str))
        return 0
    if args.timing_only:
        return run_timing_only()
    return run_full(args.after, args.poll_seconds, args.max_wait_hours)


if __name__ == "__main__":
    raise SystemExit(main())

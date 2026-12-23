"""Round 3 package C runner: second tokenizer (NT v2 100M) and second checkpoint.

Modes (exactly one):

``--smoke``      synthetic tree, toy tokenizers and toy model in a throwaway directory; no gate, no real outcome.
``--gate-only``  run the Round 3 execution gate and print its receipt; generates nothing.
``--run``        the full, run-once execution: wait for packages A and B to have finished, take the inference
                 lock, pass the gate, write the started receipt, compare tokenizers, extract and fit, write the
                 allowlisted outputs and the finished receipt.

The full run uses ``src.round3_contract.verify_run`` and its run receipts, writes only allowlisted outputs and
never overwrites anything. Use the CPU environment whose package versions the design froze
(``.venv-cpu-check``); the design check refuses any other versions.
"""

from __future__ import annotations

import argparse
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
from src import round3_transfer as transfer

DESIGN_SHA256 = "5b0c0cc568a754ed0ae3dda409609328769fc3e24f731585f9530fb14027545f"
PACKAGE = "transfer"
PACKAGE_ID = "C"
ENTRY_POINTS = ("tools/run_round3_transfer.py", "src/round3_transfer.py")
RETAINED = "paper/round3/transfer"
TEMPORARY = ".round3-tmp/transfer"
LOCK_PATH = ".round3-tmp/inference.lock"
TEMP_REPRESENTATION = "nt_hidden_last_meanpool.npz"
RETAINED_OUTPUTS = (
    "tokenizer_pairs.csv",
    "tokenizer_transitions.csv",
    "tokenizer_summary.json",
    "replay_dnabert2.json",
    "singleton_vs_batched.json",
    "representation_audit.json",
    "prediction_test_predictions.csv",
    "prediction_metrics.csv",
    "prediction_paired_comparisons.csv",
    "prediction_selection.json",
    "results.json",
    "summary.md",
    "run_metadata.json",
)
RUN_AFTER = ("heads", "native")  # the plan serializes inference A -> B -> C
TORCH_THREADS = 8


def output_paths() -> list[str]:
    return [f"{RETAINED}/{name}" for name in RETAINED_OUTPUTS] + [f"{TEMPORARY}/{TEMP_REPRESENTATION}"]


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


def finished_packages(root: Path, packages: tuple[str, ...]) -> dict[str, bool]:
    """Whether each earlier package has a finished receipt (any status): it no longer needs the inference slot."""
    return {
        name: any((root / "paper/round3" / name / "receipts").glob("finished_[0-9][0-9][0-9][0-9].json"))
        for name in packages
    }


def wait_for_earlier_packages(root: Path, packages: tuple[str, ...], poll_seconds: float = 60.0) -> None:
    while True:
        state = finished_packages(root, packages)
        if all(state.values()):
            return
        log(f"waiting for earlier packages to finish: {state}")
        time.sleep(poll_seconds)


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


# --------------------------------------------------------------------------- smoke


def run_smoke(directory: Path) -> dict[str, Any]:
    """Whole pipeline on synthetic data. Not a scientific outcome; touches no archived data and no checkpoint."""
    design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
    jaspar = ROOT / transfer.JASPAR_PATH
    results, files, metadata = transfer.run_smoke(directory, design, jaspar)
    log(f"smoke complete: status {results['status']}, {len(files)} files, {metadata['total_seconds']:.1f} s")
    return {"status": results["status"], "files": sorted(files)}


# --------------------------------------------------------------------------- real run


def load_encoders(design: contract.Design) -> Any:
    dnabert2, nt = transfer.load_tokenizers(design)
    return transfer.make_encoders(dnabert2, nt)


def load_model(design: contract.Design) -> dict[str, Any]:
    import torch

    torch.set_num_threads(TORCH_THREADS)
    torch.set_grad_enabled(False)
    return transfer.load_nt_model(design)


_STAGE = {"value": "gate"}


def gate_with_retries(retry_seconds: float, poll_seconds: float = 60.0) -> dict[str, Any]:
    """The gate, retried while it refuses (for example while another package's files are being committed)."""
    deadline = time.time() + retry_seconds
    while True:
        try:
            return gate()
        except Exception as exc:  # noqa: BLE001
            if time.time() >= deadline:
                raise
            log(f"gate refused ({type(exc).__name__}: {str(exc).splitlines()[0][:200]}); retrying in {poll_seconds:g} s")
            time.sleep(poll_seconds)


def run_full(wait: bool = True, gate_retry_minutes: float = 30.0) -> int:
    design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
    started_wall = time.time()
    started_utc = now_utc()
    if wait:
        wait_for_earlier_packages(ROOT, RUN_AFTER)
    with transfer.inference_lock(ROOT / LOCK_PATH, PACKAGE_ID, log=log) as lock_info:
        log("inference lock acquired; verifying the execution gate")
        try:
            receipt = gate_with_retries(gate_retry_minutes * 60)
        except Exception as exc:  # noqa: BLE001 - any gate refusal is recorded; no outcome was generated
            path = contract.write_failure_receipt(
                ROOT, design, PACKAGE,
                {"stage": "gate", "error": f"{type(exc).__name__}: {exc}", "started_utc": started_utc, "command": sys.argv},
            )
            log(f"gate refused; failure receipt {path}")
            return 2
        index = contract.begin_run(
            ROOT, design, PACKAGE,
            {"gate": receipt, "started_utc": started_utc, "command": sys.argv, "design_sha256": DESIGN_SHA256},
        )
        _STAGE["value"] = "run"
        out_dir = ROOT / RETAINED
        files: dict[str, str] = {}
        try:
            results, files, metadata = transfer.run_package(
                ROOT, design, out_dir, ROOT / TEMPORARY,
                encoder_factory=lambda: load_encoders(design),
                model_loader=lambda: load_model(design),
                lock_path=None,  # already held by this process
            )
        except BaseException as exc:  # noqa: BLE001 - every failure, including interrupts, leaves a receipt
            status = "crashed" if isinstance(exc, KeyboardInterrupt) else "failed"
            payload = {
                "stage": _STAGE["value"],
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "elapsed_seconds": time.time() - started_wall,
                "ended_utc": now_utc(),
                "retained_outputs": sorted(p.name for p in out_dir.iterdir() if p.name != "receipts") if out_dir.is_dir() else [],
            }
            contract.finish_run(ROOT, design, PACKAGE, index, status, payload)
            contract.write_failure_receipt(ROOT, design, PACKAGE, {**payload, "run": index})
            log(f"run failed: {exc}")
            return 1
        ended_utc = now_utc()
        run_metadata = {
            "note": "timing, memory and disk are metadata only and are not part of the deterministic content",
            "started_utc": started_utc,
            "ended_utc": ended_utc,
            "elapsed_seconds": time.time() - started_wall,
            "lock_wait_seconds": lock_info["waited_seconds"],
            "stage_metadata": metadata,
            "temporary_bytes": directory_bytes(ROOT / TEMPORARY),
            "retained_bytes_before_metadata": sum((out_dir / n).stat().st_size for n in files),
            "device": "cpu",
            "environment": environment_info(),
            "gate_receipt": receipt,
            "command": sys.argv,
        }
        files["run_metadata.json"] = transfer.write_new(out_dir / "run_metadata.json", transfer.dumps(run_metadata))
        complete = results["status"] == "complete"
        payload = {
            "artifacts_sha256": files,
            "elapsed_seconds": run_metadata["elapsed_seconds"],
            "ended_utc": ended_utc,
            "result_status": results["status"],
            "prediction_status": results["prediction"]["status"],
        }
        if not complete:
            payload["prediction_not_run_reason"] = results["prediction"].get("reason")
        contract.finish_run(ROOT, design, PACKAGE, index, "success" if complete else "failed", payload)
        if not complete:
            contract.write_failure_receipt(ROOT, design, PACKAGE, {**payload, "run": index, "stage": "prediction"})
        log(f"run finished: {results['status']} in {run_metadata['elapsed_seconds']:.1f} s")
    return 0 if complete else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--gate-only", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=None, help="directory for smoke outputs (default: a temporary one)")
    parser.add_argument("--gate-retry-minutes", type=float, default=30.0, help="keep retrying a refused gate this long")
    parser.add_argument("--no-wait-for-earlier", action="store_true", help="do not wait for packages A and B (deliberate override)")
    args = parser.parse_args(argv)
    if args.smoke:
        directory = args.smoke_dir or Path(tempfile.mkdtemp(prefix="round3-transfer-smoke-"))
        run_smoke(directory)
        return 0
    if args.gate_only:
        print(json.dumps(gate(), indent=2, sort_keys=True, default=str))
        return 0
    return run_full(wait=not args.no_wait_for_earlier, gate_retry_minutes=args.gate_retry_minutes)


if __name__ == "__main__":
    raise SystemExit(main())

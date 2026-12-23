"""Run Package D (alternative prediction regularization) of Round 3 through the frozen gate.

    python tools/run_round3_prediction.py --check-gate   # verify only, writes nothing
    python tools/run_round3_prediction.py --smoke --out DIR   # synthetic data, no gate, no retained output
    python tools/run_round3_prediction.py                # the single real run
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits

from src import round3_contract as contract
from src import round3_prediction as rp

DESIGN_SHA256 = "5b0c0cc568a754ed0ae3dda409609328769fc3e24f731585f9530fb14027545f"
PACKAGE = "prediction"
RETAINED = "paper/round3/prediction"
OUTPUT_NAMES = ("validation_scores.csv", "test_metrics.csv", "paired_intervals.csv", "test_predictions.csv",
                "results.json", "summary.md", "run_metadata.json")
ENTRY_POINTS = ("tools/run_round3_prediction.py", "src/round3_prediction.py")


def peak_memory_mb() -> float | None:
    """Peak working set of this process (Windows) or maximum resident set (POSIX); metadata only."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):  # type: ignore[attr-defined]
                return counters.PeakWorkingSetSize / 2**20
            return None
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:  # noqa: BLE001 - metadata only
        return None


def compute(data: dict[str, Any], rng: np.random.Generator, draws: int, root: Path | None) -> tuple[dict[str, str], dict[str, Any]]:
    clusters = rp.held_out_blocks(data)
    resamples = rp.block_draws(clusters, rng, draws)
    y = data["labels"]["test"]
    with threadpool_limits(limits=1):
        analysis = rp.analyse(data, resamples)
    rows = rp.comparisons(y, analysis["predictions"], resamples)
    replay: dict[str, Any] = {}
    if root is not None:
        frozen = contract.load_design_path(root / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
        digests = frozen.package(PACKAGE)["estimands"]["replay"]["archived_classifier_sha256"]
        replay = rp.verify_replay(analysis, data, digests, root)
    return rp.render_outputs(data, analysis, rows, clusters, replay, draws, {}), {"analysis": analysis}


def smoke(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    data = rp.synthetic_cohort()
    design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
    rng = contract.stream(design, PACKAGE, "block_bootstrap")
    outputs, _ = compute(data, rng, 200, None)
    for name, text in outputs.items():
        (out / name).write_text(text, encoding="utf-8")
    print(f"smoke ok: {sorted(outputs)} -> {out}")
    return 0


def versions() -> dict[str, str]:
    names = ("numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")
    return {n: metadata.version(n) for n in names} | {"python": platform.python_version()}


def real_run(check_only: bool) -> int:
    outputs = [f"{RETAINED}/{name}" for name in OUTPUT_NAMES]
    start = time.perf_counter()
    try:
        receipt = contract.verify_run(PACKAGE, root=ROOT, expected_design_sha256=DESIGN_SHA256, outputs=outputs,
                                      entry_points=ENTRY_POINTS)
    except Exception as error:  # noqa: BLE001 - any gate refusal is recorded
        print(f"gate refused: {type(error).__name__}: {error}", file=sys.stderr)
        if not check_only:
            try:
                design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
                path = contract.write_failure_receipt(ROOT, design, PACKAGE, {
                    "stage": "gate", "error": f"{type(error).__name__}: {error}", "argv": sys.argv,
                    "design_sha256": DESIGN_SHA256})
                print(f"failure receipt: {path}", file=sys.stderr)
            except Exception as inner:  # noqa: BLE001 - the refusal stands even if the receipt cannot be written
                print(f"could not write failure receipt: {inner}", file=sys.stderr)
        return 2
    print(f"gate passed in {time.perf_counter() - start:.1f}s; freeze {receipt['freeze_commit']}")
    if check_only:
        return 0
    design = contract.load_design_path(ROOT / contract.DESIGN_RELPATH, expected_sha256=DESIGN_SHA256)
    index = contract.begin_run(ROOT, design, PACKAGE, {"argv": sys.argv, "gate": receipt, "versions": versions(),
                                                        "blas_threads": 1, "seed": rp.SEED, "draws": rp.DRAWS})
    began = time.perf_counter()
    try:
        data = rp.load_cohort(ROOT)
        rng = contract.stream(design, PACKAGE, "block_bootstrap")
        texts, _ = compute(data, rng, rp.DRAWS, ROOT)
        fitted = time.perf_counter() - began
        directory = ROOT / RETAINED
        directory.mkdir(parents=True, exist_ok=True)
        hashes: dict[str, str] = {}
        for name, text in texts.items():
            with (directory / name).open("xb") as handle:
                handle.write(text.encode("utf-8"))
            hashes[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        disk = sum(p.stat().st_size for p in directory.glob("*") if p.is_file())
        metadata_text = json.dumps({"seconds_total": time.perf_counter() - began, "seconds_compute": fitted,
                                    "peak_memory_mb": peak_memory_mb(), "retained_bytes_before_metadata": disk,
                                    "versions": versions(), "blas_threads": 1, "head": receipt["head_commit"],
                                    "output_sha256": hashes}, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with (directory / "run_metadata.json").open("xb") as handle:
            handle.write(metadata_text.encode("utf-8"))
        contract.finish_run(ROOT, design, PACKAGE, index, "success", {"output_sha256": hashes,
                                                                      "seconds": time.perf_counter() - began})
    except BaseException as error:  # noqa: BLE001 - every failure leaves a receipt
        detail = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
        contract.finish_run(ROOT, design, PACKAGE, index, "failed", detail)
        contract.write_failure_receipt(ROOT, design, PACKAGE, {"stage": "run", "run": index, **detail})
        print(detail["error"], file=sys.stderr)
        return 1
    print(f"done in {time.perf_counter() - began:.1f}s")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="synthetic data; no gate; writes only under --out")
    parser.add_argument("--out", type=Path, help="smoke output directory")
    parser.add_argument("--check-gate", action="store_true", help="run the gate only; write nothing")
    args = parser.parse_args()
    if args.smoke:
        if args.out is None:
            parser.error("--smoke requires --out")
        return smoke(args.out)
    return real_run(args.check_gate)


if __name__ == "__main__":
    raise SystemExit(main())

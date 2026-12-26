"""Run the tracked offline CPU audit, build and test sequence, stopping at the first failure."""
import argparse
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TEST_TEMP_ROOT = Path(".test-tmp")
TEST_RUN_PLACEHOLDER = TEST_TEMP_ROOT / "<run>"
NEW_MODULES = ["src/mapped_robustness.py", "src/selection_bounds.py",
               "src/round2_support.py", "src/round2_benchmark.py",
               "tools/build_sensitivity.py", "tools/build_round2.py", "tools/build_round3.py",
               "tools/verify_linux_reports.py", "tools/reproduce_cpu.py", "src/reviewer_diagnostics.py", "tools/count_historical_correspondence.py",
               "src/planted_control.py", "tools/run_planted_control.py", "tools/build_blind.py", "tools/check_blind.py", "tools/build_pdfs.py",
               "src/naive_vs_repaired.py", "tools/run_naive_vs_repaired.py", "src/severity_matched.py", "tools/run_severity_matched.py",
               "src/signflip_calibration.py", "tools/run_signflip_calibration.py", "tools/build_x_reports.py"]
QUALITY = [
    ("ruff", [PY, "-m", "ruff", "check", "--isolated", "--no-cache", *NEW_MODULES]),
    ("mypy", [PY, "-m", "mypy", "--follow-imports=silent", "--ignore-missing-imports",
              "--explicit-package-bases", "--no-sqlite-cache", "--cache-dir", os.devnull, *NEW_MODULES]),
]
STEPS = [
    ("git history is complete", ["git", "rev-parse", "--is-shallow-repository"]),
    ("pip check", [PY, "-m", "pip", "check"]),
    *QUALITY,
    ("preflight", [PY, "tools/preflight.py"]),
    ("compile", [PY, "-m", "compileall", "-q", "src", "tools"]),
    ("audit variant study", [PY, "tools/audit_variant_study.py"]),
    ("audit ADASTRA feasibility", [PY, "tools/audit_adastra_feasibility.py"]),
    ("audit mapped variant", [PY, "tools/audit_mapped_variant.py"]),
    # Read-only frozen-design audit plus smoke benchmark; the full grid and --strict stay off CI.
    ("round 2 bundle check", [PY, "tools/build_round2.py", "check", "--bundle", "paper/round2"]),
    # Receipts, run history and headline estimands recomputed from the saved Round 3 outputs; PDFs by hash and
    # plotted coordinates. The strict regeneration stays in the Linux job (tools/verify_linux_reports.py).
    ("round 3 bundle check", [PY, "tools/build_round3.py", "check"]),
    # Synthetic planted-mechanism control (paper/planted): hashes, row structure and the summary recomputed from the saved
    # per-seed CSV files; no training. The planted tests and the blinded-copy check are surfaced as their own steps.
    ("planted control check", [PY, "tools/run_planted_control.py", "check"]),
    ("planted control tests", [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_planted_control.py", "tests/test_planted_manuscript_claims.py"]),
    # Naive-versus-repaired (X1), severity-matched (X2) and sign-flip calibration (X3): receipts, design hashes and outputs
    # recomputed from the saved files. No model is loaded; the severity check verifies provenance and file digests only.
    ("naive vs repaired check", [PY, "tools/run_naive_vs_repaired.py", "check"]),
    ("severity matched check", [PY, "tools/run_severity_matched.py", "--check"]),
    ("signflip calibration check", [PY, "tools/run_signflip_calibration.py", "check"]),
    ("x report inserts check", [PY, "tools/build_x_reports.py", "check"]),
    ("x package tests", [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_naive_vs_repaired.py", "tests/test_severity_matched.py",
                         "tests/test_signflip_calibration.py", "tests/test_x_manuscript_claims.py"]),
    ("blinded copies check", [PY, "tools/check_blind.py"]),
    ("tests (not artifact)", [PY, "-m", "pytest", "-q", "-m", "not artifact",
                             "--basetemp", (TEST_RUN_PLACEHOLDER / "unit").as_posix()]),
    ("query correspondence", [PY, "tools/check_query_correspondence.py"]),
    ("sensitivity report check", [PY, "tools/build_sensitivity.py", "--check"]),
    ("paper artifacts", [PY, "tools/build_paper_artifacts.py"]),
    ("tests (artifact)", [PY, "-m", "pytest", "-q", "-m", "artifact",
                         "--basetemp", (TEST_RUN_PLACEHOLDER / "artifact").as_posix()]),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="print the ordered commands and exit")
    parser.add_argument("--quality-only", action="store_true", help="run only pinned ruff and mypy")
    args = parser.parse_args()
    steps = QUALITY if args.quality_only else STEPS
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1"}
    with ExitStack() as cleanup:
        run_temp = None
        for name, command in steps:
            if not args.list and "--basetemp" in command:
                if run_temp is None:
                    (ROOT / TEST_TEMP_ROOT).mkdir(exist_ok=True)
                    run_temp = Path(cleanup.enter_context(
                        TemporaryDirectory(prefix="cpu-", dir=ROOT / TEST_TEMP_ROOT)
                    )).relative_to(ROOT)
                base_arg = command.index("--basetemp") + 1
                phase = Path(command[base_arg]).relative_to(TEST_RUN_PLACEHOLDER)
                command = command.copy()
                command[base_arg] = (run_temp / phase).as_posix()

            print(f"== {name}: {' '.join(command)}", flush=True)
            if args.list:
                continue
            if name.startswith("git history"):
                shallow = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
                if shallow.stdout.strip() != "false":
                    print("Full Git history is required (clone without --depth; CI uses fetch-depth: 0).", file=sys.stderr)
                    return 1
                continue
            subprocess.run(command, cwd=ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"FAILED (exit {exc.returncode}): {' '.join(map(str, exc.cmd))}")

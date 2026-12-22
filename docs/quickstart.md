# Quickstart: run the calibration benchmark

MINTS ships a reusable statistical calibration benchmark for clustered paired differences (Round 2, package B). It simulates paired differences in standardized units, applies four interval and test procedures, and reports rejection rates, coverage, bias and RMSE with Wilson Monte Carlo intervals. The grid is 2 cluster layouts x 4 regimes x 5 effect sizes = 40 settings, 4 methods, 160 result rows. Its design, seed and acceptance bounds are frozen in [`paper/round2/design.json`](../paper/round2/design.json); the evidence and its limits are in [round2_evidence.md](round2_evidence.md). Nothing here needs a GPU, a model checkpoint or network access after installation.

## Install and run

Python 3.14 is required (`pyproject.toml` says `>=3.14`, the version used by CI and by every run below). From a clone of the repository:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
python -m pip install -e .
mints-benchmark
```

The install pulls only numpy and scipy. Use an editable install: the package is the repository's flat `src/` directory, and the default design file is read from `paper/round2/design.json` in the checkout. Elsewhere, pass `--design PATH`. No `pip install` of the dependencies listed in `requirements*.txt` is needed for the benchmark.

`mints-benchmark` runs the `smoke` profile (12 replicates per setting, 99 bootstrap and 99 sign-flip draws). It finished in under a second here. Real output, first lines (the table continues for the 32 null-effect rows, 2 layouts x 4 regimes x 4 methods):

```text
profile=smoke cells=40 methods=4 rows=160 replicates_per_cell=12 bootstrap_draws=99 sign_flip_draws=99 base_seed=2026122202
design_sha256=88d61f4e58a39f9307e974f50502e85b9db2bcc4f1b3f9d4be49f0921f3e304a
layout                         regime                           method                         type I   MC 95% interval  coverage
---------------------------------------------------------------------------------------------------------------------------------
archive                        normal_independent               cluster_percentile_bootstrap    0.083    [0.015, 0.354]     0.917
archive                        normal_independent               cluster_sign_flip               0.000    [0.000, 0.242]       n/a
archive                        normal_independent               cluster_t                       0.000    [0.000, 0.242]     1.000
```

The last line is `normal_t_calibration=not_run`. With 12 replicates the Monte Carlo intervals are wide; **a smoke run checks that the code runs and supports no scientific statement.** "type I" is the rejection rate in the effect-size-0 cells, where `cluster_percentile_bootstrap`, `cluster_sign_flip`, `cluster_t` and `paired_case_t` are the four procedures. The `normal_clustered_shared_shock` regime adds a shock shared by every case and is a deliberate stress regime in the frozen design; do not read its null-cell rejection rate as a bug.

## Full frozen protocol

```powershell
mints-benchmark --profile full --quiet --out full.json
```

The full profile (2000 replicates per setting, 999 draws each) took 54.2 s of wall-clock time on the Windows machine used here, and the final line was `normal_t_calibration=pass` (the frozen check on the `cluster_t` method in the equal-size synthetic layout under independent normal data). In that setting the rates were:

| Method | Rejection rate at effect 0 (Monte Carlo 95% interval) | Coverage |
| --- | --- | ---: |
| `cluster_percentile_bootstrap` | 0.0695 [0.0592, 0.0815] | 0.9305 |
| `cluster_sign_flip` | 0.0495 [0.0408, 0.0599] | n/a |
| `cluster_t` | 0.0475 [0.0390, 0.0577] | 0.9525 |
| `paired_case_t` | 0.0425 [0.0345, 0.0523] | 0.9575 |

`full.json` holds all 160 rows plus `design_sha256`. On that run the rows agreed with the stored `paper/round2/benchmark.json` to the bundle's cross-platform tolerance (`rel_tol=1e-9`, `abs_tol=1e-12`), and the 12-replicate rows agreed with `paper/round2/benchmark_smoke.json`, even though the fresh environment resolved numpy 2.5.5 and scipy 1.18.1 rather than the pinned 2.4.4 and 1.17.1. That comparison was run once by a script, is not part of the CLI, and was not repeated on Linux (Linux execution of Round 2 is unverified; see [round2_evidence.md](round2_evidence.md)).

## Options

| Flag | Meaning |
| --- | --- |
| `--profile smoke\|full` | Replicate and draw counts from the design (default `smoke`). |
| `--design PATH` | A design JSON with a `benchmark` object (default `paper/round2/design.json`). |
| `--out FILE`, `--force` | Write the full result as JSON; an existing file is only replaced with `--force`. |
| `--quiet` | Skip the summary table. |

The CLI validates the design against the implemented protocol and exits with status 2 and a one-line message for a missing, malformed or inconsistent design. It does not enforce the frozen design hash; it prints it (`design_sha256`) so you can compare. Use `python tools/build_round2.py check --bundle paper/round2` to verify the frozen bundle itself. The seed lives in the design, so results are a deterministic function of the design file and profile.

Without installing, `python -m src.benchmark_cli` from the repository root does the same (numpy and scipy must be importable).

## Use as a library

```python
from pathlib import Path
from src import benchmark_cli, round2_benchmark

design, digest = benchmark_cli.load_design(Path("paper/round2/design.json"), "smoke")
result = round2_benchmark.run_benchmark(benchmark_cli.archive_cluster_sizes(design), design)
```

To benchmark your own cluster layout, edit the `layouts` entries of a copy of the design. The layout named `archive` must stay and its sizes are the input multiset; `run_benchmark` rejects a design that disagrees with it. A changed design is a new protocol; it will not match the frozen bundle or its hash.

## Rest of the repository

The package install does not include the model pipeline. For the full offline CPU route (all tests, audits, ruff and mypy at pinned versions) follow [offline_cpu.md](offline_cpu.md): `python -m pip install -r requirements-cpu.txt -r requirements-quality.txt`, then `python tools/reproduce_cpu.py`. The optional extras `pip install -e ".[pipeline]"` and `".[quality]"` mirror `requirements.txt` and `requirements-quality.txt`, but `requirements-cpu.txt` remains the route for the CPU-only torch wheel. Data and model terms are in the [model and data card](model_data_card.md).

# Offline CPU reproduction

This page covers the tracked CPU route: saved-evidence audits, deterministic rebuilds, synthetic and artifact tests, the retrospective sensitivity report check and pinned static checks for the new analysis modules and the read-only Round 2 bundle check. It reruns no model, tokenizer, genome or classifier and makes no new scientific claim. The retrospective cluster-influence and selection-sensitivity diagnostics are computational stress tests on archived scores; they cannot establish biological causation, independent donors or replication. The [claim-to-evidence map](sensitivity_evidence.md) lists each saved value, its JSON path and its status.

## One command

```powershell
python -m pip install -r requirements-cpu.txt -r requirements-quality.txt
python tools/reproduce_cpu.py
```

`python tools/reproduce_cpu.py --list` prints the ordered commands and shows `<run>` in place of the generated scratch directory name. `--help` and `--list` leave scratch untouched, and `--quality-only` runs only ruff and mypy. The command stops at the first failing step and exits non-zero. CI (`.github/workflows/cpu.yml`) runs this command on Ubuntu and Windows after installing both requirement files. Steps, in order:

1. `git rev-parse --is-shallow-repository` must report `false` (full history, below).
2. `python -m pip check`.
3. `ruff check --isolated --no-cache` and `mypy --follow-imports=silent --ignore-missing-imports` (plus `--explicit-package-bases --no-sqlite-cache`) over `src/mapped_robustness.py`, `src/selection_bounds.py`, `src/round2_support.py`, `src/round2_benchmark.py`, `tools/build_sensitivity.py`, `tools/build_round2.py` and `tools/reproduce_cpu.py`. Existing modules are not linted or type-checked; they are followed silently only.
4. `tools/preflight.py`, then `python -m compileall -q src tools`.
5. `tools/audit_variant_study.py`, `tools/audit_adastra_feasibility.py`, `tools/audit_mapped_variant.py`, then `python tools/build_round2.py check --bundle paper/round2` (see [Round 2 bundle verification](#round-2-bundle-verification)).
6. `pytest -m "not artifact"` (base temp `.test-tmp/<run>/unit`), `tools/check_query_correspondence.py`.
7. `python tools/build_sensitivity.py --check`, the read-only tolerant check described under [Sensitivity report verification](#sensitivity-report-verification). It is not a byte-for-byte regeneration check; `--check --strict` is.
8. `tools/build_paper_artifacts.py`, then `pytest -m artifact` (base temp `.test-tmp/<run>/artifact`).

The runner creates a unique directory under `.test-tmp` when it reaches the first pytest step. Both pytest phases use separate subdirectories because pytest clears its base temp directory before use. The runner removes its own directory on success or failure and preserves unrelated entries under `.test-tmp`.

The script sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `PYTHONUTF8=1` for every step. It touches only tracked inputs; nothing under the git-ignored `submission/` tree is required. Package, PDF and clean-distribution verification (`tools/verify_clean_package.py`, `distribution-audit.yml`, `raw-audit.yml`) are separate routes that need ignored release resources and are not part of this command.

## Environment

- Python 3.14 (CI uses 3.14; `tools/preflight.py` rejects other minor versions). The local check environment is `.venv-cpu-check/Scripts/python.exe`.
- `requirements-cpu.txt` pins `torch==2.11.0+cpu` from the PyTorch CPU wheel index and includes `requirements.txt`, which pins the remaining packages exactly (numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, scikit-learn 1.8.0, pytest 9.0.3, and others). Preflight compares installed versions with those pins.
- `requirements-quality.txt` pins `ruff==0.17.8` and `mypy==2.5.0`. They are deliberately separate so scientific environments are unchanged.
- No GPU, network, model checkpoint, tokenizer cache, reference genome or residual cache is used. Saved scientific outputs are verified, not regenerated, and historical CUDA runs are not repeated.

## Focused runner checks

These commands were run with `$verify` set to a fresh directory under `.test-tmp`. The pytest cases cover CLI inspection, cleanup after a simulated pytest failure, and a successful retry with fresh scratch.

```powershell
.venv-cpu-check/Scripts/python.exe -B -m pytest -q -p no:cacheprovider --basetemp "$verify/pytest" tests/test_reproduce_cpu.py
.venv-cpu-check/Scripts/python.exe -B -m ruff check --isolated --no-cache tools/reproduce_cpu.py tests/test_reproduce_cpu.py
.venv-cpu-check/Scripts/python.exe -B -m mypy --explicit-package-bases --follow-imports=silent --ignore-missing-imports --no-sqlite-cache --cache-dir NUL tools/reproduce_cpu.py tests/test_reproduce_cpu.py
```

## Sources and hashes

Inputs are the tracked files in the repository; integrity is checked against recorded SHA-256 values rather than assumed:

- Frozen scientific outputs under `results/` and their source snapshots are verified by the audit tools, the artifact tests and the receipts they read (`results/*/report_manifest.json`, `paper/figures/lineage.json`, `paper/figures/headline_numbers.json`). The variant audit also checks the frozen baseline tag/commit tree against Git blob identities, which is why history is required.
- Inputs to the retrospective sensitivity analysis are the archived mapped-variant case scores. Their SHA-256 values at the time of writing (working-tree bytes, LF endings preserved by `.gitattributes`/`autocrlf=false`):

| File | SHA-256 |
| --- | --- |
| `results/mapped_variant/case_scores.csv` | `56313e68490c7ef9b5f13b3d52bb7a25c76b1ef74c9a5c123f78803406676f90` |
| `results/mapped_variant/cluster_scores.csv` | `c4aff10e62faca31c7a2c0e1bf3cfd1c1b4bd2d9a8ebee176708c243ddfa3b42` |
| `results/mapped_variant/cases.json` | `fb043fe6ac50e6c63f42ed5a663f16c444e9973e419846043f018f81c5060f29` |

Recompute the raw file hashes with `sha256sum` or PowerShell's `Get-FileHash`. The sensitivity report records its own input and source hashes, which `tools/build_sensitivity.py --check` re-verifies; this page does not restate generated report hashes. If the three values above disagree with the files, the evidence changed and the check must fail rather than be updated here.

## Seeds

- The general pipeline default in `src/config.py` is **1729**. The original mapped-variant protocol records **1731** in `results/mapped_variant/protocol.json` for its primary equal-cluster analysis. See `docs/mapped_variant_protocol.md` for the original bootstrap procedure.
- The retrospective cluster bootstrap and sign-flip resampling use **20261221** with **10,000** draws, the defaults in `src/mapped_robustness.py` and the constants `SEED` and `REPETITIONS` in `tools/build_sensitivity.py`. `--check` enforces these two values (and the exact command list and scope text) against the module, not against what the stored files claim, so a stored seed or draw count that differs fails even when `lineage.json` hashes were refreshed to match.

## Sensitivity report verification

`python tools/build_sensitivity.py` (re)writes `paper/sensitivity/{sensitivity.json,sensitivity.tex,sensitivity.pdf,lineage.json}`, and both it and a passing check print the sign-flip exceedance counts. `python tools/build_sensitivity.py --check` never writes. It does, in order:

1. Requires `lineage.json` and `sensitivity.json` to contain, exactly, seed `20261221`, 10,000 repetitions, the three published commands (`python tools/build_sensitivity.py`, `... --check`, `... --check --strict`) and the published scope text, and `lineage.json` to have exactly the keys `commands`, `generators`, `inputs`, `outputs`, `repetitions`, `scope`, `seed` with exactly the published input, generator and output file lists.
2. Recomputes the SHA-256 of each listed input (`results/mapped_variant/`), generator (`src/mapped_robustness.py`, `src/selection_bounds.py`, `tools/build_sensitivity.py`) and output and requires equality with `lineage.json`. Changing a generator therefore requires regenerating the outputs.
3. Re-verifies `execution.json` digests, ID sets, eligibility flags and contrast arithmetic, rebuilds the report with the published seed and draw count and compares it with `sensitivity.json`.
4. Requires `sensitivity.tex` to equal the rendering of the **stored** `sensitivity.json` byte for byte.

Numerical tolerance, exactly: stored and recomputed floats match when `math.isclose(stored, fresh, rel_tol=1e-9, abs_tol=1e-12)`. Integers, booleans, `null`, strings, key sets and list lengths must match exactly, so a one-draw change in a sign-flip count (a 1e-4 change in p) fails. Because the TeX is rendered from the stored report, drift inside the tolerance is accepted in the JSON and then appears, unchanged, in the TeX; it is bounded by the tolerance, not detected.

Hash-only limitation, exactly: the default check does **not** verify that `sensitivity.pdf` draws the numbers in the report. For the PDF it requires the SHA-256 recorded in `lineage.json`, a `%PDF-` header and a `%%EOF` trailer. A different but well-formed PDF with a refreshed lineage hash passes the default check. The default is deliberately not byte-exact on the PDF because matplotlib font embedding and library builds are not expected to be byte-identical across operating systems, and CI runs the default check on Ubuntu and Windows.

Strict option, for the publication platform:

```powershell
python tools/build_sensitivity.py --check --strict
```

After the default check, `--strict` regenerates all four outputs into a temporary directory and requires every file, including the PDF, to be byte-identical to the stored one. It was run on this Windows machine (CPython 3.14.0, matplotlib 3.10.8, numpy 2.4.4) where the tracked outputs were generated. It is not part of `tools/reproduce_cpu.py` or CI; a strict failure on another platform means only that the bytes differ there. Two local Linux container runs of `tools/verify_linux_reports.py` (2026-12-22; compressed PDF bytes differ with Debian's zlib, so PDFs are compared by decoded content) passed ([Linux reproduction](linux_reproduction.md)). `--strict` without `--check` is an error.

The sign-flip p-values are add-one Monte Carlo values, p = (1 + k) / (R + 1), where k is the number of whole-cluster sign flips whose absolute statistic is at least the observed absolute estimate (the module decides comparisons within its binary64 error bound in exact arithmetic). With R = 10,000 the floor is 1/10,001 = 0.000100; a value at the floor means no exceedance in the draws, not p = 0. The test assumes independent clusters whose effects are jointly symmetric about zero, which these data cannot establish, and it is not corrected for multiplicity or selection.

## Seeds for Round 2

The synthetic benchmark uses NumPy PCG64 with base seed **2026122202**, per-cell and per-replicate `SeedSequence([base_seed, layout_id, regime_id, effect_id, replicate_index, stream_id])` streams, 2000 replicates per cell and 999 bootstrap and 999 sign-flip draws (smoke profile: 12 replicates, 99 draws). The seed is frozen in `paper/round2/design.json`, not chosen after inspection. It is independent of the seeds above.

## Round 2 bundle verification

`python tools/build_round2.py` writes, and `check` verifies read-only, the bundle in `paper/round2/`: `support.json`, `benchmark.json`, `benchmark_smoke.json`, `figure_data.csv`, `round2.tex`, `round2.pdf` and `lineage.json`, plus the frozen `design.json` and non-canonical `run_metadata.json`. The [claim-to-evidence map](round2_evidence.md) lists each value and its JSON path.

| Command | What it does |
| --- | --- |
| `python tools/build_round2.py build --out NEW_DIR` | Writes the full bundle to a fresh directory via staging; publishes only on success. |
| `python tools/build_round2.py check --bundle paper/round2` | Validates hashes and the frozen design, recomputes support and a deterministic smoke benchmark; the PDF is checked by hash only. Run by `tools/reproduce_cpu.py` and so by CI. |
| `python tools/build_round2.py check --bundle paper/round2 --full` | Also recomputes the full 40-cell, 2000-replicate grid. The recorded bundle build spent 43.4 s on the full grid. The CPU workflow runs the smoke profile. |
| `python tools/build_round2.py check --bundle paper/round2 --full --strict` | Also requires the regenerated PDF and all outputs to be byte-identical. Publication environment only. |

Floats match with `rel_tol=1e-9`, `abs_tol=1e-12`; keys, integers, booleans, strings, nulls and list order must match exactly. The default PDF check is hash-only: it requires the `%PDF-` header, `%%EOF` trailer and the recorded SHA-256, so a different well-formed PDF with a refreshed hash would pass it; drawn content is covered by tests of artist coordinates against `figure_data.csv` and by `--strict`. `check --full --strict` passed on 2026-12-22 on the Windows machine that generated the bundle (CPython 3.14.0, numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.8). On 2026-12-22 the Linux verifier also passed once in a local Linux container (see [Linux reproduction](linux_reproduction.md) for the result and the host caveats); the hosted strict job passed on Ubuntu 24.04 at `a18b9b9` in both zlib variants in three runs (run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365); CPython 3.14.0; `round2.pdf` and `sensitivity.pdf` were compared by decoded content, not by bytes, with the system zlib, and were byte-identical with zlib-ng 2.2.4), while other Linux distributions, CPU architectures and Python patch releases other than 3.14.0 remain unverified. The default (tolerant) CPU runner passed on hosted Ubuntu and Windows in `cpu checks` run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) at `a18b9b9` (created 2026-12-22T19:32:25Z UTC) on `synthetic (ubuntu-latest)` and `synthetic (windows-latest)` (CPython 3.14.11) with the default tolerant checks (`gh run view 51150084577`); that run is not strict and certifies only its own commit. Earlier hosted runs, now outdated, are run 51007500786 at `a5d8700` and the Round 1 baseline, run 50828121507 at `7158f8c`. Since the baseline the Round 2 lineage became platform-neutral (OS and CPU live in `run_metadata.json`), `round2.pdf` is compared by decoded content (`build_round2.pdf_content_sha256`) rather than by file hash under `--strict`, and `tools/verify_linux_reports.py` plus the `linux-strict-regen` job (blocking after the three green runs) were added; see [Linux reproduction](linux_reproduction.md).

The Windows integration run used `.venv-cpu-check/Scripts/python.exe` with CPython 3.14.0. `python tools/reproduce_cpu.py` passed all steps, including ruff and mypy over seven files, 443 ordinary tests and 40 artifact tests. Both strict report checks passed, and a separate `python tools/build_paper_artifacts.py` invocation rebuilt the public paper artifacts. Round 2 lineage and run metadata record generator revision `123d41214ee7620a92935b2095d549538cbe72dc` and the frozen design records seed `2026122202`.

The same environment ran `python tools/audit_mapped_variant.py --raw --raw-root submission/release/raw_logits` (61 saved-logit cases verified) and `python tools/verify_deposit.py --data-root submission/deposit/clean-final` (125 files, 116 software files and 61 raw cases verified). These checks use local release inputs outside the tracked CPU route. The [venue checks](venue_checks.json) record the separate PDF and source ZIP verification.

## Full Git history

Clone with complete history and do not use `--depth`. CI uses `actions/checkout` with `fetch-depth: 0`. The variant audit resolves the frozen baseline tag or commit with `git rev-parse`, `git ls-tree` and `git show` and compares blob hashes; a shallow clone or an archive without `.git` fails or cannot be audited. Source archives with line-ending conversion (for example `git archive` on Windows) are not equivalent to a checkout for byte-hash checks.

## Scientific rerun limits

Passing this command shows that tracked evidence is internally consistent, the code is deterministic on CPU and the unit/artifact tests pass. On 2026-12-22 the command also exited 0 in a local Linux container (Debian 12, CPython 3.14.0; 499 non-artifact and 43 artifact tests) on a mirror of the working tree, with no LaTeX ([Linux reproduction](linux_reproduction.md)). On hosted Ubuntu and Windows the same command passed at `a18b9b9` with 500 non-artifact and 39 artifact tests on each OS (run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577); CPython 3.14.11; the local counts 502 and 43 include six git-ignored local-only tests), and the strict regeneration verifier passed on hosted Ubuntu 24.04 in both zlib variants (run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365), three runs, CPython 3.14.0). It does not rerun the DNABERT-2 scoring, the mapped-variant selection or any CTCF intervention. A fresh scientific run needs the pinned model and tokenizer, prepared hg38 and CTCF inputs, residual caches and a newly frozen protocol (`python tools/preflight.py --scientific`). The mapped endpoint is observed only after stringent selection, so cluster-size, influence and dependence diagnostics describe uncertainty of the archived conditional estimate; they do not identify effects outside eligibility, give a corrected p-value or replace independent donors, phase, genotype or replicate evidence. A new cohort or checkpoint would require separate prospective evidence. No runtime, memory or Linux scientific execution is claimed.

Remote CI is configured. Hosted run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) at `a18b9b9` passed on Ubuntu and Windows (default tolerant checks; it supersedes run 51007500786 at `a5d8700`), and the separate `linux strict regeneration` workflow (run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365) at `a18b9b9`) was observed green on hosted Ubuntu 24.04 in both zlib variants in three runs, comparing the PDFs by decoded content, not by bytes, with the system zlib. Not tested: other Linux distributions or architectures and Python patch releases other than the pinned 3.14.0; later commits are covered only by their own hosted runs. The Round 2 support audit and benchmark are retrospective and simulated: they rerun no model and say nothing about unmatched scenarios, independence or symmetry in the archive.

## Round 3 bundle verification

`python tools/build_round3.py check` (step "round 3 bundle check" of `tools/reproduce_cpu.py`) is read-only and needs no model, tokenizer or network. It verifies the frozen design and its reviews, the receipts and run history of Packages A to D, the allowlisted outputs against the hashes in the receipts, and the headline estimands, which it recomputes independently from the per-row outputs; it compares the generated report in `paper/round3/report/` with the saved outputs. `python tools/build_round3.py check --strict` additionally regenerates the whole report in a temporary directory, requires byte identity for every JSON, CSV and TeX file, compares each PDF by decoded content and requires the pinned package versions; it is part of the strict Linux verifier (`tools/verify_linux_reports.py`) and was not part of the hosted CI before the Round 3 commits (it is now run by `cpu checks` as its own step; the hosted runs of the Round 3 commits are recorded in [Round 3 evidence](round3_evidence.md)). `python tools/build_paper_artifacts.py` copies the report macros, tables and figures into `paper/generated/` and `paper/figures/` and records their hashes in `paper/figures/lineage.json`; `tests/test_round3_manuscript_claims.py` checks that those copies are exact and that the typed values in prose agree with the saved report. The strict check passed on hosted Ubuntu 24.04 with CPython 3.14.0 in both zlib variants (`cpu checks` [51341991655](https://github.com/ArjunCodess/MINTS/actions/runs/51341991655) and `linux strict regeneration` [51341991598](https://github.com/ArjunCodess/MINTS/actions/runs/51341991598) at `9986eaf`, also green at `3d84625` and `d45adc5`) and on hosted Windows with CPython 3.14.0; only comparisons of the PDFs by decoded content, not bytes, are claimed across platforms. `cpu.yml` runs Windows on CPython 3.14.0 and `ubuntu-latest` (Ubuntu 26.04, no 3.14.0 available) on the floating 3.14, where the tests that need the pinned interpreter skip with an explicit reason; `fail-fast` is off so both systems always report.

## Final-pass steps in the runner

`tools/reproduce_cpu.py` also runs `python tools/run_planted_control.py check` (design and code hashes, output hashes, row structure, and `summary.json` and `report.md` recomputed from the saved per-seed CSV files; no training), the planted-control tests and `python tools/check_blind.py` (leak check of the blinded copies in `paper/blind/`). `src/planted_control.py`, `tools/run_planted_control.py`, `tools/build_blind.py`, `tools/check_blind.py` and `tools/build_pdfs.py` are in its ruff and mypy lists. The planted control is deterministic per seed on one CPU thread but is not promised to be bitwise portable across BLAS builds, so only `check` (no retraining) is part of the route; no hosted CPU run of these steps has been recorded.

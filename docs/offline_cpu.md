# Offline CPU reproduction

This page covers the tracked CPU route: saved-evidence audits, deterministic rebuilds, synthetic and artifact tests, the retrospective sensitivity report check and pinned static checks for the new analysis modules. It reruns no model, tokenizer, genome or classifier and makes no new scientific claim. The retrospective cluster-influence and selection-sensitivity diagnostics are computational stress tests on archived scores; they cannot establish biological causation, independent donors or replication. The [claim-to-evidence map](sensitivity_evidence.md) lists each saved value, its JSON path and its status.

## One command

```powershell
python -m pip install -r requirements-cpu.txt -r requirements-quality.txt
python tools/reproduce_cpu.py
```

`python tools/reproduce_cpu.py --list` prints the ordered commands and shows `<run>` in place of the generated scratch directory name. `--help` and `--list` leave scratch untouched, and `--quality-only` runs only ruff and mypy. The command stops at the first failing step and exits non-zero. CI (`.github/workflows/cpu.yml`) runs this command on Ubuntu and Windows after installing both requirement files. Steps, in order:

1. `git rev-parse --is-shallow-repository` must report `false` (full history, below).
2. `python -m pip check`.
3. `ruff check --isolated --no-cache` and `mypy --follow-imports=silent --ignore-missing-imports` over `src/mapped_robustness.py`, `src/selection_bounds.py`, `tools/build_sensitivity.py` and `tools/reproduce_cpu.py`. Existing modules are not linted or type-checked; they are followed silently only.
4. `tools/preflight.py`, then `python -m compileall -q src tools`.
5. `tools/audit_variant_study.py`, `tools/audit_adastra_feasibility.py`, `tools/audit_mapped_variant.py`.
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

After the default check, `--strict` regenerates all four outputs into a temporary directory and requires every file, including the PDF, to be byte-identical to the stored one. It was run on this Windows machine (CPython 3.14.0, matplotlib 3.10.8, numpy 2.4.4) where the tracked outputs were generated. It has not been run on Linux or any other platform, and it is not part of `tools/reproduce_cpu.py` or CI; a strict failure on another platform means only that the bytes differ there. `--strict` without `--check` is an error.

The sign-flip p-values are add-one Monte Carlo values, p = (1 + k) / (R + 1), where k is the number of whole-cluster sign flips whose absolute statistic is at least the observed absolute estimate (the module decides comparisons within its binary64 error bound in exact arithmetic). With R = 10,000 the floor is 1/10,001 = 0.000100; a value at the floor means no exceedance in the draws, not p = 0. The test assumes independent clusters whose effects are jointly symmetric about zero, which these data cannot establish, and it is not corrected for multiplicity or selection.

## Full Git history

Clone with complete history and do not use `--depth`. CI uses `actions/checkout` with `fetch-depth: 0`. The variant audit resolves the frozen baseline tag or commit with `git rev-parse`, `git ls-tree` and `git show` and compares blob hashes; a shallow clone or an archive without `.git` fails or cannot be audited. Source archives with line-ending conversion (for example `git archive` on Windows) are not equivalent to a checkout for byte-hash checks.

## Scientific rerun limits

Passing this command shows that tracked evidence is internally consistent, the code is deterministic on CPU and the unit/artifact tests pass. It does not rerun the DNABERT-2 scoring, the mapped-variant selection or any CTCF intervention. A fresh scientific run needs the pinned model and tokenizer, prepared hg38 and CTCF inputs, residual caches and a newly frozen protocol (`python tools/preflight.py --scientific`). The mapped endpoint is observed only after stringent selection, so cluster-size, influence and dependence diagnostics describe uncertainty of the archived conditional estimate; they do not identify effects outside eligibility, give a corrected p-value or replace independent donors, phase, genotype or replicate evidence. A new cohort or checkpoint would require separate prospective evidence. No runtime, memory or Linux scientific execution is claimed.

Remote CI is configured but is not claimed to have run until a workflow run is recorded.

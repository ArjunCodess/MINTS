# Linux strict regeneration

This page covers the strict regeneration check of the two generated report bundles, `paper/sensitivity/` (`tools/build_sensitivity.py`) and `paper/round2/` (`tools/build_round2.py`), on Linux. It reruns no model and makes no new scientific claim. For the rest of the CPU route see [offline CPU reproduction](offline_cpu.md); for the Round 2 evidence see [Round 2 evidence](round2_evidence.md).

## Status

| Platform | Result | Evidence |
| --- | --- | --- |
| Windows 10 AMD64, CPython 3.14.0 (zlib-ng 1.3.1 / 2.2.4), numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.8 | Rebuild and builder checks **PASS** | 2026-12-22, at the integration commit `1cb123c` (bundle rebuilt from commit `1292521`, whose generator is that of `ae2cf29`): `python tools/verify_linux_reports.py` exited 0 with every comparison and builder check passing (two-seed builds identical apart from the `run_metadata.json` receipt, committed vs regenerated identical for both bundles, `check --full --strict` and `build_sensitivity.py --check --strict` passed). `tools/reproduce_cpu.py` also passed. |
| Linux (local Docker container: Debian 12, glibc 2.36, system zlib 1.2.13, CPython 3.14.0, numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.8, WSL2 kernel 6.6.87.2, x86-64) | **PASS** (two verifier runs, one CPU-route run) | 2026-12-22. (1) `python tools/verify_linux_reports.py` on committed state `ef8e3d1` (Round 2 bundle regenerated from its recorded revision `1292521`): two-seed builds identical for both bundles, committed vs regenerated identical for every JSON, CSV and TeX file, both PDFs identical by decoded content (compressed bytes differ: PDF recompression only), `build_sensitivity.py --check` and `build_round2.py check --full --strict` passed. First run used a local wheelhouse image variant: [`linux_container_run_2026-12-22.log`](linux_container_run_2026-12-22.log) (SHA-256 `8d427ba1045b55054bd5b6bc55c80f978193237abb9db3d79ae536aa3e76aac4`). (2) The same verifier again, run with the then-committed `Dockerfile.repro` (since removed) built unchanged and the then-documented `docker run` command, same result: [`linux_container_run_2026-12-22_committed_dockerfile.log`](linux_container_run_2026-12-22_committed_dockerfile.log) (SHA-256 `4f0f38f00d283d5de27ffcea7d0bc13a0ee67308fc49dd2f83bfea2b744ef4d3`). (3) `python tools/reproduce_cpu.py` (ruff, mypy, audits, Round 2 check, sensitivity check, `pytest -m "not artifact"`: 499 passed, paper artifacts rebuild, `pytest -m artifact`: 43 passed) exited 0 in the container on a mirror of the working tree, which includes uncommitted edits: [`linux_container_run_2026-12-22_cpu_route.log`](linux_container_run_2026-12-22_cpu_route.log) (SHA-256 `6e7a2b04d84e35a22b1e44267f91b8a77ba60dfa599fe213bd8e3da3e99fe2ce`). Read the caveats under [Local Linux run](#local-linux-run). |
| Hosted Linux (`linux-strict-regen` workflow, both zlib variants) | **PASS, observed green in 3 runs** | Hosted Ubuntu 24.04 (runner image `ubuntu24` 20261129.29.1, kernel 7.0.0-1020-azure, glibc 2.39, x86-64, CPython 3.14.0 from `actions/setup-python`), commit `a18b9b9`. Run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365), attempt 1 (2026-12-22T19:32Z; `system` job 19:36:47Z, `zlib-ng-2.2.4` job 19:39:32Z) and two re-runs of the same run (attempts 2 and 3), each with both matrix jobs green. `zlib-ng-2.2.4` variant (runtime `1.3.1.zlib-ng`, the compressor of the Windows publication interpreter): every JSON, CSV, TeX and PDF output byte-identical to the committed bundles, including the PDFs, and `build_sensitivity.py --check --strict` and `build_round2.py check --full --strict` passed. `system` variant (zlib 1.3): JSON, CSV and TeX byte-identical, and both PDFs classified `PDF recompression only` (identical decoded streams and object structure; compressed bytes differ), so **PDFs were compared by decoded content, not by bytes, and rendered pages were not compared**; `build_sensitivity.py --check --strict` was skipped by design and `build_round2.py check --full --strict` passed. The same-platform two-seed builds (`PYTHONHASHSEED` 1 and 2) were identical in every job. The paired `cpu checks` run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) at the same commit passed on Ubuntu and Windows. |

**Not tested on hosted or local Linux:** other Linux distributions (only Ubuntu 24.04 hosted and Debian 12 locally), other CPU architectures (x86-64 only; no aarch64 run), other glibc, libm or BLAS builds, and Python patch releases other than the pinned 3.14.0 (the default hosted runners now resolve `3.14` to CPython 3.14.11, as `cpu checks` run 51150084577 shows; strict mode requires the recorded Python and package versions, which is why the strict job pins 3.14.0, and strict mode was not run on 3.14.11). The hosted runs are on one commit; later commits are exercised by their own runs.

A Linux failure is a statement about that platform's output. It is not evidence that the numbers are wrong: the log classifies each difference, and the tolerant checks (`--check`, `check --full`) decide numerical agreement.

## What "strict" means

Strict means the same commit with the pinned packages reproduces every report on any OS and CPU. It does not require the same compressor:

| File | Required match | Why |
| --- | --- | --- |
| `support.json`, `benchmark.json`, `benchmark_smoke.json`, `figure_data.csv`, `round2.tex`, `design.json`, `sensitivity.json`, `sensitivity.tex` | byte for byte | Deterministic numeric and report content. |
| `paper/round2/lineage.json` | byte for byte | It records no OS, CPU, zlib or FreeType fact (see below), and it identifies `round2.pdf` by decoded content, not by file hash. |
| `round2.pdf`, `sensitivity.pdf` | identical decoded content | Compressed stream bytes depend on the zlib implementation. The comparison is described below. |
| `paper/sensitivity/lineage.json` | byte for byte, except the SHA-256 it records for `sensitivity.pdf` when that PDF is content-identical | That bundle and its generator are frozen (below), so the file hash cannot move out of this lineage. |
| `paper/round2/run_metadata.json` | present | Timestamps, durations, the observed environment and the PDF file hash as written. No rerun can reproduce it. |

### PDF content comparison

`build_round2.pdf_content_sha256` (also used by the verifier) reads the PDF in file order, decompresses every FlateDecode stream, and replaces each stream body with the SHA-256 of its decompressed bytes. It then blanks `/Length` values, integer length objects, the xref table and the `startxref` offset, which all follow from the compressed sizes, and hashes the result. Fonts, drawing operators, object structure and document info therefore still have to match exactly. The parser refuses a PDF if any stream is not FlateDecode or is not recognized, so a compressed body can never enter the digest unnoticed. Rendered pages are not compared.

The committed artifact keeps its file hash: `run_metadata.json` `pdf_sha256` for Round 2, and `lineage.json` `outputs` for the sensitivity bundle. Every check verifies the committed file against that hash. A regeneration is not required to reproduce it.

### Round 2 receipt fields

`lineage.json` keeps the receipt fields that `design.json` `bundle_checks.receipt_fields` declares, with these contents:

- `platform` is `{"python_implementation": "CPython", "operating_system_and_cpu": "not part of the receipt; ..."}`. OS, release, CPU, libc, compiler, zlib and FreeType versions and the other Matplotlib dependencies are in `run_metadata.json` `environment`.
- `package_versions` (python, numpy, scipy, matplotlib) stays. These are the pins in `requirements.txt` and the CI interpreter, so they are platform-neutral. `--strict` requires them, because the RNG streams and SciPy special functions they select determine the numbers.
- `pdf_check` records `content_sha256` and how it is computed. `artifacts` lists every bundle file except the PDF.

`check --full --strict` now requires the regenerated reports byte for byte, the regenerated PDF by decoded content, and the pinned package versions and Python implementation. It no longer compares the OS or CPU.

**Deviation from the frozen design text.** `design.json` (SHA-256 `88d61f4e…3e304a`) is unchanged. Its `bundle_checks` text still describes the strict PDF mode as `regenerated_bytes`, lists only timestamps and durations under `separate_run_metadata`, and was written when `platform` held the OS and CPU. The implementation now compares decoded content, adds the environment and PDF file hash to `run_metadata.json`, and keeps only the interpreter implementation in `platform`. No code reads those three design entries, and the analysis design, seed, grid and statistical outputs are untouched. Changing the design text would change the frozen design hash, so it was left as is.

### Sensitivity bundle limitation

`design.json` `bundle_checks.preserve_against_base_sha` freezes `paper/sensitivity/`, and `paper/sensitivity/lineage.json` records the SHA-256 of `tools/build_sensitivity.py`. Neither the bundle nor its generator can change without breaking the Round 2 preservation check and the sensitivity hash check. Therefore:

- `paper/sensitivity/lineage.json` still records the `sensitivity.pdf` file hash. The verifier accepts a difference in that field only, and only when the PDF itself is content-identical.
- `build_sensitivity.py --check --strict` still compares PDF bytes. The verifier runs it only when the regenerated `sensitivity.pdf` is byte-identical to the committed one. Otherwise it runs `--check`, and its own content comparison is the strict check.

## Command

```bash
python -m pip install -r requirements-cpu.txt
python tools/verify_linux_reports.py            # add --keep DIR to keep the clones and builds
```

The tool never reads the working tree's bundles or builds from it. It needs `git` and full history:

1. Clones `HEAD` into scratch (`git clone --shared`, `core.autocrlf=false`), so uncommitted edits are never measured and checkout bytes do not depend on the user's Git configuration. The committed `paper/sensitivity/` and `paper/round2/` in this clone are the baselines.
2. Clones the commit recorded in `paper/round2/lineage.json` (`source_revision.head`). `build_round2.py` records the commit it runs from and refuses a dirty generator snapshot, so a rebuild at any later commit differs in `lineage.json` by construction. The sensitivity bundle records no revision and is rebuilt from `HEAD`.
3. Builds both bundles twice, with `PYTHONHASHSEED=1` and `2` (exposes any set or dict hash-order dependence), each with a fresh `MPLCONFIGDIR`, `MPLBACKEND=Agg`, and `MATPLOTLIBRC`, `SOURCE_DATE_EPOCH` and `PYTHONPATH` unset. Thread counts and locale are inherited and printed.
4. Compares the two builds with each other, then the first with the committed bundle, under the rules in the table above.
5. Runs the builders' own checks on the committed bundles: `build_round2.py check --full --strict` and `build_sensitivity.py --check`, plus `build_sensitivity.py --check --strict` when the sensitivity PDF bytes were reproduced.
6. Prints the environment first (platform, packages, zlib compile and runtime version, FreeType, libc, locale, `os.linesep`, the resolved font file and its SHA-256, Matplotlib PDF settings, `numpy.show_runtime()`, and the `run_metadata.json` environment record) and a summary last. The exit status is 0 only if every comparison passes and every check passes.

### Difference classes

For each differing file the log gives the first differing offset and one class. Only the classes marked "pass" are accepted:

| Class | Meaning | Outcome |
| --- | --- | --- |
| `PDF recompression only` | every Flate stream decodes to the same bytes and the rest of the file matches once stream lengths and xref offsets are blanked | pass |
| `lineage PDF file hash only` | a `lineage.json` differs only in the hash recorded for a `.pdf` | pass for `paper/sensitivity` when its PDF passes; fail for Round 2 |
| `line endings only` | identical after CRLF to LF | fail |
| `serialization only` | parsed JSON values and order identical | fail |
| `order or float differences within report tolerance` | only key order or floats within `rel_tol=1e-9`, `abs_tol=1e-12`; each float shown with `repr` and delta | fail (byte strictness); numerically consistent |
| `PDF content differs` | decoded stream objects, fonts or document info differ (listed) | fail |
| `values or structure differ` | values outside tolerance, type, key, length or reordering of list items or CSV rows. A change in Round 2 `platform` or `package_versions` lands here | fail |
| `text differs` | first changed line of `.tex` | fail |
| `differs (diagnostic parse failed)` | a PDF the content parser refuses, or unparseable JSON or CSV | fail |

## Regenerating the Round 2 bundle

`build_round2.py build` records `HEAD` and refuses to run unless all four generator files (`src/round2_support.py`, `src/round2_benchmark.py`, `tools/build_round2.py`, `tools/build_sensitivity.py`) are committed and clean. `check` requires the recorded commit to contain exactly the current generator blobs. A generator change therefore needs two commits:

1. Commit the generator change, with everything else except `paper/round2/`.
2. From that commit, run `python tools/build_round2.py build --out NEW_DIR` (outside the repository or in an ignored path), replace the files in `paper/round2/` with those in `NEW_DIR`, and run `python tools/build_round2.py check --bundle paper/round2 --full --strict`.
3. Commit `paper/round2/`.

Between the two commits the committed bundle does not match the generator, so the CPU checks fail on the first commit alone. Push both together.

On 2026-12-22 this sequence was replayed in a scratch clone with the platform-neutral generator. Relative to the bundle built at `123d412`, `support.json`, `benchmark.json`, `benchmark_smoke.json`, `figure_data.csv`, `round2.tex`, `round2.pdf` and `design.json` were byte-identical. Only these changed:

- `lineage.json`: the `tools/build_round2.py` generator hash, `source_revision.head`, `platform` (OS and CPU removed), `pdf_check` (`content_sha256` and method replace the file hash), and `artifacts` (PDF entry removed).
- `run_metadata.json`: timestamps, durations, `head_revision`, the new `environment`, and `pdf_sha256` (`bc5c4e11…68fe`, unchanged).

## CI

`.github/workflows/linux-strict-regen.yml`, job `linux-strict-regen`, runs on push, pull request and manual dispatch on `ubuntu-24.04` with CPython **3.14.0** exactly (the interpreter in `paper/round2/lineage.json` `package_versions`; `cpu.yml` runs `ubuntu-latest` on the floating `3.14`, because that runner image is now Ubuntu 26.04 and has no CPython 3.14.0, and Windows on 3.14.0) and the pins of `requirements-cpu.txt`. It is a separate workflow, so the existing `cpu checks` jobs are unchanged. The job was non-blocking (`continue-on-error: true`) until it had been observed green. It passed in three hosted runs of commit `a18b9b9` (both matrix entries each time), so `continue-on-error` was removed and a failure of the job now fails the workflow run. The matrix has two entries, `fail-fast: false`:

- `system`: the runner's stock zlib, which is what a Linux user gets.
- `zlib-ng-2.2.4`: a diagnostic pin of the PDF compressor. It builds zlib-ng 2.2.4 with the zlib-compatible API (source tarball pinned by SHA-256) and loads it through `LD_LIBRARY_PATH`, then asserts `zlib.ZLIB_RUNTIME_VERSION == "1.3.1.zlib-ng"`, the value of the Windows publication interpreter. Observed result: with this compressor the regenerated bundles, PDFs included, were byte-identical to the Windows-committed ones in all three hosted runs; the system-zlib entry passes by decoded-content comparison only. The decoded-content rule does not depend on the compressor.

Both entries upload the regenerated bundles as an artifact for 14 days.

## Known Linux differences

1. **PDF compression library (verified on Windows and on Linux; tolerated).** Matplotlib compresses PDF streams with Python's `zlib` at level 6. The python.org Windows build of CPython 3.14.0 uses zlib-ng (`ZLIB_RUNTIME_VERSION` `1.3.1.zlib-ng`). Linux CPython links the system zlib (Debian 12 zlib 1.2.13 in the container run: both PDFs were classified `PDF recompression only`, with identical decoded streams, fonts and document info). One-shot level-6 recompression of the decoded streams of the committed PDFs reproduces 45 of 46 streams (`sensitivity.pdf`) and 55 of 56 (`round2.pdf`) with that zlib-ng. With classic zlib 1.3.2 (CPython 3.13.15) and 1.2.13 (CPython 3.12.7) it reproduces 1 of 46 and 1 of 56. A PDF rewritten with zlib 1.3.2 has the same `pdf_content_sha256`, and the verifier classifies it as `PDF recompression only`. An earlier version of this page reported 45 and 54 streams. That parser only recognized single-line stream dictionaries and missed a Form XObject in each PDF and a tiling pattern in `round2.pdf`. The new parser counts every stream and refuses a PDF it cannot fully parse.
2. **Platform record in Round 2 lineage (fixed).** `lineage.json` used to record `Windows`/`AMD64`, and `--strict` required them. The observed environment is now in `run_metadata.json`, and `--strict` no longer compares the OS or CPU.
3. **Unpinned Matplotlib dependencies (possible; no effect in the one Linux run).** `fonttools` subsets the embedded DejaVu Sans (`pdf.fonttype` 42) and is not pinned in `requirements.txt` (the Windows build used 4.66.1, recorded in `run_metadata.json`). A different version can change the decoded font stream and would show as `PDF content differs`. Pinning it would remove this risk. FreeType (2.6.1, bundled in the Matplotlib wheels) is recorded the same way. In the Linux container run fonttools was 4.69.1 against 4.66.1 for the Windows build, and the decoded font streams were still identical.
4. **BLAS-kernel-dependent L2 digests (observed, Round 3).** The frozen `archived_classifier_sha256` digests of `paper/round3/prediction` hash the raw bytes of L2 logistic-regression fits, which depend on the summation order of the BLAS kernel. On the hosted Linux and Windows runners (OpenBLAS 0.3.31.188.0, SkylakeX kernel) the refit selects the same C and reproduces the archived test probabilities to at most 8.1e-14 and the reference coefficients to at most 3.4e-14, but none of the three digests is equal to the frozen one; on the Windows 10 machine that archived them (Haswell kernel) all three are. Bitwise digests of L2 fits are therefore not portable across BLAS builds or CPU kernels. `tests/test_round3_prediction.py` asserts digest equality only on the reference BLAS and a 1e-9 numeric replay everywhere; measurements and the caveat that the reference condition is inferred are in [Round 3 evidence](round3_evidence.md) (finding 2). This is a property of the digest, not of the figures: the Round 3 report bundle, which reads only saved outputs, regenerates identically on Linux.
5. **libm-dependent floats (possible; none observed in the one Linux run).** `NormalDist().inv_cdf` (Wilson interval) uses `math.log`, and `scipy.special.stdtr`, `stdtrit` and `ndtri` use the platform C math library internally. glibc and the Windows UCRT may differ in the last unit in the last place. Any such difference would fail the byte comparison. It would show as `order or float differences within report tolerance` in the JSON reports, and possibly as a changed rounded digit in `.tex` or `figure_data.csv`. In the Linux container run (glibc 2.36, one Intel x86-64 CPU) every JSON, CSV and TeX output, including the 162,809-byte `benchmark.json`, was byte-identical to the Windows-generated bundle, so no libm difference appeared there; other CPUs and libm versions were not tried.

Ruled out from the code: line endings (every output is written with `write_bytes`, `csv` uses `lineterminator="\n"`, and `.gitattributes` marks `paper/sensitivity/**` and `paper/round2/**` as `-text`), dictionary order (`json.dumps(..., sort_keys=True)`), path separators (no output contains a filesystem path; lineage keys are literal POSIX strings), locale (no locale-aware formatting), and font lookup (Matplotlib's bundled DejaVu Sans is listed before system fonts, and the resolved file and hash are printed). Hash-order dependence and same-platform determinism are tested directly by the two-seed builds.

## Local Linux run

Docker is not needed to run this check. On any Linux machine with CPython 3.14.0, install the CPU pins and run the verifier, as the hosted `linux-strict-regen` job does:

```bash
python -m pip install -r requirements-cpu.txt
python tools/verify_linux_reports.py
```

The tool clones the committed state (`HEAD`) into scratch space, so uncommitted edits are never measured.

The 2026-12-22 runs below were made in a local Docker container (Debian 12, CPython 3.14.0, Debian's stock zlib) built from a `Dockerfile.repro` that installed `requirements-cpu.txt` and ran the verifier with the repository mounted read-only. That file was removed after the hosted job became blocking; it remains in the history at commit `5dd6e43`. The image contained no LaTeX, so no PDF was compiled on Linux; the tests do not compile PDFs.

### Result of the verifier runs (2026-12-22)

`python tools/verify_linux_reports.py` exited 0 twice: "Strict regeneration verification: PASS on Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.36". The summary lines were: environment; build sensitivity and build round2 with `PYTHONHASHSEED` 1 and 2 (PASS); `sensitivity --check` on the committed bundle; `round2 check --full --strict` on the committed bundle ("support and full grid recomputed byte for byte; PDF regenerated and compared by decoded content"); same platform, seeds 1 vs 2: sensitivity 4 identical, round2 8 identical plus the timestamp receipt; committed vs regenerated: sensitivity 2 identical, 1 PDF recompression only and 1 lineage PDF file hash only (the accepted case for the frozen bundle), round2 7 identical, 1 PDF recompression only and the timestamp receipt. `build_sensitivity.py --check --strict` was skipped by design because Debian's zlib does not reproduce the sensitivity PDF's compressed bytes. The first run used a locally built wheelhouse variant of the image ([log](linux_container_run_2026-12-22.log)); the second used the then-committed `Dockerfile.repro` (since removed) with no change ([log](linux_container_run_2026-12-22_committed_dockerfile.log); its last line, `EXIT 0`, was appended by the shell wrapper that ran it). Both measured committed state `ef8e3d1`.

### Result of the CPU route and full test suite on Linux (2026-12-22)

`python tools/reproduce_cpu.py` ran in the same image (plus `requirements-quality.txt`) and exited 0: pinned ruff and mypy over the ten listed modules, preflight, the audits, the Round 2 bundle check, `pytest -m "not artifact"` (**499 passed**, 43 deselected), the sensitivity check, `tools/build_paper_artifacts.py`, and `pytest -m artifact` (**43 passed**) ([log](linux_container_run_2026-12-22_cpu_route.log), SHA-256 `6e7a2b04d84e35a22b1e44267f91b8a77ba60dfa599fe213bd8e3da3e99fe2ce`). The log is of that run, made before this page and the three Linux-log checks in `tests/test_redteam_fixes.py` were written (those checks need the log to exist); after they were added both pytest phases were run again in the container on the updated mirror: 502 non-artifact tests passed (43 deselected), 43 artifact tests passed (502 deselected), and ruff and mypy again passed; that re-run has no saved log. Before the CPU route first passed, the Linux runs found three genuine problems, all fixed:

1. `tools/build_paper_artifacts.py` refused the historical pair files. `paper/figures/historical_correspondence.json` recorded SHA-256 digests of the pair TSVs as they are in a Windows worktree (CRLF), but the files are LF in the index, so a Linux checkout hashes differently. The digests are now of the bytes with CRLF read as LF (`sha256_text_lf` in `tools/count_historical_correspondence.py`, used by both the counter and the build; the counts themselves did not change), and `tests/test_redteam_fixes.py` checks that an LF and a CRLF copy give the recorded digests.
2. The recorded Linux log is cited by the README, the docs, `paper/main.tex`, `paper/supplement.tex` and a test, but the `*.log` rule in `.gitignore` excluded it, so a clean clone lacked it and `test_recorded_linux_container_run_is_a_pass_and_is_cited` failed. `.gitignore` now has `!docs/linux_container_run_*.log`.
3. `paper/figures/lineage.json` records the hash of `src/reviewer_diagnostics.py`, which had been hashed with CRLF line endings although `.gitattributes` makes `src/*.py` LF. The file is now LF and the lineage was rebuilt.

**What the CPU-route run measured.** The tree under test was a mirror of the Windows working tree at the time (uncommitted edits included), not committed state. It was built from `git ls-files -co --exclude-standard` plus `.git`, with text files whose index form is LF converted from CRLF to LF as a Linux checkout would have them, file modes set to 644, and two eol=crlf CSVs left CRLF. The git-ignored local-only `tests/test_submission_reporting.py` (6 tests), the ignored submission tools it imports and `results/submission_v1/` were copied as well; without them the counts would be 497 and 39. A committed-state run (`git clone` inside the container, then the same command) is not recorded here. `paper/figures` CSV and JSON files are rewritten by the build with the platform's line endings (CRLF on Windows, LF on Linux); the Linux rebuild is self-consistent (the lineage and the artifact tests agree) but its bytes differ from the Windows-committed ones, as the existing CI matrix already implies.

**Not run on Linux:** LaTeX compilation of the paper, supplement and venue PDFs (done on Windows with MiKTeX only), `tools/count_historical_correspondence.py --check` (needs the pinned tokenizer cache), any model, tokenizer or genome work, and any local-container run of the zlib-ng variant. The full synthetic benchmark comparison against `paper/round2/benchmark.json` ran on Windows and, inside `round2 check --full --strict`, in the verifier above.

What this shows: the committed Round 2 and sensitivity bundles regenerate on a second operating system, libc, zlib and BLAS build with the same numbers (no libm or ordering difference), the PDF content rule behaved as designed, and the CPU test route passes on Linux for the working tree. What it does not show: results on other CPUs, glibc or zlib versions; agreement of the system-zlib Linux PDFs by compressed bytes (they match only by decoded content). It is one local machine; the hosted `linux-strict-regen` runs are described in the Status table above and in [run 51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365).

### Caveats of these runs (host-specific, not properties of the repository)

1. **Why the then-committed `Dockerfile.repro` failed earlier on this host, and what changed.** The earlier builds crashed inside pip (`AttributeError: 'int' object has no attribute 'rfind'`, `TypeError: 'tuple' object is not callable`, segmentation faults) in 10 attempts of the committed Dockerfile plus one with pip pinned to 26.0.1. Those errors cannot come from pip's code; they match the random corruption in item 2. After the WSL configuration was repaired (item 2) the same committed Dockerfile built on the first attempt with no edit (pip 25.2 from the base image, `pip check`: no broken requirements), so `Dockerfile.repro` was not changed. A pip pin, `--no-cache-dir` (already present) or a wheelhouse is not needed; the wheelhouse variant was a workaround for the broken guest only. Which part of the repair (kernel, kernel command line, a fresh Docker data disk) was decisive was not isolated.
2. **The Linux guest on this machine was not reliable until it was changed.** The default WSL2 kernel (6.18.58.1) and, less often, the older kernel produced random failures in unmodified pure-Python code: a pure standard-library `html.parser` loop failed with `TypeError`, `AttributeError` or a segmentation fault in most runs of CPython 3.14.0 (and of 3.13 and of musl-based Alpine), while the same script passed every time with Windows CPython 3.14.0 and under emulated aarch64. A first verifier run on that guest failed with `'numpy.ndarray' object has no attribute 'integers'` and a segmentation fault; that was a symptom of the host and was discarded. The working configuration uses the WSL 2.6.1 kernel (6.6.87.2, extracted from `wsl.2.6.1.0.x64.msi` of the microsoft/WSL release 2.6.1; msi SHA-256 `593CACE63530E67BD3A19FDE9AC2A272EFE3734D03AFDDACB8394DE7055B6235`; signature not checked) instead of 6.18.58.1, `kernelCommandLine=idle=poll intel_idle.max_cstate=0`, `swap=0`, 6 processors and 8 GB. During the first verifier run a Windows power setting ("processor idle disable") was also on; this pass did not change it and did not re-run the stress script. The association with idle states is an observation, not a diagnosed cause (the host is an Intel Core i7-14700K); a fill-and-verify of 1 GiB patterns found no errors. Any Linux result from a machine that fails such a stress script should be distrusted; these results are credible because byte-for-byte comparison of deterministic outputs against committed hashes would not match by chance under corrupted memory, and the tests and runs here passed repeatedly.
3. **Same revision, one machine.** The verifier measured `ef8e3d1`. The later edits touch no file under `paper/round2/`, `paper/sensitivity/` or the four generator files, so they cannot change that verdict, but they were not what the verifier cloned.

## Round 3 report bundle

`tools/verify_linux_reports.py` also regenerates `paper/round3/report/` (`tools/build_round3.py check --strict`) and compares it with the committed bundle. The hosted and container Linux runs recorded above (a18b9b9 and the local containers of 2026-12-22) predate Round 3, and the last hosted runs observed (`cpu checks` 51240710558 and `linux strict regeneration` 51240710607 at `f81cb89`) also predate every Round 3 commit. Hosted CI for the Round 3 commits has not been observed, so no Linux result for the Round 3 bundle is recorded in the sections above. Since then `linux strict regeneration` (job `linux-strict-regen`, Ubuntu 24.04, CPython 3.14.0, both zlib variants) was green on the Round 3 commits, including run [51341991598](https://github.com/ArjunCodess/MINTS/actions/runs/51341991598) at `9986eaf`, so the Round 3 bundle regenerates on hosted Linux byte-identically for JSON, CSV and TeX and by decoded content for PDFs. The Round 3 runs themselves were CPU runs on Windows 10 (CPython 3.14.0).

# Linux strict regeneration

This page covers the strict regeneration check of the two generated report bundles, `paper/sensitivity/` (`tools/build_sensitivity.py`) and `paper/round2/` (`tools/build_round2.py`), on Linux. It reruns no model and makes no new scientific claim. For the rest of the CPU route see [offline CPU reproduction](offline_cpu.md); for the Round 2 evidence see [Round 2 evidence](round2_evidence.md).

## Status

| Platform | Result | Evidence |
| --- | --- | --- |
| Windows 10 AMD64, CPython 3.14.0 (zlib-ng 1.3.1 / 2.2.4), numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.8 | Rebuild and builder checks **PASS** | 2026-12-22, at the integration commit `1cb123c` (bundle rebuilt from commit `1292521`, whose generator is that of `ae2cf29`): `python tools/verify_linux_reports.py` exited 0 with every comparison and builder check passing (two-seed builds identical apart from the `run_metadata.json` receipt, committed vs regenerated identical for both bundles, `check --full --strict` and `build_sensitivity.py --check --strict` passed). `tools/reproduce_cpu.py` also passed. |
| Linux | **Not yet run** | The hosted `linux-strict-regen` job (below) would be the first Linux run. No local Linux run was possible. The job is non-blocking (`continue-on-error: true`) until a hosted run is observed green. |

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

`.github/workflows/linux-strict-regen.yml`, job `linux-strict-regen`, runs on push, pull request and manual dispatch on `ubuntu-24.04` with CPython **3.14.0** exactly (the interpreter in `paper/round2/lineage.json` `package_versions`; `cpu.yml` uses the floating `3.14`) and the pins of `requirements-cpu.txt`. It is a separate workflow, so the existing `cpu checks` jobs are unchanged. The job has `continue-on-error: true` until a hosted Linux run is observed green. The matrix has two entries, `fail-fast: false`:

- `system`: the runner's stock zlib, which is what a Linux user gets.
- `zlib-ng-2.2.4`: a diagnostic pin of the PDF compressor. It builds zlib-ng 2.2.4 with the zlib-compatible API (source tarball pinned by SHA-256) and loads it through `LD_LIBRARY_PATH`, then asserts `zlib.ZLIB_RUNTIME_VERSION == "1.3.1.zlib-ng"`, the value of the Windows publication interpreter. Whether its output is byte-equal to the Windows build is not known in advance. The decoded-content rule does not depend on it.

Both entries upload the regenerated bundles as an artifact for 14 days.

## Known Linux differences

1. **PDF compression library (verified on Windows, predicted on Linux; now tolerated).** Matplotlib compresses PDF streams with Python's `zlib` at level 6. The python.org Windows build of CPython 3.14.0 uses zlib-ng (`ZLIB_RUNTIME_VERSION` `1.3.1.zlib-ng`). Linux CPython links the system zlib. One-shot level-6 recompression of the decoded streams of the committed PDFs reproduces 45 of 46 streams (`sensitivity.pdf`) and 55 of 56 (`round2.pdf`) with that zlib-ng. With classic zlib 1.3.2 (CPython 3.13.15) and 1.2.13 (CPython 3.12.7) it reproduces 1 of 46 and 1 of 56. A PDF rewritten with zlib 1.3.2 has the same `pdf_content_sha256`, and the verifier classifies it as `PDF recompression only`. An earlier version of this page reported 45 and 54 streams. That parser only recognized single-line stream dictionaries and missed a Form XObject in each PDF and a tiling pattern in `round2.pdf`. The new parser counts every stream and refuses a PDF it cannot fully parse.
2. **Platform record in Round 2 lineage (fixed).** `lineage.json` used to record `Windows`/`AMD64`, and `--strict` required them. The observed environment is now in `run_metadata.json`, and `--strict` no longer compares the OS or CPU.
3. **Unpinned Matplotlib dependencies (possible, unverified).** `fonttools` subsets the embedded DejaVu Sans (`pdf.fonttype` 42) and is not pinned in `requirements.txt` (the Windows build used 4.66.1, recorded in `run_metadata.json`). A different version can change the decoded font stream and would show as `PDF content differs`. Pinning it would remove this risk. FreeType (2.6.1, bundled in the Matplotlib wheels) is recorded the same way.
4. **libm-dependent floats (possible, unverified).** `NormalDist().inv_cdf` (Wilson interval) uses `math.log`, and `scipy.special.stdtr`, `stdtrit` and `ndtri` use the platform C math library internally. glibc and the Windows UCRT may differ in the last unit in the last place. Any such difference would fail the byte comparison. It would show as `order or float differences within report tolerance` in the JSON reports, and possibly as a changed rounded digit in `.tex` or `figure_data.csv`.

Ruled out from the code: line endings (every output is written with `write_bytes`, `csv` uses `lineterminator="\n"`, and `.gitattributes` marks `paper/sensitivity/**` and `paper/round2/**` as `-text`), dictionary order (`json.dumps(..., sort_keys=True)`), path separators (no output contains a filesystem path; lineage keys are literal POSIX strings), locale (no locale-aware formatting), and font lookup (Matplotlib's bundled DejaVu Sans is listed before system fonts, and the resolved file and hash are printed). Hash-order dependence and same-platform determinism are tested directly by the two-seed builds.

## Local Linux run

`Dockerfile.repro` builds a Linux image with CPython 3.14.0 and the CPU pins (Debian's stock zlib):

```bash
docker build -f Dockerfile.repro -t mints-repro .
docker run --rm -v "$PWD:/repo:ro" mints-repro
```

The repository is mounted read-only and the tool clones its committed state inside the container. The image needs a few GB of disk for the PyTorch CPU wheel. It was not built or run for this page.

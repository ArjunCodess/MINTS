# Round 2: support audit and synthetic calibration, claim-to-evidence map

The Round 2 results below come from the bundle in `paper/round2/`. `python tools/build_round2.py` derives the bundle from archived mapped-variant and control-diagnostic tables and the frozen design in `paper/round2/design.json`. `tests/test_round2_manuscript_claims.py` compares the values in the manuscript, README and this page with the bundle. This page records local verification against the [frozen Round 2 plan](IMPROVEMENT_PLAN_R2.md). The Round 1 evidence is documented in the [sensitivity evidence map](sensitivity_evidence.md).

## Status and scope

Both studies are retrospective and the mapped positive-sensitivity gate and its stopping decision remain in force. The support audit describes where the archived paired endpoint has observed support, using saved numerical evidence only. The benchmark measures the calibration of standard procedures on simulated paired differences and never uses saved score values to set a simulation parameter. Round 1 numbers, the archived primary interval and every stopped decision are preserved:

| Round 1 result (unchanged) | Value | Source |
| --- | --- | --- |
| Archived equal-cluster mean | -0.015966 nats | `results/mapped_variant/summary.json` |
| Archived 95% cluster-bootstrap interval | [-0.024454, -0.009146] | same |
| Clusters whose removal erases the equal-cluster sign | 29 of 60 | `paper/sensitivity/sensitivity.json` |
| Hypothetical bounds over 433 eligible scenarios | [-0.5977, 0.5933] nats | same |

## Plan status

Local integration verification was performed on Windows on 2026-12-22. The generator has a committed revision, and the integration commits through `ef8e3d1` (platform-neutral lineage, PDF comparison by decoded content, Linux verifier, workflow and Docker image) exist locally; origin/main was `a5d8700` when this page was first written. The red-team fix pass (editorial sources, README, docs, tracked PDFs and venue files rebuilt after it) was committed and pushed (`a18b9b9`), and hosted checks ran on it (see the table below); the 2026-12-23 documentation update that records them is a later commit with the same bundles.

| Plan item | State | Evidence and caveat |
| --- | --- | --- |
| Frozen plan | Unchanged | Verified against generator revision `123d412`. |
| Frozen design | Committed by `bbbae8b` (2026-12-21 19:37:16 UTC) | `paper/round2/design.json`, SHA-256 `88d61f4e58a39f9307e974f50502e85b9db2bcc4f1b3f9d4be49f0921f3e304a`, equals the hash in `lineage.json` and both benchmark files. The recorded full run began at 2026-12-22T07:57:48.353789Z. |
| A. Support audit and tests | Committed at `c5ef3ce` | Verified by the CPU runner. |
| B. Calibration benchmark and tests | Committed at `f5fceb3` | Verified by the CPU runner. |
| C. Generator and provenance checks | Committed at `123d412` | The bundle passes the default and full strict checks on Windows. |
| C. CPU runner integration | Verified locally | The runner checks the Round 2 modules with ruff and mypy and runs the read-only bundle check. The existing Ubuntu and Windows matrix invokes this runner after push. |
| D. Editorial sources, tracked PDFs, venue candidates and CBM ZIP | Rebuilt and verified locally | The [venue checks](venue_checks.json) record the builds, hashes, abstract counts and clean extraction check. |
| Hosted Ubuntu and Windows jobs on the integration SHA, with UTC run time and link | Passed at `a18b9b9` (superseding `a5d8700`) | Hosted `cpu checks` run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) at `a18b9b9` (created 2026-12-22T19:32:25Z) succeeded on `synthetic (ubuntu-latest)` and `synthetic (windows-latest)` (CPython 3.14.11), running `python tools/reproduce_cpu.py` with the default tolerant bundle checks, not `--strict`: ruff and mypy, audits, 500 non-artifact and 39 artifact tests on each OS. The local Windows counts (502 and 43) include six git-ignored local-only tests that a clean checkout does not have. The earlier run [51007500786](https://github.com/ArjunCodess/MINTS/actions/runs/51007500786) at `a5d8700` (created 2026-12-22T08:09:49Z) is outdated, and the Round 1 baseline is [50828121507](https://github.com/ArjunCodess/MINTS/actions/runs/50828121507) at `7158f8c`, with 312 ordinary and 18 artifact tests on each OS. |
| Linux execution of the Round 2 bundle | Passed in a local Linux container (verifier twice, CPU route once) and **observed green on hosted Ubuntu 24.04 at `a18b9b9`** (both zlib variants, 3 runs) | Hosted: workflow `linux strict regeneration`, run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365) (attempt 1, 2026-12-22T19:32Z, and two re-runs), CPython 3.14.0, glibc 2.39, x86-64, job `linux-strict-regen` in the `system` zlib 1.3 and zlib-ng 2.2.4 variants. Every JSON, CSV and TeX file of `paper/round2/` was byte-identical to the committed bundle in both variants; `round2.pdf` was byte-identical with zlib-ng 2.2.4 and matched by decoded content only (compressed bytes differ) with the system zlib; `build_round2.py check --full --strict` passed in both. The run-metadata receipt is checked for presence only. Not tested: other Linux distributions or CPU architectures, and Python patch releases other than the pinned 3.14.0 (default hosted runners use 3.14.11). Local container: on 2026-12-22 `python tools/verify_linux_reports.py` passed twice in a local Docker container (Debian 12, CPython 3.14.0, system zlib 1.2.13) on committed state `ef8e3d1`, the second time with the then-committed `Dockerfile.repro` (since removed) unchanged: every JSON, CSV and TeX file was byte-identical to the committed bundle and `round2.pdf` matched by decoded content ([log](linux_container_run_2026-12-22.log), [second log](linux_container_run_2026-12-22_committed_dockerfile.log); host caveats in [Linux reproduction](linux_reproduction.md)). `python tools/reproduce_cpu.py` also exited 0 there on a mirror of the working tree (499 non-artifact and 43 artifact tests passed; [log](linux_container_run_2026-12-22_cpu_route.log)); PDFs were not compiled on Linux. The strict job is blocking (`continue-on-error` removed after the three green runs). |
| Submission or publication to a venue | Not authorized, not done | Requires separate authorization. The repository itself is pushed to `origin/main` (hosted checks at `a18b9b9` above). |

See [offline CPU reproduction](offline_cpu.md) for the Windows verification commands and results.

## Commands, seed and environment

| Item | Value | Where recorded |
| --- | --- | --- |
| Build | `python tools/build_round2.py build --out NEW_DIR` | `lineage.json` `canonical_commands` |
| Read-only check | `python tools/build_round2.py check --bundle paper/round2` | same |
| Full recompute | `python tools/build_round2.py check --bundle paper/round2 --full` | same |
| Strict byte check | `python tools/build_round2.py check --bundle paper/round2 --full --strict` | same |
| RNG | NumPy PCG64, base seed **2026122202**, `SeedSequence([base_seed, layout_id, regime_id, effect_id, replicate_index, stream_id])` | `design.json` `benchmark.rng` |
| Full profile | 2000 replicates per cell, 999 bootstrap draws, 999 sign-flip draws | `benchmark.json` rows, `design.json` |
| Smoke profile | 12 replicates, 99 draws; supports no scientific statement | `benchmark_smoke.json` |
| Cells | 2 layouts x 4 regimes x 5 effects = 40 cells, 4 methods = 160 rows | `benchmark.json` `rows` |
| Environment of the tracked run | Windows AMD64, CPython 3.14.0, numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.8 | `lineage.json` |
| Run time of the full grid | 43.4 s benchmark, 44.4 s total, finished 2026-12-22T07:58:32.402220Z | `run_metadata.json` (non-canonical) |
| Numerical tolerance across platforms | `rel_tol=1e-9`, `abs_tol=1e-12`; keys, integers, nulls and list order exact | `lineage.json` |

`run_metadata.json` records generator revision `123d41214ee7620a92935b2095d549538cbe72dc` and is excluded from lineage hashes and numerical comparison. `lineage.json` records the generator, input and artifact hashes, and `design.json` pins seed `2026122202`.

## Support audit

| Quantity | Value | JSON path |
| --- | ---: | --- |
| Eligible scenarios | 433 | `counts.eligible` |
| Matched / unmatched | 61 / 372 | `counts.matched`, `counts.unmatched` |
| Distinct matched clusters | 60 | `counts.distinct_matched_clusters` |
| Retained strata | 3 of 6 | `strata.*.*.status` |
| Retained eligible, fraction of 433 | 313, 0.7229 | `audit_gates.retained_eligible`, `eligible_fraction` |
| Retained matched, fraction of 61 | 60, 0.9836 | `audit_gates.retained_matched`, `matched_fraction` |
| Cluster-weight effective sample size | 50.054 | `audit_gates.cluster_ess` |
| Largest cluster weight | 0.0373 | `audit_gates.largest_cluster_weight` |
| Publication gate | passes, no failure reasons | `audit_gates.publish`, `reasons` |
| Overlap-standardized descriptive mean | -0.019561 nats | `estimands.standardized_mean` |
| Unweighted mean of the same 60 retained cases | -0.016529 nats | `estimands.retained_matched_case_mean` |
| Unweighted mean of all 61 matched cases | -0.015919 nats | `estimands.all_matched_case_mean` |

Strata (cohort, opportunity), where match rate is matched over eligible:

| Cohort | Opportunity | Eligible | Matched | Unmatched | Matched clusters | Match rate | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| original4096 | 0 | 33 | 0 | 33 | 0 | 0.0000 | unsupported |
| original4096 | 1 | 32 | 1 | 31 | 1 | 0.0312 | unsupported |
| original4096 | 2+ | 95 | 20 | 75 | 19 | 0.2105 | retained |
| expansion | 0 | 55 | 0 | 55 | 0 | 0.0000 | unsupported |
| expansion | 1 | 70 | 6 | 64 | 6 | 0.0857 | retained |
| expansion | 2+ | 148 | 34 | 114 | 34 | 0.2297 | retained |

The three unsupported strata fail the rule of at least 5 distinct matched clusters (`insufficient_matched_clusters`); all have at least 5 unmatched scenarios. Their 120 eligible scenarios and one matched case are outside the standardized comparison. Marginal tables are in `support.json` under `marginals`: transitions have 311 eligible and 42 matched (rate 0.1350), transversions 122 and 19 (0.1557), and chromosome match rates range from 0 (chrX, 5 eligible) to 0.3077 (chr16, 13 eligible).

What this does and does not show:

- The audit shows where, on two coarse recorded features, matched and unmatched scenarios both exist. It describes the 60 retained matched cases under a different composition (weights proportional to eligible counts per stratum).
- Opportunity count is computed upstream of sham selection and outcome scoring, but it is tied to match feasibility by construction, which is why the match rate is 0 at opportunity 0.
- No interval or p-value is attached. Unmatched outcomes are structurally undefined, so the standardized mean is not an estimate for unmatched scenarios, a population effect or the effect of matching.
- The archived equal-cluster mean remains the primary mapped result. The standardized and unweighted values differ by 0.003032 nats; this is a descriptive difference between two weightings, not a test.

## Synthetic calibration

Design: standardized paired components, four regimes (independent normal rho 0; clustered normal rho 0.7; centered exponential cluster effects with rho 0.7, which violates sign symmetry; clustered normal with a replicate-wide shared shock of standard deviation 0.5, which violates between-cluster independence) and two layouts kept separate: the archive layout (59 singleton clusters and one doubleton) and a synthetic stress layout of 20 clusters of three. Effects are 0, +/-0.25 and +/-0.5. Methods: whole-cluster percentile bootstrap interval, whole-cluster sign-flip test, Student t on cluster means and a case-level paired t that treats rows as independent. Rates have 95% Wilson Monte Carlo intervals; bootstrap exclusion and sign-flip rejection are separate procedures, and no pooled significance claim is made.

Pre-specified calibration check (`benchmark.json` `diagnostics.normal_t_calibration`): cluster t, stress layout, independent normal null, rejection required in [0.03, 0.07] and coverage in [0.93, 0.97]. Observed rejection 0.0475 (95/2000, Wilson [0.0390, 0.0577]) and coverage 0.9525 (1905/2000, Wilson [0.9423, 0.9610]); status `pass`. No threshold, seed or method was changed after inspecting any result.

Null (delta = 0) rejection rate with Wilson 95% interval; coverage in parentheses (sign flip has no interval). Archive layout:

| Regime | Percentile bootstrap | Sign flip | Cluster t | Case-level t |
| --- | --- | --- | --- | --- |
| Independent normal | 0.0590 [0.0495, 0.0702] (0.9410) | 0.0495 [0.0408, 0.0599] | 0.0490 [0.0404, 0.0594] (0.9510) | 0.0490 [0.0404, 0.0594] (0.9510) |
| Clustered normal | 0.0530 [0.0440, 0.0637] (0.9470) | 0.0475 [0.0390, 0.0577] | 0.0460 [0.0377, 0.0561] (0.9540) | 0.0500 [0.0413, 0.0604] (0.9500) |
| Centered exponential (stress regime) | 0.0595 [0.0500, 0.0707] (0.9405) | 0.0530 [0.0440, 0.0637] | 0.0525 [0.0436, 0.0632] (0.9475) | 0.0525 [0.0436, 0.0632] (0.9475) |
| Shared shock (stress regime) | 0.6315 [0.6101, 0.6524] (0.3685) | 0.6205 [0.5990, 0.6415] | 0.6185 [0.5970, 0.6395] (0.3815) | 0.6235 [0.6020, 0.6445] (0.3765) |

Stress layout (20 clusters of three):

| Regime | Percentile bootstrap | Sign flip | Cluster t | Case-level t |
| --- | --- | --- | --- | --- |
| Independent normal | 0.0695 [0.0592, 0.0815] (0.9305) | 0.0495 [0.0408, 0.0599] | 0.0475 [0.0390, 0.0577] (0.9525) | 0.0425 [0.0345, 0.0523] (0.9575) |
| Clustered normal | 0.0720 [0.0615, 0.0842] (0.9280) | 0.0460 [0.0377, 0.0561] | 0.0455 [0.0372, 0.0555] (0.9545) | 0.2195 [0.2019, 0.2382] (0.7805) |
| Centered exponential (stress regime) | 0.0860 [0.0745, 0.0991] (0.9140) | 0.0670 [0.0569, 0.0788] | 0.0650 [0.0550, 0.0767] (0.9350) | 0.2165 [0.1990, 0.2351] (0.7835) |
| Shared shock (stress regime) | 0.4860 [0.4641, 0.5079] (0.5140) | 0.4450 [0.4233, 0.4669] | 0.4430 [0.4214, 0.4649] (0.5570) | 0.6390 [0.6177, 0.6598] (0.3610) |

Reading these cells:

- **Layout versus regime.** The archive layout has 59 singleton clusters, so cluster-level and case-level procedures differ only through 60 versus 61 observations and nearly coincide (0.0490 and 0.0490 under the independent normal null). Differences among methods appear only in the stress layout. Regime effects (skewness, shared shock) are separate from layout effects, and the stress layout is deliberately artificial, so none of this is evidence about the archive's own dependence.
- **Case-level t versus cluster t.** With clusters of three and rho 0.7, the case-level t treats correlated rows as independent and rejects 0.2195 of true nulls (coverage 0.7805), while cluster t rejects 0.0455 (coverage 0.9545). The factor 1 + (m - 1) rho = 2.4 for equal clusters of size m = 3 is consistent in size with this inflation; it is arithmetic illustration, not a fit.
- **Bootstrap.** The percentile bootstrap is liberal in the stress layout (0.0695, 0.0720, 0.0860 on the first three regimes), and in this layout it resamples only 20 clusters; the sign flip and cluster t are closer to nominal there, except on the skewed regime (0.0670 and 0.0650).
- **Shared shock.** All four procedures reject 0.4430 or more of true nulls in both layouts, because resampling or averaging clusters cannot remove a shock common to every cluster. The benchmark cannot say whether the archive has such a shock.
- **Power.** At delta = +0.25 in the archive-layout independent regime the four procedures reject 0.4960, 0.4770, 0.4740 and 0.4745 (bootstrap, sign flip, cluster t, case-level t); at delta = +0.5, 0.9750, 0.9725, 0.9715 and 0.9725. These are standardized simulated units and cannot set the power of the real study or show independence or symmetry in the archive. All power cells are in `benchmark.json` and `figure_data.csv`.

## Standard methods versus study-specific design

| Component | Kind |
| --- | --- |
| Direct standardization over strata; Kish-type effective sample size of cluster-summed weights | Standard |
| Whole-cluster percentile bootstrap, add-one sign-flip test, Student t, Wilson interval | Standard |
| Cohort-by-opportunity strata, retention rule (5 clusters, 5 unmatched), coverage gates (0.5 of 433 and of 61), effective-sample-size gate (20), weight gate (0.10) | Study-specific choices, frozen in advance, not derived |
| Archive-multiset layout, 20-by-3 stress layout, four regimes, normal-t calibration check | Study-specific design for this archive |
| Machine-checked prose against report fields | Study-specific engineering |

## Claims and evidence

| Claim | Saved value | JSON path | Kind |
| --- | --- | --- | --- |
| 433 = 61 + 372; 60 clusters | 433, 61, 372, 60 | `support.json` `counts.*` | Archive reconciliation |
| Three of six strata retained | 313 of 433 (0.7229); 60 of 61 (0.9836) | `audit_gates.*` | Descriptive coverage |
| Weight gate | ESS 50.054; largest cluster weight 0.0373 | `audit_gates.*` | Descriptive guardrail |
| Standardized mean | -0.019561 nats vs -0.016529 same cases unweighted; -0.015919 all 61 | `estimands.*` | Descriptive; no interval or p-value |
| Calibration check | rejection 0.0475, coverage 0.9525; pass | `benchmark.json` `diagnostics`, rows | Synthetic |
| Case-level t over-rejects clustered stress null | 0.2195 [0.2019, 0.2382], coverage 0.7805 | rows `layout_id=1, regime_id=1, effect_id=0, method=paired_case_t` | Synthetic |
| Cluster t, same cell | 0.0455 [0.0372, 0.0555], coverage 0.9545 | same cell, `cluster_t` | Synthetic |
| Shared shock defeats all procedures | null rejection 0.4430 to 0.6390 | rows `regime_id=3, effect_id=0` | Synthetic stress regime |

## Not run, not established

- No new model, tokenizer, genome, classifier or biological run, and no new data.
- No inference about the 372 unmatched scenarios, a population or the effect of matching.
- Independence, sign symmetry and the absence of shared shocks in the archived clusters are not established; genomic proxy clusters are not verified donors.
- Seed-to-seed variation is not measured: one base seed was used. Monte Carlo intervals are not corrected across the 40 cells.
- Strict byte-identical regeneration was run on the Windows machine that generated the bundle and in a local Linux container (JSON, CSV and TeX byte-identical; PDFs by decoded content; one machine, two runs). The hosted strict Linux job (`linux-strict-regen`, run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365) at `a18b9b9`, three runs, `system` zlib and zlib-ng 2.2.4) reproduced the bundle on Ubuntu 24.04: JSON, CSV and TeX byte-identical in both variants, PDFs byte-identical with zlib-ng 2.2.4 and by decoded content only with the system zlib. The hosted `cpu checks` run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) ran the default tolerant checks.
- Donors, genotype and phase, replicate input and mapping-corrected counts remain unverified, as does prospective evidence from a new cohort or checkpoint.

## Where each claim is stated

| File | Content |
| --- | --- |
| `paper/main.tex` | Introduction paragraph, Methods paragraph "Support audit and synthetic calibration", Results subsection "Support audit and synthetic calibration", claims-table rows, limitations paragraph, lineage sentence and conclusion. Values are typed literals. After the red-team review the abstract carries no support or synthetic-benchmark numbers (only the Round 1 retrospective seed), so the claim tests check the body. |
| `paper/supplement.tex`, `paper/round2/round2.tex` | Section "Round 2: support audit and synthetic calibration" with definitions, uncertainty, layout versus regime, commands and the generated tables and figure. |
| `README.md`, `docs/offline_cpu.md` | Commands, seed, limits and the CPU route. |
| `tools/build_venue_materials.py` | Community, structured and extended GLBIO abstracts, CBM highlights. The CBM abstract is derived from `paper/main.tex`. These no longer quote the support or benchmark numbers. |

## File hashes (from `paper/round2/lineage.json`)

| File | SHA-256 |
| --- | --- |
| `design.json` | `88d61f4e58a39f9307e974f50502e85b9db2bcc4f1b3f9d4be49f0921f3e304a` |
| `support.json` | `f826d07eb0bac51f3678fe08372b5e29e1d740998582602c5bdb38a0722dce8a` |
| `benchmark.json` | `ecab225fce236fddd287ccbdaeff536fad56036c789b3d80656a1a462ee74ebf` |
| `benchmark_smoke.json` | `cef9194d47cf7622c0b3d2b84156c41bde8d4dfa186bab85d6746115f2bfb275` |
| `figure_data.csv` | `389d62a6dcf426b8d759276d7fc67767603be241045abfa2df7d8bf3b8a580c5` |
| `round2.tex` | `ebe9adc79d14c4619bfb248a3d36bd4d468cea1bb2731cdad467ee92b9dd8956` |
| `round2.pdf` | `bc5c4e116614903c5f1279eb2051594d26a8a4cbff5e4ea33033f1040b4d68fe` |

The default check treats the PDF by hash only (`%PDF-` header, `%%EOF` trailer, recorded SHA-256). Only `--strict` regenerates it.

## Rebuild after editing these sources

Run `python tools/build_paper_artifacts.py` from the repository root; it also regenerates the post hoc diagnostics (`paper/figures/reviewer_diagnostics.json`, `paper/generated/supp_reviewer.tex`) and verifies `paper/figures/historical_correspondence.json` (recompute with `python tools/count_historical_correspondence.py --check`, which needs the pinned tokenizer cache). `paper/round2/` is not rewritten by this step. When building outside the repository tree, set `BIBINPUTS` to the `paper/` directory, otherwise the bibliography is empty. From `paper/`, run `latexmk -pdf -cd -interaction=nonstopmode -halt-on-error "-outdir=$scratch" main.tex supplement.tex` with `$scratch` set to a fresh directory, then copy both PDFs back to `paper/`. From the root, run `python tools/build_venue_materials.py --compile` to regenerate the venue candidates, manifest and ignored CBM source ZIP. Verify the five PDFs, word counts and clean extraction build as recorded in [venue checks](venue_checks.json).

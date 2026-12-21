# MINTS improvement plan

Keep the frozen studies, selection gates and historical lineage intact. The mapped endpoint is observed only after stringent selection. Cluster size, influential observations and dependence can affect uncertainty, while even precise conditional estimates cannot identify effects outside eligibility. All additions are retrospective computational diagnostics. They cannot establish biological causation, independent donors or replication.

## A. Cluster influence and robustness

Own src/mapped_robustness.py and tests/test_mapped_robustness.py. Use the archived equal-cluster mean as the primary estimate, with the case mean and median cluster mean as sensitivity estimates. Compute a seeded cluster bootstrap interval, a two-sided cluster sign-flip sensitivity test under symmetry, leave-one-cluster-out range and the minimum whole clusters whose removal erases the observed sign. Prove minimality by sorting signed sums and testing prefixes with at least one remaining cluster. Verify against exhaustive small examples, ties and unequal sizes with pytest. Report influence as a descriptive stress test, never a corrected p-value.

## B. Selection sensitivity

Own src/selection_bounds.py and tests/test_selection_bounds.py. Derive sharp finite-population bounds for a hypothetical extension of paired JS differences to unobserved scenarios using the natural-log JS range. Include a tipping mean and a sensitivity curve restricting the missing mean. Check the unit and denominator against tracked receipts. If a common endpoint is undefined, label the extension explicitly hypothetical. Verify extreme completions, full coverage, invalid inputs and the observed data via pytest. No imputation or claim of transport.

## C. Offline reproducibility

Own tools/reproduce_cpu.py, tests/test_reproduce_cpu.py, requirements-quality.txt, .github/workflows/cpu.yml and docs/offline_cpu.md. Provide one fail-fast command for the tracked CPU audit, build and test sequence in CI with pinned quality checks for new modules. Isolate pytest scratch by invocation and verify that inspection and failure preserve unrelated files. Document environment, sources, hashes, seeds, full-history requirement and scientific rerun limits. Verify CLI help, pip check, compilation, lint, typing and the workflow locally. Avoid ignored submission resources.

## Integration and publication

Lead owns this plan, README.md, paper/supplement.tex, tools/build_sensitivity.py, tests/test_sensitivity_report.py and paper/sensitivity/. Connect A and B to archived case scores with identity and arithmetic checks, record seed, commands and source/input hashes, generate a compact figure and numeric insert. Verify deterministic regeneration, run the tracked CPU workflow, compile both papers and inspect the figure and logs. Keep the main hypothesis and stopping decision unchanged. A new cohort or checkpoint would require separate prospective evidence.

## Status

- [x] A. Cluster influence and robustness: `src/mapped_robustness.py` and `tests/test_mapped_robustness.py` delivered. Saved values are in `paper/sensitivity/sensitivity.json`.
- [x] B. Selection sensitivity: `src/selection_bounds.py` and `tests/test_selection_bounds.py` delivered, with the hypothetical-extension labels and the 433 and 12,288 denominators.
- [x] C. Offline reproducibility: `tools/reproduce_cpu.py`, `requirements-quality.txt`, `.github/workflows/cpu.yml` and `docs/offline_cpu.md` delivered. The workflow is configured; no remote run is recorded here.
- [x] Integration: `tools/build_sensitivity.py` and `tests/test_sensitivity_report.py` write and verify `paper/sensitivity/` under seed 20261221 and 10,000 draws; the archived primary interval keeps seed 1731. README, the supplement section and the [claim-to-evidence map](sensitivity_evidence.md) report only saved values.
- [x] Editorial integration: `paper/main.tex` (abstract, introduction, methods, results, claims table, discussion, conclusion), `paper/supplement.tex` and the abstracts in `tools/build_venue_materials.py` describe the diagnostics; `tests/test_sensitivity_manuscript_claims.py` ties their typed numbers to the saved report.
- [x] Rebuild and validation: all five PDFs and the CBM source ZIP rebuilt, the strict sensitivity check passed on Windows, and the full CPU workflow passed 314 ordinary and 22 artifact tests. See the editorial rebuild entry in [venue checks](venue_checks.json).
- [ ] Optional: run `python tools/build_sensitivity.py --check --strict` on Linux. It has only been run on the Windows machine that generated the outputs.
- [ ] Out of scope here: a prospective cohort or checkpoint, independent-donor, genotype/phase, replicate and mapping-corrected evidence.

# Retrospective sensitivity: claim-to-evidence map

Every number below is read from `paper/sensitivity/sensitivity.json` (JSON path in the third column), which `python tools/build_sensitivity.py` derives from the archived mapped-variant evidence under `results/mapped_variant/`. Nothing here is a new experiment, model run or biological measurement. Source hashes, generators and seeds are in `paper/sensitivity/lineage.json`; the read-only verification is `python tools/build_sensitivity.py --check` (details and tolerance in [offline CPU reproduction](offline_cpu.md)).

## Status and scope

The diagnostics are exploratory and retrospective. They were added after the mapped-query gate failed and change no gate, hypothesis, membership or stopping decision. Head search, intervention-based power assessment and confirmation remain stopped. They cannot establish biological causation, independent donors, transport beyond the selected cases or replication. A new cohort or checkpoint would require separate prospective evidence.

## Seeds and resampling

| Quantity | Seed | Draws | Where recorded |
| --- | ---: | ---: | --- |
| Archived primary equal-cluster bootstrap interval | 1731 | 10,000 | `results/mapped_variant/protocol.json`; reported primary result |
| Retrospective cluster bootstrap and sign-flip | 20261221 | 10,000 | `seed`, `repetitions` in `sensitivity.json` and `lineage.json`; defaults in `src/mapped_robustness.py` |

The archived interval is [-0.024454, -0.009146]. The recomputed equal-cluster interval, [-0.024412, -0.009113], differs slightly from it. The archived interval remains the reported primary interval; the recomputation is a sensitivity check, not a replacement.

## Denominators

| Population | Count | Source |
| --- | ---: | --- |
| Archived ADASTRA records | 512,556 | `docs/mapped_variant_results.md` |
| Screened scenarios (selected, reference verified) | 12,288 | `verification.selected`, `verification.reference_verified` |
| Motif- and correspondence-eligible scenarios | 433 | `verification.motif_eligible`, `verification.correspondence_eligible` |
| Eligible scenarios with no matched sham (endpoint undefined) | 372 | `selection_bounds.correspondence_eligible.undefined_endpoint_scenarios` |
| Matched-control cases scored | 61 | `verification.matched_controls`, `robustness.cases` |
| Genomic proxy clusters | 60 | `robustness.clusters` |
| Largest cluster | 2 cases | `robustness.largest_cluster_cases` |
| Screen outcomes: absent reference motif / matched sequence control / no matched sham | 11,855 / 61 / 372 | `verification.ineligible_reasons` |

## Claims and evidence

| Claim | Saved value | JSON path | Kind |
| --- | --- | --- | --- |
| Case-weighted, equal-cluster and median-cluster means | -0.015919, -0.015966, -0.008569 nats | `robustness.estimators.*.estimate` | Standard estimators |
| Case-weighted mean differs from archived primary by | 0.0000468 | `case_weighted.minus_archived_primary` | Arithmetic check |
| 95% whole-cluster percentile bootstrap intervals | [-0.024289, -0.009144]; [-0.024412, -0.009113]; [-0.014096, -0.005823] | `robustness.estimators.*.bootstrap_ci_low/high` | Standard resampling |
| Sign-flip exceedances and add-one p | 0 of 10,000 for all three; p = 1/10,001 = 0.0001 (Monte Carlo floor, not zero) | `sign_flip.estimators.*` | Standard resampling; assumes independent, jointly sign-symmetric clusters; not corrected for multiplicity or selection |
| Leave-one-cluster-out ranges | case [-0.016529, -0.013040]; equal-cluster [-0.016587, -0.013039]; median [-0.008898, -0.008240] | `robustness.estimators.*.leave_one_cluster_out_min/max` | Study-specific descriptive diagnostic |
| Minimum whole clusters whose removal erases the sign | 29, 29, 39 | `robustness.estimators.*.minimum_clusters_to_erase_sign` | Study-specific; exact for the saved values (proof in `src/mapped_robustness.py`); the listed clusters are one minimal set, not the only one |
| Hypothetical bounds, 433 correspondence-eligible scenarios | [-0.597741, 0.593256] nats; coverage 61/433 = 0.140878; tipping missing mean 0.002610, feasible | `selection_bounds.correspondence_eligible` | Study-specific finite-population bound |
| Hypothetical bounds, 12,288 screened scenarios | [-0.689785, 0.689627] nats; coverage 61/12,288 = 0.004964; tipping missing mean 0.000079, feasible | `selection_bounds.full_screen` | Study-specific finite-population bound |

The bounds assume only that every unobserved paired Jensen-Shannon difference lies in [-ln 2, ln 2] = [-0.693147, 0.693147] nats (`js_limit_nats`). Endpoints are undefined outside the 61 matched scenarios under the frozen protocol, so each bound is a hypothetical extension, not imputation, transport or a model of the selection process. A tipping missing mean is the mean over unobserved scenarios that would bring the population mean to zero; both values lie within the allowed range, so the bounds do not determine the population sign.

## Assumptions and uncertainty

- Bootstrap intervals condition on the fixed checkpoint, eligibility rules and saved clusters; they omit model-fitting and selection variability.
- Clusters are genomic proxies, not verified independent donors.
- Sign-flip p-values assume independence and joint sign symmetry about zero, which these data cannot establish.
- Nothing is corrected for multiplicity across the three estimators or for selection into the 61 cases.

## Where each claim is stated

| File | Content |
| --- | --- |
| `paper/main.tex` | Abstract, Methods paragraph "Retrospective sensitivity diagnostics", Results paragraph after the mapped-query gate, claims-table row, Discussion lineage note and Conclusion sentence. Values are typed literals; the checks below compare them with the JSON. |
| `paper/supplement.tex`, `paper/sensitivity/sensitivity.tex` | Section "Exploratory mapped-contrast sensitivity" with seed, denominator and unrun-item paragraphs; the generated tables and figure. |
| `README.md`, `docs/offline_cpu.md` | Commands, seeds, hashes and limits. |
| `tools/build_venue_materials.py` | GLBIO structured abstract and community abstract (source of `paper/venues/*.txt`, `glbio_abstract.tex`). The CBM abstract is derived from `paper/main.tex`. |

## Not run, not established

- No new model, tokenizer, genome, classifier or biological run, and no new data.
- `python tools/build_sensitivity.py --check --strict` (byte-identical regeneration) was run only on the Windows machine that generated the outputs; it has not been run on Linux or any other platform and is not part of CI.
- Remote execution of `.github/workflows/cpu.yml` is configured but has no recorded run.
- Independent donors, genotype and phase, replicate input and mapping-corrected counts remain unverified.
- Prospective evidence from a new cohort or checkpoint is not available.

## Rebuild after editing these sources

`paper/main.tex`, `paper/supplement.tex` and `tools/build_venue_materials.py` changed in the editorial pass that added this page, so PDFs and hash receipts need rebuilding by a separate step: `python tools/build_paper_artifacts.py`, then LaTeX for `paper/main.tex` and `paper/supplement.tex`, then `python tools/build_venue_materials.py --compile`, which rewrites `paper/venues/manifest.json`. `paper/sensitivity/*` are unchanged and must pass `python tools/build_sensitivity.py --check` before and after.

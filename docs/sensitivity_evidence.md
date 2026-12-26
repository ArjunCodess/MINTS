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
| `paper/main.tex` | Abstract (seed only), Methods paragraph "Retrospective sensitivity diagnostics", Results paragraph after the mapped-query gate, claims-table row, Discussion lineage note and Conclusion sentence. Values are typed literals; the checks below compare them with the JSON. |
| `paper/supplement.tex`, `paper/sensitivity/sensitivity.tex` | Section "Exploratory mapped-contrast sensitivity" with seed, denominator and unrun-item paragraphs; the generated tables and figure. |
| `README.md`, `docs/offline_cpu.md` | Commands, seeds, hashes and limits. |
| `tools/build_venue_materials.py` | CBM candidate and abstracts (the GLBIO and ISMB outputs were removed on 2026-12-26 under the ISCB policy on large language models). The CBM, XAI and workshop abstracts are derived from `paper/main.tex` and `paper/workshop.tex`. |

## Not run, not established

- No new model, tokenizer, genome, classifier or biological run, and no new data.
- `python tools/build_sensitivity.py --check --strict` (byte-identical regeneration) was run on the Windows machine that generated the outputs and, byte for byte including the PDF, in the zlib-ng 2.2.4 variant of the hosted `linux-strict-regen` job at `a18b9b9` (run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365), three runs); it is not part of `cpu checks`. In two local Linux container runs (2026-12-22, Debian 12 zlib 1.2.13; [log](linux_container_run_2026-12-22.log), [second log](linux_container_run_2026-12-22_committed_dockerfile.log)) the bundle was regenerated twice and matched the committed `sensitivity.json` and `sensitivity.tex` byte for byte and `sensitivity.pdf` by decoded content; the PDF's compressed bytes differ there, so `--check --strict` itself was skipped by the verifier by design.
- Hosted `.github/workflows/cpu.yml` run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) at `a18b9b9` (2026-12-22; it supersedes run 51007500786 at `a5d8700`) passed on Ubuntu and Windows with the default tolerant checks, which include `python tools/build_sensitivity.py --check`; the hosted `linux-strict-regen` job passed at the same commit in both zlib variants in three runs (run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365); the system-zlib variant compares the PDF by decoded content, not by bytes).
- Independent donors, genotype and phase, replicate input and mapping-corrected counts remain unverified.
- Prospective evidence from a new cohort or checkpoint is not available.

## Rebuild after editing these sources

`paper/main.tex`, `paper/supplement.tex` and `tools/build_venue_materials.py` changed again in the red-team fix pass (the abstracts no longer quote the selection bounds; the bounds are in the body table and this page). The PDFs and venue receipts were rebuilt locally after that pass; to rebuild: `python tools/build_paper_artifacts.py`, then LaTeX for `paper/main.tex` and `paper/supplement.tex`, then `python tools/build_venue_materials.py --compile`, which rewrites `paper/venues/manifest.json`. `paper/sensitivity/*` are unchanged and must pass `python tools/build_sensitivity.py --check` before and after.

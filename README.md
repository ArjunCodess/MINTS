# MINTS

**Mechanistic Interpretability for Nucleotide Transformer Sequences**

MINTS is a reproducible mechanistic-interpretability pipeline for genomic transformers. It extracts DNABERT-2 QK/OV circuit matrices, probes frozen residual streams, aligns JASPAR CTCF motif scores to nucleotide tokens, measures attention associations under genomic controls, and runs activation patching on held-out sequence pairs.

MINTS asks a narrow question: what evidence is required before calling a genomic-transformer attention head a biological motif detector? The pipeline separates label decodability, motif-local association, and intervention effects on a specified output. These measurements support different claims, and the current results do not establish a native CTCF causal mechanism. Evidence is exploratory, single-author and limited to one checkpoint (DNABERT-2) and two motifs (CTCF, TATA), with a second checkpoint (Nucleotide Transformer v2 100M) used only for tokenizer correspondence and residual-feature prediction (**single-checkpoint limitation: all head-intervention evidence is from DNABERT-2, and the planted control is a toy transformer**); the Round 3 plan, design, code, runs and design reviews, the planted-mechanism control, the three analyses X1 to X3 below and the related-work text were produced by AI agents acting for the author; no external pre-registration or independent replication exists (see [epistemic status](docs/redteam_review.md#resolution-status) and the status table in the paper).

## Results at a glance

**Contributions first.** A frozen calibration benchmark and a reusable audit toolkit (`mints-benchmark`); correspondence and selection-support audits with measured prevalence; evidence that cluster-level inference matters (small on the real layouts, large under tight clustering); a sign-robust native contrast (at least 29 of 60 clusters must be removed to erase it); planted-control validation including its limits; strict cross-platform regeneration; and a freeze-before-run protocol that keeps failure receipts. The negative results below are findings about evaluation practice and are kept in the main text. All head-intervention evidence is from one checkpoint (DNABERT-2) and two motifs.

The paper (extended: [`paper/main.pdf`](paper/main.pdf); short: [`paper/workshop.pdf`](paper/workshop.pdf)) states what the evidence supports first and what it counts against with equal prominence; nothing negative is moved to an appendix. Everything is one checkpoint (DNABERT-2), two motifs and, for the control below, a toy model. All numbers are saved outputs.

**What the evidence supports**

| Result | Saved values | Evidence |
| --- | --- | --- |
| **Correspondence violations are common and countable.** Equal tensor shapes did not guarantee equal nucleotide intervals in saved historical pairs. | 253 of 327 TATA and 3,513 of 13,303 splice-donor pairs (six of ten held-out TATA pairs behind a withdrawn ranking); the executable certificate reproduces all 438 saved queries in 61 cases. | [`docs/query_correspondence.md`](docs/query_correspondence.md), [`paper/figures/historical_correspondence.json`](paper/figures/historical_correspondence.json) |
| **The selection-support audit makes coverage explicit.** A reusable validity instrument: conclusions are stated for the cases that can be matched. | 61 of 433 eligible scenarios matched (14% coverage; 12,288 screened); 3 of 6 support strata retained; retention rose from 1 to 61 only after two matching rules were relaxed. | [`docs/round2_evidence.md`](docs/round2_evidence.md) |
| **Inference choices are calibrated, with a documented failure region.** | Case-level paired t rejects a true clustered null in 0.2195 of replicates against 0.0455 at the cluster level (frozen benchmark). The planted control reproduces this on trained toy models (0.241 against 0.0687 with tight blocks; Gaussian anchor 0.2125 against 0.052) and shows that the block sign-flip maximum test has family-wise rate 0.196 (0.341 for the skewed decoy null); the benchmark's shared-shock regime rejects at least 0.4430 by construction. | [`docs/round2_evidence.md`](docs/round2_evidence.md), [`paper/planted/report.md`](paper/planted/report.md) |
| **The negative native contrast is sign-robust.** | Variant minus sham -0.015966 nats [-0.024454, -0.009146] over 61 cases in 60 clusters; every leave-one-cluster-out mean stays negative; at least 29 of 60 clusters must be removed to erase the sign. Selection bounds at 14% coverage, [-0.5977, 0.5933], contain both signs. | [`docs/sensitivity_evidence.md`](docs/sensitivity_evidence.md) |
| **A planted-mechanism control shows what the head audit can detect** (synthetic toy transformer; says nothing about DNABERT-2). | Planted head detected in 17 of 20 seeds (0.85 [0.64, 0.95]) and a second motif in 15 of 20; 16/16 and 13/14 among models that learned the task (post hoc). A mechanism spread over all eight layer-0 heads is detected as a single head in 0 of 20. 10 of 16 criteria fixed in advance met. | [`paper/planted/report.md`](paper/planted/report.md), [`paper/planted/interpretation.md`](paper/planted/interpretation.md), [`docs/final_pass.md`](docs/final_pass.md) |
| **Cluster-level inference matters: small on the real layouts, large under tight clustering (X1).** | Mapped contrast -0.0159 (case) against -0.0160 (cluster) nats, interval-width ratio 0.98; one changed decision among 144 heads (head 6/7, adjusted p 0.0372 sequence-level against 0.0650 block-level); matched simulations 5.64% against 5.45% (mapped) and 6.23% against 5.20% (head layout) null rejection; tight-block null models of the planted control 63.1% against 34.1% (decoy) and 50.5% against 5.05% (noise) family-wise flags; 253/327 TATA and 3,513/13,303 donor pairs admitted by equal token counts fail strict interval correspondence. | [`paper/naive_vs_repaired/report.md`](paper/naive_vs_repaired/report.md) |
| **The evidence regenerates across platforms.** | At `6b75d41` hosted `cpu checks` ([51615426932](https://github.com/ArjunCodess/MINTS/actions/runs/51615426932), Windows and Ubuntu) and `linux strict regeneration` ([51615426754](https://github.com/ArjunCodess/MINTS/actions/runs/51615426754), both zlib variants) completed successfully; hosted CI for the commits that add X1 to X3 will be recorded after they are pushed. Bitwise L2 digests do not port across BLAS builds (a documented finding). | [`docs/round3_evidence.md`](docs/round3_evidence.md), [`docs/linux_reproduction.md`](docs/linux_reproduction.md) |

**What the same evaluations count against (findings about evaluation practice)**

| Finding | Saved values |
| --- | --- |
| A fixed head with a positive held-out effect is not head-specific. | Head 5/8 restores about 5% of a weak trained CTCF readout's gap (0.0157 [0.0066, 0.0251]); rank 10 of 144; 144-head maximum-statistic adjusted p 0.1620; moderately unusual against the average head, not head-unique. |
| In our tests the native endpoint responded to gross context disruption but met no gate at motif scale. | Masking the nearest 2 or 8 tokens per side gives 0.319 and 0.347 nats against 0.0290 for the archived sham; the failed gate stays closed. |
| A second checkpoint adds nothing to the motif baseline. | NT v2 baseline + residual 0.866 against 0.920; elastic-net combined minus baseline -0.0211 [-0.0425, 0.0004], sign unchanged. |
| The any-head maximum-|t| test is not silent on null models. | 11 of 20 decoy and 19 of 20 noise null models have a head with adjusted p at or below 0.05, with tiny effects (0.017 and 0.0003 logits against 0.38 planted); 1 of 20 and 0 of 20 with an effect-size floor. 6 of 16 criteria not met (C1, C2, C4, C5, C9, C12). |
| The head 5/8 motif-versus-sham contrast cannot be separated from perturbation severity (X2). | The 0.05 caliper matched 32 of 135 edits (23.7%, below the 70% requirement fixed in advance); matched contrast 0.0047 [-0.0157, 0.0225], rank 25 of 144, adjusted p 1.00 (full cohort 0.0157, rank 10); 29.8% of the contrast retained (49.0% against the original contrast on the same edits), below the 50% criterion; severity-adjusted motif coefficient 0.0124 [0.0033, 0.0213] (rank 7) falls to 0.0047 [-0.0159, 0.0225] (rank 26); 22 of 32 matched pairs differ in signed gap direction. The matched interval is wide and contains the original estimate, so the data neither show that head 5/8 lacks a motif-specific effect nor support one. | [`paper/severity/report.md`](paper/severity/report.md) |
| No sign-flip variant we compared met both a false-flag bar and a power bar (X3). | Replay of two seeds per condition, tight layout, toy models: block sign flip 47.5% false flags on the decoy null (noise 5.12%); CR2 with Holm 37.75%; centered block bootstrap 7.375% (planted head found in 1 of 2 models of each planted condition); Webb 48.1%; sign-count test 96.9% (a median-sign null); effect-size gate 0.75% (descriptive, post hoc motivated, keeps the original p-value). Head 5/8 is unflagged under every method (adjusted p 0.154 to 1.000). Wilson intervals describe resamples and omit model-to-model uncertainty. | [`paper/signflip/report.md`](paper/signflip/report.md) |

**What this does not show:** how DNABERT-2 represents CTCF or TATA motifs through any head or mechanism, anything beyond one checkpoint and two motifs, independent replication (everything after the failed mapped gate is retrospective on one cohort; protocols are frozen only in the author's git history), effects outside the 61 matched cases, or biological binding causality.

## Quickstart

Python 3.14 is required (`pyproject.toml` says `>=3.14`). The calibration benchmark needs no GPU, model checkpoint or network access after installation:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
python -m pip install -e .
mints-benchmark                         # smoke profile; supports no scientific statement
mints-benchmark --profile full --quiet --out full.json   # frozen 2000-replicate protocol
```

[`docs/quickstart.md`](docs/quickstart.md) shows real output and the library API. The full pipeline and the saved-evidence audits are described under [Running](#running) and [Reproduce saved evidence without model downloads](#reproduce-saved-evidence-without-model-downloads). Related documents: [model and data card](docs/model_data_card.md), [Linux reproduction](docs/linux_reproduction.md), [citation audit](docs/citation_audit.md) and the [red-team review with its resolution status](docs/redteam_review.md). The [Round 3 evidence map](docs/round3_evidence.md) ties every Round 3 statement to its saved output.

## Submission materials

| File | What it is |
| --- | --- |
| [`paper/workshop.pdf`](paper/workshop.pdf) | Workshop version (neutral article-class layout; body 5 pages, 7 with references and appendix). The target workshop's style file is not applied: replace the preamble of `paper/workshop.tex` when a venue is chosen. |
| [`paper/main.pdf`](paper/main.pdf), [`paper/supplement.pdf`](paper/supplement.pdf) | Extended paper (TMLR-style single column, unblinded) and supplement. |
| [`paper/blind/workshop_blind.pdf`](paper/blind/workshop_blind.pdf), [`paper/blind/extended_blind.pdf`](paper/blind/extended_blind.pdf), [`paper/blind/supplement_blind.pdf`](paper/blind/supplement_blind.pdf) | Double-blind copies built from the same sources: no names, affiliation, e-mail, repository URL, dataset DOI or AI-tool names; empty PDF author field; the method name MINTS is replaced by "the audit". |
| `paper/venues/` | CBM fallback candidate and the XAI 2027 and workshop abstracts, rebuilt by `tools/build_venue_materials.py --compile`; see [`docs/submission_routes.md`](docs/submission_routes.md) and [`docs/venue_checks.json`](docs/venue_checks.json). The GLBIO and ISMB/ECCB materials were removed because the ISCB policy on large language models forbids LLM-drafted sections and abstracts. |

```powershell
python tools/build_paper_artifacts.py   # macros and tables from saved evidence, including paper/planted/summary.json
python tools/build_pdfs.py              # main, supplement, workshop and the blinded copies
python tools/check_blind.py             # leak check of the blinded sources and PDFs (names, e-mail, URLs, AI tools)
python tools/run_planted_control.py check
```

Sources carry `% public:begin ... % public:end` and `%BLIND%` markers; `tools/build_blind.py` documents the blinding procedure. What changed in the final pass is in [`docs/final_pass.md`](docs/final_pass.md).

## How to cite

Cite the software with [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button reads it; version 0.1.0). The versioned sequence-free reproduction dataset is archived on Zenodo: [10.5281/zenodo.23267982](https://doi.org/10.5281/zenodo.23267982). That DOI refers to the dataset deposit, not to the manuscript. If the manuscript is cited, use the title and version of the PDF you read, because the text changed after review (see the [resolution status](docs/redteam_review.md#resolution-status)).

## Native masked-flank feasibility pilot

The paper is titled **MINTS: Nucleotide correspondence and control feasibility in DNABERT-2 interventions**. It is a single-checkpoint, two-motif case study. Its findings are: (i) in the saved historical pairs, equal token counts did not imply equal nucleotide intervals (253 of 327 TATA pairs and 3,513 of 13,303 splice-donor pairs; counts from `tools/count_historical_correspondence.py`); (ii) a gap between decodability, attention association and causal use; (iii) unstable restoration ratios; (iv) a negative fitted CTCF incremental comparison (residual-only AUROC 0.67), which does not prove absence of additional information; and (v) a small, trained-readout CTCF motif-minus-sham effect (the motif patch recovers about 5.2% of the mean motif clean-minus-corrupted score gap, 0.0164 of 0.3134; the selected head, layer 5 head 8, had the largest mean of 144 heads on 12 discovery sequences, but no head survived multiplicity correction there). Individual-head screen failures leave distributed mechanisms unresolved. What is new and what is applied standard practice is stated in the paper's introduction; the calibration benchmark is a textbook calibration check, not a methodological advance.

A separate discovery-only pilot loads the pinned pretrained MLM head with no missing prediction weights and measures recovery of one unchanged masked flank token across composition-preserving CTCF edits and matched shams. Exact token spans and target IDs must agree, and the motif difference must remain visible after masking. No trained probe or prior trained-readout head is reused.

    python tools/run_native_endpoint.py --device cuda --output results/native_endpoint_new
    python tools/build_native_artifacts.py

The runner requires the pinned local model/tokenizer cache and prepared CTCF sequences, writes its full protocol before scoring, and refuses nonempty output directories. The artifact builder verifies the saved default `results/native_endpoint` run; a new exploratory run does not silently replace the manuscript evidence. The saved pilot retains 12 discovery sequences in 11 genomic clusters. Its motif-minus-sham loss is -0.0568 nats, with a 95% cluster interval of [-0.2513, 0.0869], so it stops before head selection or confirmation. This is an inconclusive feasibility result, not a precise mechanistic null.

The [literature and biological-source review](docs/native_endpoint_review.md) records overlap with the July 2026 dictionary-ablation preprint, requirements for a future frozen confirmation, and GSE81945's hg19/allele-data compatibility limits. The already inspected chromosomes 20/21 cannot provide fresh confirmation for this extension. Any revised endpoint starts a new exploratory study.

The research paper lives in [`paper/main.pdf`](paper/main.pdf), with source in [`paper/main.tex`](paper/main.tex) and supporting evidence in the separately compiled [`paper/supplement.pdf`](paper/supplement.pdf). [Venue materials](paper/venues/README.md) and [submission routes](docs/submission_routes.md) provide the review files, the verified and unverified venue facts and the owner decisions; nothing has been submitted.

## Hardened mechanistic assays

The current assay workflow is separate from the archived results below. It validates nucleotide correspondence before patching, preserves composition, contrasts motif edits with matched shams, selects heads on discovery chromosomes, and evaluates their trained-readout effects on held-out chromosomes. Historical TATA PM rankings are diagnostic artifacts: six of ten archived pairs have incompatible nucleotide boundaries at patched positions.

Use Python 3.14. The Windows CUDA and fresh Windows CPU environments are locally verified. Windows CPU checks pass locally. The hosted `cpu checks` workflow (run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) at `a18b9b9`, CPython 3.14.11) passed the tests and saved-evidence audits on Ubuntu and Windows (500 non-artifact and 39 artifact tests on each; the local Windows run counts 502 and 43 because it includes six git-ignored local-only tests; the earlier run 51007500786 at `a5d8700` is superseded). Later hosted runs were also green: `cpu checks` [51235179047](https://github.com/ArjunCodess/MINTS/actions/runs/51235179047) and `linux strict regeneration` [51235179087](https://github.com/ArjunCodess/MINTS/actions/runs/51235179087) at `5dd6e43`, and `cpu checks` [51240710558](https://github.com/ArjunCodess/MINTS/actions/runs/51240710558) and `linux strict regeneration` [51240710607](https://github.com/ArjunCodess/MINTS/actions/runs/51240710607) at `f81cb89`, the last pushed commit and the last hosted runs observed. The first hosted run of the Round 3 commits failed (run [51319958271](https://github.com/ArjunCodess/MINTS/actions/runs/51319958271) at `8574b02`: local-only genome inputs, a BLAS-dependent L2 digest and the unpinned interpreter; see [Round 3 evidence](docs/round3_evidence.md)); after test and workflow fixes `cpu checks` [51341991655](https://github.com/ArjunCodess/MINTS/actions/runs/51341991655) and `linux strict regeneration` [51341991598](https://github.com/ArjunCodess/MINTS/actions/runs/51341991598) were green at `9986eaf` (both `cpu checks` entries, Windows on CPython 3.14.0 and `ubuntu-latest` on the floating 3.14 where the four pinned-interpreter report tests skip, and both zlib variants of the strict job, which runs the Round 3 `check --strict` on Ubuntu 24.04 with CPython 3.14.0). At `0be0c31` (the pushed state that holds the Round 3 bundle) `cpu checks` [51344378331](https://github.com/ArjunCodess/MINTS/actions/runs/51344378331) (Windows and Ubuntu) and `linux strict regeneration` [51344378375](https://github.com/ArjunCodess/MINTS/actions/runs/51344378375) (both zlib variants) were green. At `6b75d41` (the pushed state that holds the planted control, the workshop and blinded copies and the final-pass edits) `cpu checks` [51615426932](https://github.com/ArjunCodess/MINTS/actions/runs/51615426932) (Windows and Ubuntu) and `linux strict regeneration` [51615426754](https://github.com/ArjunCodess/MINTS/actions/runs/51615426754) (both zlib variants) completed successfully. These runs predate the naive-versus-repaired, severity-matched and sign-flip analyses and the revision that adds them; hosted CI for those commits will be recorded after they are pushed, and none is claimed for them here. The hosted `linux strict regeneration` workflow (job `linux-strict-regen`; run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365) at the same commit `a18b9b9`) was observed green on hosted Ubuntu 24.04 (CPython 3.14.0, glibc 2.39, x86-64) in both zlib variants, `system` zlib and zlib-ng 2.2.4, in three runs (the first run and two re-runs of that commit), so the job is now blocking. With zlib-ng 2.2.4 every JSON, CSV, TeX and PDF output was byte-identical to the committed bundles; with the system zlib the JSON, CSV and TeX files were byte-identical and the two PDFs matched by decoded content, not by bytes. Still not tested: other Linux distributions or CPU architectures, and Python patch releases other than the pinned 3.14.0 (the default hosted runners resolve `3.14` to 3.14.11, which is why the strict job pins 3.14.0 and strict mode requires the recorded package versions). `tools/verify_linux_reports.py` passed twice in a local Linux Docker container on 2026-12-22 (Debian 12, CPython 3.14.0, committed state `ef8e3d1`; the second time with the image recipe then committed as `Dockerfile.repro`, since removed; Docker is not required), and `tools/reproduce_cpu.py` (ruff, mypy, audits, 499 non-artifact and 43 artifact tests) passed there on a mirror of the working tree, uncommitted edits included ([details and caveats](docs/linux_reproduction.md)). The PDFs were compiled on Windows only; no LaTeX was run on Linux. No Linux scientific model run is claimed. TransformerLens and Triton are optional: scientific interventions use native HF hooks and the validated PyTorch attention fallback.

    python -m pip install -r requirements-cuda-windows.txt
    python -m pip check
    python tools/preflight.py --scientific
    python main.py hardened --device cuda
    python tools/build_hardened_artifacts.py
    python results/hardened/cohort_diagnostics/build_balance.py
    python tools/build_paper_artifacts.py

For CPU checks, install requirements-cpu.txt and run:

    python -m pytest -q -m "not artifact" --basetemp .test-tmp
    python -m pytest -q -m artifact --basetemp .test-tmp/artifact

The artifact suite validates saved scientific outputs; passing synthetic tests alone does not certify biological results. Fresh scientific execution needs the pinned tokenizer/model cache, prepared hg38/CTCF inputs, and downstream residual caches from the ingestion pipeline. Historical cache reuse records byte hashes and its provenance limits, rather than assigning checkpoint identity from hashes. The runner retrieves and MD5-verifies the small independent ENCODE DNase input ENCFF598KWZ.

Results go to [results/hardened](results/hardened), with stage commands, runtime versions, source hashes, exclusions and raw effects. Six stages cover diagnostics, known-mechanism calibration, incremental prediction, controlled patching, native genomic sensitivity, and accessible CTCF peak-overlap prediction/intervention. Use the stage option to run one stage. Completed stages refuse replacement unless the explicit replace-stage option is supplied; previous execution receipts are archived. Use a fresh output directory when changing the scientific protocol.

Default caps are 12 discovery sequences, 64 confirmation sequences with up to three eligible edits each, and 256 randomly selected pairs per genomic configuration. Motif scoring scans all 51,249 peaks. The independent CTCF cohort caps each class at 512 training, 128 validation and 128 test examples. These caps, candidate searches, seeds and eligibility exclusions are recorded in the protocol and manifests. The TATA study retained 16 confirmation sequences, and donor matched-edit eligibility was insufficient. For a two-base GT-to-TG swap, a width- and transition-matched non-motif sham necessarily creates a new GT hit, so this exclusion reflects control feasibility. Increasing caps cannot resolve that constraint; donor intervention requires a wider-context control design. Increase the explicit CLI caps for larger studies without silently pooling discovery and confirmation.

Prediction compares motif/position/composition baselines with baseline-plus-residual models on identical populations, tuning regularization on chromosomes 18/19 and evaluating on 20/21. Paired AUROC intervals use sequence and transitive genomic-block sampling. Patching reports motif-minus-sham score effects on the unnormalised, signed score scale ("absolute" means unnormalised, not unsigned), individual scores, leave-one-out estimates, six position schemes and reverse interventions. Native CTCF comparisons recompute PWM thresholds, token matching and alternate aggregation, with content-only and position-only controls and simultaneous inference over heads.

The added CTCF output is a trained frozen readout of peak overlap within independently measured accessible windows. It does not certify native pretrained binding causality, and non-overlap is not verified absence of binding. Oracle detector calibration measures power in engineered attention computations. Normalized CTCF BED-score balance and sequence-complexity diagnostics are reported in the descriptive cohort audit. Repeat annotations, quantitative CTCF occupancy, distant homology and cross-cell biological replication remain unavailable or outside the implemented inference scope.

Legacy pipeline resume now requires immutable upstream receipts with compatible model/tokenizer revision, settings, pooling, source and artifact hashes. Older outputs without these receipts cannot be resumed as verified new executions. Historical manuscript inserts remain in `paper/results.tex` and `paper/hardened_results.tex`. Current reporting uses `paper/generated/`, with input, generator and output hashes in [`paper/figures/lineage.json`](paper/figures/lineage.json). Original protocols, memberships, outcomes, source receipts, timestamps and stopped studies remain intact.

### Current held-out results and corrected reporting

The repaired interventions compare motif and sham effects on a fixed trained readout, with edits averaged within sequence. The primary held-out results are:

| Motif | Sequences | Clusters | Motif-minus-sham effect | 95% block interval | Primary block p-value |
|---|---:|---:|---:|---:|---:|
| CTCF | 64 | 45 | 0.0157 | [0.0066, 0.0251] | 0.0028 |
| TATA | 16 | 15 | 0.0243 | [-0.0338, 0.1014] | 0.5772 |

The CTCF motif-minus-sham effect on this trained readout is small and positive (41 of 64 sequences positive; median 0.0175); TATA is inconclusive. The motif patch recovers about 5.2% of the mean motif clean-minus-corrupted score gap (0.0164 / 0.3134 = 0.0524, block-bootstrap interval [0.0302, 0.0776]), the selected head (layer 5, head 8) had the largest mean of the 144 heads on the 12 discovery sequences (raw p 0.0933), and none of the 144 discovery heads survives Holm or max-statistic correction (`paper/figures/reviewer_diagnostics.json`). The selected head's mean base density is 1.0016, near the background value of one. These results do not establish native biological binding causality. A second motif and a second readout have not been tried; Round 3 added a second checkpoint for tokenizer and prediction checks only (see [Round 3](#round-3-head-specificity-native-calibration-a-second-checkpoint-and-regularization)).

Secondary reporting now labels sequence-Holm and block-Holm corrections separately; block claims use block Holm. The six within-configuration native sensitivity discovery counts are 0, 1, 7, 44, 12 and 55; all six become zero under the saved overall correction. Identity-aware clustering preserves 45 CTCF and 15 TATA blocks. The [supplement](paper/supplement.pdf) reports these corrections and their limitations without changing the original outcomes or reopening failed gates.

## Historical workflow and results

## Key Achievements

- **One-command reproducibility:** `python main.py` runs the configured data, model, circuit, probe, control, motif-scoring, patching, and uncertainty analyses. Package versions, seeds, runtimes, failures, and artifact hashes make individual runs traceable.
- **Leakage checks:** Pinned dataset and model revisions, exact partition membership, chromosome and window checks, reverse-complement checks, and equal-length near-duplicate detection protect held-out evaluation.
- **Performance context before mechanism:** Frozen DNABERT-2 readouts are compared with composition and 3-6-mer classifiers, with sequence-bootstrap intervals. The k-mer classifier has higher point AUROC on both promoter tasks.
- **Sequence-level genomic controls:** Motif-present and motif-absent CTCF peaks are matched on chromosome, GC fraction, and length. Native attention and content-QK contrasts use matched-pair inference and separate Holm corrections across heads.
- **Held-out probe patching:** Test-only clean/corrupted pairs retain scalar scores, denominators, pair-level effects, medians, and intervals. Repeated clean sequences form one bootstrap cluster; probe restoration is not presented as native biological behavior.
- **Artifact-backed manuscript:** One generated [`paper/results.tex`](paper/results.tex) supplies numerical variables and table bodies, with source hashes linking displayed results to saved machine-readable artifacts.

## Overview

### What it does

MINTS prepares nucleotide benchmark data, loads DNABERT-2, exports model internals, trains residual-stream probes, scores biological motifs, creates motif-destroying counterfactuals, and writes reproducible outputs under [`results/`](results). A biological motif-detector claim requires aligned localization and causal evidence for the same motif on a validated native output.

### Why it matters

Genomic prediction accuracy can reflect distributed representations, sequence composition, or dataset shortcuts. Probes and attention maps help formulate hypotheses, but neither identifies a causal biological mechanism on its own. MINTS makes the output target, control population, token alignment, and uncertainty explicit before interpreting a component.

### What is novel here

The project combines curated biological motif hypotheses with circuit measurements and interventions in one auditable workflow. Its contribution is a bounded validity audit of nucleotide correspondence and control feasibility in one checkpoint, including negative screens and the limits of probe-based interventions. New empirical content: the prevalence counts for equal-shape/unequal-interval pairs in the saved historical pairs, the failed-gate native studies and the post hoc diagnostics. Applications of standard methods: cluster bootstrap, sign-flip and leave-one-out summaries, overlap standardization and selection bounds. Standard practice: interval-based token alignment and matched controls. The calibration benchmark is a textbook calibration check, not a methodological advance. The project does not establish a universal evidence standard or algorithmic priority; related work that is not cited here is listed as an unverified TODO in the [red-team resolution status](docs/redteam_review.md#resolution-status).

### Biology and tokenization primer


MINTS uses biological motifs as concrete mechanistic hypotheses. CTCF is the strict test case because it has a curated JASPAR binding motif and public ENCODE GM12878 peak calls. TATA boxes and splice donor sites are used for auxiliary perturbation tests because their sequence edits are compact and task-relevant.

| Term | Meaning |
|---|---|
| Motif | Recurring DNA pattern associated with a biological function |
| PWM | Position weight matrix for scoring motif-like DNA windows |
| JASPAR | Public motif database; this project uses CTCF matrix `MA0139.1` |
| CTCF | DNA-binding protein involved in chromatin organization and regulatory insulation |
| TATA box | A/T-rich promoter element used for promoter perturbation tests |
| Promoter | Regulatory DNA region near a gene start site |
| Splice donor/acceptor | Intron boundary signals, usually `GT` and `AG` in genomic DNA |
| Nucleotide token | Model input unit covering one or more DNA characters |
| k-mer | Fixed-length DNA substring, such as a 6-mer |
| BPE | Learned variable-length tokenizer; DNABERT-2 BPE tokens can span different nucleotide counts |

Token support is interval-based. A motif hit spans a half-open nucleotide interval `[a, b)`, and a model token spans `[u, v)`. The token supports the motif when `max(0, min(v, b) - max(u, a)) >= 1`, meaning at least one nucleotide base overlaps. Special tokens with zero-width offsets stay aligned to hidden states but do not receive motif support.

The [query-correspondence checker](docs/query_correspondence.md) matches nucleotide spans, vocabulary IDs and unchanged content across reference, variant and sham inputs. It permits different row indices and token counts, and a post-study certificate reproduces all 438 saved queries in 61 cases without new model scoring. It checks the declared maps and constraints; it does not establish tokenizer provenance or isolate segmentation effects elsewhere.

### How it works

1. Read [`src/config.py`](src/config.py), pin upstream revisions, and prepare output directories.
2. Download and tokenize downstream tasks, recording labels, coordinates, exact membership, and sequence hashes.
3. Check train/test chromosome separation, overlapping windows, exact and reverse-complement duplicates, and equal-length pairs within two substitutions.
4. Download ENCODE GM12878 CTCF BED peaks and the hg38 reference, then extract peak sequences.
5. Load DNABERT-2 on the configured device and capture residual streams and attention-head contexts through compatible forward hooks.
6. Cache residual vectors, export QK/OV matrices, and fit frozen readouts alongside sequence baselines.
7. Run composition, position, random-label, and distribution-shift probe controls.
8. Align JASPAR CTCF PWM scores to BPE token spans and export the historical motif-local QK and enrichment screens.
9. Generate test-only motif edits and patch individual head contexts, saving clean, corrupted, and patched probe scores.
10. Sweep descriptive screening thresholds and run matched genomic controls using validated native attention and sequence-level content QK.
11. Compute sequence or sequence-pair uncertainty, correct head-level searches, and generate manuscript tables and figures from saved artifacts.

## Main Results

### DNABERT-2 Residual Probes

The frozen readout is a standardized, balanced logistic classifier over mean-pooled layer-11 representations. It is reported once; it is not encoder fine-tuning. GC and k-mer classifiers use sequence-derived features alone.

| Task | GC AUROC [95% CI] | 3-6-mer AUROC [95% CI] | Frozen readout AUROC [95% CI] |
|---|---:|---:|---:|
| TATA promoter | 0.8955 [0.8496, 0.9337] | 0.9297 [0.8947, 0.9598] | 0.9136 [0.8748, 0.9476] |
| Other promoter | 0.9088 [0.8937, 0.9236] | 0.9406 [0.9292, 0.9517] | 0.9383 [0.9253, 0.9499] |
| Splice donor | 0.6560 [0.6375, 0.6750] | 0.8185 [0.8046, 0.8320] | 0.8954 [0.8838, 0.9059] |
| Splice acceptor | 0.6361 [0.6156, 0.6547] | 0.7956 [0.7792, 0.8113] | 0.8847 [0.8724, 0.8959] |

The labels are decodable from frozen representations. K-mer classifiers have higher point AUROC on both promoter tasks, while DNABERT-2 readouts have higher point AUROC on the splice tasks. These point comparisons do not establish statistical superiority or identify a causal motif feature. Intervals resample test sequences conditional on fixed trained classifiers; they exclude training and checkpoint variability.

Source: [`classification_metrics.csv`](results/review/classification_metrics.csv) and the corresponding saved per-sequence predictions.

### Probe Interpretation Controls

GC matching uses a 0.02 fraction caliper without replacement and reports the retained population. Unconstrained matching of a balanced test set can merely reorder its examples, so identical full and matched AUROC is not evidence that composition has been controlled.

| Task | Full test examples | GC-matched examples | Matched readout AUROC [95% CI] |
|---|---:|---:|---:|
| TATA promoter | 212 | 82 | 0.7787 [0.6663, 0.8681] |
| Other promoter | 1,372 | 456 | 0.7254 [0.6796, 0.7710] |
| Splice donor | 3,000 | 2,256 | 0.8600 [0.8448, 0.8751] |
| Splice acceptor | 3,000 | 2,352 | 0.8607 [0.8457, 0.8750] |

Promoter readout AUROC is lower on the retained populations, and the GC baseline approaches chance. Because matching selects a different population, the AUROC change does not isolate a GC effect. Coordinate, random-label, and GC-shift controls provide additional checks without certifying a biological mechanism.

### CTCF QK and Attention Enrichment

The historical scan covers 51,249 CTCF peak sequences. It distinguishes 256,918 unique motif-support tokens from 281,915 token occurrences summed separately across overlapping motif hits. No head passed the historical motif-local QK and attention-enrichment screens. Their weight-only reconstruction and token-weighted aggregation limit interpretation; screen failure does not establish that no detector exists.

The separate native-attention assay retains 5,220 matched motif-present/absent peak pairs. It finds positive density contrasts in 58 heads after Holm correction. Sequence-level content-QK correlations and matched contrasts are reported separately. These are conditional genomic associations, not native CTCF causal effects; PWM-absent peaks remain binding-assay peaks rather than unbound controls.

Sources: [`ctcf_native_control_inference.csv`](results/review/ctcf_native_control_inference.csv), [`ctcf_sequence_qk_inference.csv`](results/review/ctcf_sequence_qk_inference.csv), and the [assay manifest](results/review/ctcf_native_controls_manifest.json).

![Native-attention density contrasts](results/review/ctcf_native_controls.png)

### Activation Patching

The archived held-out TATA experiment retains 10 shape-compatible test pairs, six with incompatible nucleotide boundaries at patched positions; its PM ranking is withdrawn as aligned intervention evidence. The head with the largest observed mean PM is layer 2, head 7: mean 0.3611, median 0.0306, and marginal mean interval [-0.0265, 1.0250]. Head selection is exploratory, and this interval includes zero.

The scalar target is a trained probe's decision function. Sign-changing clean-corrupted differences and PM overshoot limit interpretation of mean restoration; interventions also change composition and can combine off-manifold activations. These effects do not establish native motif detection.

Sources: [pair-level summary](results/review/heldout_patching_summary.json) and [raw held-out patching effects](results/cross_model/review_tata_heldout/patching/promoter_tata_batch_dnabert_activation_patching_pair_effects.npz).

![Held-out TATA pair effects and denominators](results/review/heldout_patching.png)

## Running

Create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For the recorded CUDA environment, use Python 3.14 and install the [exact package versions](results/review/clean_requirements.txt):

```powershell
python -m pip install -r results/review/clean_requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

Run the full configured pipeline:

```powershell
python main.py
```

For isolated outputs, specify a new run directory. The runner refuses to overwrite a completed run and records environment details and artifact hashes:

```powershell
python tools/review_full_pipeline.py --run-directory results/review/full_run
```

Useful flags:

- `--device`: choose `auto`, `cuda`, a specific CUDA device, or `cpu`.
- `--max-probe-train` and `--max-probe-test`: cap activation caching and probing for exploratory runs.
- `--max-qk-alignment-sequences` and `--max-patching-pairs`: cap historical QK scans and patching; caps do not apply to every pipeline stage.
- `--only-probe-controls`, `--only-task-performance`, and `--only-threshold-sensitivity`: rerun the named analysis from its required saved inputs.
- `--probe-bootstrap-samples` and `--probe-ci-level`: configure cached-residual probe intervals; the manuscript artifact analyses use their recorded fixed settings.
- `--from-step`: resume at a named stage and continue forward.
- `--overwrite`: replace generated input datasets and downloaded artifacts.
- `--json`: print a machine-readable completion payload.

Resume an interrupted run:

```powershell
python main.py --from-step systematic_causal_intervention
python tools/review_full_pipeline.py --run-directory results/review/full_run --from-step strict_mechanistic_proofs
```

Regenerate individual artifact analyses after their inputs exist:

```powershell
python tools/review_audit.py
python tools/review_tables.py
python tools/review_patching.py
python tools/review_ctcf_controls.py
python -m pytest -q
```

The audit and classifier refits reuse datasets and activation caches; patching and genomic controls run model inference. The default workflow excludes unvalidated cross-model comparisons and experimental sparse-feature searches retained in the source tree.

### Reproduce saved evidence without model downloads

Use Python 3.14 and the pinned CPU dependencies for numerical reproduction. These commands audit saved populations, gates and correspondence before rebuilding the paper:

```powershell
python -m pip install -r requirements-cpu.txt
python -m pip check
python tools/audit_variant_study.py
python tools/audit_adastra_feasibility.py
python tools/audit_mapped_variant.py
python tools/check_query_correspondence.py
python tools/build_sensitivity.py --check
```

For the one-command version of this route (with pinned lint and type checks for the new analysis modules and the Round 2 bundle check), see [offline CPU reproduction](docs/offline_cpu.md). The checker includes a dependency-light example with hand-constructed maps; this is a contract test, not model calibration. Retokenizing saved cases with `--saved-cases --output NEW_PATH.json` requires the pinned tokenizer and JASPAR cache, but no model weights. Numerical reproduction uses saved cluster assignments. Independent sequence reconstruction and fresh inference require upstream resources and a separately frozen protocol.

### Build the paper

```powershell
python tools/build_paper_artifacts.py
latexmk -pdf -cd -interaction=nonstopmode -halt-on-error '-outdir=review-build' paper/main.tex paper/supplement.tex
Copy-Item -LiteralPath paper/review-build/main.pdf -Destination paper/main.pdf
Copy-Item -LiteralPath paper/review-build/supplement.pdf -Destination paper/supplement.pdf
python tools/build_venue_materials.py --compile
```

The current generator uses saved CSV/JSON/NPZ inputs and writes numerical variables and table bodies under [`paper/generated/`](paper/generated), with presentation hashes in [`paper/figures/lineage.json`](paper/figures/lineage.json). Historical reporting uses `tools/review_manuscript_artifacts.py` and `paper/results.tex`; its `--input-run-directory PATH` option imports isolated-run outputs. Use `python tools/review_patching.py --summarize-run PATH` to recompute exact-input cluster intervals from saved pair effects without rerunning the model. Rebuilding reports does not reopen stopped studies; new experiments require a specified claim and a separately frozen protocol.

## Data

The pipeline obtains downstream tasks from [`InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`](https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised). Tasks are `promoter_tata`, `promoter_no_tata`, `splice_sites_donors`, and `splice_sites_acceptors`. Saved data have chromosome-separated train/test partitions and no independent validation partition.

CTCF inputs use ENCODE experiment `ENCSR000DKV`, BED peak file `ENCFF827JRI`, the UCSC hg38 reference, and JASPAR matrix [`MA0139.1`](https://jaspar.elixir.no/matrix/MA0139.1/). The configured URL list is [`data/ENCODE4_v1.5.1_GRCh38.txt`](data/ENCODE4_v1.5.1_GRCh38.txt); only BED peak files are downloaded from that list.

Generated inputs live in `data/hf_downstream/`, `data/encode/`, `data/genomes/`, and `data/ctcf/`. Dataset construction, licenses, alignment definitions, and limitations are described in the paper. Membership checks do not independently reconstruct upstream biological labels or rule out reference-genome overlap during pretraining.

### Public reproduction data

The [versioned Zenodo dataset](https://doi.org/10.5281/zenodo.23267982) contains sequence-free evidence and all 61 unchanged numeric logit files. Download `mints-results-v1.zip`, extract it into `DATA_DIR`, and run:

```powershell
python tools/verify_deposit.py --data-root DATA_DIR
```

The verifier checks file hashes, raw divergences, headline estimates, uncertainty, secondary Holm reporting and overall sensitivity corrections. The deposit contains no checkpoint weights, input DNA windows, full genomes or biological reads. Code and the current papers remain on GitHub; the mixed-resource reviewer archive stays private.

## Outputs

- [`paper/figures/headline_numbers.json`](paper/figures/headline_numbers.json): recomputed current headline estimates and uncertainty.
- [`paper/figures/lineage.json`](paper/figures/lineage.json): current reporting inputs, generators and output hashes.
- [`results/correspondence_audit/query_certificate.json`](results/correspondence_audit/query_certificate.json): post-study verification of all 438 saved queries.
- [`results/pipeline_run.json`](results/pipeline_run.json): pipeline stages, runtimes, and completion or failure details.
- [`results/review/classification_metrics.csv`](results/review/classification_metrics.csv): sequence-baseline and frozen-readout metrics with uncertainty.
- [`results/review/correctness_audit.json`](results/review/correctness_audit.json): partition checks, motif-count stages, and artifact provenance.
- [`results/review/ctcf_native_control_inference.csv`](results/review/ctcf_native_control_inference.csv): matched native-attention contrasts and corrected tests.
- [`results/review/ctcf_sequence_qk_inference.csv`](results/review/ctcf_sequence_qk_inference.csv): sequence-level QK correlations and matched contrasts.
- [`results/review/heldout_patching_summary.json`](results/review/heldout_patching_summary.json): held-out probe effects and denominator diagnostics.
- [`results/review/tables_manifest.json`](results/review/tables_manifest.json): manuscript table and figure sources and hashes.
- [`results/review/clean_reproduction.json`](results/review/clean_reproduction.json): completed scientific stages and reproducibility limits.
- [`results/review/completion_validation.json`](results/review/completion_validation.json): test/build results, artifact checks, and author verification.

Large datasets, weights, activation caches, QK/OV archives, and token-score dumps are generated locally and ignored by Git. Small summaries, selected pair-level evidence, manifests, and figures accompany the code. Recorded runs preserve failures and resumptions rather than treating partial execution as completion.

## Repository Layout

- [`main.py`](main.py): CLI entry point.
- [`src/config.py`](src/config.py): pinned inputs, model defaults, task names, paths, and analysis settings.
- [`src/reproduce.py`](src/reproduce.py): pipeline orchestration and execution manifests.
- [`src/data_ingestion.py`](src/data_ingestion.py) and [`src/integrity.py`](src/integrity.py): task construction, membership records, and leakage checks.
- [`src/modeling.py`](src/modeling.py), [`src/activations.py`](src/activations.py), and [`src/circuits.py`](src/circuits.py): model hooks, residual caches, and circuit extraction.
- [`src/motif_scoring.py`](src/motif_scoring.py) and [`src/qk_alignment.py`](src/qk_alignment.py): PWM alignment and QK/attention measurements.
- [`src/probing.py`](src/probing.py) and [`src/inference.py`](src/inference.py): frozen probes, controls, uncertainty, and multiplicity correction.
- [`src/counterfactuals.py`](src/counterfactuals.py) and [`src/patching.py`](src/patching.py): clean/corrupted pairs and head-context interventions.
- [`tools/`](tools): isolated execution, artifact audits, genomic controls, statistics, and manuscript generation.
- [`tests/`](tests): pipeline, leakage, metric-range, raw-result, and artifact-consistency tests.
- [`paper/`](paper): main manuscript, separate supplement, generated numerical inputs, references, figures and venue PDFs.

Original MINTS code is [MIT licensed](LICENSE). Original manuscript text, figures and scientific outputs are [CC-BY-4.0](LICENSE-OUTPUTS). [License scope](docs/licensing.md) separates these grants from third-party datasets, models, genome resources and venue style files, which retain their own terms.

## Native endpoint follow-up

The [follow-up diagnostics](docs/native_followup.md) record geometry feasibility, independent masked-token recovery, native intervention controls, eligibility and cluster influence, and the recovered measured allele table. Hash-verified evidence lives in `results/native_followup/`. Tight within-sequence geometry matching is structurally infeasible for the original 19-base edits; the failed sensitivity gate remains in force.

## Natural-variant feasibility

The [v2 protocol](docs/MINTS_v2_protocol.md), [data inventory](docs/variant_data_feasibility.md), and [feasibility result](docs/MINTS_v2_feasibility.md) describe a separate, frozen exploratory study. The published benchmark retained no cases under the strict BPE and substitution-control rules, so native scoring, head selection and confirmation stopped before execution. `python tools/build_variant_artifacts.py` verifies the saved study and regenerates its report. New scientific attempts require fresh output directories. The baseline manifest preserves the exact merged audit commit and Git tree.

`python tools/audit_variant_study.py` performs the [offline evidence audit](docs/variant_verification.md) used by CI, including population and gate consistency checks. Candidate-level diagnostics explain the matching failures without changing the frozen rules.

The [downloaded ADASTRA cohort](docs/adastra_feasibility.md) adds a separate sequence-only screen of the complete public CTCF table. Its download, coordinate denominator, hash-selected membership and feasibility receipts are recorded under `results/adastra_exploratory/`; `python tools/audit_adastra_feasibility.py` verifies them offline. Missing biological QC keeps native inference and confirmation disabled.

The [expanded diagnostic and mapped-query study](docs/mapped_variant_results.md)
reaches a separately frozen negative exploratory endpoint. The 12,288-case
diagnostic found one strict control in the added 8,192 cases. A minimal revision
retained 61 paired reference-SNV/sham scenarios in 60 genomic proxy clusters,
with exact query-span/ID mapping and verified native intervention wiring. Matched
shams changed native predictions more than motif-overlapping variants: the
cluster contrast is -0.015966 nats, with a 95% cluster-bootstrap interval [-0.024454, -0.009146]. The
positive sensitivity gate failed, so no head search or confirmation ran.
Biological donor/phase/input/mapping QC remains a separate limit.

The [new protocol](docs/mapped_variant_protocol.md), independent constraint
intersections, case/query/cluster evidence, source snapshots, provenance gaps
and execution receipts are preserved. Official metadata expose some real ChIP
allele counts but do not establish independent donors or verified haplotypes.
Run `python tools/audit_mapped_variant.py` without scientific caches, or add
`--raw` to verify the preserved local native logits. Run
`python tools/build_mapped_report.py` to regenerate tables, figures and the
manuscript insert from audited evidence. This study does not reopen earlier
stopped protocols or establish a causal CTCF circuit.

### Exploratory sensitivity diagnostics

`python tools/build_sensitivity.py` adds retrospective, exploratory stress tests
of the archived mapped contrast; it changes no gate, hypothesis or stopping
decision. After verifying the `execution.json` digests, case/eligibility IDs and
arithmetic, it computes (seed 20261221, 10,000 resamples) whole-cluster
bootstrap, sign-flip, leave-one-cluster-out and sign-erasure summaries for
case-weighted, equal-cluster and median-cluster estimates, plus hypothetical
case-weighted selection bounds for both the 433 correspondence-eligible and the
12,288 screened scenarios. Endpoints are undefined outside eligibility, so the
bounds describe an extension under the stated range assumption, not
imputation, transport, donors, causation or replication. Outputs, commands, seed
and source hashes are under `paper/sensitivity/` with a lineage separate from
`paper/figures/lineage.json`. `python tools/build_sensitivity.py --check` is
read-only and tolerant of platform floating-point noise. The cluster and
selection-bound modules are `src/mapped_robustness.py` and
`src/selection_bounds.py`.

Saved values (`paper/sensitivity/sensitivity.json`; 61 cases, 60 genomic proxy
clusters, largest cluster 2 cases; resampling seed 20261221 with 10,000 draws,
whereas the archived primary interval used seed 1731 and remains the reported
primary result):

| Estimator | Estimate (nats) | 95% cluster-bootstrap interval | Clusters to erase sign |
|---|---:|---:|---:|
| Case-weighted mean | -0.015919 | [-0.024289, -0.009144] | 29 |
| Equal-cluster mean | -0.015966 | [-0.024412, -0.009113] | 29 |
| Median cluster mean | -0.008569 | [-0.014096, -0.005823] | 39 |

All three sign-flip tests have 0 exceedances in 10,000 flips, so the add-one
p-value is at its Monte Carlo floor 1/10,001 = 0.0001 (not zero) and assumes
independent, sign-symmetric clusters; it is not corrected for multiplicity or
selection. Hypothetical case-weighted bounds, assuming only that each unobserved
paired difference lies in [-ln 2, ln 2] nats, are [-0.5977, 0.5933] over the 433
correspondence-eligible scenarios (61/433 observed) and [-0.6898, 0.6896] over
the 12,288 screened scenarios (61/12,288 observed). The bootstrap and sign-flip
are standard resampling statistics; leave-one-cluster-out, minimum sign-erasing
removal and the selection bounds are descriptive diagnostics specific to this
study. The mapped gate remains failed and head search remains stopped.

Not run: no model, tokenizer, genome or classifier execution, no new experiment
or biological measurement. `build_sensitivity.py --check --strict` was run on the Windows machine that generated the outputs and, byte for byte including the PDF, in the zlib-ng 2.2.4 variant of the hosted strict Linux job at `a18b9b9` (run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365), three runs); with the system zlib the hosted job skips it by design and the sensitivity bundle passes by decoded PDF content, as it did in one local container (see [Linux reproduction](docs/linux_reproduction.md)). The hosted `cpu checks`
workflow passed on Ubuntu and Windows at `a18b9b9` (run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577), default
tolerant checks; superseded run 51007500786 at `a5d8700`). [Claim-to-evidence map](docs/sensitivity_evidence.md);
[one-command offline reproduction](docs/offline_cpu.md): `python -m pip install
-r requirements-cpu.txt -r requirements-quality.txt`, then
`python tools/reproduce_cpu.py`.

### Round 2: support audit and synthetic calibration

A second retrospective layer, planned in [IMPROVEMENT_PLAN_R2.md](docs/IMPROVEMENT_PLAN_R2.md) and mapped claim by claim in [docs/round2_evidence.md](docs/round2_evidence.md), asks where the archived paired endpoint has observed support and how standard procedures calibrate on simulated paired differences. It reruns no model, adds no data or biological measurement, and changes no gate or stopping decision; head search remains stopped. The design (`paper/round2/design.json`) was committed before the full grid was generated, and the bundle in `paper/round2/` has its own hashed `lineage.json`.

Commands (run from the repository root with the CPU environment):

```powershell
python tools/build_round2.py build --out NEW_DIR
python tools/build_round2.py check --bundle paper/round2
python tools/build_round2.py check --bundle paper/round2 --full
python tools/build_round2.py check --bundle paper/round2 --full --strict
```

The default check recomputes support and a smoke benchmark and treats the PDF by hash only. `--full` recomputes the 40-cell grid (2 layouts x 4 regimes x 5 effects, 4 methods each; 2000 replicates, 999 bootstrap and 999 sign-flip draws; NumPy PCG64, base seed 2026122202). `--strict` also requires byte-identical regenerated outputs; it was run only on the Windows machine that generated the bundle and not on Linux. The default check is part of `python tools/reproduce_cpu.py`.

Saved values (`paper/round2/support.json`, `benchmark.json`):

| Quantity | Value |
|---|---:|
| Eligible / matched / unmatched scenarios; matched clusters | 433 / 61 / 372; 60 |
| Strata retained (cohort x opportunity 0, 1, 2+) | 3 of 6 |
| Retained eligible; retained matched | 313 of 433 (0.7229); 60 of 61 (0.9836) |
| Cluster-weight effective sample size; largest cluster weight | 50.054; 0.0373 |
| Overlap-standardized descriptive mean | -0.019561 nats |
| Unweighted mean, same 60 cases; all 61 cases | -0.016529; -0.015919 nats |
| Case-level t null rejection, clustered stress layout (Wilson 95%) | 0.2195 [0.2019, 0.2382] |
| Cluster t null rejection, same cell (Wilson 95%) | 0.0455 [0.0372, 0.0555] |

The archived equal-cluster mean (-0.015966 nats, interval [-0.024454, -0.009146]) remains the primary mapped result. The standardized mean is a finite-archive description of matched contrasts under a different composition. It has no interval or p-value and says nothing about the 372 unmatched scenarios, a population or the effect of matching. In the benchmark, cluster t and sign flip stay near nominal on normal nulls in both layouts, the percentile bootstrap is liberal in the stress layout of 20 clusters of three, the case-level t over-rejects clustered nulls there, and every procedure fails under a replicate-wide shared shock. The archive layout (59 singletons and one doubleton) cannot separate cluster-level from case-level procedures. Synthetic power cannot set the power of the real study or show independence or symmetry in the archive.

Not run: no model, tokenizer, genome or classifier execution, no new data, and the strict check was not run on other Linux distributions, CPU architectures or Python patch releases than those named here. The strict check passed in a local Linux container (twice; Debian 12, CPython 3.14.0, system zlib 1.2.13, committed state `ef8e3d1`; [log](docs/linux_container_run_2026-12-22.log) and [log](docs/linux_container_run_2026-12-22_committed_dockerfile.log), caveats in [Linux reproduction](docs/linux_reproduction.md)): all JSON, CSV and TeX files were byte-identical and both PDFs identical by decoded content. The hosted `cpu checks` run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) at `a18b9b9` passed on Ubuntu and Windows with default (tolerant) checks. The hosted strict Linux regeneration job ([`linux-strict-regen`](docs/linux_reproduction.md), run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365) at `a18b9b9`) was observed green on hosted Ubuntu 24.04 in both zlib variants in three runs: JSON, CSV and TeX files byte-identical in both, both PDFs byte-identical with zlib-ng 2.2.4 and identical by decoded content (not by bytes) with the system zlib. The Round 2 lineage is platform-neutral (OS and CPU are recorded in `run_metadata.json`, not in `lineage.json`), PDFs are compared by decoded content, and the bundle records generator revision `123d41214ee7620a92935b2095d549538cbe72dc`. The tracked PDFs and venue files were rebuilt locally after the last manuscript edit (see [`docs/venue_checks.json`](docs/venue_checks.json)).

### Round 3: head specificity, native calibration, a second checkpoint and regularization

A third retrospective layer, planned in [IMPROVEMENT_PLAN_R3.md](docs/IMPROVEMENT_PLAN_R3.md) and mapped claim by claim in [docs/round3_evidence.md](docs/round3_evidence.md), asks four questions about the audit's weakest points. The four analyses were frozen in [`paper/round3/design.json`](paper/round3/design.json) at freeze commit `dbca6f1` before they ran, with two AI-agent design reviews ([`reviews.md`](paper/round3/reviews.md)), and were run once each on the same checkpoint, cohort and cases. They are retrospective, not independent replication, and the Round 3 plan, design, code, runs and design reviews were produced by AI agents acting for the author. The failed native gate stays closed.

| Question | Result (saved values) |
| --- | --- |
| Is the selected head (layer 5, head 8) specific? | No. Effect 0.0157 [0.0060, 0.0251], rank 10 of 144; above the other-143 mean (Holm p 0.0114) and its layer (Holm p 0.0080), but the 144-head maximum-statistic adjusted p is 0.1620 and no head has an adjusted p at or below 0.05 (31 heads have unadjusted intervals excluding 0). Readout nulls: selected-head tail 0.002 to 0.003, across-head maximum 0.057 to 0.064. |
| Can the native endpoint respond at all? | To gross context ablation; a response at motif scale was not shown. Floor 7.27e-17 nats; masking the nearest 2 or 8 tokens per side gives 0.319 and 0.347 nats against 0.0290 for the archived sham (both detectable; dose ordering weak, possibly saturated). The archived variant-minus-sham stays -0.0160 [-0.0245, -0.0090]. Says nothing about binding or single-nucleotide sensitivity. |
| Do the findings transfer to a second checkpoint or tokenizer? | The NT v2 tokenizer corresponds strictly (100%) by construction, declared in advance and not a robustness finding; DNABERT-2 has 253/327 TATA and 3,513/13,303 donor interval mismatches with equal token counts. NT residual-only AUROC 0.507, baseline + residual 0.866 below the motif baseline 0.920, indistinguishable from DNABERT-2 combined (-0.009 [-0.048, 0.028]). Prediction and tokenization only; no head interventions on NT. |
| Does the L2 regularization choice drive the negative increment? | Partly. Elastic-net combined minus baseline -0.0211 [-0.0425, 0.0004] against -0.0454 [-0.0770, -0.0152] for L2: sign unchanged, interval touches zero. |

The first Package A run stopped under its frozen replay rule (raw-score discrepancy 2.582e-4 against a 2.0e-4 ceiling on one ill-conditioned sequence); its failure receipt (SHA-256 `198cd4e4d822...`) is preserved, and one dated amendment (commit `4bae82c`, before any Package A output) applied the unchanged ceiling to the analysed quantities. A bounded caveat on one edit in the batched head grid is in the [evidence map](docs/round3_evidence.md).

```powershell
python tools/build_round3.py check            # read-only verification from the saved outputs
python tools/build_round3.py check --strict   # also regenerates the report and requires byte identity
python tools/build_paper_artifacts.py         # copies the report macros, tables and figures into paper/
```

`tools/reproduce_cpu.py` includes the non-strict check; the strict regeneration is part of `tools/verify_linux_reports.py`. Hosted CI for the Round 3 commits is recorded in the CI paragraph above. Not done: independent biological positive controls, genotype- and donor-resolved validation, a fresh confirmation cohort, cross-checkpoint head interventions and additional motif families.

### Packages X1 to X3: practical cost, severity matching and sign-flip calibration

Three further retrospective analyses (the same checkpoint, cohort and trained models; not independent replication) were run on 2026-12-26 and are written into the paper and supplement from saved outputs by `tools/build_x_reports.py`. They have hashed designs and start and finish receipts. Their freeze status differs and is stated plainly: only the severity design was committed before its run (`703f9e8`); the naive-versus-repaired and sign-flip designs have their hash in a receipt written before the run but were not committed first, so their ordering rests on the receipts. One aborted sign-flip replay attempt (an undefined variable, fixed before any statistic was computed) is kept in its receipts.

| Package | Question | Saved outputs | Read-only check |
| --- | --- | --- | --- |
| X1 naive versus repaired | How much do the inference and correspondence errors cost? | [`paper/naive_vs_repaired/`](paper/naive_vs_repaired/) | `python tools/run_naive_vs_repaired.py check` |
| X2 severity matched | Does the head 5/8 contrast survive matching on perturbation severity? | [`paper/severity/`](paper/severity/) | `python tools/run_severity_matched.py --check` |
| X3 sign-flip calibration | Does any sign-flip alternative meet a false-flag and a power bar? | [`paper/signflip/`](paper/signflip/) | `python tools/run_signflip_calibration.py check` |

`python tools/build_x_reports.py check` verifies that the generated TeX inputs match the saved summaries. `tools/reproduce_cpu.py` and the hosted CPU workflow run all four checks (none loads a model), and `tests/test_x_manuscript_claims.py` ties the manuscript numbers to the saved files.

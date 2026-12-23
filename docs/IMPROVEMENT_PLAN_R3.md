> **Provenance.** Planning pass by GPT-6.3 Astra on 2026-12-23, based on commit `f81cb89e1f5df5ff4ace48af309c5c78ffbc990f`. The plan is executed by Claude agents. Citations marked UNVERIFIED have not been checked. The text below is the plan verbatim. Packages A to D are frozen in `paper/round3/design.json`.

# MINTS improvement plan — Round 3

Round 3 should answer whether the selected CTCF head is exceptional, whether the native endpoint can detect meaningful perturbations, and which findings survive a change of tokenizer or checkpoint. The local resources support all three investigations without a GPU or new model downloads.

## 1. Verified feasibility and priorities

The inspected base is `f81cb89e1f5df5ff4ace48af309c5c78ffbc990f`. The machine reports an i7-14700K with 20 cores, 28 logical processors, 32 GB RAM and approximately 16.7 GiB free on C:.

**The original CTCF scorer is reproducible.** A read-only, in-memory reconstruction using the archived cohort, residual cache, original validation grid and single-threaded BLAS selected `C=0.01` and reproduced the complete frozen classifier SHA-256, `65ee2282f8de69b19dc56b75dacf6c2d94465f3eaaba3a131e9e4d229c939098`. No new intervention outcomes were examined.

| Resource | Verified availability |
|---|---|
| DNABERT-2-117M | Pinned revision `7bce263b15377fc15361f52cfab88f8b586abda0`, 468 MB original checkpoint, tokenizer and model code |
| Nucleotide Transformer v2 100M | Revision `f34324c6fde36a4f635f0f1f06cac5d25acd6798`, 392 MB safetensors, vocabulary, configuration and model code |
| CTCF interventions | 135 confirmation edits across 64 sequences, discovery effects, frozen selection and original confirmation scores |
| Prediction | CTCF residuals and cohort covering 1,024 training, 256 validation and 256 test examples |
| Native endpoint | 61 mapped cases, 438 queries, token IDs, sequences, archived scores and local GRCh38 |
| Correspondence | Historical TATA and splice-donor pairs, activation caches and cross-model outputs |

The historical NT comparison covers downstream probes, QK alignment and attention enrichment. It does **not** establish paired interval correspondence across tokenizers, prediction on the hardened CTCF cohort or cross-checkpoint intervention specificity. Package C therefore adds genuinely new evidence.

Both pinned revisions responded as public and ungated through Hugging Face metadata. The [DNABERT-2 revision](https://huggingface.co/zhihan1996/DNABERT-2-117M/tree/7bce263b15377fc15361f52cfab88f8b586abda0) lacks explicit checkpoint licensing metadata. The [NT revision](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-100m-multi-species/tree/f34324c6fde36a4f635f0f1f06cac5d25acd6798) records CC-BY-NC-SA-4.0. Use cached resources offline and distribute no weights or additional upstream DNA.

Reserve 8 GiB free disk, cap additional working storage at 3 GiB, load one model at a time, use FP32 evaluation with gradients disabled, start with eight Torch threads and limit BLAS concurrency. Runtime estimates below are provisional elapsed CPU-machine hours.

## 2. Freeze before inference

### Package F — Protocol and execution contract

**Own:** `paper/round3/design.json`, `paper/round3/reviews.md`, `src/round3_contract.py`, `tools/freeze_round3.py`, `tests/test_round3_contract.py`.

**Budget:** 0.25–0.75 hours, under 100 MB.

Inventory input hashes, model files, tokenizer revisions, package versions, original memberships and scorer reconstruction. Permit timing on synthetic sequences and numerical replay of published results before the freeze.

Commit a dedicated design containing:

- Base SHA, allowlisted inputs, outputs, estimands, exclusions, model revisions, precision tolerances, multiplicity families and resource fallbacks.
- Seed `20261223`, independent deterministic streams, 10,000 block-bootstrap draws, 9,999 randomization draws where applicable and two-sided 95% intervals.
- Existing CTCF block construction, within-sequence edit aggregation, native cluster membership and all previous stopping decisions.
- Explicit distinction between historical observations, newly frozen analyses on known populations and independent replication.

A and B implementers independently review the contract before the freeze commit. Record their objections and resolutions as agent design reviews. Require each runner to verify the committed design hash, freeze ancestry, clean scientific source revision and input hashes before generating outcomes.

Any resource amendment requires a new dated design commit before examining affected results. Outcome-informed changes become separately labeled exploratory analyses.

**Acceptance:** Tests reject changed inputs, altered designs, inconsistent memberships and accidental overwrite. Preserve every unsuccessful run receipt. The freeze commit must precede all new scientific outcomes.

## 3. Scientific work packages

Each package owns its named implementation, runner, tests and output directory exclusively. Provide synthetic smoke tests, full execution and read-only verification. Save compact numerical evidence and receipts separately from temporary inference caches.

### Package A — CTCF head specificity and shuffled-readout nulls

**Own:** `src/round3_heads.py`, `tools/run_round3_heads.py`, `tests/test_round3_heads.py`, `paper/round3/heads/`.

**Budget:** 2–10 hours, under 1 GiB temporary storage and 100 MB retained.

Reconstruct the verified original scorer and replay layer 5/head 8 against archived scores. Establish CPU–CUDA tolerances from this replay before inspecting other heads.

Run the original edit-position denoising intervention across all 144 heads, both motif and sham, on all 135 confirmation edits. This requires 38,880 patched examples. Cache clean activations and unpatched representations, batch compatible interventions, and retain pooled residual differences for subsequent linear projections. Validate optimized inference against the original single-example implementation.

The primary endpoint remains signed patched-minus-corrupted decision-score change for motif minus sham, averaged over edits within sequence.

1. **Measure specificity.** Publish the complete 12×12 effect matrix, selected-head rank, difference from the other 143 heads' mean and difference from the other 11 same-layer heads' mean. Use paired genomic-block intervals. Enumerate the uniform random-head distribution exactly and treat rank as descriptive because heads are heterogeneous.
2. **Correct for multiplicity.** Use synchronized genomic-block sign flips with maximum absolute studentized statistics across the 144 zero-effect tests. Apply Holm correction to the two selected-versus-reference contrasts. Report symmetry and dependence assumptions.
3. **Test readout dependence.** Fit 999 training-label permutations preserving chromosome-specific class counts, retaining the original scaler and fixed regularization. Project cached residual differences through each classifier. Compare the original selected-head statistic and across-head maximum with their respective shuffled distributions. Report convergence, quantiles and empirical tail fractions.

The shuffled-readout analysis tests dependence on learned label structure. It cannot establish biological randomization or native binding causality.

**Acceptance:** Exactly 135 paired edits × 144 heads, 64 sequence-level observations per head, complete role pairing, finite outputs and reproducible nulls. Test tied heads, swapped roles, duplicated edits, hook cleanup and synchronized resampling.

If synthetic timing projects more than 12 hours, freeze the fallback before opening new results. Include all 12 selected-layer heads and three uniformly sampled heads from each remaining layer, totaling 45 heads. Report the reduced comparison without claiming exhaustive rank. Never promote a newly discovered winner to confirmation.

### Package B — Native endpoint noise floor and responsiveness

**Own:** `src/round3_native.py`, `tools/run_round3_native.py`, `tests/test_round3_native.py`, `paper/round3/native/`.

**Budget:** 0.5–3 hours, under 400 MB temporary storage and 30 MB retained.

Use all 438 mapped queries from the 61 original cases. Preserve the original masked query, reference tokenization, vocabulary, width weights and 60-cluster aggregation.

Measure repeat-forward JS and identity-hook JS as numerical floors. Add two deterministic context-ablation controls by masking the nearest two and nearest eight non-special context tokens on each side of the query. Preserve token positions and record clipping and actual masked counts.

Report numerical floors, both perturbation distributions, strong-minus-weak paired cluster intervals, and archived variant and sham scales alongside them. Count observations exceeding the measured floor without dividing by near-zero values.

**Acceptance:** Replay archived divergences within frozen precision limits, validate query identity and special-token exclusion, independently recompute JS from sampled logits and retain the existing `2e-4` maximum-logit implementation check.

A detectable context-ablation response establishes sensitivity to substantial context disruption. It cannot validate real CTCF binding or single-nucleotide sensitivity. Report absent or inconsistent dose ordering honestly. The previously failed native gate remains closed.

### Package C — Second tokenizer and checkpoint

**Own:** `src/round3_transfer.py`, `tools/run_round3_transfer.py`, `tests/test_round3_transfer.py`, `paper/round3/transfer/`.

**Budget:** 0.5–3 hours, under 500 MB temporary storage and 50 MB retained.

First reproduce the DNABERT-2 correspondence counts. Run the cached NT tokenizer on the same 327 TATA pairs, 13,303 splice-donor pairs and 10 held-out TATA pairs. Reconstruct nucleotide spans from actual emitted tokens, verifying complete coverage, ambiguous bases, special tokens and terminal fragments.

Report paired transitions between unequal token counts, equal counts with interval mismatches and strict correspondence. Include edit-local mismatches and keep the held-out subset separate.

Then extract final-layer mean-pooled NT representations for the same 1,536 CTCF cohort rows. Fit the original residual-only and baseline-plus-residual prediction procedures using the existing validation grid. Report paired held-out AUROC differences against the motif/composition baseline and DNABERT-2 with genomic-block intervals.

**Acceptance:** Exact membership, validated checkpoint loading, finite representations, no silent truncation, reconstructed nucleotide coverage and deterministic predictions. Compare singleton and batched inference on frozen examples.

If model loading fails, retain the tokenizer comparison. If span reconstruction fails, report the affected denominator and unavailable comparison. Prediction transfer permits two-checkpoint prediction claims while head intervention evidence remains DNABERT-2-specific.

### Package D — Alternative prediction regularization

**Own:** `src/round3_prediction.py`, `tools/run_round3_prediction.py`, `tests/test_round3_prediction.py`, `paper/round3/prediction/`.

**Budget:** 0.1–0.75 hours, under 100 MB.

Replay the archived CTCF baseline, residual and combined classifiers. Add balanced elastic-net logistic regression with standardized features, `saga`, fixed `l1_ratio=0.5`, `C ∈ {0.01, 0.1, 1}`, seed `20261223`, tolerance `1e-5` and 10,000 iterations.

Select by validation AUROC with the smallest C breaking ties. Preserve training and test membership.

**Acceptance:** Publish validation scores, convergence flags, held-out AUROC/AUPRC, paired block intervals for combined-minus-baseline and test predictions. Test partition isolation and tie handling. Report nonconvergence and any reversal without expanding the grid after inspection.

## 4. Reproduction and publication

### Package E — Evidence builder and CI

**Own:** `tools/build_round3.py`, `tools/reproduce_cpu.py`, `tools/verify_linux_reports.py`, `tests/test_round3_report.py`, `tests/test_reproduce_cpu.py`, `tests/test_verify_linux_reports.py`, `.github/workflows/cpu.yml`, `.github/workflows/linux-strict-regen.yml`, `paper/round3/report/`.

**Budget:** 0.5–1.5 hours, under 300 MB.

Generate claim values, TeX tables, head heatmap, native-control distributions and tokenizer-transition figure from saved numerical outputs. Record source, design, inputs, commands, versions and artifact hashes in lineage. Separate timing metadata from deterministic content.

The default Windows/Linux route must regenerate summaries without checkpoints or network access. Independently recompute estimands and null summaries, test altered values with refreshed hashes, verify plotted coordinates and preserve strict Linux decoded-PDF comparison.

**Acceptance:** Existing preservation checks pass with `results/`, `paper/sensitivity/` and `paper/round2/` byte-identical to the base. Verify the new bundle on Windows and Linux. Hosted success requires observed runs on the actual integration SHA.

### Package G — Manuscript and release integration

**Own:** `README.md`, `docs/round3_evidence.md`, `docs/redteam_review.md`, `docs/model_data_card.md`, `docs/citation_audit.md`, `docs/linux_reproduction.md`, `docs/offline_cpu.md`, `docs/venue_checks.json`, `paper/main.tex`, `paper/supplement.tex`, their PDFs, `paper/references.bib`, `paper/generated/`, `paper/figures/`, `paper/venues/`, `tools/build_paper_artifacts.py`, `tools/build_venue_materials.py`, `tests/test_round3_manuscript_claims.py` and existing manuscript/venue claim tests.

**Budget:** 1–2 hours, under 700 MB temporary storage.

Update the abstract, novelty statement, epistemic-status table, claims table, limitations and red-team resolution ledger from actual outcomes. Generate numerical macros wherever practical. Preserve historical discovery nulls, 14% matched coverage, native stopping decisions and retrospective status.

Run the paper builder, compile main and supplement with `latexmk`, rebuild venue materials with `--compile`, inspect all five PDFs, verify abstract limits and test clean extraction of the CBM source ZIP. Record commands, hashes and hosted run links.

**UNVERIFIED for the owner:** Geiger on interchange interventions, Wang on path patching, Conmy on automated circuit discovery, Syed on attribution patching, Meng on causal tracing, Jain and Wallace on attention explanations, Tang and Koo on DNA probing, BEND and the primary NT v2 publication. Verify bibliographic identity and claim support before citation. Retain existing unresolved preprint checks.

## 5. Execution order and scope

```text
F inventory + design → A/B review → freeze commit
    ├── A head inference ───────────┐
    ├── B native calibration ───────┤
    ├── C tokenizer + NT inference ─┼── E verification → G integration → CI
    └── D regularization ───────────┘
```

Assign one Claude Sonnet 5.6 high-effort agent per package. Implementation and fixture tests can overlap after the freeze. Serialize full inference A → B → C to protect memory and thermal headroom. D can run alongside lightweight verification. E can develop against fixtures while inference proceeds.

Budget approximately **5–22 elapsed compute hours** overall. Record measured runtime, peak memory and disk use. Protect the complete head comparison and native calibration before spending compute on secondary extensions.

**Implement and run:** the frozen protocol, head-specificity comparison, shuffled-readout nulls, native calibration, matched tokenizer comparison, validated NT prediction, alternative regularization and publication verification.

**Documented future work:** independent biological positive controls, genotype- and donor-resolved validation, a fresh confirmation cohort, cross-checkpoint head interventions, additional motif families and broader architecture-level generalization. Submission, external deposit and push require separate authorization.

Round 3 succeeds if the evidence establishes which claims survive these controls, including the possibility that the selected head is ordinary, the native endpoint is insensitive or residual features provide no incremental predictive value.

# Model and data card

This card covers what MINTS uses, what it distributes, what it is for and what it cannot support. It restates facts from the [README](../README.md), [licensing scope](licensing.md) and [resource terms](resource_terms.md); those pages and the recorded receipts they cite are authoritative. MINTS trains no new foundation model and releases no model weights. The software artifact is the analysis pipeline plus the reusable calibration benchmark (see the [quickstart](quickstart.md)).

## What MINTS is

A reproducible mechanistic-interpretability pipeline for genomic transformers. It extracts DNABERT-2 QK/OV circuit matrices, probes frozen residual streams, aligns JASPAR CTCF motif scores to nucleotide tokens, measures attention associations under genomic controls, and runs activation patching on held-out sequence pairs. Round 2 adds a support audit of the archived paired endpoint and a synthetic calibration benchmark of the clustered inference procedures ([round2_evidence.md](round2_evidence.md)).

## Third-party models

| Model | Use | Terms recorded in this repository |
| --- | --- | --- |
| DNABERT-2 (pinned checkpoint `zhihan1996/DNABERT-2-117M`, revision `7bce263b15377fc15361f52cfab88f8b586abda0`) | Subject of all interpretability measurements | Upstream code is Apache-2.0. The pinned model card supplies no checkpoint license field, so checkpoint redistribution terms are **not established**. No weights are packaged; the pipeline downloads them. |
| Nucleotide Transformer v2 100M (`InstaDeepAI/nucleotide-transformer-v2-100m-multi-species`, revision `f34324c6fde36a4f635f0f1f06cac5d25acd6798`) | Round 3 second checkpoint: tokenizer correspondence and frozen-representation prediction on the archived CTCF cohort (final hidden state, mean-pooled, dimension 512). No head interventions, no native-endpoint run | Hugging Face model-card metadata records CC-BY-NC-SA-4.0 (non-commercial, share-alike); the card was not re-fetched in Round 3. No model weights are redistributed or packaged, and the repository only records the pinned revision. The DNABERT-2 checkpoint licence metadata remains absent (see above). Any user of the Round 3 NT results must respect the NT terms when downloading the weights. |

Probes trained by MINTS (standardized, balanced logistic classifiers over mean-pooled layer-11 representations) are readouts on a frozen encoder, not fine-tuned models, and are not released as models.

## Data provenance

| Source | Role | Terms recorded in this repository |
| --- | --- | --- |
| [`InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`](https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised) (pinned revision `851f9946252e90c665cdb3cc3eedb78f1f26197c`) | Tasks `promoter_tata`, `promoter_no_tata`, `splice_sites_donors`, `splice_sites_acceptors`; chromosome-separated train/test partitions, no independent validation partition | No explicit license in the inspected pinned metadata. Redistribution of analyzed excerpts is unresolved; no blanket CC-BY grant is made. The dataset is not redistributed. |
| ENCODE experiment `ENCSR000DKV`, BED peaks `ENCFF827JRI` (GM12878) | CTCF peak calls | ENCODE terms permit downloading, analyzing and publishing results for the processed resources used. Preserve accession and producer attribution. No raw reads are packaged. |
| UCSC hg38 reference (hg19 where noted) | Sequence for CTCF windows | Assembly-specific notices apply: hg19 permits public use; hg38 retains a third-party rights caveat. Full genomes are not redistributed. |
| JASPAR `MA0139.1` | CTCF motif matrix | CC-BY-4.0 upstream; retain matrix version and attribution. |
| ADASTRA 6.1 (Mabel v6.1, Zenodo record 14174114) | Allele-specific binding resource for the natural-variant study | CC-BY-4.0 upstream; retain attribution. The license does not establish biological quality control. |

The Round 2 benchmark uses **no biological data values**. Every benchmark value is simulated in standardized units; the only archive-derived input is the multiset of cluster sizes (59 clusters of size 1 and one of size 2).

## What is distributed

- MINTS original software: MIT ([`LICENSE`](../LICENSE)).
- Original manuscript text, figures, explanatory documentation and numerical analysis outputs: CC-BY-4.0 ([`LICENSE-OUTPUTS`](../LICENSE-OUTPUTS)). Modified scientific outputs must identify changes.
- Public versioned reproduction dataset on Zenodo ([10.5281/zenodo.23267982](https://doi.org/10.5281/zenodo.23267982)): original computed observations and 61 unchanged numeric logit files under CC-BY-4.0. It excludes upstream input DNA windows, dataset distributions, checkpoint weights and tokenizer files.
- Not distributed: checkpoint weights, tokenizer files, full genomes, biological reads, the mixed-resource reviewer archive (private).
- Third-party material keeps its own terms; the OUP authoring template in `paper/venues/vendor` is LPPL 1.3-or-later and is not MIT code. A license for upstream code does not establish a license for model weights or datasets used with it.

## Intended use

- Reproducing and auditing the reported numbers; reusing the clustered paired-difference calibration benchmark to check how a bootstrap, sign-flip, cluster-t or case-level t procedure behaves under a cluster layout and dependence regime you specify.
- Studying what evidence is needed before calling a genomic-transformer attention head a biological motif detector, for one fixed checkpoint and task set.
- Education and methods development in mechanistic interpretability for genomic models.

## Out of scope and limitations

- **Not clinical or diagnostic.** Nothing here supports variant interpretation, regulatory or clinical decisions.
- **No native CTCF causal mechanism is established.** Probe decodability, attention association and intervention effects support different claims; the saved results do not show that any head is a CTCF detector. Individual-head screen failures leave distributed mechanisms unresolved, and a negative incremental comparison does not prove the absence of additional information.
- **One checkpoint family and fixed tasks.** Findings are for the pinned DNABERT-2 checkpoint and four downstream tasks; no general statement about genomic transformers follows.
- **Labels and measurements are upstream.** Membership checks do not independently reconstruct upstream biological labels or rule out reference-genome overlap with pretraining. Source licenses do not certify label or measurement quality.
- **Retrospective, small effective sample.** The Round 2 support audit covers 61 matched cases in 60 clusters, with 3 of 6 strata retained; the study is retrospective and the mapped positive-sensitivity gate and its stopping decision stay in force ([round2_evidence.md](round2_evidence.md)).
- **Benchmark scope.** The 40 simulated settings measure calibration under stated conditions only (two cluster layouts, four dependence regimes, five effect sizes, 2000 replicates per setting). A pass of the frozen `cluster_t` check is a check of one setting, not a guarantee for other data. The smoke profile supports no scientific statement.
- **Platform coverage.** Local verification was on Windows with Python 3.14, plus local Linux container runs (Debian 12, CPython 3.14.0) on 2026-12-22 of the strict regeneration verifier (twice) and of `tools/reproduce_cpu.py` including 499 non-artifact and 43 artifact tests ([Linux reproduction](linux_reproduction.md)). On hosted GitHub Actions at `a18b9b9`, `cpu checks` passed on Ubuntu and Windows (run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577)) and the strict regeneration job passed on Ubuntu 24.04 in both zlib variants in three runs (run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365); PDFs compared by decoded content, not by bytes, with the system zlib). Other Linux distributions, CPU architectures and Python patch releases other than the pinned 3.14.0 were not tested.
- **Unresolved permissions.** Excerpt redistribution for the pinned downstream dataset and checkpoint-related output terms are unresolved; resolve them before depositing any archive that mixes upstream material.

## Citation

See [`CITATION.cff`](../CITATION.cff).

## Round 3 additions

Round 3 (`docs/round3_evidence.md`) re-uses the archived CTCF cohort and confirmation edits, the 61 mapped cases and the saved historical pairs. It adds no new dataset, genome or biological measurement. The second checkpoint is used only for tokenizer correspondence and frozen-representation prediction. Derived Round 3 outputs (per-row scores, intervals, figures) are original scientific outputs under CC-BY-4.0; they contain no checkpoint weights, no input DNA windows and no sequences beyond the genomic coordinates already in the repository. The Round 3 plan, design, code, runs and design reviews were produced by AI agents acting for the author; the reviews are not human reviews.

## Final-pass additions: planted-mechanism control and blinded copies

- **Planted-mechanism control** (`paper/planted/`, `src/planted_control.py`, `tools/run_planted_control.py`; synthetic). Small transformers (3 layers, 8 heads, d=64) are trained from scratch on random ACGT sequences with a planted k-mer and a convolutional side channel into one layer-0 head. No pretrained weights, no biological data and no third-party model are involved; the trained toy models are not saved or released. They test the audit statistics under known ground truth and say nothing about DNABERT-2 or any biological system. 100 models (5 conditions, 20 seeds) were trained for the single final run; the outputs, a development pilot and the interrupted first launch are kept in `paper/planted/receipts/`.
- **Related work** (`docs/citation_audit.md`): 51 entries were added to `paper/references.bib`; they are bibliographic records, not redistributed material.
- **Blinded copies** (`paper/blind/`) are built from the same sources with identifying text removed; the CC-BY-4.0 terms of the manuscript text apply to them as to the unblinded copies.
- Limits unchanged: one checkpoint and two motifs for every DNABERT-2 result, a second checkpoint for tokenization and prediction only, and no cross-checkpoint head intervention.

## X1 to X3 additions (2026-12-26)

- **Naive versus repaired** (`paper/naive_vs_repaired/`, `src/naive_vs_repaired.py`), **severity-matched controls** (`paper/severity/`, `src/severity_matched.py`) and **sign-flip calibration** (`paper/signflip/`, `src/signflip_calibration.py`) reuse the archived CTCF cohort and confirmation edits, the 61 mapped cases, the saved historical pairs and the saved planted-control and Round 3 outputs. They add no dataset, genome or biological measurement. X2 additionally scores 480 sham candidates in the already inspected sequences with the pinned DNABERT-2 checkpoint on CPU; X1 and X3 load no model.
- Scope limits: all head-intervention evidence is from one checkpoint (DNABERT-2) and two motifs; the severity-matched control has inadequate overlap (32 of 135 edits) and a trained peak-overlap readout; the sign-flip replay covers two seeds per condition of a toy architecture in one block layout. Only X2's design was committed before its run.
- Out of scope: a statement that head 5/8 has or lacks a motif-specific effect; calibration of any sign-flip method for DNABERT-2.

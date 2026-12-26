# Venue strategy

Retargeted on 2026-12-26 after the ISCB policy on large language models ruled out the GLBIO and ISMB/ECCB routes; see [submission routes](submission_routes.md) for the verified facts, what remains UNVERIFIED and the owner items. Nothing has been submitted.

The strongest existing contribution is an implemented evaluation toolkit and a measured case study: a frozen calibration benchmark (`mints-benchmark`), correspondence and selection-support audits with measured prevalence, evidence on when cluster-level inference matters, planted-control validation with its limits, strict cross-platform regeneration and a freeze-before-run protocol that keeps failure receipts. The negative results (head 5/8 not head-unique and not separable from perturbation severity, no sign-flip variant calibrated in the replay, the native endpoint meeting no gate at motif scale) are findings about evaluation practice and stay in the main text. All head-intervention evidence is from one checkpoint (DNABERT-2) and two motifs, so the paper is a case study and not a general evidence standard. The recommendations below are editorial judgments, not predictions of acceptance.

## Candidate routes

| Route | Assessment | Status |
| --- | --- | --- |
| XAI World Conference 2027, Mechanistic Interpretability track (short paper, 10 to 16 pages, Springer LNCS, single-blind, 1 February 2027 upload deadline) | Best topical fit: a mechanistic-interpretability evaluation-practice paper with honest negatives. Needs a condensed LNCS version. No dual submission. AI tools are allowed with the authors responsible. | Primary candidate; page rules and the LNCS class UNVERIFIED. |
| ICLR 2027 workshops (suggested deadline 1 February 2027) | Possible if an accepted workshop on interpretability, biology or evaluation exists; the neutral workshop version (8 pages including references and appendix) is the base. | Accepted list and per-workshop rules UNVERIFIED; do not run in parallel with XAI without reading overlap rules. |
| MLCB (merging with MLSB into MLBio) | Plausible audience for a genomic-model evaluation paper. | 2027 call, page limit, anonymity and AI policy UNVERIFIED; watchlist. |
| FM4Science | Not targetable: contributions must be primarily human-authored. | Excluded. |
| Computers in Biology and Medicine | Journal fallback with an existing candidate. Elsevier's policy requires an AI-use declaration and bars generating sections without genuine author contribution; CBM's own guide could not be read (403). | Owner decision on the authorship rule first. |
| GLBIO 2027, ISMB/ECCB 2027 | Removed: the ISCB policy forbids LLM-drafted sections and abstracts. | Excluded; materials removed from the build. |

## Journals considered earlier (not re-verified on 2026-12-26)

The October 2026 scope assessments of PLOS Computational Biology, Bioinformatics Advances, Bioinformatics, Patterns, eLife, Nature Machine Intelligence, Nature Methods and Nucleic Acids Research remain in git history (`docs/venue_strategy.md` before this change). Each of those venues' generative-AI rules is UNVERIFIED and must be read before any of them is considered, given the ISCB and Elsevier rules above. A reproducible audit alone did not clearly meet the significance bars described for the more selective of them.

## What strengthens this paper now

The three retrospective analyses added in this revision show where the audit's own inference fails (tight clustering, skewed block effects) and where the head contrast cannot be separated from severity; they strengthen the evaluation-practice framing and weaken the head-specificity claim. Broader adoption, independent-checkpoint intervention evidence and agreement with binding measurements would require new evidence under separately frozen protocols. Reframing failed gates or adding unplanned favorable endpoints would not strengthen the contribution.

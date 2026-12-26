# Red-team review of the MINTS manuscript

Reviewer stance: skeptical referee for a NeurIPS/ICLR workshop and for TMLR. Read-only review of `paper/main.tex` and `paper/main.pdf`, `paper/supplement.tex` and `paper/supplement.pdf`, `README.md`, `docs/round2_evidence.md`, `docs/sensitivity_evidence.md` and `results/`. Numbers were rechecked against the saved evidence, not copied from the prose. No model, tokenizer or genome was run. Where I computed a new quantity, I used only saved CSV/JSON, and I name the file.

Fix labels used below:
- **FIXABLE-BY-TEXT**: wording, framing or structure only.
- **FIXABLE-WITH-EXISTING-DATA**: a new analysis of already saved files, with no new model inference.
- **NOT-FIXABLE-HERE**: needs new data, compute, model inference, or a push or hosted run.

---

## (a) Summary and recommendation

**What the paper does.** It argues that activation patching in a BPE-tokenized genomic transformer (DNABERT-2) can silently compare different nucleotide positions. It proposes a correspondence checker (span plus vocabulary maps), matched sequence controls, and a gated protocol that separates a *trained readout* target from a *native* masked-LM target. Results:
1. Six of ten historical TATA pairs have boundary mismatches.
2. A discovery-selected head (layer 5, head 8) gives a small positive motif-minus-sham patch effect on a trained CTCF readout (0.0157, block interval [0.0066, 0.0251]; 64 sequences, 45 clusters).
3. Native endpoints fail their "positive differential sensitivity" gates. In 61 matched ADASTRA SNV cases, sham edits move masked-token predictions more than variant edits (contrast -0.015966 nats).
4. A first retrospective layer: cluster bootstrap and sign-flip tests, leave-cluster-out ranges and worst-case selection bounds.
5. A second retrospective layer: a support audit (3 of 6 strata) and a synthetic calibration grid (case-level t over-rejects with clustered stress data; everything fails under a shared shock).

**Strengths a fair reviewer will credit.**
- The scope statements are unusually honest.
- Failed gates are reported as failed.
- Denominators are separated (512,556 / 12,288 / 433 / 61 / 60).
- Hashes, seeds and a Zenodo deposit are provided.
- I confirmed that every headline number I checked matches the saved files (table below).

**Main concern.** The paper reads as a stack of careful but thin retrospective analyses around one small positive result and one small, hard-to-interpret negative result, on one model.
- The genuinely new empirical content is small: one weak-readout effect and one negative native-sensitivity contrast.
- Roughly half of the manuscript (sensitivity diagnostics, support audit, synthetic benchmark, "proofs", machine-checked prose) is standard statistics or trivial combinatorics presented as part of the contribution.
- The central negative claim (sham > variant "contradicts positive differential sensitivity") is not separated from endpoint insensitivity, tokenization asymmetry and selection.
- The correspondence-audit idea, which is the paper's title claim, has almost no prevalence evidence (n = 10 historical pairs).

**Recommendation.**
- **Workshop (NeurIPS/ICLR): borderline, leaning weak reject as written.** The idea is relevant and the honesty is good, but the abstract is unreadable at 6-decimal density, the contribution is unclear, and the headline effect is small, weakly anchored and single-model. It becomes a weak accept as a 4-page paper if it is restructured around (i) the correspondence failure with prevalence data, and (ii) the native negative result with its confounds quantified.
- **TMLR: major revision.** TMLR judges whether claims are supported, not novelty. The paper is mostly well hedged, so it is closer to acceptable there. The issues that would still block acceptance are the overclaim list in section (d), the missing head-specificity and effect-scale controls (weakness 2), and the "frozen/confirmatory" framing of a study the protocol file itself labels exploratory (weakness 7).

---

## Numeric verification against saved evidence

All of these match unless marked.

| Claim in text | Source checked | Result |
|---|---|---|
| Mapped variant/sham JS 0.013053 / 0.029018; contrast -0.015966; interval [-0.024454, -0.009146] | `results/mapped_variant/summary.json`, `paper/generated/numbers.tex` | Match. 0.013053 - 0.029018 = -0.015965, a rounding artefact only. |
| 61 cases, 60 clusters, 29 index shifts, 15 boundary-stable, 11 width-matched, 433 eligible, 12,288 screened, 512,556 records | `summary.json`, `case_scores.csv` (re-counted) | Match. |
| Leave-one-cluster-out range [-0.016587, -0.013039]; 29/29/39 clusters to erase sign; 0/10,000 exceedances; bounds [-0.5977, 0.5933] and [-0.6898, 0.6896]; tipping means 0.0026 and 0.000079 | `paper/sensitivity/sensitivity.json` | Match. |
| Support audit: 313/433 (0.7229), 60/61 (0.9836), ESS 50.054, max weight 0.0373, standardized -0.019561 vs -0.016529 vs -0.015919 | `paper/round2/support.json` | Match. |
| Synthetic grid: 0.2195 vs 0.0455; 0.0475 calibration check; shared shock ≥ 0.4430; archive-layout nulls 0.0460-0.0595; power 0.4740-0.4960 and 0.9715-0.9750; bootstrap 0.0695-0.0720 | `paper/round2/benchmark.json` (all 160 rows) | Match. |
| CTCF 0.0157 [0.0066, 0.0251], p = 0.0028, 64 seq, 45 clusters, 135 edits; TATA 0.0243 [-0.0338, 0.1014], 16 seq, 15 clusters; sham distance median/max 36/129 and 116/266; 12/22, 64/107, 12/122, 16/106 retained | `results/hardened/ctcf/interventions/*`, `.../patching/promoter_tata/*` | Match. |
| Prediction AUROC 0.9199 / 0.6699 / 0.8745; increment -0.0454 [-0.0756, -0.0166] | `paper/generated/prediction.tex`, `numbers.tex` | Match. |
| Sensitivity counts 0, 1, 7, 44, 12, 55 within and 0 overall | `paper/generated/geometry.tex` | Match. |
| 438 recorded queries | `results/correspondence_audit/query_certificate.json` | Match. |
| Masked-flank pilot -0.0568 [-0.2513, 0.0869] | supplement text; `results/native_followup/summary.json` | Not recomputed. The pilot's leave-cluster-out range, -0.0922 to +0.0163, is in `summary.json`. |

**Mismatches and inconsistencies found.** No headline-number mismatch. These are wording, consistency and omission problems:

1. **`paper/supplement.tex` ("Endpoint and control diagnostics") and `paper/native_followup.tex:2`.** It says: "Removing one entire genomic cluster moves the original mean contrast **from -0.0922 to 0.0163** nats, including a sign change." The pilot mean is -0.0568. In `results/native_followup/summary.json`, -0.0922 and +0.0163 are the min and max of the leave-cluster-out means. The sentence misdescribes a range as a before/after move, and `docs/native_followup.md` words it correctly. Fix by text: "leave-one-cluster-out means range from -0.0922 to +0.0163 (sign changes)".
2. **README line 28 vs README ~389/426 and `docs/round2_evidence.md`.** Line 28 says "Linux CPU CI verify saved-evidence audits and reporting". Elsewhere the same files say no hosted or Linux run exists for Round 2 and only a Round 1 baseline run is recorded. Both cannot be stated without a qualifier.
3. **README line 426 vs `docs/round2_evidence.md`.** README says "The tracked PDFs and venue files predate these edits and must be rebuilt." The evidence page says they were rebuilt and verified locally, and `paper/main.pdf` (13:30) postdates `paper/main.tex` (13:22). The README is stale. `paper/generated/numbers.tex` (13:37) is also newer than `main.pdf`. I checked that the PDF abstract numbers equal `numbers.tex`, so there is no content drift now, but it is the kind of staleness a reviewer will find.
4. **Methods §3.4 vs saved primary endpoint.** Methods says "patched minus corrupted fixed decision score." The saved frozen endpoint is named `motif_minus_sham_absolute_decision_score_change` (`frozen_selection.json`). The column `absolute_effect` is signed (patched - corrupted; negative values exist). "Absolute" means unnormalised, not |.|, and the manuscript never says so. A reader will assume magnitude.
5. **Conclusion: "in this eligible population."** The 61 cases are the matched subset of the 433 eligible scenarios (coverage 14%). The paper itself says the other 372 have an undefined endpoint, so "eligible population" is inaccurate.
6. **Main text vs `results/mapped_variant/protocol.json`.** The main text calls the mapped study "frozen" and its gate a stopping rule. The saved protocol says `"role": "exploratory single-SNV reference scenarios"`, and the ledger says `native_outcomes_opened: true`, `confirmation_assigned: false`. See weakness 7.
7. **Omission, not mismatch.** The discovery result for the selected head (5/8) is not reported in the paper: on 12 discovery sequences it has raw p = 0.0933, Holm p = 1.0 and max-statistic p = 1.0 (`results/hardened/ctcf/interventions/discovery_inference.csv`). No head is significant on discovery. See weakness 2.

---

## (b) The ten weakest points, ranked

### 1. The native "negative" result cannot be separated from endpoint insensitivity, tokenization asymmetry and selection
- **Location.** Abstract: "Larger sham shifts contradict positive differential sensitivity here and stop native head search." Results §4.3: "Table~\ref{tab:mapped} and Figure~\ref{fig:mapped} show larger sham shifts." Conclusion: "contradicting positive differential sensitivity in this eligible population."
- **Problem. Overclaim and missing control.**
  - **No positive control.** Nothing shows that this endpoint (full-vocabulary JS of a masked query outside the edit) can detect motif sensitivity in this model. The engineered fixtures use oracle features and never touch the native model. A failed gate therefore has at least four readings: no sensitivity, an insensitive endpoint, sham confounds, or selection.
  - **Tiny scale.** Variant and sham JS are 0.013 and 0.029 nats, about 2% and 4% of the maximum ln 2 = 0.693. The difference is 0.016 nats. No noise floor or null-edit baseline gives it meaning.
  - **The sham is not matched on tokenization.** Edit-token-width matching was removed to get from 11 to 61 cases. The 11 width-matched cases give -0.006758 with interval [-0.014121, +0.000623], which includes zero. That is in `summary.json` and the supplement but not in the main Results.
  - **Sham token change moves the contrast.** From `case_scores.csv` (61 cases), cases where the sham changes more tokens than the variant (n = 15) have mean contrast -0.0279, against -0.0120 for the rest (n = 46). Query-index-shift cases (n = 29) average -0.0218 against -0.0106 for non-shift cases (n = 32).
  - **Heavy-tailed, driven by few cases.** 50 of 61 contrasts are negative, but the median is -0.0082 against a mean of -0.0159. The five most negative cases carry 49% of the total sum (-0.478 of -0.971). The largest sham JS is 0.280 against a median of 0.018.
  - **Tiny retained fraction.** The 61 cases are 0.5% of screened scenarios and 14% of eligible ones. The paper says so, but the abstract and conclusion still speak of "sensitivity" at the model level.
  - **The strongest piece is understated.** The 15 boundary-stable cases (all negative, mean -0.0127) are the best evidence against a tokenization artefact, but are described only as "post-inspection".
- **Severity.** High. This is the paper's main native finding.
- **Fix.**
  - FIXABLE-BY-TEXT: reframe as "under these matched but tokenization-asymmetric controls, the sham perturbs predictions at least as much as the variant", and move the width-matched interval into the main Results.
  - FIXABLE-WITH-EXISTING-DATA: add a supplement table that regresses contrast on `sham_token_change - alternate_token_change`, `query_index_shift`, `edit_width_matched`, `full_boundary_stable` and `reference_tokens`, with cluster-robust SEs. Add a trimmed or median-based summary and a leave-top-5 result. Files: `results/mapped_variant/case_scores.csv`, `summary.json`.
  - NOT-FIXABLE-HERE: a native positive control (e.g. an edit class known to disrupt masked-LM prediction, a noise floor from random same-geometry edits, or more matched cases) needs new inference.

### 2. The headline CTCF effect is small, weakly anchored and not head-specific
- **Location.** Abstract: "Repaired CTCF patching of a discovery-selected head yields a motif-minus-sham effect of 0.0157 decision-score units on a fixed trained readout…". Discussion and Table `tab:claims`: "A fixed selected head contributes to the specified trained output under retained controls."
- **Problem. Missing baseline and effect-scale issues.**
  - **Weak target.** The readout has test AUROC 0.6699 (Table 1, "Residual only"). Its pre-execution gate was 0.6, validation AUROC was 0.6859, and the position/composition baseline reaches 0.9199. A patch effect on a barely-above-gate readout has little biological or mechanistic meaning.
  - **Effect size is small.** From `confirmation_pair_effects.csv` (primary scheme: edit, denoise): the mean motif patch effect is 0.0147 against a mean clean-minus-corrupted gap of 0.2956, about 5% restoration. The text says only "does not imply large probability restoration" without the number.
  - **Corruption magnitude is not matched.** Sequence-level mean clean-minus-corrupted gap is 0.313 for motif edits against 0.070 for shams, a factor of 4.5. A patch effect that scales with the gap would produce a positive motif-minus-sham contrast even for an unspecific head. The 0.0157 contrast is about 6.5% of the gap difference (0.0157 / 0.2433). The sequence-level correlation between effect and gap is 0.25.
  - **Weak per-sequence support.** 41 of 64 sequences have a positive contrast. The 135 edits average within 64 sequences.
  - **Selection from noise on discovery.** The head was picked as the maximum over 144 heads on 12 discovery sequences. The selected head's discovery mean is 0.0284 with raw p = 0.0933, max-statistic p = 1.0, Holm p = 1.0, so no head is supported on discovery. Held-out shrinkage to 0.0157 is the expected winner's curse. The held-out p = 0.0028 is valid for the single frozen head, but nothing shows the head is special.
  - **No comparison heads.** No other head's held-out effect is reported, so the paper cannot say whether layer 5 / head 8 differs from a random head.
  - **Different dependence.** The abstract adds "while its mean base density is near background", which concerns an unrelated attention-density assay.
- **Severity.** High.
- **Fix.**
  - FIXABLE-BY-TEXT: report the 5% figure, the readout AUROC and the discovery null in the main text. State the effect as "small, within a weak readout, for one pre-frozen head".
  - FIXABLE-WITH-EXISTING-DATA: add a gap-normalised effect and a regression of per-sequence effect on corruption gap (motif and sham) from `results/hardened/ctcf/interventions/confirmation_pair_effects.csv`. Add a sign test and trimmed mean (41/64 positive).
  - NOT-FIXABLE-HERE: held-out effects for the other 143 heads, random-head and shuffled-readout nulls (needs forward passes, although the residual cache `ctcf_fresh_residuals.npz` may shorten this), and another model or readout.

### 3. Contribution unclear: the correspondence audit is standard practice, with almost no prevalence evidence and thin related work
- **Location.** Abstract: "Six of ten historical TATA patching pairs fail correspondence." Intro: "The contribution is a validity audit." Related work §2.
- **Problem. Contribution unclear, missing baseline, missing related work.**
  - **Standard practice.** Aligning corresponding tokens before patching is routine in the activation-patching literature (same-template prompts, padding, position alignment), which the paper itself cites (Heimersheim and Nanda; Zhang and Nanda). The new part is applying it to DNA BPE, and the manuscript does not show that this matters beyond one case.
  - **Tiny, withdrawn sample.** The evidence is 6 of 10 shape-compatible *held-out* pairs from a pooled analysis the paper itself withdraws (327 pooled pairs, 317 train / 10 test). The failure rate over the full 327 TATA pairs and the 13,303 donor pairs is never reported.
  - **No consequence shown.** The paper never shows that naive equal-index patching and mapped patching give different scientific conclusions on the same data, so the cost of the problem is unquantified. The supplement says historical PM ratios were "unstable", which is not a comparison.
  - **Related work gaps.** I would expect a reviewer to ask about interchange and causal-abstraction interventions (Geiger et al.), IOI-style circuit work (Wang et al.), ACDC and path or attribution patching (Conmy; Syed), causal tracing (Meng et al.), probing-versus-baseline results for DNA language models (e.g. Tang and Koo's evaluation of pretrained DNA LM representations; BEND), Nucleotide Transformer and Evo 2 interpretability and SAE work, and "attention is not explanation" (Jain and Wallace). Please verify every reference before citing; I am listing them from memory and have not checked them. The manuscript cites 14 works.
- **Severity.** High. A workshop reviewer will ask "what is the new thing, and does it matter?"
- **Fix.**
  - FIXABLE-WITH-EXISTING-DATA: compute the span/vocabulary correspondence-violation rate over all pairs in `results/counterfactuals/promoter_tata_batch_activation_patching_pairs.tsv` (327 rows) and `splice_sites_donors_batch_activation_patching_pairs.tsv` (13,303 rows). This needs the pinned tokenizer, which the repo's query-correspondence tool already uses, but no model inference. Also report how many pairs would pass a strict equal-span rule.
  - FIXABLE-BY-TEXT: extend related work and say plainly that the checker is an application of standard alignment to this tokenizer.
  - NOT-FIXABLE-HERE: showing a changed scientific conclusion needs re-running patching under both schemes on new data, and a second tokenizer or model.

### 4. The Round 2 synthetic benchmark is textbook, partly tautological, and mostly irrelevant to the archive; yet it is in the abstract
- **Location.** Abstract: "In a synthetic benchmark (seed 2026122202; 40 cells of 2000 replicates), case-level t tests reject a true null in 0.2195 … and every method fails under a shared shock." §3.4 "Synthetic calibration", §4.4, Conclusion.
- **Problem. Contribution padding and statistical framing.**
  - **Textbook result.** Clustered data analysed as independent over-reject by about the design effect 1 + (m - 1)ρ = 2.4. The supplement itself notes this. It is not a finding.
  - **Tautological regime.** The "shared shock" adds one replicate-wide N(0, 0.5²) term to every difference. The true mean of each replicate is then δ + shock ≠ 0, so the null is false in every replicate by construction. Rejection of 0.44-0.64 is expected for any method and is not a failed calibration. Calling this "every method fails" is misleading.
  - **No bearing on the paper's data.** The archive layout is 59 singletons and one doubleton, where cluster and case procedures coincide (0.0490 vs 0.0490). The conclusion "case-level t over-rejects" comes only from a deliberately artificial 20 × 3 layout with ρ = 0.7.
  - **Decorative construction.** Because X - Y = D, the L component cancels, so the "paired components" setup is cosmetic.
  - **Weak internal checks.** The "pre-specified calibration check" tests the exact cluster t on its home case (independent normal, equal clusters). One seed; Monte Carlo intervals uncorrected over 40 cells; seed-to-seed variation not measured.
  - **Prespecification is self-attested.** A design committed by the sole author days after the results were known, with no external registration, is a weak form of "pre-specified". The benchmark layout was built from the archive's own cluster sizes.
- **Severity.** Medium-high. It dilutes the paper and invites a "padding" verdict.
- **Fix.**
  - FIXABLE-BY-TEXT: remove it from the abstract and the Introduction contribution list, shorten it to a supplement paragraph, relabel the shared-shock regime as "a violated-null sanity check", and delete "every method fails".
  - FIXABLE-WITH-EXISTING-DATA: replace it with something archive-specific, e.g. report the observed cluster-size distribution and a variance-inflation bound from `case_scores.csv`, or a jackknife of cluster assignments.

### 5. The support audit has almost no information content
- **Location.** Abstract: "A retrospective support audit retains three of six strata (60 of 61 matched cases); its standardized descriptive mean is -0.019561 nats against -0.016529 unweighted." Results §4.4.
- **Problem. Contribution, statistical.**
  - **Two coarse features.** Two cohorts and three opportunity bins. The opportunity count is tied to matching "by construction" (match rate is 0 at opportunity 0), so the stratification is partly definitional.
  - **Arbitrary gates.** Thresholds (5 clusters, 5 unmatched, 0.5 coverage, ESS ≥ 20, weight ≤ 0.10) are admitted to be non-derived. Retention of 60 of 61 matched cases makes the audit almost guaranteed to pass.
  - **The reweighting changes nothing meaningful.** The standardized and unweighted means differ by 0.0030, while the bootstrap interval half-width is about 0.0077. No interval is attached, so the reader cannot tell the difference from noise.
  - **Six-decimal reporting.** It adds noise rather than information.
  - **Cannot address the real selection problem.** The quantity says nothing about the 372 unmatched scenarios, which is where the generalisation question lives.
- **Severity.** Medium.
- **Fix.**
  - FIXABLE-WITH-EXISTING-DATA: attach a cluster bootstrap interval to the standardized mean, using the strata in `paper/round2/support.json` and `results/mapped_variant/case_scores.csv`.
  - Compare match rate against additional pre-match covariates already saved in `results/control_diagnostics/cases.csv` (token counts, chromosome, PWM score).
  - FIXABLE-BY-TEXT: drop it from the abstract and present it as a descriptive appendix item.

### 6. The Round 1 sensitivity diagnostics and "selection bounds" are standard or vacuous, and they consume abstract space
- **Location.** Abstract: "erasing the sign requires removing at least 29 of 60 clusters, while hypothetical bounds over 433 eligible scenarios, [-0.5977, 0.5933] nats, leave the population sign undetermined." Methods "Retrospective sensitivity diagnostics".
- **Problem. Overclaim of significance, statistical.**
  - **Vacuous by construction.** With 14% coverage and the worst-case range [-ln 2, ln 2], any observed mean is consistent with either sign. The bound is a restatement of the coverage fraction, not evidence. The result "leave the population sign undetermined" is certain before looking at any data.
  - **Trivial diagnostic.** The "minimum clusters to erase the sign" is a sort-and-drop calculation, not a statistical method. The paper presents it as "study-specific".
  - **Floor p-value.** The sign-flip p-value sits at its Monte Carlo floor (1/10,001) and rests on a symmetry assumption the paper says is unverifiable.
  - **Two intervals for one estimand.** The archived interval (seed 1731) and the recomputed one (seed 20261221) differ at the fifth decimal. Three estimators are reported with no multiplicity correction, as the text admits.
- **Severity.** Medium.
- **Fix.**
  - FIXABLE-BY-TEXT: one sentence in the main text and the rest in the supplement. State that the bounds are uninformative by construction.
  - FIXABLE-WITH-EXISTING-DATA: replace the worst-case range with data-anchored ones, e.g. cap unobserved |difference| at the largest observed |contrast| (0.189) or at an observed quantile, and report a tipping analysis against that. Files: `case_scores.csv`, `paper/sensitivity/sensitivity.json`.

### 7. Epistemic status is blurred: an exploratory study is presented with confirmatory vocabulary
- **Location.** Abstract: "A frozen mapped-query variant study…"; Intro: "Its frozen design was committed before the full benchmark grid ran"; Methods: "pre-specified calibration check"; Results: "The frozen gates remain failed."
- **Problem. Framing, internal inconsistency.**
  - **Saved role is exploratory.** `results/mapped_variant/protocol.json` has `"role": "exploratory single-SNV reference scenarios"`, and `inspection_ledger.json` has `"native_outcomes_opened": true`, `"confirmation_assigned": false`. Protocol-frozen is not the same as confirmatory, and the manuscript's gate language implies the latter.
  - **Analyst degrees of freedom.** The manuscript admits that complete-boundary and edit-width matching were "relaxed during sequence-only development before the mapped protocol was frozen". The retained count moved from 1 to 61 by relaxing controls. The relaxed rules are exactly what makes the sham differ from the variant in token width (weakness 1).
  - **Post-hoc subsets.** The 15 boundary-stable cases (15/15 negative) and the width-matched subset are post-inspection.
  - **Self-attested prespecification.** Everything is attested by a sole author through git timestamps, with no external registration. The paper admits this once ("without external registration") but still uses "pre-specified" repeatedly.
  - **Layered post-hoc work.** Two further retrospective layers (Round 1, Round 2) were added after the gate failed. The paper marks them retrospective but still counts them among its results.
- **Severity.** Medium-high for TMLR; medium for a workshop.
- **Fix.** FIXABLE-BY-TEXT. Add a small table labelling each analysis as prespecified, protocol-frozen exploratory, or post hoc. Replace "frozen study" with "protocol-frozen exploratory study" and "prespecified" with "specified in advance by the author (git-timestamped)". No new data is needed.

### 8. One model, one tokenizer, two motifs: the title and framing generalise beyond the evidence
- **Location.** Title: "…in genomic transformer interventions." Abstract: "Interventions in genomic transformers can compare different nucleotide positions even when activation tensors have equal shapes."
- **Problem. Scope overclaim.**
  - **Single checkpoint.** Everything rests on DNABERT-2 (BPE, ALiBi), pinned to one revision. The Nucleotide Transformer comparison was excluded because it "lacks established pinned loading and attention equivalence", and the paper says no cross-architecture conclusion is drawn. The title and first abstract sentence still speak about genomic transformers in general.
  - **Few tasks.** Only CTCF and TATA are used for the intervention work, with n = 64 and 16 sequences. TATA is underpowered (interval [-0.034, 0.101]).
  - **Fixed-tokenizer scope.** The related-work contrast with LDARNet and Motif-Vocab concerns other tokenizers, which the audit does not test.
- **Severity.** Medium.
- **Fix.**
  - FIXABLE-BY-TEXT: title and abstract scoped to "BPE-tokenized DNABERT-2".
  - NOT-FIXABLE-HERE: a second tokenizer and model (e.g. a k-mer or character-level model, where the problem should vanish, as a negative control) would need new inference.

### 9. Two "limited proofs" and the soundness paragraph are trivial consequences of the authors' own control design
- **Location.** Intro: "Two limited proofs identify incompatible control constraints." Methods "Two-base donor obstruction" and "Same-side distance obstruction"; "Soundness and completeness under declared maps". Conclusion: "diagnoses two limited control-feasibility failures."
- **Problem. Contribution inflation, internal logic.**
  - **Donor obstruction.** A two-base GT-to-TG edit with a same-transition sham requires the sham to go TG-to-GT, which recreates the motif. This is a two-line observation about a constraint set the authors chose.
  - **Distance obstruction.** Width-19 windows with a 2-base distance tolerance are disjoint, so distances differ by at least 19. This is arithmetic.
  - **Self-inflicted.** Both "failures" arise because the sham constraints were tightened. The authors then loosen them (16-base tolerance; token-width matching removed) to get usable cases. That is a design trade-off, not a finding about models or about feasibility in general.
  - **Soundness paragraph.** The checker is an interval sweep. The "proof" is an informal argument and does not need the weight it carries in the Methods.
- **Severity.** Low-medium.
- **Fix.** FIXABLE-BY-TEXT: relabel as "observations" or "two short feasibility arguments", move to the supplement, and cut "diagnoses failures" from the conclusion.

### 10. Reproducibility and consistency gaps
- **Location.** Discussion lineage paragraph; README; `docs/round2_evidence.md`; supplement §5.
- **Problem. Reproducibility gap, internal inconsistency.**
  - **Single-machine byte-identity.** Strict byte-identical regeneration has been run only on one Windows machine (CPython 3.14.0, NumPy 2.4.4).
  - **No hosted evidence for this revision.** (As written at review time. Update 2026-12-23: hosted `cpu checks` run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) and the hosted strict Linux run [51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365) now exist for `a18b9b9`; see the resolution status.) There was no Linux run and no hosted run on the integration revision. The only recorded hosted run was the Round 1 baseline.
  - **Pins of limited portability.** CPython 3.14 and 2026-vintage library versions are hard for reviewers to match.
  - **Author-controlled deposit.** The Zenodo record (10.5281/zenodo.23267982) holds sequence-free data. I did not check that the DOI resolves.
  - **Typed-literal drift risk.** The abstract and results use typed literals rather than generated macros for the Round 1 and Round 2 numbers. Tests exist, but a PDF that is rebuilt from changed sources can drift.
  - **Wording errors** listed under "Mismatches" 1-3 above (supplement misdescription, README contradictions, stale README note).
  - **Positive.** Fresh model inference is not needed to verify the reported tables.
- **Severity.** Low-medium.
- **Fix.**
  - FIXABLE-BY-TEXT: correct the three README / supplement statements.
  - NOT-FIXABLE-HERE: a hosted Ubuntu and Windows run on the integration SHA and a Linux strict run need a push or hosted CI, which this review may not do (update 2026-12-22: a local Linux container run of the strict verifier and of the CPU route now exists, see [Linux reproduction](linux_reproduction.md); a hosted run still does not; update 2026-12-23: hosted Ubuntu and Windows `cpu checks` and a hosted strict Linux run in both zlib variants now exist for `a18b9b9`, see the resolution status). Until then the abstract and Discussion should say "reproduced on one Windows machine".

### Minor issues worth fixing (not ranked)
- **Abstract density.** About 265 words, with eleven numerical results, 4-6 decimals and four seeds or tallies. The abstract of a 4-page workshop paper should have three or four numbers.
- **Prediction paragraph (Results §4.1).** "Shared regularization … can impair estimation. Thus, the fitted concatenation underperforms the baseline" follows a speculation with "Thus". The negative increment (-0.0454) is within a design in which the concatenation has far more features than the baseline. Add a second regularisation arm or drop the causal-sounding explanation. FIXABLE-WITH-EXISTING-DATA if the saved predictions allow a residual-PCA variant, otherwise text.
- **Engineered fixtures.** "Perfect detection and zero false positives" is circular because oracle features are supplied. Say "recovers by construction".
- **"Independent checker".** It is independent only of the pipeline, not of the author. Say "separately implemented".
- **Attention-density result in the abstract.** It belongs to a different assay and is not interpretable in an abstract without a definition of "base density".
- **Date and citation dependence.** The related-work positioning depends on 2026 preprints (arXiv 2607.19618, 2609.28386). I could not verify them.

---

## (c) Novelty ledger

Classes: **NE** = new empirical result; **NA** = new application of a standard method; **SP** = standard practice.

| # | Claimed contribution (where stated) | Class | Does the evidence support the wording? |
|---|---|---|---|
| 1 | Nucleotide-span and vocabulary correspondence checking for patching (Abstract, Intro) | NA of SP. Token alignment before patching is routine. | Partly. The checker works and is tested, but prevalence evidence is 6/10 pairs from a withdrawn pooled analysis, and no changed conclusion is shown. "Audits this failure" is stronger than the data. |
| 2 | Mapped-query construction and transfer of head channels at mapped indices (Methods) | NA. Engineering of standard patching with index maps. | Yes as an implementation. Not a methodological advance. |
| 3 | Executable certificate with soundness/completeness and complexity (Methods) | SP. Interval sweep; informal proof. | Wording ("proves contract correctness") is heavy for what it is. Say "argues". |
| 4 | Two obstruction proofs (Intro, Conclusion) | SP / trivial. Consequences of the authors' own constraints. | Not supported as findings. They are observations. |
| 5 | Repaired CTCF patching gives 0.0157 on a trained readout (Abstract, Table 2, Conclusion) | NE, small. Single model; one pre-frozen head; readout AUROC 0.67. | Direction supported by the held-out test. The strength of "component effect" is not: effect ≈ 5% of the gap, corruption magnitude unmatched, no comparison heads, discovery null. |
| 6 | TATA readout inconclusive (Table 2) | NE (null, underpowered, n = 16). | Supported as "inconclusive". |
| 7 | Native endpoints fail positive-sensitivity gates; sham > variant (Abstract, Results, Conclusion) | NE (negative, small, selected). | Direction supported on the 61 cases. "Contradict positive differential sensitivity" is too strong (weakness 1). The masked-flank pilot (12 sequences, 11 clusters) is too small for a precise null, as the paper says. |
| 8 | Retention of 61 versus 1 case under relaxed controls (Intro) | Engineering outcome of relaxing constraints. | Wording is careful ("neither isolates motif effects"). Should not read as a validity gain. |
| 9 | Retrospective cluster bootstrap and sign-flip, leave-cluster-out, minimum-removal (Abstract, Methods) | NA of SP, plus trivial descriptive diagnostics. | Supported as descriptive. The p-value is at its floor and assumption-dependent. |
| 10 | Worst-case selection bounds (Abstract, Methods) | NA of standard partial-identification logic; vacuous at 14% coverage. | The paper says "hypothetical" and "undetermined", which is accurate but is not a result. |
| 11 | Support audit with study-specific gates (Abstract, Methods) | NA of direct standardization and Kish ESS with ad hoc strata. | Descriptive wording is honest. The result carries no information. |
| 12 | Synthetic benchmark of cluster vs case procedures (Abstract, Methods) | SP (design effect), plus a tautological shock regime. | The over-rejection is real in the simulation but textbook and irrelevant to the archive layout. "Every method fails" is an artefact of the construction. |
| 13 | Machine-checked prose and hashed lineage (Intro, Discussion) | SP/engineering. | Good practice, not a scientific contribution. Remove from the contribution list. |
| 14 | Incremental prediction: concatenation underperforms baseline (Results §4.1) | SP analysis; result NE for this cohort. | Supported as stated, but the cause is conjecture (regularisation). |
| 15 | Fixture calibration: perfect detection (Results §4.2) | SP. Circular by construction. | Wording should say "by construction". |

---

## (d) Overclaiming sentences and suggested replacements

All text is quoted from `paper/main.tex`.

### Abstract

| # | Sentence | Problem | Suggested replacement |
|---|---|---|---|
| A1 | "Six of ten historical TATA patching pairs fail correspondence." | n = 10, from a withdrawn pooled analysis, shape-compatible pairs only; reads as a prevalence. | "In one withdrawn historical analysis, six of ten shape-compatible held-out TATA pairs had token-boundary mismatches at patched positions; the rate in other pairs is not measured here." (Replace with the 327-pair rate if weakness 3 is done.) |
| A2 | "Repaired CTCF patching of a discovery-selected head yields a motif-minus-sham effect of 0.0157 decision-score units on a fixed trained readout over 64 held-out sequences in 45 clusters (95% block interval [0.0066, 0.0251]), while its mean base density is near background." | No scale (about 5% of the clean-corrupt gap); readout AUROC 0.67; head chosen with no discovery-significant effect; "base density" undefined here. | "For one pre-frozen head (selected on 12 discovery sequences, none significant after correction), patching restores about 5% of the clean-corrupt score gap of a weak trained readout (AUROC 0.67), with a motif-minus-sham effect of 0.0157 (95% block interval [0.0066, 0.0251]; 64 held-out sequences, 45 clusters)." |
| A3 | "A frozen mapped-query variant study retains 61 cases in 60 clusters." | Protocol file labels it exploratory. | "A protocol-frozen, exploratory mapped-query variant study retains 61 of 12,288 screened scenarios (60 clusters)." |
| A4 | "Larger sham shifts contradict positive differential sensitivity here and stop native head search." | Not separated from endpoint insensitivity or token-width asymmetry; width-matched subset interval includes 0. | "In this matched sample, sham edits shifted masked-token predictions more than variant edits, so the sensitivity gate was not met and head search was not run; sham token-width differences and endpoint sensitivity are not excluded as explanations." |
| A5 | "Retrospective checks (seed 20261221) keep the contrast negative: erasing the sign requires removing at least 29 of 60 clusters, while hypothetical bounds over 433 eligible scenarios, [-0.5977, 0.5933] nats, leave the population sign undetermined." | Bounds are uninformative by construction; presented as a finding. | "Cluster-influence checks keep the contrast negative (29 of 60 clusters must be removed to erase the sign); worst-case bounds are uninformative because only 14% of eligible scenarios have a defined endpoint." |
| A6 | "A retrospective support audit retains three of six strata (60 of 61 matched cases); its standardized descriptive mean is -0.019561 nats against -0.016529 unweighted, with no inference about the 372 unmatched scenarios." | Differences of 0.003 are inside the noise; no interval. | Delete from the abstract, or "A descriptive stratum audit changes the mean by 0.003 nats (no interval)." |
| A7 | "In a synthetic benchmark (…), case-level t tests reject a true null in 0.2195 of clustered stress-layout replicates against 0.0455 for cluster-level t, and every method fails under a shared shock." | Textbook design effect in an artificial layout; the shock regime has a false null by construction; irrelevant to the near-unclustered archive. | Delete from the abstract. If kept: "A simulation with 20 clusters of three reproduces the textbook over-rejection of case-level t under clustering (0.22 vs 0.05); the archived data are almost unclustered." |
| A8 | "This computational validity audit is not evidence of biological binding causality or generally calibrated sensitivity to learned mechanisms." | Appropriate. Keep. | No change. |

### Introduction

| # | Sentence | Problem | Suggested replacement |
|---|---|---|---|
| I1 | "MINTS audits this failure using explicit nucleotide-span and vocabulary correspondence, matched sequence controls and separate trained-readout and native targets." (abstract/intro) | "Audits" implies a measured prevalence. | "MINTS checks for this failure with…, and reports one case where it occurs." |
| I2 | "The mapped-query protocol retains 61 of 12,288 screened scenarios, compared with one under the original rules." | Reads as a gain in coverage; the increase comes from relaxing controls. | "Retention rises from 1 to 61 because complete-boundary and edit-width matching were relaxed, at the cost of token-width asymmetry between variant and sham." |
| I3 | "Two limited proofs identify incompatible control constraints." | Trivial consequences of the authors' constraint choices. | "Two short arguments show that these specific constraint sets are unsatisfiable." |
| I4 | "The contribution is a validity audit, without claims of algorithmic superiority or priority for alignment and component ablation." | Fine, but "audit" is not delivered with prevalence data. | Keep, and add the prevalence result (weakness 3). |
| I5 | "Its frozen design was committed before the full benchmark grid ran." | Self-attested; no registry. | "…was committed to the author's repository before the full grid was run (no external registration)." |
| I6 | "What is specific to this study is the pairing of an observed-support audit with a calibration grid built around the archived dependence layout, the gate thresholds, and machine-checked prose." | Calls ad hoc choices and engineering a contribution. | Delete "the gate thresholds, and machine-checked prose"; say the benchmark and audit are descriptive supplements. |
| I7 | Title "…in genomic transformer interventions" | One model. | "…in DNABERT-2 interventions", or add "case study" to the subtitle. |

### Methods and Results sentences that feed the claims

| # | Sentence | Replacement |
|---|---|---|
| M1 | "This proves contract correctness, without identifying a biological mechanism." | "This argues that the checker implements its stated contract…" |
| M2 | "Engineered fixtures achieve perfect detection and zero false positives within the implemented families." | "…recover the planted effects by construction, since oracle features are supplied." |
| M3 | "Thus, the fitted concatenation underperforms the baseline" (after the regularisation speculation) | "The fitted concatenation underperforms the baseline; regularisation may contribute but is not tested." |
| M4 | "The mapped-query result demonstrates this distinction in saved natural-variant scenarios" | "…illustrates this distinction in 61 matched scenarios." |

### Conclusion

| # | Sentence | Problem | Suggested replacement |
|---|---|---|---|
| C1 | "MINTS checks nucleotide correspondence and diagnoses two limited control-feasibility failures." | The failures are of the authors' own constraint sets. | "MINTS checks nucleotide correspondence; two of the authors' own tight control designs proved unsatisfiable and were relaxed." |
| C2 | "Repaired CTCF patching supports a specified trained-readout component effect…" | No scale; no other-head control. | "…supports a small effect (about 5% of the clean-corrupt gap) of one pre-frozen head on a weak trained readout." |
| C3 | "In the 61-case mapped-query study, sham divergence exceeds variant divergence and every leave-one-cluster-out mean is negative, contradicting positive differential sensitivity in this eligible population." | The 61 are the matched subset (14% of eligible); "contradicting" is too strong. | "In the 61 matched cases (14% of eligible scenarios), sham divergence exceeds variant divergence and every leave-one-cluster-out mean is negative; this is not met by a positive differential-sensitivity gate, and endpoint and token-width explanations are not excluded." |
| C4 | "Exploratory cluster-influence checks keep this sign, whereas hypothetical selection bounds cannot identify effects outside the 61 matched cases." | Accurate; the second clause is true by construction. | Shorten: "The sign is stable to dropping clusters; effects outside the 61 matched cases are not identified." |
| C5 | "…synthetic calibration shows case-level t over-rejecting clustered nulls and every procedure failing under a shared shock." | Textbook, plus a false null by construction. | Delete or demote. |
| C6 | "This reproducible audit…" | Byte-level reproduction on one Windows machine only. | "This audit is reproducible from saved evidence (strict byte-identity verified on one Windows machine)." |

---

## Suggested restructuring if the aim is a workshop paper

1. **Lead with the correspondence audit with prevalence.** Run the tokenizer-only analysis across all 327 TATA and 13,303 donor pairs. This is the one title-claim that existing data can strengthen.
2. **Report the CTCF effect honestly.** Give the scale (5%), the readout AUROC and the discovery null, with the gap-normalised analysis.
3. **Report the native negative result.** Include the confound table (token-change asymmetry, width-matched interval, boundary-stable subset).
4. **Move sensitivity bounds, the support audit and the synthetic benchmark to the supplement** in one paragraph each. Remove them from the abstract and the contribution list.
5. **Replace "frozen/pre-specified" with a prespecified / exploratory / post hoc table.**

---

## Resolution status

This section was appended in the fix pass that followed the review (uncommitted working tree at the time of writing). The review text above is unchanged. "Fixed" means that the manuscript, supplement, README or docs now say what the review asks for, with every new number computed from saved files. "Open" means the fix needs new inference or data that were not authorized or do not exist; those limits are stated in the paper instead. Nothing under `results/` or `paper/sensitivity/` changed (both are hash-frozen by the Round 2 preservation check), and `paper/round2/` is unchanged.

New computations (recorded commands, no model scoring):

| What | Command | Seed | Output |
| --- | --- | --- | --- |
| Tokenizer-only prevalence of equal-shape/unequal-interval pairs over all saved historical pairs | `python tools/count_historical_correspondence.py` (`--check` recomputes and compares; needs the pinned DNABERT-2 tokenizer cache, no weights) | none (deterministic) | `paper/figures/historical_correspondence.json` |
| Post hoc diagnostics on saved CTCF and mapped-query scores (gap-normalised CTCF effect, discovery-head multiplicity, native confound subsets, concentration, cluster-robust regression, variance-inflation bound, data-anchored selection bounds, support-interval bootstrap) | `python tools/build_paper_artifacts.py` (uses `src/reviewer_diagnostics.py`) | 20261222 (10,000 draws, PCG64); the archived primary seed 1731 is reused for subset intervals so the saved primary and width-matched summaries reproduce exactly | `paper/figures/reviewer_diagnostics.json`, `paper/generated/supp_reviewer.tex` |

### The ten weakest points

| # | Point | Status | What was done / why open |
| --- | --- | --- | --- |
| 1 | Native negative result confounded by endpoint insensitivity, token asymmetry, selection | **Partly fixed** | Reframed as an exploratory, post hoc-qualified native result; the width-matched interval (n = 11, -0.006758 [-0.014121, 0.000623]), the sham-more-tokens subset, boundary-stable and index-shift subsets, concentration (top 5 of 61 cases carry 49.2% of the summed contrast), regression and variance-inflation bound (1.033) are reported (supplement section "Post hoc diagnostics"). **Open:** a positive control or noise floor for the native endpoint needs new model inference. |
| 2 | CTCF effect small, weakly anchored, not head-specific | **Partly fixed** | Scale (the motif patch recovers about 5.2% of the mean motif clean-minus-corrupted gap: 0.0164 / 0.3134 = 0.0524, block CI [0.0302, 0.0776]), sign test, median/trimmed mean, gap-normalised regression, AUROC and the discovery null (head 5/8: raw p 0.0933, Holm 1.0, max-statistic 1.0; 0 of 144 heads survive) are reported. **Open:** held-out effects of the other 143 heads, random-head and shuffled-readout nulls, and a second readout or model need new inference. |
| 3 | Contribution unclear, standard practice, no prevalence, thin related work | **Partly fixed** | Prevalence added over every saved pair (TATA 253/327 = 77.4% interval-mismatch with equal token counts; splice donor 3,513/13,303 = 26.4%; held-out TATA 6/10). Novelty statement distinguishes new empirical content, applications of standard methods and standard practice; related-work paragraph uses only existing verified citations. **Open:** a demonstration that the check changes a conclusion in another model or tokenizer; extra related work (list below) was not added because it is unverified. |
| 4 | Synthetic benchmark textbook, tautological shock regime, in abstract | **Fixed (text)** | Removed from abstracts; described as a calibration check specified in advance by the author, a design-effect illustration and a violated-null sanity regime; the archive's variance-inflation bound is stated. Not moved wholesale to the supplement (a condensed body paragraph remains because the claim tests and lineage depend on it). |
| 5 | Support audit nearly uninformative | **Fixed (text)** | Standardized mean reported with a cluster-bootstrap interval ([-0.0359, -0.0087]) and the weighted-minus-unweighted difference (-0.0030 [-0.0149, 0.0033], includes zero); demoted from the abstract. |
| 6 | Sensitivity bounds vacuous, in abstract | **Fixed (text, data-anchored computation added)** | Stated as uninformative by construction at 14% coverage; data-anchored bounds ([-0.1643, 0.1598]; p95 cap [-0.0596, 0.0551]) added; removed from abstract. |
| 7 | Epistemic status blurred | **Fixed** | Paper adds an epistemic-status paragraph and a status table with git evidence (mapped protocol frozen in `78e783c`, outcomes in `6ec8431`; CTCF selection and outcomes in the single commit `6f9e4a0`, so no independent ordering exists; Round 2 design `bbbae8b` before the full grid). No external registration. "Pre-frozen/pre-specified" removed. |
| 8 | One model, one tokenizer, two motifs vs title | **Fixed (scope text); open (evidence)** | Title and abstract scoped to DNABERT-2, CTCF and TATA, "case study". **Open:** a second checkpoint or tokenizer needs new inference. |
| 9 | "Limited proofs" trivial | **Fixed (relabelled)** | Relabelled "observations" and described as consequences of the stated constraint sets; kept in the body (moving them changes numbering that tests check). |
| 10 | Reproducibility and consistency gaps | **Mostly fixed; one item open** | README and docs corrected (see mismatches). **Resolved 2026-12-23:** the hosted strict Linux job was observed green on hosted Ubuntu 24.04 at `a18b9b9` in both zlib variants in three runs ([run 51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365); PDFs compared by decoded content, not by bytes, with the system zlib; the verifier also passed in a local Linux container, [log](linux_container_run_2026-12-22.log)). Still not tested: other Linux distributions or CPU architectures and Python patch releases other than the pinned 3.14.0. **Open:** typed numeric literals in prose are guarded by claim tests rather than generated. |

### Numeric and wording mismatches (items 1-7 of "Numeric verification")

| # | Item | Status |
| --- | --- | --- |
| 1 | Leave-one-cluster-out range vs pilot mean | **Fixed in the supplement copy** (`tools/build_paper_artifacts.py` rewrites the sentence when it generates `paper/generated/supp_native_followup.tex`: "range from -0.0922 to +0.0163 nats around the pilot mean of -0.0568 nats"). **`paper/native_followup.tex` itself was not edited**: its hash is recorded in `results/native_followup/report_manifest.json` and asserted by `tests/test_native_followup.py`, and `results/` is preservation-checked. The archived source keeps the old sentence; the owner may choose to re-freeze the receipts. |
| 2 | README line 28 Linux CI claim | **Fixed** (hosted `cpu checks` run [51150084577](https://github.com/ArjunCodess/MINTS/actions/runs/51150084577) at `a18b9b9` passed tests on Ubuntu and Windows with default tolerant checks, superseding run 51007500786 at `a5d8700`; the hosted strict Linux job was observed green at `a18b9b9` in both zlib variants in three runs, [run 51150084365](https://github.com/ArjunCodess/MINTS/actions/runs/51150084365); a local-container Linux run of the same verifier also passed on 2026-12-22). |
| 3 | README "PDFs must be rebuilt" | **Fixed**; PDFs and venue files were rebuilt in the fix pass. |
| 4 | Methods wording vs saved endpoint name | **Fixed**: `absolute` means unnormalised and signed. |
| 5 | "this eligible population" | **Fixed**: 61 of 433 (14%) matched scenarios. |
| 6 | "frozen" vs exploratory protocol role | **Fixed** (see point 7). |
| 7 | Head 5/8 discovery null omitted | **Fixed**: reported in the paper and README. |

### Minor items

| Item | Status |
| --- | --- |
| Abstract density, attention-density in abstract | Fixed (abstract rewritten, 248 words, one seed). |
| Prediction paragraph "Thus" | Fixed. A second-regularisation analysis is **open** (new fitting). |
| Engineered fixtures | Fixed ("by construction"). |
| "Independent checker" | Fixed ("separately implemented"). |
| 2026 preprint dependence | **Open for the owner**: the preprint identifiers (arXiv 2607.19618, 2609.28386) could not be verified. |

### Overclaim table (A1-A8, I1-I7, M1-M4, C1-C6)

Replacement wording was applied where it is accurate for the saved evidence: A1-A7, I1-I7, M1-M4 and C1-C6 are reworded in `paper/main.tex` and `tools/build_venue_materials.py`; A8 is unchanged as the review recommends. Two replacements were adapted rather than copied, because the review's wording would have stated something not computed: C2 says "about 5% of the clean-minus-corrupted gap" using the computed motif ratio 0.0524 (mean motif effect over mean motif gap) rather than the review's 0.0147/0.2956 figure, and A4/C3 use "not met" for the failed gate instead of "contradict".

### Suggested additional related work: TODO for the owner, UNVERIFIED

None of the following is cited in `paper/references.bib`; each was proposed from the reviewer's memory, no title, venue, year or identifier has been checked, and none must be cited before it is verified (see [citation audit](citation_audit.md)): interchange interventions (Geiger and colleagues); path patching on indirect-object identification (Wang and colleagues); automated circuit discovery (Conmy and colleagues); attribution patching (Syed and colleagues); causal tracing (Meng and colleagues); probing of DNA language models (Tang and Koo); the BEND benchmark; interpretability or sparse-autoencoder work on Nucleotide Transformer and Evo 2; attention-as-explanation critiques (Jain and Wallace).

## Round 3 resolution of open items

Round 3 (`docs/round3_evidence.md`, `paper/round3/`) ran four analyses frozen at commit `dbca6f1` (one dated amendment, `4bae82c`) and run once on the same checkpoint, cohort and cases. They are retrospective, not independent replication, and the Round 3 plan, design, code, runs and design reviews were produced by AI agents. The table below updates only the items that were marked open above; the review text and the earlier status table are unchanged. Nothing is marked closed that Round 3 did not run.

| Open item (point) | Round 3 status | What was done and what remains |
| --- | --- | --- |
| Native positive control or noise floor (1) | **Partly closed (context-ablation responsiveness only)** | Numerical floor 7.27e-17 nats; context ablation of the nearest 2 and 8 tokens per side raises divergence to 0.319 and 0.347 nats against 0.0290 for the archived sham, both detectable. This shows the endpoint can respond to gross context disruption. It is not a motif-sensitivity or binding positive control and says nothing about single-nucleotide changes; the archived variant-minus-sham remains -0.0160 [-0.0245, -0.0090] and the native gate remains closed. |
| Other-head and shuffled-readout nulls (2) | **Closed (other-head and shuffled-readout nulls)** | All 144 heads were scored on the archived confirmation edits. The selected head ranks 10 of 144, exceeds the other-143 and same-layer means (Holm 0.0114 and 0.0080) and label-shuffled readouts (tails 0.0020 and 0.0030), but does not survive 144-head maximum-statistic correction (adjusted p 0.1620; no head at or below 0.05). Conclusion: not head-unique. A bounded caveat on one ill-conditioned edit in the batched grid is recorded. A second readout remains untried. |
| Second checkpoint or tokenizer (8) | **Partly closed (tokenizer and prediction only; no cross-checkpoint head interventions)** | NT v2 100M tokenizer: strict correspondence by construction (not a robustness finding); DNABERT-2 counts reproduced (253/327 and 3,513/13,303 interval mismatches). NT prediction: residual-only 0.507, baseline + residual 0.866 below the baseline 0.920, indistinguishable from DNABERT-2 combined. No head intervention or native-endpoint run on NT. |
| Second-regularization analysis (minor item) | **Closed (second regularization)** | Elastic net combined minus baseline -0.0211 [-0.0425, 0.0004] against -0.0454 for L2: sign unchanged, interval touches zero; three-value grid, one cohort. |
| Demonstration that the check changes a conclusion in another model (3) | **Still open** | NT v2 has no variable-length tokenization problem by construction, so Round 3 neither shows nor refutes that the check changes a conclusion elsewhere. |
| Typed numeric literals in prose (10) | **Partly closed** | Round 3 numbers in the manuscript come from generated macros copied from the saved report. Earlier-round literals remain guarded by claim tests. |
| Related work (3, minor) | **Superseded by the final pass (closed there)** | At the time of Round 3 the candidates were UNVERIFIED TODOs. They were verified and added in the final pass; see the final-pass table below. |

Still open: an independent biological positive control for the native endpoint, genotype- and donor-resolved validation, a fresh confirmation cohort, cross-checkpoint head interventions, additional motif families, external registration and independent replication. Hosted CI for the Round 3 commits was recorded afterwards (README; runs 51341991655 and 51341991598 at `9986eaf`, 51344378331 and 51344378375 at `0be0c31`).

## Final pass resolution of open items (2026-12-24)

The final pass (`docs/final_pass.md`) added a related-work section with verified citations, a synthetic planted-mechanism control (`paper/planted/`), a reframing of the paper that leads with what the evidence supports, a workshop version and double-blind copies. It changed no earlier result, gate or number. It was done by AI agents acting for the author; no human reviewer has read the new related-work text against the full texts of the cited papers. The table updates only items marked open above.

| Open item (point) | Final-pass status | What was done and what remains |
| --- | --- | --- |
| Related work and positioning (3, minor) | **Closed (related work)** | 66 bibliography entries, 51 of them added and verified against primary or index records on 2026-12-24 (`docs/citation_audit.md`); the paper now reviews interventions on model internals, attention and probes, genomic sequence models, statistical validity and reproducibility, acknowledges the nucleotide-dependency precedent and Ali (2026), cites the procedures it uses (Holm, Westfall and Young, Nichols and Holmes, Phipson and Smyth), and no longer claims that aligning positions is a standard practice supported by Heimersheim and Nanda. Most checks are at abstract level; the owner check list in the audit stays open. |
| Native positive control (1) | **Still open (the synthetic control adds validation evidence for the head audit but does not close it)** | The planted-mechanism control is a toy transformer on synthetic sequences. It shows how the head-audit statistics behave under a known mechanism (planted head detected in 17 of 20 seeds, 15 of 20 for a second motif; any-head test flags 11 and 19 of 20 null models, with tiny effects; 10 of 16 criteria fixed in advance met). It is not a DNABERT-2 positive control, and the native endpoint has not been calibrated against any planted mechanism. |
| Other-head and shuffled-readout nulls (2) | **Closed (unchanged); further evidence** | The planted control shows that a head can be flagged by the maximum-statistic test with a negligible effect, so effect size, rank and the all-head contrast must accompany an adjusted p-value; this supports the earlier reading of head 5/8 as not head-unique and adds no new claim about DNABERT-2. |
| Benchmark relevance to the archive (4) | **Partly addressed** | Trained toy null models reproduce the over-rejection of case-level t under within-block correlation (0.241 against 0.0687, tight blocks; Gaussian anchor 0.2125 against 0.052) and expose a failure region (block sign-flip family-wise rate 0.196; 0.341 for skewed block effects). This corroborates the benchmark; it does not show that the archive's clusters are independent or sign-symmetric. |
| Epistemic status (7) | **Statements extended** | The planted control, the related-work text and its citation checks were also produced by AI agents; the design hash of the planted control is in a run-start receipt, not in an earlier commit; a development pilot was seen; the first launch was interrupted before any result was written. All are stated in the paper. |
| Reproducibility and consistency gaps (10) | **Partly closed** | Hosted runs at `0be0c31` recorded (README); the BLAS dependence of the frozen L2 digests is documented; the final-pass commits have no hosted run yet. |

Still open: an independent biological positive control for the native endpoint, genotype- and donor-resolved validation, a fresh confirmation cohort, cross-checkpoint head interventions, additional motif families, external registration and independent replication.

## Resolution of open items by the X1 to X3 pass (2026-12-26)

The review text above is unchanged. The pass that added the naive-versus-repaired (X1), severity-matched (X2) and sign-flip calibration (X3) analyses touched these points; each status says what was done and what stays open.

| Point | Status | What was done / why open |
| --- | --- | --- |
| 2. CTCF effect small, weakly anchored, not head-specific | **Weakened further, stated plainly** | X2 matched only 32 of 135 edits on perturbation severity (23.7%, below a 70% requirement fixed in advance); the matched head 5/8 contrast is 0.0047 [-0.0157, 0.0225], rank 25 of 144, so the motif-versus-sham contrast cannot be separated from severity in this readout, and the data neither show that the head lacks a motif-specific effect nor support one. The head-specificity wording was softened accordingly. **Open:** a design with adequate overlap would need new sham construction or a new cohort. |
| 4. Round 2 benchmark textbook and partly tautological | **Partly answered** | X1 measures the practical cost of ignoring clustering: small on the real layouts (mapped contrast -0.0159 against -0.0160 nats; one changed decision among 144 heads), about 0.2 and 1.0 percentage points of null rejection in matched simulations, and large in tight-block null models (63.1% against 34.1% decoy, 50.5% against 5.05% noise). The benchmark is still described as a textbook calibration check offered as a reusable artifact. |
| 8. One model, one tokenizer, two motifs | **Fixed (text); open (evidence)** | A bold single-checkpoint paragraph now opens the introduction, the does-not-show box and the scope paragraph repeat it, and the abstract says all head-intervention evidence is from one checkpoint. **Open:** head interventions on a second checkpoint remain unrun. |
| 1. Native result confounded | **Wording tightened** | The native endpoint is described as responding to gross context ablation, with no response at motif scale shown, not "only" gross disruption. The failed gate stays closed. |
| 10. Reproducibility and consistency | **Updated** | Hosted CI is cited only for `6b75d41` (runs 51615426932 and 51615426754). The three new packages have read-only checks in `tools/reproduce_cpu.py` and the CPU workflow; hosted CI for those commits will be recorded after they are pushed. The freeze status of each package is stated accurately: only X2's design was committed before its run, and X1 and X3 rest on receipts. |
| Sign-flip calibration (new) | **Open, reported** | A replay of two seeds per condition found no sign-flip variant meeting both a false-flag and a power bar; the audit's maximum-statistic flags are not calibrated family-wise evidence. Wilson intervals omit model-to-model uncertainty; the effect-size gate is descriptive and post hoc motivated. |

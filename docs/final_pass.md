# Final pass: related work, planted-mechanism control, reframing, workshop version and blinded copies

Date: 2026-12-24. Everything in this pass was produced by AI agents acting for the author. Nothing here changes an earlier result, number, receipt, frozen runner or design file; emphasis, ordering, framing and one synthetic control were added. No negative result was removed or moved out of the main text.

## What changed

| Area | Change |
| --- | --- |
| Framing | Abstract, introduction, contributions, discussion and conclusion now begin with what the evidence supports and then state each negative result and limit as a constructive finding about evaluation practice. A box "What this paper does and does not show" sits at the end of the introduction. The epistemic-status and transparency statements are kept and extended. |
| Related work | A related-work section (section 2 of `paper/main.tex`) replaces the untracked fragment `paper/related_work.tex`, which is deleted. 51 verified entries were added to `paper/references.bib` (66 in total); the checks are recorded in `docs/citation_audit.md`. Wording fixes (a) to (f) removed the method name from the related-work text, the claim that Heimersheim and Nanda support aligning positions, and the "not reviewed here" sentence. |
| Planted-mechanism control | A toy transformer with a planted motif mechanism, 20 seeds in each of 5 conditions, was run once with its design hash in a run-start receipt (`paper/planted/`, `src/planted_control.py`, `tools/run_planted_control.py`). It is reported in a main-text methods subsection, a results subsection with two tables and in supplement section 6. Ten of its 16 criteria were met and six were not (C1, C2, C4, C5, C9, C12); all 16 are in the paper. |
| Workshop version | `paper/workshop.tex` and `paper/workshop.pdf`: 7 pages in a neutral article layout, of which 5 are body, then references and the criteria appendix. The owner swaps in the target workshop's style file. |
| Blinded copies | `paper/blind/` holds blinded sources and PDFs of the extended paper, the workshop paper and the supplement. |
| Venue materials | `tools/build_venue_materials.py` was updated: new abstracts (all at most 250 words), highlights and figure text; GLBIO stays at nine pages with marked omissions. |
| Runner and workflow | `tools/reproduce_cpu.py` and `.github/workflows/cpu.yml` gained "planted control check", "planted control tests" and "blinded copies check" steps; the new modules are in the ruff and mypy lists. |
| Documents | README (results at a glance, submission materials), `docs/redteam_review.md` (final-pass resolution), `docs/model_data_card.md`, `docs/round3_evidence.md`, `docs/offline_cpu.md`, `docs/citation_audit.md`, `docs/venue_checks.json`. |

## How the headline results are framed

1. Correspondence: a measured problem (253 of 327 TATA and 3,513 of 13,303 splice-donor pairs with equal token counts but different intervals) plus a checker; the claim stops at saved pairs.
2. Selection support: made explicit (61 of 433 eligible scenarios have a matched sham) and every conclusion is stated as conditional on it.
3. Calibration: a frozen benchmark and the planted control show cluster-aware inference behaving as theory predicts, and the same control shows where the head audit's maximum-statistic test over-flags null models and where block sign flips fail.
4. Native contrast: sign-robust and negative, with the intervals and the retrospective status stated; it responds to gross context ablation only.
5. Head 5/8: moderately unusual and not head-unique (rank 10 of 144, adjusted p 0.162 in Round 3); no intervention was run on the second checkpoint.
6. Reproducibility: regenerable from saved evidence with hashed lineage; the bitwise-reproducibility limit (BLAS) is reported.

## Planted control: what it does and does not add

Detection of the planted head was 17 of 20 seeds (0.85, Wilson interval 0.64 to 0.95) and 15 of 20 (0.75) for the second motif; the any-head test flagged 11 of 20 decoy-label and 19 of 20 label-noise models, with maximum effects of 0.017 and 0.0003 logits against a planted median of 0.38; the effect-size-aware versions flagged 1 of 20 and 0 of 20. In the distributed arm (the mechanism spread over several heads) the detection criterion was met in 0 of 20 seeds, head (0,0) ranked first in 1 of 20, and some head was flagged in 20 of 20. The case-level versus cluster-level comparison reproduced the benchmark's over-rejection (0.241 against 0.0687, tight blocks), with a failure region for block sign flips (0.196 family-wise rate; 0.341 with skewed block effects). It is a toy, synthetic and one architecture. It adds validation evidence for the audit's statistics; it does not close the native positive-control item of the red-team review. Disclosed in the paper: the design hash is in a run-start receipt recorded at git HEAD 0be0c31 with a dirty tree (design and outputs were not committed before the run); a development pilot on other seeds was seen; the first launch was interrupted at 32 of 100 jobs with no result written.

## Blinding

- One source, two outputs: `% public:begin` and `% public:end` blocks, and `%BLIND%` lines, in the `.tex` files; the remaining identifying text is removed by the rules in `tools/build_blind.py` (name, affiliation, email, repository and archive links, the identity of the AI agents, acknowledgements and declarations). The blinded copies keep a neutral sentence that AI-assisted tooling was used for implementation and review; the unblinded copies keep the full statement.
- Decision on the method name: it is dropped from the blinded copies (they say "the audit"), because it is also the repository name and is searchable.
- `tools/check_blind.py` checks the sources, the PDF bytes (including decoded streams), the PDF metadata (empty Author, anonymized Title) and, with `--strict`, the extracted text; the blinded PDFs are built from a mirror whose figure PDFs have the embedded tool name scrubbed.
- Limits: commit hashes and hosted run identifiers are kept (they identify no person but are searchable), the cited arXiv-style preprints may be searchable by their titles, and the writing style is not anonymized. The owner should re-read the blinded PDFs before upload and apply the venue's own rules.

## Edits to existing tests

1. `tests/test_round3_manuscript_claims.py`: the test that required the citation audit to list Round 3 candidates only as unverified TODOs was replaced by one that requires unverified candidates to stay out of the bibliography, every bibliography key to appear in the audit, and "Manski (1990)" to remain unverified and absent from the bibliography. Reason: the candidates were verified and added in this pass, so the old assertion described a superseded state; the new assertion keeps the guard against unverified entries.
2. The same file's GLBIO test reads the final-pass entry of `docs/venue_checks.json` (falling back to the Round 3 entry) and the renamed section heading "Selection support and synthetic calibration (descriptive)". Reason: the rebuild entry and the heading changed with the reframing; the page-limit, hash and omission-marker assertions are unchanged.

## Page counts

| File | Pages |
| --- | --- |
| `paper/main.pdf` | 26 |
| `paper/supplement.pdf` | 35 |
| `paper/workshop.pdf` | 7 (body 5) |
| `paper/blind/extended_blind.pdf`, `supplement_blind.pdf`, `workshop_blind.pdf` | 26, 35, 7 |
| `paper/venues/glbio.pdf`, `glbio_abstract.pdf`, `cbm.pdf` | 9, 1, 26 |

## Hosted CI

The hosted runs observed for commit `0be0c31` are `cpu checks` 51344378331 and `linux strict regeneration` 51344378375, both green. The commits of this pass were not pushed when this text was written, so no hosted run is claimed for them; hosted CI will be recorded after push.

## Limits that remain, and what the owner must verify

- No head intervention on a second model, no native positive control, one checkpoint and two motifs for DNABERT-2 results; the planted control is a toy.
- Citations were checked against bibliographic records and mostly at abstract level; the owner should read the cited papers for the statements the paper attributes to them (in particular the claims about Makelov et al., Kramar et al., Brixi et al., Maiwald et al. and Ali), and the list in `docs/citation_audit.md`.
- The wording of the AI-agent disclosure and of the blinded neutral sentence, the choice to drop the method name from blinded copies, and the deletion of `paper/related_work.tex`.
- The workshop paper uses a neutral layout; its page count will change with the venue's style file and the target workshop's limit should be checked.

## Gates (local, Windows, CPython 3.14.0 in `.venv-cpu-check`)

| Gate | Result |
| --- | --- |
| `python tools/reproduce_cpu.py` | exit 0: ruff and mypy over 16 files, audits, round 2 and round 3 checks, planted control check and tests, blinded copies check, 907 non-artifact and 48 artifact tests |
| `python tools/verify_linux_reports.py` | passed (strict regeneration on Windows) |
| `python tools/build_round3.py check --strict` | passed |
| `python tools/run_planted_control.py check` | passed (100 per-seed rows, criteria met 10/16) |
| `python tools/check_blind.py --strict` | passed (3 sources and PDFs, 17 forbidden patterns) |
| Linux or hosted run of these commits | not run; none claimed |

## Astra review fixes (2026-12-26)

Date: 2026-12-26. This pass was done by an AI agent acting for the author, in response to a review relayed with the task for this pass; no new review text is reproduced here. It adds three retrospective analyses, tightens claims in both directions and retargets the venues. Nothing here changes an earlier result, number, receipt, frozen runner or design file; no negative result was removed or moved out of the main text. No commit was made by this pass; the next step commits it.

### What changed

| Area | Change |
| --- | --- |
| Three analyses | The paper (new methods subsection and three results subsections), the supplement (section "Packages X1--X3", ten generated tables), the workshop paper and the blinded copies now report: X1 naive versus repaired inference and correspondence (`paper/naive_vs_repaired/`), X2 severity-matched controls for head 5/8 (`paper/severity/`) and X3 calibration of sign-flip alternatives (`paper/signflip/`). Numbers come from `tools/build_x_reports.py` (macros `\xnv...`, `\xsm...`, `\xsf...` and the `x_table_*` inserts); `tests/test_x_manuscript_claims.py` recomputes the headline counts from the per-row CSV files. |
| What they say | X1: small cost on the real layouts (mapped contrast -0.0159 against -0.0160 nats, interval-width ratio 0.98; one changed decision among 144 heads, head 6/7), a null rejection difference of about 0.2 and 1.0 percentage points in matched simulations, and a large cost under tight clustering (63.1% against 34.1% decoy and 50.5% against 5.05% noise family-wise flags). X2: overlap inadequate (32 of 135 edits, 23.7%, against a 70% requirement fixed in advance); matched head 5/8 contrast 0.0047 [-0.0157, 0.0225], rank 25 of 144; the original contrast cannot be separated from perturbation severity in this readout, and the data neither support nor exclude a motif-specific effect. X3: none of six sign-flip variants met both the 0.07 false-flag and 0.9 power bars in a replay of two seeds per condition; head 5/8 is unflagged under every method. |
| Freeze status | The design hash of X1 and X3 is in a receipt written before each run, but neither design was committed before the run, so their ordering rests on the receipts and not on repository history; only the X2 design was committed first (`703f9e8`). The paper, supplement, workshop paper, README and status table say so. The aborted first X3 replay attempt is kept in its receipts. |
| Single-checkpoint limitation | A bold paragraph near the start of the introduction (main and workshop), the does-not-show box, the scope paragraph, the README and the model and data card state that all head-intervention evidence is from DNABERT-2, that the second checkpoint was used only for tokenizer correspondence and residual-feature prediction, that only two motifs and tasks were studied, and that the planted control is a toy. |
| Claim strength | The native endpoint is now described as responding to gross context ablation without a response at motif scale having been shown (the old wording "only" was removed from headings and boxes); the head 5/8 reading is weakened by the severity-matched control; the sign-flip flags of the audit are described as not calibrated family-wise evidence; negative results use "did not find", "cannot distinguish" and "consistent with" wording. |
| Reframing | The abstract, introduction and conclusion now begin with the contributions: a frozen calibration benchmark and reusable audit toolkit (`mints-benchmark`), correspondence and selection-support audits with measured prevalence, evidence that cluster-level inference matters (small on real layouts, large under tight clustering), sign-robustness (at least 29 of 60 clusters), planted-control validation with its limits, strict cross-platform regeneration and a freeze-before-run protocol with preserved failure receipts. The negative results are stated as findings about evaluation practice and stay in the main text. |
| Venues | The ISCB policy on large language models forbids LLM-drafted sections and abstracts, so the GLBIO and ISMB/ECCB materials were removed from the build (`git rm` of `paper/venues/glbio*`, `ismb_abstract.txt`, `oup_waiver_request.txt`, the OUP class and styles and `vendor/`), `tools/build_venue_materials.py` was reduced to the CBM fallback and the XAI and workshop abstracts, the `% venue:glbio-omit` markers were removed from `paper/main.tex`, and the routes were retargeted (see `docs/submission_routes.md`). |
| CI wording | Hosted runs are cited only where observed: `cpu checks` 51615426932 and `linux strict regeneration` 51615426754 at `6b75d41`. Hosted CI for the commits that add X1 to X3 will be recorded after they are pushed. `tools/reproduce_cpu.py` and `.github/workflows/cpu.yml` gained read-only check steps for the three packages and the generated inserts (no model is loaded). |

### Edits to existing tests

- `tests/test_planted_manuscript_claims.py`: the hosted-run constants now name the `6b75d41` runs (the old run ids stay in the known set), and the heading phrase for the native paragraph was updated. Reason: the CI wording and the heading changed as above.
- `tests/test_round3_manuscript_claims.py`: the GLBIO page-limit test was replaced by a check of the venue rebuild record (`x4_rebuild` in `docs/venue_checks.json`, hashes of the main, supplement, workshop, blinded and CBM PDFs) and of the removal of the ISCB files, and the venue-abstract test now reads `paper/venues/cbm_abstract.txt`. Reason: the GLBIO candidate and its abstracts no longer exist.
- `tests/test_round2_manuscript_claims.py`, `tests/test_venue_bundle.py`, `tests/test_redteam_fixes.py`: the clean-checkout copies now also include `paper/workshop.tex` (the builder reads it for the workshop abstract), the local ZIP path became `submission/cbm-fallback/cbm-source.zip`, the removed `COMMUNITY` and `STRUCTURED` abstract checks were dropped (the main abstract is still limited to 250 words and must keep the seed), and `paper/venues/glbio.tex` left the stale-claim list. Reason: the same removal.

### Open items for the owner

- XAI World Conference 2027: obtain the official Springer LNCS class and condense the paper to 10 to 16 pages; the XAI dual-submission ban applies across every route.
- Computers in Biology and Medicine: decide whether the AI-written manuscript meets the journal's authorship rule (the journal's own guide returned 403) before using that fallback.
- FM4Science requires primarily human-authored contributions and is not a target; the ICLR workshop list and MLCB's 2027 call are unverified.
- The CBM cover letter now contains a sentence about AI use written for the author to confirm.
- Hosted CI for the new commits is not claimed until pushed; local gates are listed below.

### Gates (local, X4 pass, 2026-12-26)

Windows 10, CPython 3.14.0 in `.venv-cpu-check`, working tree on top of `703f9e8` (uncommitted). None of these is a hosted run.

| Gate | Result |
| --- | --- |
| `pytest -m "not artifact"` | 936 passed, 48 deselected |
| `pytest -m artifact` | 48 passed, 936 deselected |
| ruff and mypy (as configured in `tools/reproduce_cpu.py`) | clean, 23 files |
| `python tools/reproduce_cpu.py` | exit 0 (quality, round 2 and round 3 checks, sensitivity check, paper artifacts, both test sets) |
| `python tools/verify_linux_reports.py` | PASS (run on Windows, not in a container) |
| `python tools/build_round3.py check --strict` | passed |
| `python tools/run_planted_control.py check` | passed (100 per-seed rows, criteria met 10/16) |
| `python tools/run_naive_vs_repaired.py check` | passed |
| `python tools/run_severity_matched.py --check` | passed (design, receipts and 8 outputs) |
| `python tools/run_signflip_calibration.py check` | passed |
| `python tools/build_x_reports.py check` | passed |
| `python tools/check_blind.py --strict` | passed (3 sources and PDFs, 18 forbidden patterns) |

Page counts after the final local rebuild: `paper/main.pdf` 30, `paper/supplement.pdf` 39, `paper/workshop.pdf` 8, the three blinded PDFs 30, 39 and 8, `paper/venues/cbm.pdf` 30. Abstracts: main and CBM and XAI 246 words, workshop 235 words. The pages that carry the new material were rendered and inspected; the logs show no overfull boxes. Hosted CI for the new commits will be recorded after they are pushed.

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

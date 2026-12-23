# Round 3 design reviews

Status: DRAFT

This file records the agent design reviews required by `docs/IMPROVEMENT_PLAN_R3.md` (package F) before the Round 3 freeze commit. The reviews are by AI agents, not by independent human reviewers. The design is `paper/round3/design.json`. The runner gate in `src/round3_contract.py` refuses to run unless this file is marked FROZEN at the freeze commit.

Draft design SHA-256 (CRLF read as LF): `1d7fa656619f34edfa119bd5e72962c01a4a0194ab6f2d3496978315854e4194`. Base commit: `f81cb89e1f5df5ff4ace48af309c5c78ffbc990f`. This hash describes the draft and is replaced by the final hash when the freeze commit is made.

## Reviewers

| Reviewer | Package | Scope | Status |
| --- | --- | --- | --- |
| Package A implementer | A, heads | Estimands, nulls, multiplicity, fallback grid, tolerances, outputs | pending |
| Package B implementer | B, native | Estimand, controls, floor definition, tolerances, outputs | pending |

No reviewer has read the draft yet. Nothing below is a review result.

## Objections and resolutions

| # | Reviewer | Objection | Resolution | Design change |
| --- | --- | --- | --- | --- |
| – | – | pending | – | – |

## Author notes for the reviewers (open points, not decisions)

These are the places where the plan was ambiguous and the draft picked one reading. Each needs an explicit accept or reject.

1. **Endpoint scale.** The plan says "signed patched-minus-corrupted". The archive names the endpoint "absolute decision-score change". For `direction=denoise` the archived `absolute_effect` column equals `patched_score - corrupted_score` exactly on every row, so the draft treats the two as the same quantity and states the identity as a verified check.
2. **Studentization.** The plan does not define the studentized statistic. The draft uses the mean of the 64 sequence values over the cluster-robust (CR0) standard error across the 45 genomic blocks.
3. **Selected-versus-reference p-values.** The plan asks for Holm over two contrasts without naming the p-value. The draft uses an add-one two-sided paired block bootstrap p-value.
4. **Readout-null statistics.** The draft uses the signed head effect for the selected head and the signed maximum across the 144 heads, one-sided upper tail with add-one. The absolute maximum is a descriptive companion.
5. **Replay tolerance for package A.** The plan says to derive CPU-CUDA tolerances from the replay. The draft freezes the rule and a hard ceiling of 2e-4 (the archived native numerical tolerance, reused as an assumption). No tolerance value is chosen from outcomes.
6. **Package B perturbation input and "strong minus weak".** The draft applies context ablation to the archived reference sequence of each case and reads strong as masking the nearest 8 tokens and weak as the nearest 2.
7. **Floor-exceedance threshold.** The draft uses the maximum over all 438 queries of the larger of the two numerical floors, and forms no ratios.
8. **Layer for package C.** The plan says final layer. The archived DNABERT-2 representation used `probe_layer=11` of `hidden_states`, so "final layer" is a different relative depth for the second checkpoint. The draft follows the plan and states this in the claim boundary.
9. **Multiplicity for B, C and D.** The plan names no tests. The draft declares estimation only, with unadjusted 95% intervals and no significance claim.
10. **Reduced head grid.** The 33 non-selected-layer heads are frozen now from the declared stream so the fallback cannot be chosen after results are seen.
11. **Not edited by this package.** `.gitattributes` should mark `paper/round3/** -text` and `docs/IMPROVEMENT_PLAN_R3.md text eol=lf`, and `.gitignore` should list `.round3-tmp/`. The contract hashes LF-normalized bytes so a CRLF checkout still verifies.

## Freeze checklist

- [ ] Package A implementer review recorded above, objections resolved.
- [ ] Package B implementer review recorded above, objections resolved.
- [ ] `python tools/freeze_round3.py check` passes on the final design.
- [ ] This file changed to `Status: FROZEN` in the freeze commit, together with the final design.
- [ ] The freeze commit contains no output under `paper/round3/{heads,native,transfer,prediction}/`.

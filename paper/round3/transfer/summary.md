# Package C: second tokenizer and checkpoint

Status: complete

## Tokenizer correspondence (pairs; populations are never pooled)

| population | tokenizer | pairs | unavailable | unequal count | equal count, interval mismatch | strict |
|---|---|---|---|---|---|---|
| promoter_tata_all_pairs | dnabert2 | 327 | 0 | 0 | 253 | 74 |
| promoter_tata_all_pairs | nt | 327 | 0 | 0 | 0 | 327 |
| splice_donor_all_pairs | dnabert2 | 13303 | 0 | 0 | 3513 | 9790 |
| splice_donor_all_pairs | nt | 13303 | 0 | 0 | 0 | 13303 |
| promoter_tata_heldout_pairs | dnabert2 | 10 | 0 | 0 | 6 | 4 |
| promoter_tata_heldout_pairs | nt | 10 | 0 | 0 | 0 | 10 |

Declared expectation: Declared before the run: the NT v2 tokenizer tiles non-overlapping 6-mers plus <cls>, so a single-nucleotide substitution of equal length changes exactly one token and keeps the token count. Strict correspondence for NT is therefore expected to be about 100% by construction, except around ambiguous bases and terminal fragments. A near-100% NT result is not a finding about robustness.

## Prediction transfer

| classifier | test AUROC | 95% block interval | test AUPRC | selected C |
|---|---|---|---|---|
| nt_residual | 0.506958 | [0.428327, 0.584938] | 0.498957 | 0.1 |
| nt_baseline_plus_residual | 0.865601 | [0.818691, 0.908491] | 0.858033 | 0.01 |
| motif_position_composition | 0.919922 | [0.883016, 0.951914] | 0.938568 | None |
| dnabert2_residual | 0.669922 | [0.602778, 0.738638] | 0.652752 | None |
| dnabert2_baseline_plus_residual | 0.874512 | [0.831174, 0.915634] | 0.876953 | None |

| contrast | AUROC difference | 95% block interval |
|---|---|---|
| nt_residual minus motif_position_composition | -0.412964 | [-0.499603, -0.328008] |
| nt_baseline_plus_residual minus motif_position_composition | -0.054321 | [-0.094131, -0.017317] |
| nt_residual minus dnabert2_residual | -0.162964 | [-0.267946, -0.061434] |
| nt_baseline_plus_residual minus dnabert2_baseline_plus_residual | -0.008911 | [-0.048381, 0.028143] |

Estimation only: unadjusted intervals, no hypothesis test, no significance claim.


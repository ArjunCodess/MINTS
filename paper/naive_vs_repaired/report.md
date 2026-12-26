# Practical cost of the inference and correspondence errors

The comparison uses saved model scores. The 95% percentile intervals condition on the archived cohorts. All differences are naive minus repaired.

| Observed contrast | Naive estimate [95% CI] | Repaired estimate [95% CI] | Estimate difference | CI width ratio | Naive p | Repaired p | p difference | Decision flip |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mapped variant minus sham | -0.01591890 [-0.02436076, -0.00916846] | -0.01596574 [-0.02468185, -0.00919429] | +0.00004684 | 0.98094 | 0.00014570875 | 0.0001 | +4.570875e-05 | no |
| Head 5/8 | 0.01573344 [0.00601659, 0.02527372] | 0.01573344 [0.00593538, 0.02518808] | -0.00000000 | 1.00023 | 0.0022769668 | 0.003 | -0.00072303318 | no |
| Head 5/8 vs other 143 | 0.01343088 [0.00356580, 0.02325657] | 0.01343088 [0.00345049, 0.02304768] | +0.00000000 | 1.00478 | 0.0093919174 | 0.01 | -0.00060808263 | no |
| Head 5/8 vs same-layer 11 | 0.01586105 [0.00543552, 0.02614022] | 0.01586105 [0.00551476, 0.02588289] | +0.00000000 | 1.01652 | 0.0077358114 | 0.0074 | +0.00033581145 | no |

The primary p-values use a naive paired t and repaired sign flip, with Holm adjustment for the two head-versus-reference contrasts. The width ratio compares percentile intervals. The CSVs also contain same-method diagnostics and the block-bootstrap-tail p-values used for the archive's two Holm contrasts. Sign flips assume independent sign-symmetric units.

The mapped positive gate failed with case inference and failed with cluster inference. The 144-head max-|t| test flagged 1 sequence-level and 0 block-level heads. For head 5/8 the adjusted p-values were 0.14250 and 0.16070. Sequence-only flags were [[6, 7]] and block-only flags were [], in layer/head order.

| Layout/contrast | Rows | Blocks | Raw ICC | Row-weighted Kish clusters | Repaired Kish clusters | Repaired equivalent iid rows | Design effect |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mapped variant minus sham | 61 | 60 | 0.74520 | 59.06349 | 60.00000 | 60.12767 | 1.01451 |
| Head 5/8 | 64 | 45 | 0.12064 | 36.57143 | 36.57143 | 58.68962 | 1.09048 |
| Head 5/8 vs other 143 | 64 | 45 | 0.14234 | 36.57143 | 36.57143 | 57.82688 | 1.10675 |
| Head 5/8 vs same-layer 11 | 64 | 45 | 0.09156 | 36.57143 | 36.57143 | 59.88750 | 1.06867 |

Kish counts describe weight concentration across blocks. Equivalent iid rows use a Gaussian random-intercept variance model with ICC clipped to [0, 1]. The mapped layout has one within-cluster degree of freedom, so its fitted ICC is weakly informed.

## Simulations (12,000 per layout and effect)

| Layout and metric | Naive [95% CI] | Repaired [95% CI] | Difference [95% paired CI] |
|---|---:|---:|---:|
| Mapped false-positive rate | 0.05642 [0.05243, 0.06069] | 0.05450 [0.05058, 0.05871] | 0.00192 [-0.00021, 0.00404] |
| Mapped null coverage | 0.93258 [0.92796, 0.93693] | 0.93392 [0.92933, 0.93822] | -0.00133 [-0.00399, 0.00132] |
| Mapped power | 0.76883 [0.76121, 0.77629] | 0.76300 [0.75531, 0.77052] | 0.00583 [0.00236, 0.00930] |
| Mapped planted coverage | 0.93258 [0.92796, 0.93693] | 0.93392 [0.92933, 0.93822] | -0.00133 [-0.00399, 0.00132] |
| Heads false-positive rate | 0.06225 [0.05807, 0.06671] | 0.05200 [0.04817, 0.05612] | 0.01025 [0.00774, 0.01276] |
| Heads null coverage | 0.92608 [0.92126, 0.93063] | 0.93517 [0.93062, 0.93943] | -0.00908 [-0.01188, -0.00628] |
| Heads power | 0.77425 [0.76668, 0.78164] | 0.73458 [0.72661, 0.74241] | 0.03967 [0.03547, 0.04386] |
| Heads planted coverage | 0.92608 [0.92126, 0.93063] | 0.93517 [0.93062, 0.93943] | -0.00908 [-0.01188, -0.00628] |

In the mapped simulation, treating rows as independent changed the null rejection rate by +0.19 percentage points and percentile coverage by -0.13 percentage points.
In the head simulation, treating rows as independent changed the null rejection rate by +1.03 percentage points and percentile coverage by -0.91 percentage points.

Rejection compares naive paired t with repaired sign flip. Coverage compares percentile intervals. Each layout uses its observed sizes and fitted ICC with a planted shift of 0.35 marginal SD. Monte Carlo intervals use Wilson marginals and paired differences. They condition on a Gaussian model and the fitted ICC.

## Correspondence and selection support

| Historical DNABERT-2 pairs | Equal counts | Strict correspondence | Excess accepted | Unequal counts |
|---|---:|---:|---:|---:|
| promoter_tata_all_pairs | 327/327 | 74/327 | 253 | 0 |
| promoter_tata_heldout_pairs | 10/10 | 4/10 | 6 | 0 |
| splice_donor_all_pairs | 13303/13303 | 9790/13303 | 3513 | 0 |

The mapped mean describes 61/433 eligible scenarios (14.09%). The 372 unmatched scenarios have an undefined paired endpoint. Applying the matched mean to every eligible scenario would give -0.01591890 nats. A hypothetical extension bounded by ±ln(2) instead spans [-0.59774089, 0.59325565] nats, leaving the sign unresolved. The Round 2 overlap audit retains 60 matches in strata covering 313 eligible scenarios with weighted cluster ESS 50.05372. Its standardized mean is -0.01956076 nats versus -0.01652915 nats for the same cases unweighted.

Mapped variant and sham token counts changed in 16 and 20 of the scored cases. The archived edited-width and full-boundary checks passed in 11 and 15 cases, respectively. The native score uses mapped query correspondence and the historical strict rule concerns equal-index patching. The pair ledger measures eligibility and has no paired unaligned/aligned intervention outcomes. The held-out TATA rows are reported separately.

## Planted controls

| Centered-null calibration | Naive [95% CI] | Repaired [95% CI] | Difference [95% paired CI] | Discordant decisions, bounds |
|---|---:|---:|---:|---:|
| null_decoy / loose / familywise sign-flip | 0.34600 [0.24185, 0.45015] | 0.28600 [0.17904, 0.39296] | 0.06000 [0.04220, 0.07780] | 500–3998 / 8000 |
| null_decoy / loose / per-head t | 0.10830 [0.08965, 0.12695] | 0.08122 [0.06405, 0.09840] | 0.02708 [0.01965, 0.03450] | 5199–36389 / 192000 |
| null_decoy / tight / familywise sign-flip | 0.63125 [0.55932, 0.70318] | 0.34125 [0.22009, 0.46241] | 0.29000 [0.22085, 0.35915] | 2320–5188 / 8000 |
| null_decoy / tight / per-head t | 0.21514 [0.19141, 0.23886] | 0.08770 [0.06847, 0.10693] | 0.12744 [0.10310, 0.15178] | 24468–58144 / 192000 |
| null_noise / loose / familywise sign-flip | 0.15975 [0.14887, 0.17063] | 0.05788 [0.05364, 0.06211] | 0.10188 [0.09174, 0.11201] | 815–1741 / 8000 |
| null_noise / loose / per-head t | 0.11008 [0.10284, 0.11732] | 0.05158 [0.04873, 0.05443] | 0.05850 [0.05261, 0.06439] | 11232–31038 / 192000 |
| null_noise / tight / familywise sign-flip | 0.50500 [0.48051, 0.52949] | 0.05050 [0.04481, 0.05619] | 0.45450 [0.43122, 0.47778] | 3636–4444 / 8000 |
| null_noise / tight / per-head t | 0.26677 [0.25954, 0.27399] | 0.04961 [0.04602, 0.05320] | 0.21715 [0.21171, 0.22259] | 41693–60745 / 192000 |

Calibration intervals use trained-model seed means, with paired differences within seed. The saved marginal counts identify the net number of flags and bound the number of discordant decisions. Exact discordance requires joint flags per replicate.

The actual block-level audit flagged 11/20 null_decoy models (Wilson 95% CI [0.3421, 0.7418]).
The actual block-level audit flagged 19/20 null_noise models (Wilson 95% CI [0.7639, 0.9911]).
The per-model files save block-level flags and lack sequence-level scores, leaving actual-model naive flags unidentified. The centered-null replay gives the controlled paired comparison, with a different denominator from the actual-model audit.

Design SHA-256 `29c2beb2da7b2adfecc065d14a7e5bcc14a331975dd84b4122358accfbafe9d6`. PCG64 seed `2026122601`. Commands, dependencies and elapsed time are in `run_metadata.json`.

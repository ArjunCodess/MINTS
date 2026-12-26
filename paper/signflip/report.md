# Block sign-flip calibration

Mean-null methods meeting the 0.07 false-flag bar in both replayed null conditions and the 0.9 power bar in both planted conditions: none. Mean-null methods meeting the false-flag bar alone: none. The results are conditional on the replayed models.

Frozen design SHA-256 84ec91bafd66c8f5904470acf8281146615d5dfdd8cd0e7cd5c37a2e4aba2bcb.

## What failed in the archive

| Condition/layout | Models | Mean ICC | Mean abs. skew | Mean excess kurtosis | Block max-t | Sequence max-t |
|---|---:|---:|---:|---:|---:|---:|
| null_decoy/tight | 20 | 0.3862 | 1.7342 | 14.1198 | 2730/8000 (0.3412, 0.3309-0.3517) | 5050/8000 (0.6312, 0.6206-0.6418) |
| null_noise/tight | 20 | 0.6825 | 0.2130 | 0.1382 | 404/8000 (0.0505, 0.0459-0.0555) | 4040/8000 (0.5050, 0.4940-0.5160) |
| pooled/tight | 40 | 0.5344 | 0.9736 | 7.1290 | 3134/16000 (0.1959, 0.1898-0.2021) | 9090/16000 (0.5681, 0.5604-0.5758) |
| null_decoy/loose | 20 | 0.0710 | 1.7005 | 13.0452 | 2288/8000 (0.2860, 0.2762-0.2960) | 2768/8000 (0.3460, 0.3357-0.3565) |
| null_noise/loose | 20 | 0.1653 | 0.2565 | 0.1331 | 463/8000 (0.0579, 0.0530-0.0632) | 1278/8000 (0.1598, 0.1519-0.1679) |
| pooled/loose | 40 | 0.1181 | 0.9785 | 6.5891 | 2751/16000 (0.1719, 0.1662-0.1779) | 4046/16000 (0.2529, 0.2462-0.2597) |

The tight decoy pools combine within-block dependence with asymmetric, heavy-tailed block means. Centering forces the population mean to zero and leaves the skew intact. Sign flips symmetrize the reference distribution, so a zero-mean null can fail the flip test's symmetry assumption. Loose blocks still show decoy inflation. Tight noise-label pools have higher ICC and much lower rejection, so ICC alone does not explain the decoy result.

Within the tight decoy models, Spearman associations between block family-wise rejection and ICC, absolute skew, and excess kurtosis are -0.420, 0.850, and 0.880. The corresponding noise values are 0.214, -0.033, and 0.178. These model-level associations describe the archive and cannot isolate the cause of inflation.

The original uncentered audits of motif-null architectures allow genuine small mean patch effects. Across all archived seeds, any-head flags occurred in 11/20 (0.5500, 0.3421-0.7418) for decoy and 19/20 (0.9500, 0.7639-0.9911) for noise. The corresponding material flag rates were 1/20 (0.0500, 0.0089-0.2361) and 0/20 (0.0000, 0.0000-0.1611). These architecture-level flags and the centered-pool false flags answer different questions.

## Replay and Round 3 comparison

Rates show numerator/denominator, proportion and descriptive 95% Wilson interval. The centered null replay reproduced the archived baseline rejection count for each replayed model. All original adjusted p-values matched for the replayed planted audits and Round 3.

| Method | Decoy false flags | Noise false flags | Pooled false flags | Planted power | Replication power | Round 3 5/8 adjusted p | Round 3 heads flagged |
|---|---:|---:|---:|---:|---:|---:|---:|
| signflip | 380/800 (0.4750, 0.4406-0.5096) | 41/800 (0.0512, 0.0380-0.0688) | 421/1600 (0.2631, 0.2421-0.2852) | 2/2 (1.0000, 0.3424-1.0000) | 1/2 (0.5000, 0.0945-0.9055) | 0.1620 | 0 |
| cr2_holm | 302/800 (0.3775, 0.3446-0.4116) | 14/800 (0.0175, 0.0105-0.0292) | 316/1600 (0.1975, 0.1787-0.2177) | 2/2 (1.0000, 0.3424-1.0000) | 1/2 (0.5000, 0.0945-0.9055) | 0.3676 | 0 |
| pairs_bootstrap | 59/800 (0.0737, 0.0576-0.0940) | 28/800 (0.0350, 0.0243-0.0501) | 87/1600 (0.0544, 0.0443-0.0666) | 1/2 (0.5000, 0.0945-0.9055) | 1/2 (0.5000, 0.0945-0.9055) | 0.5008 | 0 |
| webb | 385/800 (0.4813, 0.4468-0.5159) | 44/800 (0.0550, 0.0412-0.0730) | 429/1600 (0.2681, 0.2470-0.2904) | 2/2 (1.0000, 0.3424-1.0000) | 1/2 (0.5000, 0.0945-0.9055) | 0.1542 | 0 |
| median_sign_holm | 775/800 (0.9688, 0.9543-0.9787) | 24/800 (0.0300, 0.0202-0.0443) | 799/1600 (0.4994, 0.4749-0.5238) | 2/2 (1.0000, 0.3424-1.0000) | 2/2 (1.0000, 0.3424-1.0000) | 1.0000 | 2 |
| material_signflip | 6/800 (0.0075, 0.0034-0.0163) | 0/800 (0.0000, 0.0000-0.0048) | 6/1600 (0.0037, 0.0017-0.0082) | 2/2 (1.0000, 0.3424-1.0000) | 1/2 (0.5000, 0.0945-0.9055) | 0.1620 | 0 |

The archived Round 3 head 5/8 effect is 0.01573344, with adjusted p 0.1620 and 0 family-wise flags. The original pointwise intervals exclude zero for 31 heads. Head 5/8 stays above the decision threshold under every method. Methods flagging at least one head include median_sign_holm.

## Assumptions and scope

- **signflip**. Frozen sequence-weighted mean, CR0 max-absolute-t with whole-block Rademacher flips. Requires independent block vectors with joint symmetry for the complete-null randomization calibration.
- **cr2_holm**. Intercept-only CR2 with block leverage n_g/N, Satterthwaite degrees of freedom under independent homoskedastic sequence working model, two-sided marginal t and Holm. Approximate with independent blocks and variance estimated by cluster scores.
- **pairs_bootstrap**. Sample whole blocks with replacement, recompute the sequence-weighted cluster-ratio mean and CR0, and center each resample's numerator at the original mean. Max-absolute-t, add-one tails. Requires independent identically distributed blocks and stable studentization.
- **webb**. Restricted null wild cluster bootstrap with equal mass on plus/minus sqrt(1/2), 1 and sqrt(3/2), shared across all heads within each block, using uncentered scores (intercept fixed at zero) and recomputed CR0. Max-absolute-t, add-one tails. Approximate, requiring independent blocks and sufficiently representative cluster scores.
- **median_sign_holm**. Exact two-sided sign-count permutation tiebroken by discarding zero block means, then Holm across heads. Requires independent fair signs conditional on nonzero block effects, not symmetry of magnitudes. Targets a block-median/sign-balance null, not the centered sequence-mean null. No exchangeability of motif and sham roles is assumed or claimed.
- **material_signflip**. Sign-flip adjusted p at most alpha and absolute effect at least the specified material threshold. Identical adjusted p to signflip. This bounds a material false-flag outcome and does not repair mean-null p-values.

The sign-count test uses the signs of block means as its permutation statistic. A zero mean can coexist with an imbalanced sign distribution, so its centered-pool rejection rate measures how often it flags a mean-null family with a potentially non-null sign balance. Role swaps would require motif/sham exchangeability under a sharp null. The assay fixes the motif edit and draws constrained sham positions, so the design supplies no randomized role assignment.

The absolute synthetic material floor is 0.01909408. Round 3 uses a floor of 0.00107388 from its full-score contrast of 0.24373884. This transports a recovery fraction across score scales and is a descriptive sensitivity choice.

Resamples within a model share a fitted network and empirical block pool. Wilson intervals describe the counts and omit model-to-model uncertainty. Only the first two seeds per condition and the tight layout were replayed. Power counts whether head (0,0) is flagged and has a coarse denominator. Across the full frozen archive, the baseline flags head (0,0) in 18/20 (0.9000, 0.6990-0.9721) primary and 15/20 (0.7500, 0.5313-0.8881) replication models under this power definition. Round 3 applies the methods to archived data from one fitted model.

Replay used the frozen planted master seed 20261224 with indices 0 and 1. The Round 3 baseline uses its frozen master seed 20261223. The bootstrap streams use master seed 20261226 and the spawn keys in the frozen design.

Run from the repository root with Python in .venv-cpu-check/Scripts/.

    python tools/run_signflip_calibration.py replay --workers 8
    python tools/run_signflip_calibration.py run
    python tools/run_signflip_calibration.py check

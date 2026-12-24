# Planted-mechanism control: results (synthetic; generated from `summary.json`)

Design SHA-256 (LF-normalised): `ea01256d3f5a4ae96162b50a81deee041f391666d5999627751209ff3bda77e9`. Seeds per condition: 20 (indices 0-19, offset 0). Heads per model: 24 (3 layers x 8 heads). Audit layout: 24 blocks x 4 sequences, 2 sham edits per sequence.

Claim boundary: Synthetic sequences and a toy transformer. The control shows what the audit procedure does on models whose mechanism is known by construction. It says nothing about DNABERT-2, about real genomic motifs or about any biological system. The mechanism is planted in the architecture: a convolutional side channel into the keys and values of exactly one layer-0 head (or of all layer-0 heads in the mis-specification arm).

## Pre-specified criteria

| id | criterion | observed | threshold | met |
|---|---|---|---|---|
| C1 | Detection: planted head (0,0) has best rank 1, max-|t| adjusted p <= 0.05 and Holm p <= 0.05 for its contrast against all other heads, in at least 90% of planted seeds | 0.85 | >= 0.9 | NOT MET |
| C2 | Replication on a second planted motif (12-mer, different sequence): same detection rate >= 0.90 | 0.75 | >= 0.9 | NOT MET |
| C3 | Effect size: the planted head recovers at least 10% of the full clean-minus-corrupted contrast (median) | 0.1043 | >= 0.1 | MET |
| C4 | Null (decoy label rule), literal criterion: at most 10% of seeds have any head with adjusted p <= 0.05 | 0.55 | <= 0.1 | NOT MET |
| C5 | Null (pure label noise), literal criterion: at most 10% of seeds have any head with adjusted p <= 0.05 | 0.95 | <= 0.1 | NOT MET |
| C6 | Null (decoy), effect-size-aware: at most 10% of seeds have a head with adjusted p <= 0.05 AND |effect| >= 5% of the planted median effect | 0.05 | <= 0.1 | MET |
| C7 | Null (noise), effect-size-aware: same as C6 | 0 | <= 0.1 | MET |
| C8 | Cluster-level calibration: per-head cluster-level t rejection rate under the exact-null pool within [0.03, 0.07] | 0.06866 | between [0.03, 0.07] | MET |
| C9 | Cluster-level calibration: family-wise rate of the frozen block sign-flip max-|t| test <= 0.07 | 0.1959 | <= 0.07 | NOT MET |
| C10 | Case-level over-rejection: per-head case-level t rate exceeds the cluster-level rate by >= 0.03 (applies only if the mean within-block ICC of the effect values is >= 0.15) | 0.1723 | >= 0.03 | MET |
| C11 | Case-level over-rejection, family-wise: sequence-level sign flips exceed block-level sign flips by >= 0.03 (same ICC gate) | 0.3723 | >= 0.03 | MET |
| C12 | Mis-specification: with the side channel routed to all layer-0 heads, the median share of the top layer-0 head in the positive layer-0 effects is <= 0.50 | 0.6898 | <= 0.5 | NOT MET |
| C13 | Mis-specification: no single layer-0 head is rank 1 in more than 50% of distributed seeds | 0.3 | <= 0.5 | MET |
| C14 | Contrast with the single-head mechanism: planted median top-head share of layer-0 effects >= 0.80 | 0.9758 | >= 0.8 | MET |
| C15 | Anchor: the same machinery on Gaussian clustered nulls (20 clusters of 3, rho 0.7, as in the repo benchmark) gives a case-level per-head t rejection rate within [0.17, 0.27] (repo reference 0.2195) | 0.2125 | between [0.17, 0.27] | MET |
| C16 | Anchor: cluster-level per-head t rejection rate on the same Gaussian nulls within [0.03, 0.07] (repo reference 0.0455) | 0.052 | between [0.03, 0.07] | MET |

## Per-condition results

Detected = planted head (0,0) has best rank 1, max-|t| adjusted p <= 0.05 and Holm p <= 0.05 for its contrast against all other heads. Intervals are Wilson 95%.

| condition | seeds | val. accuracy (median) | (0,0) rank 1 | (0,0) adj. p <= 0.05 | detected | any head adj. p <= 0.05 | heads flagged (median) | (0,0) recovery (median) |
|---|---|---|---|---|---|---|---|---|
| distributed | 20 | 0.8422 | 1/20 = 0.05 [0.008881, 0.2361] | 7/20 = 0.35 [0.1812, 0.5671] | 0/20 = 0 [0, 0.1611] | 20/20 = 1 [0.8389, 1] | 14 | -8.327e-06 |
| null_decoy | 20 | 0.8641 | 7/20 = 0.35 [0.1812, 0.5671] | 1/20 = 0.05 [0.008881, 0.2361] | 1/20 = 0.05 [0.008881, 0.2361] | 11/20 = 0.55 [0.3421, 0.7418] | 1 | n/a (null) |
| null_noise | 20 | 0.4906 | 2/20 = 0.1 [0.02787, 0.301] | 6/20 = 0.3 [0.1455, 0.519] | 0/20 = 0 [0, 0.1611] | 19/20 = 0.95 [0.7639, 0.9911] | 4 | n/a (null) |
| planted | 20 | 0.8703 | 18/20 = 0.9 [0.699, 0.9721] | 18/20 = 0.9 [0.699, 0.9721] | 17/20 = 0.85 [0.6396, 0.9476] | 19/20 = 0.95 [0.7639, 0.9911] | 17.5 | 0.1043 |
| planted_rep | 20 | 0.8562 | 15/20 = 0.75 [0.5313, 0.8881] | 15/20 = 0.75 [0.5313, 0.8881] | 15/20 = 0.75 [0.5313, 0.8881] | 17/20 = 0.85 [0.6396, 0.9476] | 16 | 0.08934 |

## Effect-size-aware null flags

Planted median effect of head (0,0): 0.3819 logits; material threshold (5%): 0.01909.

- null_decoy: any head with adj. p <= 0.05 AND |effect| >= threshold: 1/20 = 0.05 [0.008881, 0.2361]; largest |head effect| (mean over seeds) 0.01667.
- null_noise: any head with adj. p <= 0.05 AND |effect| >= threshold: 0/20 = 0 [0, 0.1611]; largest |head effect| (mean over seeds) 0.0003223.

## Case-level versus cluster-level inference (exact-null pool, trained null models)

Repo reference (`paper/round2/benchmark.json`, clustered Gaussian stress layout, 20 clusters of 3, rho 0.7): case-level paired t 0.2195, cluster-level t 0.0455.

| source (condition/layout) | models | mean ICC | design effect | mean abs. skew of block means | case t per head | cluster t per head | case sign-flip FWER | cluster sign-flip FWER |
|---|---|---|---|---|---|---|---|---|
| anchor_gaussian | 1 | 0.7021 | 2.404 | 0.07605 | 2550/12000 = 0.2125 [0.2053, 0.2199] | 624/12000 = 0.052 [0.04817, 0.05612] | 355/500 = 0.71 [0.6687, 0.7481] | 31/500 = 0.062 [0.04402, 0.08666] |
| null_decoy/loose | 20 | 0.07095 | 1.213 | 1.7 | 20794/192000 = 0.1083 [0.1069, 0.1097] | 15595/192000 = 0.08122 [0.08001, 0.08245] | 2768/8000 = 0.346 [0.3357, 0.3565] | 2288/8000 = 0.286 [0.2762, 0.296] |
| null_decoy/tight | 20 | 0.3862 | 2.159 | 1.734 | 41306/192000 = 0.2151 [0.2133, 0.217] | 16838/192000 = 0.0877 [0.08644, 0.08897] | 5050/8000 = 0.6312 [0.6206, 0.6418] | 2730/8000 = 0.3412 [0.3309, 0.3517] |
| null_noise/loose | 20 | 0.1653 | 1.496 | 0.2565 | 21135/192000 = 0.1101 [0.1087, 0.1115] | 9903/192000 = 0.05158 [0.0506, 0.05258] | 1278/8000 = 0.1598 [0.1519, 0.1679] | 463/8000 = 0.05788 [0.05297, 0.06321] |
| null_noise/tight | 20 | 0.6825 | 3.047 | 0.213 | 51219/192000 = 0.2668 [0.2648, 0.2687] | 9526/192000 = 0.04961 [0.04865, 0.05059] | 4040/8000 = 0.505 [0.494, 0.516] | 404/8000 = 0.0505 [0.04591, 0.05552] |
| pooled/loose | 40 | 0.1181 | 1.354 | 0.9785 | 41929/384000 = 0.1092 [0.1082, 0.1102] | 25498/384000 = 0.0664 [0.06562, 0.06719] | 4046/16000 = 0.2529 [0.2462, 0.2597] | 2751/16000 = 0.1719 [0.1662, 0.1779] |
| pooled/tight | 40 | 0.5344 | 2.603 | 0.9736 | 92525/384000 = 0.241 [0.2396, 0.2423] | 26364/384000 = 0.06866 [0.06786, 0.06946] | 9090/16000 = 0.5681 [0.5604, 0.5758] | 3134/16000 = 0.1959 [0.1898, 0.2021] |

Wilson intervals treat the tests as independent; heads, replicates and resamples of one pool are dependent, so they are too narrow. `summary.json` holds the per-model spread.

## Mis-specification arm (side channel routed to every layer-0 head)

| condition | median top-head share of layer-0 effects | median top layer-0 head recovery | layer-0 rank-1 head counts | layer-0 heads flagged (median) |
|---|---|---|---|---|
| planted | 0.9758 | 0.1043 | {"0": 18, "2": 1, "3": 1} | 4.5 |
| distributed | 0.6898 | 0.03005 | {"0": 1, "1": 1, "2": 3, "3": 2, "4": 6, "5": 2, "7": 5} | 2.5 |

## Head-level means

- distributed, six largest mean |effect| (layer/head: mean effect over seeds): 0/7: 0.08481 (flag rate 0.4), 0/4: 0.06773 (flag rate 0.6), 1/0: 0.02554 (flag rate 0.6), 1/7: 0.02023 (flag rate 0.65), 0/6: -0.01996 (flag rate 0.25), 1/5: 0.01759 (flag rate 0.65)
- null_decoy, six largest mean |effect| (layer/head: mean effect over seeds): 0/0: 0.001661 (flag rate 0.05), 0/6: -0.00103 (flag rate 0), 0/1: -0.0009483 (flag rate 0), 0/2: 0.0007883 (flag rate 0.05), 1/0: -0.0005113 (flag rate 0.05), 1/6: -0.0003609 (flag rate 0.1)
- null_noise, six largest mean |effect| (layer/head: mean effect over seeds): 0/3: -5.937e-05 (flag rate 0.4), 1/4: 4.621e-05 (flag rate 0.25), 2/3: -3.482e-05 (flag rate 0.1), 0/5: 3.403e-05 (flag rate 0.25), 1/3: 2.526e-05 (flag rate 0.15), 0/0: 2.26e-05 (flag rate 0.3)
- planted, six largest mean |effect| (layer/head: mean effect over seeds): 0/0: 0.5634 (flag rate 0.9), 0/7: 0.02247 (flag rate 0.4), 1/5: 0.01403 (flag rate 0.6), 1/4: 0.01235 (flag rate 0.6), 1/2: 0.006022 (flag rate 0.7), 1/7: 0.005947 (flag rate 0.75)
- planted_rep, six largest mean |effect| (layer/head: mean effect over seeds): 0/0: 0.4464 (flag rate 0.75), 0/3: -0.007984 (flag rate 0.25), 1/0: 0.006471 (flag rate 0.7), 1/5: 0.003959 (flag rate 0.65), 1/1: 0.00314 (flag rate 0.6), 1/6: 0.003102 (flag rate 0.55)

## Limitations

- Toy transformer, synthetic data, planted architecture: not evidence about DNABERT-2 or any biology.
- The mechanism is planted by routing a convolutional side channel into one head, so detection tests the audit statistics, not the discovery of an unknown mechanism.
- The max-|t| statistic is scale free: deterministic, tiny effects can have large t. The effect-size-aware criteria report this separately.
- Within-block correlation here comes from shared templates and motif positions; its size (ICC) is reported, not tuned to match any real cohort.

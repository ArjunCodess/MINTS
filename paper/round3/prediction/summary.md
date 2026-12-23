# Package D: alternative prediction regularization

Retrospective sensitivity analysis on the archived CTCF cohort; estimation only, no hypothesis test, no new cohort.

## Held-out metrics

| feature set | model | C | AUROC | 95% block interval | AUPRC |
|---|---|---|---|---|---|
| motif_position_composition | archived_l2 | 1.0 | 0.9199 | [0.8828, 0.9515] | 0.9386 |
| motif_position_composition | elastic_net_selected | 1.0 | 0.9190 | [0.8814, 0.9508] | 0.9382 |
| motif_position_composition | elastic_net_converged_companion | 1.0 | 0.9190 | [0.8814, 0.9508] | 0.9382 |
| residual | archived_l2 | 0.01 | 0.6699 | [0.6004, 0.7383] | 0.6528 |
| residual | elastic_net_selected | 0.1 | 0.6655 | [0.5966, 0.7340] | 0.6445 |
| residual | elastic_net_converged_companion | 0.1 | 0.6655 | [0.5966, 0.7340] | 0.6445 |
| baseline_plus_residual | archived_l2 | 0.01 | 0.8745 | [0.8296, 0.9154] | 0.8770 |
| baseline_plus_residual | elastic_net_selected | 0.1 | 0.8979 | [0.8574, 0.9353] | 0.9251 |
| baseline_plus_residual | elastic_net_converged_companion | 0.1 | 0.8979 | [0.8574, 0.9353] | 0.9251 |

## Paired block intervals (AUROC difference)

| contrast | model | estimate | 95% interval | valid draws |
|---|---|---|---|---|
| baseline_plus_residual minus motif_position_composition | archived_l2 | -0.0454 | [-0.0770, -0.0152] | 10000 |
| baseline_plus_residual minus motif_position_composition | elastic_net_selected | -0.0211 | [-0.0425, 0.0004] | 10000 |
| baseline_plus_residual minus motif_position_composition | elastic_net_converged_companion | -0.0211 | [-0.0425, 0.0004] | 10000 |
| elastic_net_selected minus archived_l2 | motif_position_composition | -0.0009 | [-0.0027, 0.0006] | 10000 |
| elastic_net_converged_companion minus archived_l2 | motif_position_composition | -0.0009 | [-0.0027, 0.0006] | 10000 |
| elastic_net_selected minus archived_l2 | residual | -0.0045 | [-0.0269, 0.0188] | 10000 |
| elastic_net_converged_companion minus archived_l2 | residual | -0.0045 | [-0.0269, 0.0188] | 10000 |
| elastic_net_selected minus archived_l2 | baseline_plus_residual | 0.0234 | [0.0036, 0.0452] | 10000 |
| elastic_net_converged_companion minus archived_l2 | baseline_plus_residual | 0.0234 | [0.0036, 0.0452] | 10000 |

## Validation and convergence

| feature set | C | validation AUROC | converged | n_iter | selected | converged companion |
|---|---|---|---|---|---|---|
| motif_position_composition | 0.01 | 0.862427 | True | 14 | False | False |
| motif_position_composition | 0.1 | 0.876099 | True | 46 | False | False |
| motif_position_composition | 1.0 | 0.876221 | True | 137 | True | True |
| residual | 0.01 | 0.599548 | True | 198 | False | False |
| residual | 0.1 | 0.665283 | True | 2069 | True | True |
| residual | 1.0 | 0.622314 | False | 10000 | False | False |
| baseline_plus_residual | 0.01 | 0.862427 | True | 479 | False | False |
| baseline_plus_residual | 0.1 | 0.867249 | True | 2045 | True | True |
| baseline_plus_residual | 1.0 | 0.835449 | True | 9331 | False | False |

## Observations (as computed)

- elastic_net_selected: combined minus baseline = -0.0211 [-0.0425, 0.0004]; archived L2 = -0.0454 [-0.0770, -0.0152]; sign unchanged; interval includes zero
- elastic_net_converged_companion: combined minus baseline = -0.0211 [-0.0425, 0.0004]; archived L2 = -0.0454 [-0.0770, -0.0152]; sign unchanged; interval includes zero
- residual: elastic-net selected C=0.1 differs from archived L2 C=0.01
- baseline_plus_residual: elastic-net selected C=0.1 differs from archived L2 C=0.01

# CTCF severity-matched controls

The candidate pool failed the frozen overlap requirement. Matched estimates describe the supported subset. The fixed 0.05 caliper matched 32/135 edits (23.7%), spanning 25/64 sequences and 24/45 genomic blocks.

The eligible pool contained 480 edit-specific sham candidates. The original sham was retained for 16 matched edits.

## Corruption balance

| Control set | Motif absolute gap | Sham absolute gap | Difference | SMD | Mean absolute imbalance | Median absolute imbalance | Opposite or zero-vs-nonzero signed gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original full | 0.401661 | 0.221469 | 0.180192 | 0.718172 | 0.312170 | 0.235638 | 57/135 |
| original on matched | 0.246367 | 0.238340 | 0.008027 | 0.046683 | 0.099886 | 0.047008 | 19/32 |
| matched | 0.246367 | 0.247107 | -0.000741 | -0.004555 | 0.020976 | 0.019845 | 22/32 |

## Layer 5, head 8

| Control set | Signed motif-minus-sham effect | 95% block interval | Rank of 144 | Adjusted p |
| --- | ---: | ---: | ---: | ---: |
| original full | 0.01573344 | [0.00587792, 0.02522134] | 10–10 | 0.1613 |
| original on matched | 0.00957318 | [-0.00884100, 0.02522005] | 14–14 | 1.0000 |
| matched | 0.00469448 | [-0.01568671, 0.02252792] | 25–25 | 1.0000 |

The matched estimate retained 29.84% of the original full-cohort contrast.

It retained 49.04% of the original contrast on the same subset.

## Dose response

| Control set | Term | Estimate | 95% block interval | Motif rank of 144 | Motif adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| original full | sham intercept at zero | -0.00341865 | [-0.01328404, 0.00759198] | — | — |
| original full | severity slope | 0.01847440 | [-0.00201001, 0.03986565] | — | — |
| original full | motif coefficient | 0.01240451 | [0.00326874, 0.02134864] | 7–7 | 0.5535 |
| matched | sham intercept at zero | 0.01500642 | [-0.00991719, 0.04453915] | — | — |
| matched | severity slope | -0.00853374 | [-0.07152993, 0.04968272] | — | — |
| matched | motif coefficient | 0.00468816 | [-0.01588434, 0.02251223] | 26–26 | 1.0000 |

The original full motif coefficient interval is entirely positive after severity adjustment.

The matched motif coefficient interval is inclusive of zero after severity adjustment.

The analysis uses a trained peak-overlap readout on previously inspected sequences. Matching on absolute score change allows different directions of corruption and leaves positional and contextual differences. The regression assumes a common linear slope. Each adjusted p-value controls its own 144-head family under block symmetry. Regression sign flips act on fixed-nuisance motif score contributions.

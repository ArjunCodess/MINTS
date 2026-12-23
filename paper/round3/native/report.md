# Round 3 package B: native endpoint noise floor and responsiveness

Evidence class: newly frozen analysis on a known population (the 61 archived mapped cases); not independent replication.
Estimation only: no hypothesis test, no significance claim. The previously failed native gate remains closed.

Design SHA-256: `5b0c0cc568a754ed0ae3dda409609328769fc3e24f731585f9530fb14027545f`.

## Verdict

weak ablation detectable (ablation minus archived sham: 0.289911, 95% interval [0.265697, 0.316288]); strong ablation detectable (ablation minus archived sham: 0.318421, 95% interval [0.2858, 0.353749]); dose ordering consistent: strong-minus-weak interval lies above 0

A detectable context-ablation response would establish sensitivity to substantial context disruption only. It cannot validate real CTCF binding or single-nucleotide sensitivity.

## Intervals (equal-cluster means over 60 clusters, JS in nats, 95% percentile intervals, 10,000 resamples)

| quantity | estimate | 2.5% | 97.5% |
|---|---|---|---|
| weak | 0.318929 | 0.294508 | 0.345444 |
| strong | 0.347439 | 0.315524 | 0.381814 |
| archived_sham | 0.0290183 | 0.020755 | 0.0401363 |
| strong_minus_weak | 0.0285098 | 0.0102361 | 0.0507198 |
| weak_minus_archived_sham | 0.289911 | 0.265697 | 0.316288 |
| strong_minus_archived_sham | 0.318421 | 0.2858 | 0.353749 |
| archived_variant | 0.0130526 | 0.0086944 | 0.0180563 |
| archived_variant_minus_archived_sham | -0.0159657 | -0.0244533 | -0.0089858 |
| repeat_forward | 1.98031e-18 | 1.10725e-18 | 2.98332e-18 |
| identity_hook_0_0 | 1.98031e-18 | 1.10725e-18 | 2.98332e-18 |
| identity_hook_5_8 | 1.98031e-18 | 1.10725e-18 | 2.98332e-18 |

## Numerical floors

Floor (max over queries of repeat and both identity hooks): 7.271624296170532e-17.

| component | max | mean | queries with JS > 0 |
|---|---|---|---|
| repeat_forward | 7.271624296170532e-17 | 2.0469884660647043e-18 | 27 |
| identity_hook_0_0 | 7.271624296170532e-17 | 2.0469884660647043e-18 | 27 |
| identity_hook_5_8 | 7.271624296170532e-17 | 2.0469884660647043e-18 | 27 |

Maximum absolute logit differences: {"cache_pass": 0.0, "identity_0_0": 0.0, "identity_5_8": 0.0, "repeat": 0.0} (tolerance 0.0002).

## Exceedance of the floor (counts; no ratio is formed for a floor below 1e-12)

| subject | queries above floor | cases above floor |
|---|---|---|
| weak | 438 / 438 | 61 / 61 |
| strong | 438 / 438 | 61 / 61 |
| archived_variant | 438 / 438 | 61 / 61 |
| archived_sham | 438 / 438 | 61 / 61 |

## Dose ordering

Verdict: consistent: strong-minus-weak interval lies above 0.
Queries strong above / equal / below weak: 262 / 0 / 176. Clusters: 37 / 0 / 23.

## Ablation extent

- weak: masked tokens per query min 4, mean 4, max 4; queries clipped: 0.
- strong: masked tokens per query min 16, mean 16, max 16; queries clipped: 0.

## Acceptance checks

- Archived replay (|JS_replay - JS_archived| <= 1e-6 + 1e-3 * JS_archived): passed=True; max ratio variant 0.879251, sham 0.390733; weakly checked (archived JS < 1e-5): variant 2, sham 1.
- Independent JS recomputation from logits: passed=True; max absolute difference 1.7763568394002505e-15 over 3066 values (tolerance 1e-12).
- Query identity and special-token exclusion validated for 438 queries.

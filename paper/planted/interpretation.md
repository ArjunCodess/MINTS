# Interpretation (written after the single completed run; numbers are from `report.md` / `summary.json`)

Synthetic toy transformer, planted architecture. Nothing here is evidence about DNABERT-2 or biology.
The design (SHA-256 `ea01256d3f5a4ae96162b50a81deee041f391666d5999627751209ff3bda77e9`) fixed 16 criteria before the run;
10 are met and 6 are not. Failures are reported as they are.

## Run history
Attempt 1 was killed by the end of the agent session at 32/100 jobs, with no result file written and no outcome seen
(`receipts/attempt1_interrupted/`). Attempt 2, with the same frozen design and unchanged code hashes, is the reported run.

## Detection (C1, C2: NOT MET; C3 met)
- planted: planted head (0,0) detected (best rank 1, adjusted p <= 0.05, Holm contrast p <= 0.05) in 17/20 seeds = 0.85
  [0.64, 0.95]; the threshold was 0.90. Replication motif (12-mer): 15/20 = 0.75 [0.53, 0.89].
- The misses are not a failure of the statistics to see a real head. Looking at them (post-hoc, `receipts/posthoc_training_success.txt`):
  4 of 20 planted and 6 of 20 replication models did not learn the task (validation accuracy about 0.5), and among models that
  learned (validation accuracy >= 0.80) the planted head was detected in 16/16 planted seeds and 13/14 replication seeds. The
  one learned-model miss (replication seed 19, validation accuracy 0.91) has a large total motif effect (4.45 logits) but a
  near-zero effect for head (0,0) at the edited rows: edit-position patching only restores the head output at the edited rows,
  and a head that broadcasts the motif signal to all query positions is under-recovered there. This breakdown is post-hoc and
  does not change the pre-specified outcome. The honest summary is: detection rate 0.85 and 0.75 over all seeds, which misses the
  0.90 bar because of unreliable toy training, with near-complete detection when the mechanism exists in the model.
- The planted head recovers a median 10.4% of the full clean-minus-corrupted contrast (C3 met, barely): the audit finds the
  head but edit-row patching recovers only a minority of its total effect.
- Max-|t| flags many heads in a planted model (median 17.5 of 24): deterministic small downstream effects have large t. Specificity
  comes from rank and the Holm contrast, not from the max-|t| test alone.

## Matched nulls (C4, C5: NOT MET; C6, C7 met)
- Literal criterion (any head with adjusted p <= 0.05): decoy null 11/20 = 0.55 [0.34, 0.74]; noise null 19/20 = 0.95 [0.76, 0.99].
  The audit does not stay silent in models whose label is independent of the motif. The flagged effects are tiny:
  largest mean |head effect| 0.017 logits (decoy) and 0.0003 logits (noise) versus 0.38 for the planted head. Applying a
  pre-specified effect-size floor (5% of the planted median effect), false flags are 1/20 (decoy) and 0/20 (noise).
- Why: the max-|t| statistic is scale free, trained networks respond deterministically (and a little) to any k-mer edit, and
  the sign-flip null assumes symmetric block effects. The test answers "is the mean effect nonzero", which is true to machine
  precision for almost any head of almost any network. A claim built on adjusted p alone would be unsafe here; the effect size
  and rank do the specific work.

## Case-level versus cluster-level inference (C8 met, C9 NOT MET, C10, C11 met; anchor C15, C16 met)
- Anchor: the same code on Gaussian clustered nulls in the repo's stress layout gives case-level t 0.2125 and cluster-level t
  0.052 (repo benchmark: 0.2195 and 0.0455), so the machinery reproduces the textbook design effect (about 2.4).
- Trained null models, tight blocks (mean ICC 0.53, design effect 2.6): per-head case-level t rejects 0.241, cluster-level t
  0.0687 (inside the [0.03, 0.07] band, barely). Loose blocks (ICC 0.12): 0.109 versus 0.0664. Case-level inference over-rejects in
  proportion to the within-block correlation, as in the repo benchmark.
- Family-wise, the frozen block sign-flip max-|t| test is far from nominal: 0.196 pooled (tight), 0.17 (loose); noise null 0.0505
  (tight, fine) but decoy null 0.341. The decoy-null block effects are heavily skewed (mean absolute skew 1.7, mean excess kurtosis 14.1)
  large) while the noise-null ones are not (0.21), and the sign-flip null requires symmetry. A Gaussian check with centred
  exponential block effects gave the same inflation in development. Sequence-level flips are much worse (0.568 tight).
  Wilson intervals here are too narrow (dependent tests); read them as indicative.

## Mis-specification arm (C12 NOT MET; C13, C14 met)
- Routing the side channel to all eight layer-0 heads with head dropout did not make attribution diffuse by the pre-specified
  criterion: the median top-head share of layer-0 effects was 0.69 (planted 0.98), above the 0.50 limit. It was diffuse in the
  other sense: no head is reliably the answer. Head (0,0) is rank 1 in 1/20 seeds and detected in 0/20; the layer-0 rank-1 head is
  spread over seven heads (largest count 6/20); the top layer-0 head recovers a median 3% of the full contrast (planted 10%);
  every distributed model had some head flagged (20/20). A single-head story would be wrong in nearly every seed.

## What this does and does not show
The audit procedure detects a known head when the model learns the mechanism and edit-row patching can restore it, ranks it first,
and separates it from other heads by contrast and rank. It does not give a clean "nothing survives" answer on a null model: any-head
adjusted p flags are common, so effect size, rank and contrast must accompany the max-|t| p value. Cluster-level inference is
needed under within-block correlation. Limits: toy transformer, planted routing, 20 seeds per condition, one audit size, thresholds
chosen in advance but with a pilot seen, training failures counted against detection.

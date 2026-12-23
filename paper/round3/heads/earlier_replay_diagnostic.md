# Earlier head 5/8 replay diagnostic and a post-run batching check

Descriptive record only. Nothing here decides a result and nothing here is an input to the analysis.

## 1. Diagnostic after the first (stopped) run

The first Package A run stopped at replay_5_8 under the frozen raw-score rule (largest raw difference 2.582e-4 against the 2.0e-4 ceiling). Afterwards the implementer ran two read-only CPU diagnostics restricted to head 5/8 on the 135 archived confirmation edits (270 role rows): the original single-example path in float32 and in float64 (`model.double()`), compared with the archive. They ran under the inference lock, wrote nothing to the repository and were the basis of amendment 1. Commands: `python diag_replay.py` and `python diag_effect.py` (scripts in the scratchpad, not retained; their numeric output is below, copied from the logs).

Output of the first diagnostic (raw scores; columns of the top rows: cpu32 vs archive, cpu64 vs archive, cpu32 vs cpu64):

```
cpu32 vs archive clean_score max 1.935e-05 median 1.588e-06 p95 7.885e-06 n>2e-4 0
cpu32 vs archive corrupted_score max 2.582e-04 median 2.062e-06 p95 6.922e-06 n>2e-4 1
cpu32 vs archive patched_score max 2.536e-04 median 2.362e-06 p95 7.188e-06 n>2e-4 1
cpu64 vs archive clean_score max 1.319e-05 median 1.588e-06 p95 5.342e-06 n>2e-4 0
cpu64 vs archive corrupted_score max 4.917e-04 median 1.689e-06 p95 6.290e-06 n>2e-4 1
cpu64 vs archive patched_score max 4.738e-04 median 1.702e-06 p95 6.256e-06 n>2e-4 1
cpu32 vs cpu64 clean_score max 3.225e-05 median 1.867e-06 p95 5.811e-06 n>2e-4 0
cpu32 vs cpu64 corrupted_score max 2.336e-04 median 1.748e-06 p95 7.270e-06 n>2e-4 1
cpu32 vs cpu64 patched_score max 2.202e-04 median 1.727e-06 p95 6.522e-06 n>2e-4 1
top rows by cpu32 vs archive
2.582e-04 4.917e-04 2.336e-04 ('chr21:31098588-31098792', 0, 'motif') corrupted_score
2.536e-04 4.738e-04 2.202e-04 ('chr21:31098588-31098792', 0, 'motif') patched_score
4.037e-05 2.343e-05 1.694e-05 ('chr21:31098588-31098792', 1, 'motif') patched_score
3.782e-05 2.677e-05 1.105e-05 ('chr21:31098588-31098792', 1, 'motif') corrupted_score
1.935e-05 1.291e-05 3.225e-05 ('chr21:43646728-43646932', 0, 'motif') clean_score
1.935e-05 1.291e-05 3.225e-05 ('chr21:43646728-43646932', 0, 'sham') clean_score
1.376e-05 4.613e-06 9.146e-06 ('chr21:44761468-44761672', 0, 'motif') corrupted_score
1.328e-05 5.346e-06 7.932e-06 ('chr21:44761468-44761672', 0, 'motif') patched_score
1.230e-05 5.480e-06 6.821e-06 ('chr20:46174628-46174832', 0, 'motif') clean_score
1.230e-05 5.480e-06 6.821e-06 ('chr20:46174628-46174832', 0, 'sham') clean_score
1.226e-05 5.375e-06 6.880e-06 ('chr20:52191668-52191872', 0, 'motif') corrupted_score
1.159e-05 7.178e-06 4.410e-06 ('chr20:34769808-34770012', 0, 'sham') patched_score
```

Output of the second diagnostic (endpoint e = patched - corrupted per row, motif-minus-sham contrast per edit, head effect):

```
cpu32 vs archive per-row effect max 6.715e-06 median 1.881e-06
   edit-level motif-minus-sham effect max 1.188e-05
cpu64 vs archive per-row effect max 1.789e-05 median 1.761e-06
   edit-level motif-minus-sham effect max 1.534e-05
cpu32 vs cpu64 per-row effect max 1.333e-05 median 1.081e-06
   edit-level motif-minus-sham effect max 1.119e-05
archive {'clean_score': 0.27611083, 'corrupted_score': -0.05049615, 'patched_score': -0.01070871, 'absolute_effect': 0.03978744}
cpu32 {'clean_score': 0.27610294, 'corrupted_score': -0.05075432, 'patched_score': -0.01096231, 'absolute_effect': 0.039792}
cpu64 {'clean_score': 0.27610633, 'corrupted_score': -0.05098789, 'patched_score': -0.01118256, 'absolute_effect': 0.03980533}
head effect archive-rows 0.015734557 cpu32 0.015735174 cpu64 0.015734915
tokens 45
```

## 2. Batching check made after the amended run (head 5/8 only, no new inference)

The amended optimized-versus-single check was run on the three frozen heads, each alone in its layer, so its batches held one head. The full grid used batches of the 12 heads of a layer. After the run, the saved grid array for head 5/8 (`.round3-tmp/heads/grid_arrays.npz`, not retained) was compared with the archive, using the same endpoint definitions as the amendment. Code (run once, inline):

```python
import numpy as np
from src import round3_heads as rh
from pathlib import Path
z=np.load('.round3-tmp/heads/grid_arrays.npz')
conf=rh.load_confirmation(Path('.')); arch=rh.archived_primary_rows(Path('.'))
slot=5*12+8; P,C=z['patched'],z['corrupted']
d=[]
for e,p in enumerate(conf.pairs):
    s,c=p['motif']['sequence_id'],int(p['candidate_index'])
    ev=[P[slot,e,r]-C[e,r] for r in range(2)]
    ea=[arch[(s,c,ro)]['patched_score']-arch[(s,c,ro)]['corrupted_score'] for ro in rh.ROLES]
    d.append((abs((ev[0]-ev[1])-(ea[0]-ea[1])),s,c))
d.sort(reverse=True)
print('edits with |c diff| >1e-5:',sum(1 for x in d if x[0]>1e-5),' >5e-5:',sum(1 for x in d if x[0]>5e-5)); print(d[:5])
```

Output:

```
edits with |c diff| >1e-5: 7  >5e-5: 1
[(0.00021834356715321607, 'chr21:31098588-31098792', 0), (1.4223599735296855e-05, 'chr20:62822828-62823032', 1), (1.2306882883672543e-05, 'chr20:51639328-51639532', 2), (1.055093631585624e-05, 'chr21:43646728-43646932', 0), (1.051452479428061e-05, 'chr20:62822828-62823032', 2)]
```

Reading, stated with its limits. In the 12-head-batch grid the endpoint of head 5/8 differs from the archive by up to 2.2e-4 on one edit (chr21:31098588-31098792, candidate 0, the same ill-conditioned corrupted sequence as in section 1), and by at most 1.4e-5 on every other edit. In the single-example replay the same edit agreed to the working tolerance (largest e difference 6.7e-6) because the corrupted and patched passes shared numerics; in the batched grid the corrupted score comes from a batch-1 prefix pass and the patched score from a batch-12 pass, so the common-mode rounding on that row does not cancel. This was not covered by the amended validation, which compared batch-1 groups. Effect on results: the edit sits in a sequence with 2 edits, so it can move any head's effect by at most 2.18e-4 / 2 / 64 = 1.7e-6, against a smallest gap of 1.46e-4 between the selected head and its neighbours in the effect ranking and an interval width of about 0.019. The rank, intervals and tests are therefore not materially affected, but the batched grid does not reproduce the single-example endpoint to the working tolerance on that edit, and that is a limitation of the retained grid.

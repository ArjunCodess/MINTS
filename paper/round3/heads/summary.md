# Package A: CTCF head specificity and shuffled-readout nulls

Retrospective, newly frozen analysis on the archived confirmation edits. Effects on a trained frozen readout only.

- Selected head 5/8: effect 0.015733 (95% block interval 0.006007 to 0.025142), t = 3.280, max-|t| adjusted p = 0.1620.
- Rank among 144 heads (descriptive): best 10, worst 10; heads tied with it: 0.
- Versus the other 143 heads: 0.013431 (0.003341 to 0.023046); p = 0.0114, Holm 0.0114.
- Versus the other 11 layer-5 heads: 0.015861 (0.005579 to 0.025719); p = 0.0040, Holm 0.0080.
- Max-|t| sign-flip family: observed maximum 3.628 at head 6/7; heads with adjusted p <= 0.05: 0.
- Within-pair label swap (primary): tail fractions, selected head 0.0020, across-head maximum 0.0570, studentized maximum 0.1520; nonconverged fits 0.
- Within-chromosome permutation (sensitivity): tail fractions, selected head 0.0030, across-head maximum 0.0640, studentized maximum 0.1370; nonconverged fits 0.
- replay max abs difference of e = patched - corrupted vs archive: 6.715e-06 (working tolerance 1e-05)
- replay max abs difference of the edit contrast c vs archive: 1.188e-05
- replay max abs raw score difference (descriptive): 2.582e-04; rows above 2e-4: 2
- optimized vs single-example max abs difference of e and c: 0.000e+00 and 0.000e+00
- projected full-grid hours from synthetic timing: 2.09

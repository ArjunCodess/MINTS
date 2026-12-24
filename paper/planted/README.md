# Planted-mechanism control (synthetic)

A ground-truth control for the head-attribution audit. Everything here is synthetic: a toy transformer on random ACGT
sequences with a planted k-mer. It is a test of the audit *procedure* (does it find a known mechanism, does it stay quiet on
a matched null, how do case-level and cluster-level inference differ), not evidence about DNABERT-2 or any biology.

| file | content |
|---|---|
| `design.json`, `design.sha256` | the frozen design (parameters, conditions, seeds, pre-specified criteria, code hashes), written before the single final run |
| `per_seed.csv` | one row per (condition, seed): accuracies, the planted head's effect, rank, adjusted p, flags, recovery, ICC |
| `head_effects.csv` | one row per (condition, seed, head): effect, bootstrap CI, CR0 t, max-abs-t adjusted p, rank |
| `calibration.csv` | one row per (null condition, audit layout, seed): case-level versus cluster-level rejection counts |
| `anchor.csv` | the same machinery on Gaussian clustered nulls in the repo's benchmark layout (20 clusters of 3, rho 0.7) |
| `summary.json` | every reported number and the criteria outcomes, recomputed from the CSVs by `check` |
| `report.md` | generated from `summary.json` and the design (no hand-written numbers) |
| `interpretation.md` | hand-written reading of the results, written after the run |
| `run_metadata.json` | timing, memory, environment, git state (never compared across builds) |
| `receipts/` | run-started marker, output hashes, run log, pilot (seeds 1000+), lint/type/test logs |

## Commands

```
python tools/run_planted_control.py --smoke                 # seconds, tiny settings, temp directory (freeze + run + check)
python tools/run_planted_control.py check                   # verify the stored outputs (no training); exit 1 on any mismatch
python tools/run_planted_control.py pilot --seeds 3         # development pilot on seeds 1000+ (not a result)
python tools/run_planted_control.py freeze                  # write design.json once (refuses if it exists)
python tools/run_planted_control.py run --workers 8         # the single final run (refuses to start twice)
python -m pytest -q tests/test_planted_control.py --basetemp .test-tmp/planted
```

`check` verifies the design hash, the code hashes recorded at run time, the output hashes, the row structure of the CSVs, and
that `summary.json` and `report.md` are exactly what the per-seed CSVs imply. The training itself is deterministic per seed
on one CPU thread but is not promised to be bitwise portable across BLAS builds; `check` does not retrain.

## Design in one paragraph

Sequences have length 128 and blocks share a template (sequences are mutated copies). A 10-mer motif (and a different decoy
10-mer) is planted with block-level propensity. **planted**: label = motif present XOR 10% noise. **null_decoy**: same
sequences, label = decoy present XOR the same noise (the motif is planted at the same rate and is independent of the label).
**null_noise**: label independent of everything. **distributed**: the planted task with the side channel routed to all eight
layer-0 heads and head dropout in training. **planted_rep**: a second planted motif (12-mer). The model is a 3-layer, 8-head,
d=64 pre-LN encoder with mean pooling and a linear readout; a convolutional side channel (kernel = motif length) feeds the
keys and values of layer-0 head 0 only (heads 0 to 7 in the distributed arm). The audit patches the clean per-head context at
the edited rows into the corrupted run, per head, for a motif edit and for a matched sham edit, and uses
`src.round3_heads.analyse_heads` unchanged for the statistics. Details and thresholds are in `design.json`.

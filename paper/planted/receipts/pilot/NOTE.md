# Pilot receipt (development, not a result)

`per_seed.csv`, `head_effects.csv`, `calibration.csv` and `pilot_summary.json` here come from
`python tools/run_planted_control.py pilot --seeds 3 --workers 8` (seeds 1000, 1001, 1002; the final run uses seeds 0 to 19).
The pilot informed the frozen design (training length and learning rate, three layers, head dropout for the distributed arm,
the tight/loose audit layouts, the criteria thresholds were chosen from principle and not tuned to the pilot outcome).

Code changes after the pilot and before the freeze: an anchor arm (`anchor.csv`, Gaussian clustered nulls in the repo's stress
layout), skew/kurtosis diagnostics of the calibration pool, and a smaller audit chunk (memory only). None of them changes the
training or audit pipeline: re-running pilot seed 1000 of `planted` and of `null_decoy` with the final code reproduced every
column of the pilot `per_seed.csv` row and every rejection count of the pilot `calibration.csv` rows exactly
(`.test-tmp/scratch/equiv.py`, output summarised here: no mismatches).

An earlier pilot attempt with 14 workers died with `BrokenProcessPool` (memory pressure with a 512-sequence audit chunk, no
traceback available); it produced no outputs and was repeated with 8 workers and a 128-sequence chunk.

The pilot `summary` inside `pilot_summary.json` predates the anchor and skew additions, so its criteria list has 14 entries.

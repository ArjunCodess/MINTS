# Attempt 1 (interrupted, no outcomes produced)

The first launch of `python tools/run_planted_control.py run --workers 8` (started 2026-12-24 17:22:19 local, against the frozen
design with SHA-256 ea01256d3f5a4ae96162b50a81deee041f391666d5999627751209ff3bda77e9) was killed when the agent session
ended, after 32 of 100 jobs had finished (all `null_decoy` and `null_noise` jobs up to seed 11 of the latter). No result files
were written (the runner writes outputs only after all jobs finish) and `run.log` here contains only job timings, so no
outcome of any seed was seen before the restart. The design file, the code hashes (checked: unchanged) and the seeds were not
touched. `run_started.json` and `run.log` of that attempt are kept here; the marker was moved so the runner would start again.
Attempt 2 is the run whose outputs are reported.

"""Post-hoc (NOT pre-specified) breakdown of detection by whether the model learned the task (val. accuracy >= 0.80).

Run: python -I paper/planted/receipts/posthoc_training_success.py   (reads per_seed.csv only)
"""
import csv
import math
from pathlib import Path

rows = list(csv.DictReader((Path(__file__).resolve().parents[1] / "per_seed.csv").open()))


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0, c - h) if k else 0.0, 3), round(min(1, c + h) if k < n else 1.0, 3)


for cond in ("planted", "planted_rep", "distributed", "null_decoy", "null_noise"):
    sub = [r for r in rows if r["condition"] == cond]
    learned = [r for r in sub if float(r["val_accuracy"]) >= 0.80]
    det = [r for r in learned if float(r["selected_best_rank"]) == 1 and float(r["selected_adjusted_p"]) <= 0.05
           and float(r["contrast_all_p_holm"]) <= 0.05]
    anyf = [r for r in learned if int(r["any_flagged"])]
    mat = None
    print(f"{cond}: learned {len(learned)}/{len(sub)}; detected among learned {len(det)}/{len(learned)} "
          f"wilson {wilson(len(det), len(learned)) if learned else None}; any-flag among learned {len(anyf)}/{len(learned)}; "
          f"not-learned seeds {[int(r['seed']) for r in sub if r not in learned]}")

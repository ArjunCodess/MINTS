"""Package D of Round 3: alternative (elastic-net) regularization of the archived CTCF readouts.

Replays the archived L2 baseline, residual and combined classifiers to their frozen digests, adds the
pre-declared balanced elastic-net logistic regression, and reports validation scores, convergence flags,
held-out AUROC/AUPRC and paired genomic-block intervals. Nothing here reads a model, a genome or the network.
"""
from __future__ import annotations

import csv
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .assay_stats import cluster_draws, genomic_clusters
from .incremental_prediction import (
    baseline_features,
    classifier_digest,
    select_regularization,
)
from .integrity import COORD, sequence_hash

SEED = 20261223
ORIGINAL_SEED = 1729
GRID: tuple[float, ...] = (0.01, 0.1, 1.0)
L1_RATIO = 0.5
TOL = 1e-5
MAX_ITER = 10000
DRAWS = 10000
FEATURE_SETS: tuple[str, ...] = ("motif_position_composition", "residual", "baseline_plus_residual")
CTCF = "results/hardened/ctcf"
JASPAR = "data/20260412145746_JASPAR2026_individual_matrices_2313119_jaspar/MA0139.1.jaspar"
PARTITIONS = ("train", "validation", "test")


class PredictionError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PredictionError(message)


# --------------------------------------------------------------------------- data


def check_partitions(names: Mapping[str, Sequence[str]], sequences: Mapping[str, Sequence[str]] | None = None) -> None:
    """Train, validation and test must be pairwise disjoint in chromosome, name and (when given) sequence identity."""
    chroms = {p: {str(COORD.search(str(n))[1]) for n in names[p]} for p in PARTITIONS}  # type: ignore[index]
    for i, a in enumerate(PARTITIONS):
        for b in PARTITIONS[i + 1:]:
            _require(not chroms[a] & chroms[b], f"{a} and {b} share chromosomes {sorted(chroms[a] & chroms[b])}")
            _require(not set(names[a]) & set(names[b]), f"{a} and {b} share example names")
            if sequences is not None:
                shared = {sequence_hash(s) for s in sequences[a]} & {sequence_hash(s) for s in sequences[b]}
                _require(not shared, f"{a} and {b} share exact or reverse-complement sequences")


def feature_sets(base: Mapping[str, np.ndarray[Any, Any]], residual: Mapping[str, np.ndarray[Any, Any]]) -> dict[str, dict[str, np.ndarray[Any, Any]]]:
    """The three archived feature definitions, per partition (``compare_readouts`` column order)."""
    return {
        "motif_position_composition": {p: base[p] for p in PARTITIONS},
        "residual": {p: residual[p] for p in PARTITIONS},
        "baseline_plus_residual": {p: np.column_stack([base[p], residual[p]]) for p in PARTITIONS},
    }


def load_cohort(root: Path) -> dict[str, Any]:
    """Archived cohort table, residual cache and recomputed motif/position/composition baseline features."""
    import pandas as pd

    from .controlled_edits import MotifDefinition
    from .motif_scoring import load_jaspar_ctcf_motif, motif_pssm

    archive = np.load(root / CTCF / "ctcf_fresh_residuals.npz", allow_pickle=True)
    residual = np.asarray(archive["residual"])
    names = [str(n) for n in archive["names"]]
    table = pd.read_csv(root / CTCF / "ctcf_case_control.tsv", sep="\t")
    _require(names == [str(n) for n in table["name"]], "residual cache and cohort table disagree on example order")
    motif = MotifDefinition("CTCF", pssm=motif_pssm(load_jaspar_ctcf_motif(path=root / JASPAR)))
    out: dict[str, Any] = {"names": {}, "sequences": {}, "labels": {}}
    base: dict[str, Any] = {}
    res: dict[str, Any] = {}
    for p in PARTITIONS:
        index = np.flatnonzero(table["partition"].to_numpy() == p)
        out["names"][p] = [names[i] for i in index]
        out["sequences"][p] = [str(table["sequence"].iloc[i]) for i in index]
        out["labels"][p] = table["label"].to_numpy()[index].astype(int)
        res[p] = residual[index]
        base[p] = baseline_features(out["sequences"][p], out["names"][p], motif)
    check_partitions(out["names"], out["sequences"])
    out["features"] = feature_sets(base, res)
    return out


# --------------------------------------------------------------------------- fits


def elastic_net_pipeline(c: float, seed: int = SEED) -> Pipeline:
    """Frozen recipe. No ``penalty`` argument: ``l1_ratio`` in (0, 1) alone selects elastic net in scikit-learn 1.8."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(solver="saga", l1_ratio=L1_RATIO, C=float(c), class_weight="balanced",
                           tol=TOL, max_iter=MAX_ITER, random_state=seed),
    )


def fit_elastic_net(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], c: float, seed: int = SEED,
                    max_iter: int = MAX_ITER) -> tuple[Pipeline, dict[str, Any]]:
    """Fit on the given (training) data only. Nonconvergence (``n_iter_ == max_iter``) is flagged, never repaired."""
    model = elastic_net_pipeline(c, seed)
    if max_iter != MAX_ITER:  # only for tests that need a cheap nonconverging fit
        model.set_params(logisticregression__max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y)
    n_iter = int(np.max(model[-1].n_iter_))
    warned = any("converge" in str(w.message).lower() for w in caught)
    return model, {"n_iter": n_iter, "converged": bool(n_iter < max_iter), "convergence_warning": warned}


def select_c(scores: Sequence[Mapping[str, Any]], *, converged_only: bool = False) -> float | None:
    """Highest validation AUROC; an exact float tie goes to the smallest C. ``None`` if nothing is eligible."""
    eligible = [s for s in scores if s["converged"] or not converged_only]
    best: Mapping[str, Any] | None = None
    for s in sorted(eligible, key=lambda s: float(s["c"])):
        if best is None or float(s["validation_auroc"]) > float(best["validation_auroc"]):
            best = s
    return None if best is None else float(best["c"])


def fit_elastic_net_grid(features: Mapping[str, np.ndarray[Any, Any]], labels: Mapping[str, np.ndarray[Any, Any]],
                         grid: Sequence[float] = GRID, seed: int = SEED, max_iter: int = MAX_ITER) -> dict[str, Any]:
    """Fit every C on train, score validation, and keep selected and converged-only companion models."""
    _require(np.unique(labels["train"]).size == 2 and np.unique(labels["validation"]).size == 2,
             "training and validation populations must contain both labels")
    models: dict[float, Pipeline] = {}
    scores: list[dict[str, Any]] = []
    for c in grid:
        model, info = fit_elastic_net(features["train"], labels["train"], c, seed, max_iter)
        auroc = float(roc_auc_score(labels["validation"], model.predict_proba(features["validation"])[:, 1]))
        models[float(c)] = model
        scores.append({"c": float(c), "validation_auroc": auroc, **info})
    selected = select_c(scores)
    companion = select_c(scores, converged_only=True)
    assert selected is not None
    by_c = {s["c"]: s for s in scores}
    return {
        "scores": scores,
        "selected_c": selected,
        "selected_converged": bool(by_c[selected]["converged"]),
        "companion_c": companion,
        "models": models,
    }


def replay_archived(features: Mapping[str, np.ndarray[Any, Any]], labels: Mapping[str, np.ndarray[Any, Any]],
                    seed: int = ORIGINAL_SEED) -> dict[str, Any]:
    """Refit the archived L2 procedure (original ``select_regularization``) on train and validation."""
    model, c, history = select_regularization(features["train"], labels["train"], features["validation"],
                                              labels["validation"], seed, GRID)
    return {"model": model, "c": c, "validation_scores": history, "classifier_sha256": classifier_digest(model)}


# --------------------------------------------------------------------------- inference


def block_draws(clusters: np.ndarray[Any, Any], rng: np.random.Generator, draws: int = DRAWS) -> list[np.ndarray[Any, Any]]:
    """One shared set of genomic-block resamples, reused for every interval so comparisons are mutually paired."""
    return list(cluster_draws(clusters, rng, draws))


def _percentile(values: Sequence[float]) -> tuple[float, float]:
    low, high = np.quantile(np.asarray(values, dtype=float), [0.025, 0.975])
    return float(low), float(high)


def paired_interval(y: np.ndarray[Any, Any], a: np.ndarray[Any, Any], b: np.ndarray[Any, Any] | None,
                    resamples: Sequence[np.ndarray[Any, Any]]) -> dict[str, Any]:
    """AUROC of ``a`` minus AUROC of ``b`` (or AUROC of ``a`` alone) with a two-sided 95% percentile interval."""
    observed = float(roc_auc_score(y, a)) - (0.0 if b is None else float(roc_auc_score(y, b)))
    draws = []
    for index in resamples:
        if np.unique(y[index]).size == 2:
            d = float(roc_auc_score(y[index], a[index]))
            if b is not None:
                d -= float(roc_auc_score(y[index], b[index]))
            draws.append(d)
    _require(len(draws) >= len(resamples) // 2, "insufficient valid two-class bootstrap draws")
    low, high = _percentile(draws)
    return {"estimate": observed, "ci_low": low, "ci_high": high, "valid_draws": len(draws), "draws": len(resamples)}


def held_out_metrics(y: np.ndarray[Any, Any], p: np.ndarray[Any, Any]) -> dict[str, float]:
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p))}


def analyse(data: Mapping[str, Any], resamples: Sequence[np.ndarray[Any, Any]], *, archived_seed: int = ORIGINAL_SEED,
            grid: Sequence[float] = GRID, seed: int = SEED, max_iter: int = MAX_ITER) -> dict[str, Any]:
    """Replay the archived L2 classifiers and fit the elastic-net grid for every feature set."""
    labels = data["labels"]
    y = labels["test"]
    result: dict[str, Any] = {"feature_sets": {}, "predictions": {}}
    for name in FEATURE_SETS:
        feats = data["features"][name]
        replay = replay_archived(feats, labels, archived_seed)
        elastic = fit_elastic_net_grid(feats, labels, grid, seed, max_iter)
        l2_prob = replay["model"].predict_proba(feats["test"])[:, 1]
        entry: dict[str, Any] = {"replay": {k: v for k, v in replay.items() if k != "model"}, "elastic": {
            k: v for k, v in elastic.items() if k != "models"}, "test": {}}
        preds = {"archived_l2": l2_prob}
        for label, c in (("elastic_net_selected", elastic["selected_c"]), ("elastic_net_converged_companion", elastic["companion_c"])):
            if c is not None:
                preds[label] = elastic["models"][c].predict_proba(feats["test"])[:, 1]
        for label, p in preds.items():
            entry["test"][label] = {**held_out_metrics(y, p), "auroc_interval": paired_interval(y, p, None, resamples)}
        result["feature_sets"][name] = entry
        result["predictions"][name] = preds
    return result


def comparisons(y: np.ndarray[Any, Any], predictions: Mapping[str, Mapping[str, np.ndarray[Any, Any]]],
                resamples: Sequence[np.ndarray[Any, Any]]) -> list[dict[str, Any]]:
    """Pre-declared paired block intervals (see design ``estimands.reported``)."""
    rows: list[dict[str, Any]] = []
    combined, baseline = "baseline_plus_residual", "motif_position_composition"
    for model in ("archived_l2", "elastic_net_selected", "elastic_net_converged_companion"):
        if model in predictions[combined] and model in predictions[baseline]:
            rows.append({"contrast": f"{combined} minus {baseline}", "model": model,
                         **paired_interval(y, predictions[combined][model], predictions[baseline][model], resamples)})
    for name in FEATURE_SETS:
        for model in ("elastic_net_selected", "elastic_net_converged_companion"):
            if model in predictions[name]:
                rows.append({"contrast": f"{model} minus archived_l2", "model": name,
                             **paired_interval(y, predictions[name][model], predictions[name]["archived_l2"], resamples)})
    return rows


def reversal_findings(analysis: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Plain statements of observed outcomes relative to the archived L2 conclusion; no interpretation added."""
    notes: list[str] = []
    key = {(r["contrast"], r["model"]): r for r in rows}
    archived = key[("baseline_plus_residual minus motif_position_composition", "archived_l2")]
    for model in ("elastic_net_selected", "elastic_net_converged_companion"):
        row = key.get(("baseline_plus_residual minus motif_position_composition", model))
        if row is None:
            notes.append(f"{model}: no eligible converged fit, combined-minus-baseline not computed")
            continue
        same_sign = (row["estimate"] < 0) == (archived["estimate"] < 0)
        excludes = row["ci_low"] > 0 or row["ci_high"] < 0
        notes.append(f"{model}: combined minus baseline = {row['estimate']:.4f} "
                     f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]; archived L2 = {archived['estimate']:.4f} "
                     f"[{archived['ci_low']:.4f}, {archived['ci_high']:.4f}]; "
                     f"sign {'unchanged' if same_sign else 'REVERSED'}; interval {'excludes' if excludes else 'includes'} zero")
    for name, entry in analysis["feature_sets"].items():
        el = entry["elastic"]
        if not el["selected_converged"]:
            notes.append(f"{name}: selected elastic-net C={el['selected_c']} did not converge (n_iter == {MAX_ITER}); provisional; "
                         f"converged-only companion C={el['companion_c']}")
        if el["selected_c"] != entry["replay"]["c"]:
            notes.append(f"{name}: elastic-net selected C={el['selected_c']} differs from archived L2 C={entry['replay']['c']}")
    return notes


# --------------------------------------------------------------------------- tables


def validation_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, entry in analysis["feature_sets"].items():
        for s in entry["replay"]["validation_scores"]:
            rows.append({"feature_set": name, "model": "archived_l2", "c": s["c"], "validation_auroc": s["validation_auroc"],
                         "converged": "", "n_iter": "", "selected": s["c"] == entry["replay"]["c"], "converged_companion": ""})
        el = entry["elastic"]
        for s in el["scores"]:
            rows.append({"feature_set": name, "model": "elastic_net", "c": s["c"], "validation_auroc": s["validation_auroc"],
                         "converged": s["converged"], "n_iter": s["n_iter"], "selected": s["c"] == el["selected_c"],
                         "converged_companion": s["c"] == el["companion_c"]})
    return rows


def metric_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, entry in analysis["feature_sets"].items():
        for model, m in entry["test"].items():
            iv = m["auroc_interval"]
            c = entry["replay"]["c"] if model == "archived_l2" else (
                entry["elastic"]["selected_c"] if model == "elastic_net_selected" else entry["elastic"]["companion_c"])
            rows.append({"feature_set": name, "model": model, "c": c, "test_auroc": m["auroc"], "test_auprc": m["auprc"],
                         "auroc_ci_low": iv["ci_low"], "auroc_ci_high": iv["ci_high"], "valid_draws": iv["valid_draws"]})
    return rows


def prediction_rows(data: Mapping[str, Any], analysis: Mapping[str, Any], clusters: np.ndarray[Any, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(data["names"]["test"]):
        row: dict[str, Any] = {"name": name, "label": int(data["labels"]["test"][i]), "block": int(clusters[i])}
        for feature, preds in analysis["predictions"].items():
            for model, p in preds.items():
                row[f"{feature}.{model}"] = float(p[i])
        rows.append(row)
    return rows


def csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    import io

    buffer = io.StringIO()
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    return buffer.getvalue()


def held_out_blocks(data: Mapping[str, Any]) -> np.ndarray[Any, Any]:
    names = data["names"]["test"]
    return np.asarray(genomic_clusters(names, np.asarray(data["sequences"]["test"])[:, None]))


# --------------------------------------------------------------------------- replay verification


def verify_replay(analysis: Mapping[str, Any], data: Mapping[str, Any], frozen: Mapping[str, str], root: Path,
                  *, auroc_tol: float = 1e-12, prediction_tol: float = 1e-9) -> dict[str, Any]:
    """Require the refit archived classifiers to equal the frozen digests, selections, validation and test numbers."""
    import json

    import pandas as pd

    selection = json.loads((root / CTCF / "ctcf_accessible_peak_overlap_selection.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(root / CTCF / "ctcf_accessible_peak_overlap_metrics.csv").set_index("method")
    archived = pd.read_csv(root / CTCF / "ctcf_accessible_peak_overlap_predictions.csv").set_index("name")
    report: dict[str, Any] = {}
    for name in FEATURE_SETS:
        replay = analysis["feature_sets"][name]["replay"]
        _require(replay["classifier_sha256"] == frozen[name], f"{name}: digest {replay['classifier_sha256']} differs from frozen {frozen[name]}")
        want = selection["classifier_selection"][name]
        _require(replay["c"] == want["c"], f"{name}: selected C {replay['c']} differs from archived {want['c']}")
        for got, ref in zip(replay["validation_scores"], want["validation_scores"], strict=True):
            _require(got["c"] == ref["c"] and abs(got["validation_auroc"] - ref["validation_auroc"]) <= auroc_tol,
                     f"{name}: validation score differs at C={ref['c']}")
        test_auroc = analysis["feature_sets"][name]["test"]["archived_l2"]["auroc"]
        _require(abs(test_auroc - float(metrics.loc[name, "auroc"])) <= auroc_tol, f"{name}: test AUROC differs from archived")
        replayed = analysis["predictions"][name]["archived_l2"]
        reference = archived.loc[data["names"]["test"], name].to_numpy(dtype=float)
        gap = float(np.max(np.abs(replayed - reference)))
        _require(gap <= prediction_tol, f"{name}: archived test predictions differ by {gap}")
        report[name] = {"digest_equal": True, "selected_c": replay["c"], "max_abs_prediction_gap": gap, "test_auroc": test_auroc}
    return report


# --------------------------------------------------------------------------- synthetic data and outputs


def synthetic_cohort(seed: int = 7, sizes: Mapping[str, int] | None = None, dims: int = 12, signal: float = 0.6) -> dict[str, Any]:
    """Small synthetic cohort with the real data layout (disjoint chromosomes, 204 nt sequences). Smoke and tests only."""
    from .controlled_edits import MotifDefinition

    sizes = sizes or {"train": 120, "validation": 50, "test": 50}
    rng = np.random.default_rng(seed)
    chroms = {"train": ["chr1", "chr2", "chr3"], "validation": ["chr18"], "test": ["chr20", "chr21"]}
    motif = MotifDefinition("TATA", pattern="TATA[AT]A")
    out: dict[str, Any] = {"names": {}, "sequences": {}, "labels": {}}
    base: dict[str, Any] = {}
    res: dict[str, Any] = {}
    for p in PARTITIONS:
        n = sizes[p]
        labels = np.asarray([i % 2 for i in range(n)])
        names = [f"{chroms[p][i % len(chroms[p])]}:{(i + 1) * 2_000_000}-{(i + 1) * 2_000_000 + 204}" for i in range(n)]
        # unique sequences per row: the random draw makes exact or reverse-complement collisions negligible
        seqs = ["".join("ACGT"[b] for b in rng.integers(0, 4, size=204)) for _ in range(n)]
        out["names"][p], out["sequences"][p], out["labels"][p] = names, seqs, labels
        res[p] = rng.normal(size=(n, dims)) + signal * labels[:, None] * (np.arange(dims) % 3 == 0)
        base[p] = baseline_features(seqs, names, motif)
    check_partitions(out["names"], out["sequences"])
    out["features"] = feature_sets(base, res)
    return out


def render_outputs(data: Mapping[str, Any], analysis: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], clusters: np.ndarray[Any, Any],
                   replay: Mapping[str, Any], draws: int, extra: Mapping[str, Any]) -> dict[str, str]:
    """Deterministic output files (name -> text). Timing and memory never appear here."""
    import json

    notes = reversal_findings(analysis, rows)
    result = {
        "recipe": {"solver": "saga", "l1_ratio": L1_RATIO, "grid_C": list(GRID), "tol": TOL, "max_iter": MAX_ITER,
                   "class_weight": "balanced", "standardized": True, "seed": SEED, "archived_l2_seed": ORIGINAL_SEED,
                   "bootstrap_draws": draws, "interval": "two-sided 95% percentile over genomic blocks of the test partition",
                   "blocks": int(np.unique(clusters).size)},
        "partitions": {p: len(data["names"][p]) for p in PARTITIONS},
        "replay": replay,
        "feature_sets": {name: {"archived_l2": {"c": e["replay"]["c"], "classifier_sha256": e["replay"]["classifier_sha256"]},
                                "elastic_net": e["elastic"]} for name, e in analysis["feature_sets"].items()},
        "observations": notes,
        **extra,
    }
    metrics = metric_rows(analysis)
    lines = ["# Package D: alternative prediction regularization", "",
             "Retrospective sensitivity analysis on the archived CTCF cohort; estimation only, no hypothesis test, no new cohort.", "",
             "## Held-out metrics", "", "| feature set | model | C | AUROC | 95% block interval | AUPRC |", "|---|---|---|---|---|---|"]
    for m in metrics:
        lines.append(f"| {m['feature_set']} | {m['model']} | {m['c']} | {m['test_auroc']:.4f} | "
                     f"[{m['auroc_ci_low']:.4f}, {m['auroc_ci_high']:.4f}] | {m['test_auprc']:.4f} |")
    lines += ["", "## Paired block intervals (AUROC difference)", "", "| contrast | model | estimate | 95% interval | valid draws |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['contrast']} | {r['model']} | {r['estimate']:.4f} | [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | {r['valid_draws']} |")
    lines += ["", "## Validation and convergence", "", "| feature set | C | validation AUROC | converged | n_iter | selected | converged companion |", "|---|---|---|---|---|---|---|"]
    for v in validation_rows(analysis):
        if v["model"] == "elastic_net":
            lines.append(f"| {v['feature_set']} | {v['c']} | {v['validation_auroc']:.6f} | {v['converged']} | {v['n_iter']} | {v['selected']} | {v['converged_companion']} |")
    lines += ["", "## Observations (as computed)", ""] + [f"- {n}" for n in notes] + [""]
    return {
        "validation_scores.csv": csv_text(validation_rows(analysis)),
        "test_metrics.csv": csv_text(metrics),
        "paired_intervals.csv": csv_text(list(rows)),
        "test_predictions.csv": csv_text(prediction_rows(data, analysis, clusters)),
        "results.json": json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        "summary.md": "\n".join(lines),
    }

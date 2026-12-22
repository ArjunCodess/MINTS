"""Post hoc diagnostics requested by the red-team review, computed from saved evidence only.

Nothing here runs a model, a tokenizer or a genome. Every input is a saved CSV or JSON under ``results/`` or
``paper/round2/``. Resampling uses NumPy PCG64 (``numpy.random.default_rng``) with the single seed ``SEED`` and
``DRAWS`` whole-cluster draws. These diagnostics are exploratory, are not corrected for multiplicity, and change no
gate, hypothesis or stopping decision.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.variant_statistics import cluster_summary

SEED = 20261222
DRAWS = 10000
ARCHIVED_SEED = 1731
LN2 = math.log(2.0)

MAPPED_SCORES = "results/mapped_variant/case_scores.csv"
MAPPED_SUMMARY = "results/mapped_variant/summary.json"
SUPPORT = "paper/round2/support.json"
CTCF_EFFECTS = "results/hardened/ctcf/interventions/confirmation_pair_effects.csv"
CTCF_DISCOVERY = "results/hardened/ctcf/interventions/discovery_inference.csv"
CTCF_FROZEN = "results/hardened/ctcf/interventions/frozen_selection.json"
CTCF_CLUSTERS = "paper/figures/intervention_sequence_clusters.csv"
INPUTS = (MAPPED_SCORES, MAPPED_SUMMARY, SUPPORT, CTCF_EFFECTS, CTCF_DISCOVERY, CTCF_FROZEN)


def _subset(scores: pd.DataFrame, label: str, mask: pd.Series, seed: int = ARCHIVED_SEED) -> dict[str, Any]:
    chosen = scores[mask]
    summary = cluster_summary(chosen.contrast.to_numpy(), chosen.cluster.to_numpy(), repetitions=DRAWS, seed=seed)
    return {"label": label, "cases": len(chosen), "clusters": summary["clusters"], "equal_cluster_mean": summary["mean"],
                "ci_low": summary["ci_low"], "ci_high": summary["ci_high"], "negative_cases": int((chosen.contrast < 0).sum())}


def cluster_robust_ols(y: np.ndarray, x: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """OLS with CR1 cluster-robust covariance; p-values from a t distribution with G - 1 degrees of freedom."""
    n, k = x.shape
    if np.linalg.matrix_rank(x) != k:
        raise ValueError("Design matrix is rank deficient")
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    resid = y - x @ beta
    labels = np.unique(groups)
    meat = np.zeros((k, k))
    for g in labels:
        score = x[groups == g].T @ resid[groups == g]
        meat += np.outer(score, score)
    g_count = len(labels)
    cov = bread @ meat @ bread * (g_count / (g_count - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(cov))
    t_stat = beta / se
    p_value = 2 * stats.t.sf(np.abs(t_stat), df=g_count - 1)
    return {"coefficients": beta.tolist(), "standard_errors": se.tolist(), "t": t_stat.tolist(), "p": p_value.tolist(),
                "observations": int(n), "clusters": int(g_count)}


def mapped_diagnostics(scores: pd.DataFrame, summary: dict[str, Any]) -> dict[str, Any]:
    primary = cluster_summary(scores.contrast.to_numpy(), scores.cluster.to_numpy(), repetitions=DRAWS, seed=ARCHIVED_SEED)
    for key in ("mean", "ci_low", "ci_high"):
        if not math.isclose(primary[key], summary["primary"][key], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Mapped primary estimate is not reproduced from the saved case scores")
    asym = scores.sham_token_change - scores.alternate_token_change
    order = scores.contrast.sort_values().index
    top5 = order[:5]
    rest = scores.drop(index=top5)
    subsets = [
        _subset(scores, "All matched cases", pd.Series(True, index=scores.index)),
        _subset(scores, "Edit-token width matched", scores.edit_width_matched),
        _subset(scores, "Edit-token width not matched", ~scores.edit_width_matched),
        _subset(scores, "Complete boundary stable", scores.full_boundary_stable),
        _subset(scores, "Boundary not stable", ~scores.full_boundary_stable),
        _subset(scores, "Query index shift", scores.query_index_shift),
        _subset(scores, "No query index shift", ~scores.query_index_shift),
        _subset(scores, "Sham changes more tokens than variant", asym > 0),
        _subset(scores, "Sham changes no more tokens than variant", asym <= 0),
        _subset(scores, "Five most negative cases removed", scores.index.isin(rest.index)),
    ]
    width_check = next(item for item in subsets if item["label"] == "Edit-token width matched")
    for key, saved in (("equal_cluster_mean", "mean"), ("ci_low", "ci_low"), ("ci_high", "ci_high")):
        if not math.isclose(width_check[key], summary["width_matched"][saved], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Width-matched subset differs from the saved summary")
    total = float(scores.contrast.sum())
    concentration = {
        "cases": len(scores), "negative_cases": int((scores.contrast < 0).sum()),
        "case_mean": float(scores.contrast.mean()), "case_median": float(scores.contrast.median()),
        "most_negative_five_sum": float(scores.contrast.loc[top5].sum()), "total_sum": total,
        "most_negative_five_share": float(scores.contrast.loc[top5].sum() / total),
        "max_abs_contrast": float(scores.contrast.abs().max()), "p95_abs_contrast": float(scores.contrast.abs().quantile(0.95)),
        "sham_more_tokens_cases": int((asym > 0).sum()), "sham_fewer_tokens_cases": int((asym < 0).sum()),
    }
    design = np.column_stack([
        np.ones(len(scores)), asym.to_numpy(float), scores.query_index_shift.to_numpy(float),
        scores.edit_width_matched.to_numpy(float), scores.full_boundary_stable.to_numpy(float),
        (scores.reference_tokens - scores.reference_tokens.mean()).to_numpy(float),
    ])
    names = ["intercept", "sham minus variant token change", "query index shift", "edit width matched",
             "complete boundary stable", "reference tokens (centered)"]
    regression = cluster_robust_ols(scores.contrast.to_numpy(float), design, scores.cluster.to_numpy())
    regression["names"] = names
    sizes = scores.groupby("cluster").size().to_numpy()
    inflation = {
        "cluster_sizes": {str(k): int(v) for k, v in pd.Series(sizes).value_counts().sort_index().items()},
        "cases": int(sizes.sum()), "sum_squared_cluster_sizes": int((sizes ** 2).sum()),
        "maximum_variance_inflation": float((sizes ** 2).sum() / sizes.sum()),
        "maximum_se_inflation": float(math.sqrt((sizes ** 2).sum() / sizes.sum())),
        "reading": "Largest factor by which treating the 61 cases as independent can understate the variance of their mean "
                "under any common within-cluster correlation (rho = 1) for equal-variance cases.",
    }
    mean = float(scores.contrast.mean())
    bounds = {}
    for population, total_scenarios in (("correspondence_eligible", summary["correspondence_eligible"]), ("full_screen", summary["selected"])):
        entry: dict[str, Any] = {"total": int(total_scenarios), "observed": len(scores)}
        for cap_name, cap in (("maximum_observed_abs_contrast", concentration["max_abs_contrast"]),
                              ("p95_observed_abs_contrast", concentration["p95_abs_contrast"]), ("ln2", LN2)):
            missing = total_scenarios - len(scores)
            entry[cap_name] = {"cap": cap, "lower": (len(scores) * mean - missing * cap) / total_scenarios,
                                   "upper": (len(scores) * mean + missing * cap) / total_scenarios,
                                   "tipping_missing_mean": -len(scores) * mean / missing,
                                   "tipping_inside_cap": bool(abs(-len(scores) * mean / missing) <= cap)}
        bounds[population] = entry
    return {"primary_check": {"mean": primary["mean"], "ci_low": primary["ci_low"], "ci_high": primary["ci_high"], "seed": ARCHIVED_SEED},
                "subsets": subsets, "concentration": concentration, "regression": regression, "cluster_size_inflation": inflation,
                "data_anchored_bounds": bounds, "case_weighted_mean": mean}


def support_interval(support: dict[str, Any], scores: pd.DataFrame) -> dict[str, Any]:
    retained_cells = [(cohort, opp, cell) for cohort, cells in support["strata"].items()
                      for opp, cell in cells.items() if cell["status"] == "retained"]
    total_retained = sum(cell["eligible"] for _, _, cell in retained_cells)
    expected = {f"{cohort}|{opp}": cell["eligible"] / (cell["matched"] * total_retained) for cohort, opp, cell in retained_cells}
    weights = {row["variant_id"]: row["weight"] for row in support["weights"]}
    stratum_of = {}
    for variant, weight in weights.items():
        hits = [name for name, value in expected.items() if math.isclose(weight, value, rel_tol=1e-9)]
        if len(hits) != 1:
            raise ValueError("Cannot assign a unique retained stratum to a weighted case")
        stratum_of[variant] = hits[0]
    names = sorted(expected)
    eligible = {f"{c}|{o}": cell["eligible"] for c, o, cell in retained_cells}
    chosen = scores[scores.variant_id.isin(weights)].copy()
    chosen["stratum"] = chosen.variant_id.map(stratum_of)
    if len(chosen) != support["audit_gates"]["retained_matched"]:
        raise ValueError("Retained matched case count differs from the support report")
    clusters = np.sort(chosen.cluster.unique())
    sums = np.zeros((len(clusters), len(names)))
    counts = np.zeros((len(clusters), len(names)))
    for i, cluster in enumerate(clusters):
        part = chosen[chosen.cluster == cluster]
        for j, name in enumerate(names):
            values = part.contrast[part.stratum == name]
            sums[i, j], counts[i, j] = values.sum(), len(values)
    size = np.array([eligible[n] for n in names], dtype=float)

    def estimate(s: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        present = c > 0
        means = np.divide(s, c, out=np.zeros_like(s), where=present)
        standardized = (means * size * present).sum(axis=-1) / (size * present).sum(axis=-1)
        unweighted = s.sum(axis=-1) / c.sum(axis=-1)
        return standardized, unweighted

    point_std, point_unw = estimate(sums.sum(axis=0), counts.sum(axis=0))
    if not math.isclose(float(point_std), support["estimands"]["standardized_mean"], abs_tol=1e-12) or \
            not math.isclose(float(point_unw), support["estimands"]["retained_matched_case_mean"], abs_tol=1e-12):
        raise ValueError("Standardized and unweighted means are not reproduced from the saved support report")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(clusters), (DRAWS, len(clusters)))
    std_draws, unw_draws = estimate(sums[idx].sum(axis=1), counts[idx].sum(axis=1))
    diff = std_draws - unw_draws
    empty = int((counts[idx].sum(axis=1) == 0).any(axis=1).sum())
    q = lambda a: [float(v) for v in np.quantile(a, [0.025, 0.975])]
    return {
        "method": "Whole-cluster percentile bootstrap of the 59 clusters holding the 60 retained matched cases; strata sizes N_h are held "
               "fixed; a stratum with no resampled case is dropped and the remaining weights are renormalized.",
        "standardized_mean": float(point_std), "standardized_interval": q(std_draws),
        "unweighted_mean": float(point_unw), "unweighted_interval": q(unw_draws),
        "difference": float(point_std - point_unw), "difference_interval": q(diff),
        "draws": DRAWS, "seed": SEED, "clusters": len(clusters), "draws_with_an_empty_stratum": empty,
    }


def ctcf_diagnostics(effects: pd.DataFrame, discovery: pd.DataFrame, memberships: pd.DataFrame,
                     frozen: dict[str, Any]) -> dict[str, Any]:
    primary = effects[(effects.scheme == "edit") & (effects.direction == "denoise")]
    pivot = primary.pivot(index=["sequence_id", "candidate_index"], columns="role",
                          values=["absolute_effect", "clean_minus_corrupted"])
    per_edit = pd.DataFrame({
        "motif_effect": pivot[("absolute_effect", "motif")], "sham_effect": pivot[("absolute_effect", "sham")],
        "motif_gap": pivot[("clean_minus_corrupted", "motif")], "sham_gap": pivot[("clean_minus_corrupted", "sham")],
    })
    seq = per_edit.groupby(level="sequence_id").mean()
    seq["contrast"] = seq.motif_effect - seq.sham_effect
    seq["gap_difference"] = seq.motif_gap - seq.sham_gap
    seq = seq.join(memberships[memberships.motif == "CTCF"].set_index("sequence_id").cluster)
    if seq.cluster.isna().any():
        raise ValueError("A confirmation sequence has no saved block")
    n = len(seq)
    positives = int((seq.contrast > 0).sum())
    mean_contrast = float(seq.contrast.mean())
    ratio = lambda frame: frame.contrast.mean() / frame.gap_difference.mean()
    labels = np.sort(seq.cluster.unique())
    groups = [seq[seq.cluster == c] for c in labels]
    rng = np.random.default_rng(SEED)
    draws = np.empty(DRAWS)
    share_draws = np.empty(DRAWS)
    for i in range(DRAWS):
        pick = rng.integers(0, len(labels), len(labels))
        sample = pd.concat([groups[j] for j in pick])
        draws[i] = ratio(sample)
        share_draws[i] = sample.motif_effect.mean() / sample.motif_gap.mean()
    design = np.column_stack([np.ones(n), seq.gap_difference.to_numpy(float)])
    regression = cluster_robust_ols(seq.contrast.to_numpy(float), design, seq.cluster.to_numpy())
    regression["names"] = ["intercept", "clean-minus-corrupted gap difference (motif minus sham)"]
    head = f"{frozen['layer']}/{frozen['head']}" if {"layer", "head"} <= set(frozen) else None
    selected = discovery[(discovery["layer"] == frozen["layer"]) & (discovery["head"] == frozen["head"])].iloc[0]
    rank = int((discovery["mean"] > selected["mean"]).sum()) + 1
    return {
        "sequences": int(n), "blocks": len(labels), "selected_head": head,
        "sequence_weighted_contrast": mean_contrast, "sequences_with_positive_contrast": positives,
        "exact_sign_test_p": float(stats.binomtest(positives, n, 0.5).pvalue),
        "sign_test_note": "Sequence-level exact binomial test; it ignores the 45 blocks and is descriptive only.",
        "contrast_median": float(seq.contrast.median()), "contrast_trimmed_mean_10pct": float(stats.trim_mean(seq.contrast, 0.1)),
        "mean_motif_effect": float(seq.motif_effect.mean()), "mean_motif_gap": float(seq.motif_gap.mean()),
        "mean_sham_effect": float(seq.sham_effect.mean()), "mean_sham_gap": float(seq.sham_gap.mean()),
        "motif_effect_over_motif_gap": float(seq.motif_effect.mean() / seq.motif_gap.mean()),
        "motif_effect_over_motif_gap_interval": [float(v) for v in np.quantile(share_draws, [0.025, 0.975])],
        "gap_difference_mean": float(seq.gap_difference.mean()),
        "contrast_over_gap_difference": float(ratio(seq)),
        "contrast_over_gap_difference_interval": [float(v) for v in np.quantile(draws, [0.025, 0.975])],
        "gap_ratio_motif_to_sham": float(seq.motif_gap.mean() / seq.sham_gap.mean()),
        "correlation_motif_effect_with_motif_gap": float(np.corrcoef(seq.motif_effect, seq.motif_gap)[0, 1]),
        "correlation_contrast_with_gap_difference": float(np.corrcoef(seq.contrast, seq.gap_difference)[0, 1]),
        "regression_on_gap_difference": regression,
        "discovery": {"heads": len(discovery), "selected_mean": float(selected["mean"]), "selected_raw_p": float(selected["p"]),
                       "selected_holm_p": float(selected["holm_p"]), "selected_max_stat_p": float(selected["max_stat_p"]),
                       "selected_rank_by_mean": rank, "heads_holm_below_005": int((discovery.holm_p < 0.05).sum()),
                       "heads_max_stat_below_005": int((discovery.max_stat_p < 0.05).sum()),
                       "heads_raw_p_below_005": int((discovery.p < 0.05).sum())},
        "resampling": {"seed": SEED, "draws": DRAWS, "unit": "saved genomic blocks (identity-aware clusters)"},
    }


def compute(root: Path, memberships: pd.DataFrame | None = None) -> dict[str, Any]:
    scores = pd.read_csv(root / MAPPED_SCORES)
    summary = json.loads((root / MAPPED_SUMMARY).read_text(encoding="utf-8"))
    support = json.loads((root / SUPPORT).read_text(encoding="utf-8"))
    effects = pd.read_csv(root / CTCF_EFFECTS)
    discovery = pd.read_csv(root / CTCF_DISCOVERY)
    if memberships is None:
        memberships = pd.read_csv(root / CTCF_CLUSTERS)
    frozen = json.loads((root / CTCF_FROZEN).read_text(encoding="utf-8"))
    return {
        "scope": "Post hoc, exploratory diagnostics computed from saved evidence; no model, tokenizer or genome run; "
              "no gate, hypothesis or stopping decision changed; not corrected for multiplicity.",
        "command": "python tools/build_paper_artifacts.py", "seed": SEED, "archived_seed": ARCHIVED_SEED, "draws": DRAWS,
        "rng": "numpy.random.default_rng (PCG64); subset intervals reuse the archived mapped seed, new bootstraps use seed",
        "mapped": mapped_diagnostics(scores, summary), "support": support_interval(support, scores),
        "ctcf": ctcf_diagnostics(effects, discovery, memberships, frozen),
    }


def _f(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace("-", "$-$") if value < 0 else f"{value:.{digits}f}"


def _interval(low: float, high: float, digits: int = 4) -> str:
    return f"[{_f(low, digits)}, {_f(high, digits)}]"


def _table(headers: list[str], rows: list[list[str]], align: str) -> str:
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def render_supplement(report: dict[str, Any], historical: dict[str, Any]) -> str:
    """LaTeX insert for the supplement. Every number is read from ``report`` or ``historical``."""
    mapped, support, ctcf = report["mapped"], report["support"], report["ctcf"]
    res = historical["results"]
    out = [r"% Generated by tools/build_paper_artifacts.py (src/reviewer_diagnostics.py) from saved evidence."]
    out.append(
        r"These diagnostics were added after a skeptical internal review of the manuscript (\path{docs/redteam_review.md}). They are post hoc "
        r"and descriptive, read only saved files, run no model, tokenizer or genome, and change no gate, hypothesis, membership or stopping decision. "
        r"Intervals are whole-cluster percentile bootstraps with " + f"{report['draws']:,}".replace(",", "{,}") +
        f" draws: subset intervals reuse the archived mapped seed {report['archived_seed']}, and the new support-audit and CTCF resamples use seed "
        f"{report['seed']} (NumPy PCG64). Nothing is corrected for multiplicity or selection."
    )
    # --- historical correspondence prevalence
    rows = []
    for key, label in (("promoter_tata_heldout_pairs", "TATA, held-out pairs"), ("promoter_tata_all_pairs", "TATA, all saved pairs"),
                       ("splice_donor_all_pairs", "Splice donor, all saved pairs")):
        r = res[key]
        rows.append([label, f"{r['pairs']:,}".replace(",", "{,}"), f"{r['shape_compatible']:,}".replace(",", "{,}"),
                     f"{r['interval_mismatch_any_index']:,}".replace(",", "{,}"),
                     f"{100 * r['interval_mismatch_any_index'] / r['shape_compatible']:.1f}\\%",
                     f"{r['strict_equal_intervals']:,}".replace(",", "{,}")])
    out.append(r"\subsection*{Prevalence of equal-index correspondence violations}")
    out.append(
        r"The pinned DNABERT-2 tokenizer (revision \path{" + historical["tokenizer_revision"] + r"}) was applied to every saved historical clean/corrupted pair "
        r"by \path{tools/count_historical_correspondence.py}; there is no model inference and no randomness, and the saved result is "
        r"\path{paper/figures/historical_correspondence.json}. Every saved pair has equal token counts, so tensor shapes never reveal the problem. "
        r"A pair violates equal-index correspondence when the nucleotide interval differs at some token index (the count at the edit tokens is identical here). "
        r"The held-out row reproduces the six of ten reported in the main text. These are pairs from the withdrawn historical constructions, not a "
        r"sample of genomic positions, and no patching result is recomputed, so they do not show that a scientific conclusion changes."
    )
    out.append(r"\begin{table}[h]\centering\small\caption{Equal-index correspondence over saved historical pairs.}" + "\n" +
               _table(["Pair set", "Pairs", "Equal token count", "Interval differs", "Share", "Strictly equal"], rows, "lrrrrr") + r"\end{table}")
    # --- mapped contrast subsets
    out.append(r"\subsection*{Mapped contrast: subsets, concentration and token-change asymmetry}")
    rows = [[s["label"], str(s["cases"]), str(s["clusters"]), _f(s["equal_cluster_mean"], 6),
             _interval(s["ci_low"], s["ci_high"], 6), f"{s['negative_cases']}/{s['cases']}"] for s in mapped["subsets"]]
    c = mapped["concentration"]
    out.append(r"\begin{table}[h]\centering\small\setlength{\tabcolsep}{4pt}\caption{Equal-cluster mean of the variant-minus-sham contrast (nats) in post hoc subsets, "
               r"with 95\% cluster-bootstrap intervals. Subsets overlap and were defined after inspection.}" + "\n" +
               _table(["Subset", "Cases", "Clusters", "Mean", "95\\% interval", "Negative"], rows, "lrrrrr") + r"\end{table}")
    out.append(
        f"Of the {c['cases']} contrasts, {c['negative_cases']} are negative, the case median is {_f(c['case_median'], 6)} against a mean of "
        f"{_f(c['case_mean'], 6)}, and the five most negative cases carry {100 * c['most_negative_five_share']:.0f}\\% of the total sum. "
        f"Removing them leaves a negative interval. The largest absolute contrast is {_f(c['max_abs_contrast'], 4)}. "
        f"The sham changes more tokens than the variant in {c['sham_more_tokens_cases']} cases and fewer in {c['sham_fewer_tokens_cases']}. "
        "The edit-token-width-matched subset, whose interval includes zero, is the cleanest control for token asymmetry but has only "
        f"{next(s for s in mapped['subsets'] if s['label'] == 'Edit-token width matched')['cases']} cases; its point estimate is also negative."
    )
    reg = mapped["regression"]
    rows = [[n, _f(b, 5), _f(se, 5), _f(p, 3)] for n, b, se, p in zip(reg["names"], reg["coefficients"], reg["standard_errors"], reg["p"], strict=True)]
    out.append(r"\begin{table}[h]\centering\small\caption{Ordinary least squares of the case contrast (nats) with cluster-robust (CR1) standard errors; "
               f"{reg['observations']} cases, {reg['clusters']} clusters, $p$ from a $t$ distribution with {reg['clusters'] - 1} degrees of freedom. "
               r"Descriptive and uncorrected; predictors are strongly related to the matching rules.}" + "\n" +
               _table(["Term", "Coefficient", "SE", "$p$"], rows, "lrrr") + r"\end{table}")
    infl = mapped["cluster_size_inflation"]
    out.append(
        f"Cluster sizes are 59 singletons and one pair, so the sum of squared cluster sizes is {infl['sum_squared_cluster_sizes']} for {infl['cases']} cases. "
        f"Treating the cases as independent can therefore understate the variance of their mean by at most a factor {infl['maximum_variance_inflation']:.3f} "
        f"(standard error by {infl['maximum_se_inflation']:.3f}) for any within-cluster correlation, assuming equal case variances. "
        "This archive-specific bound is why clustering is not what limits the mapped result."
    )
    b = mapped["data_anchored_bounds"]
    rows = []
    for population, label in (("correspondence_eligible", "433 eligible"), ("full_screen", "12{,}288 screened")):
        for cap, name in (("maximum_observed_abs_contrast", "largest observed $|$contrast$|$"), ("p95_observed_abs_contrast", "95th percentile of $|$contrast$|$"), ("ln2", r"$\ln 2$ (main text)")):
            e = b[population][cap]
            rows.append([label, name, _f(e["cap"], 4), _interval(e["lower"], e["upper"], 4), _f(e["tipping_missing_mean"], 6)])
    out.append(r"\begin{table}[h]\centering\small\caption{Hypothetical case-weighted bounds when each unobserved paired difference is assumed to lie "
               r"in $[-m,m]$. The caps below $\ln 2$ are assumptions anchored to the observed contrasts, not guarantees.}" + "\n" +
               _table(["Population", "Cap $m$", "$m$", "Bounds (nats)", "Tipping mean"], rows, "llrrr") + r"\end{table}")
    out.append(
        "Even with the cap set to the largest observed absolute contrast, the bounds straddle zero, because only 61 of 433 eligible scenarios "
        "have a defined endpoint. The tipping mean needed in the unobserved scenarios to erase the sign is the same for every cap and is smaller than each cap."
    )
    # --- support interval
    out.append(r"\subsection*{Support audit with an interval}")
    out.append(
        f"A whole-cluster percentile bootstrap of the {support['clusters']} clusters that hold the 60 retained matched cases, with the retained-stratum sizes held fixed, gives "
        f"{_f(support['standardized_mean'], 6)} {_interval(support['standardized_interval'][0], support['standardized_interval'][1], digits=6)} for the overlap-standardized mean and "
        f"{_f(support['unweighted_mean'], 6)} {_interval(support['unweighted_interval'][0], support['unweighted_interval'][1], digits=6)} for the unweighted mean of the same cases. "
        f"Their difference, {_f(support['difference'], 6)}, has interval {_interval(support['difference_interval'][0], support['difference_interval'][1], digits=6)}, which includes zero, so the reweighting does not "
        f"change the result beyond noise. In {support['draws_with_an_empty_stratum']} of {support['draws']:,} draws a stratum was empty and the remaining weights were renormalized. "
        "The interval conditions on the archive and the fixed stratum sizes and still says nothing about the 372 unmatched scenarios."
    )
    # --- CTCF
    out.append(r"\subsection*{CTCF patching: effect scale and head selection}")
    d = ctcf["discovery"]
    reg2 = ctcf["regression_on_gap_difference"]
    rows = [
        ["Motif-minus-sham effect, sequence-weighted (64 sequences, 45 blocks)", _f(ctcf["sequence_weighted_contrast"], 4)],
        ["Sequences with a positive contrast; exact sign-test $p$ (ignores blocks)", f"{ctcf['sequences_with_positive_contrast']}/{ctcf['sequences']}; {_f(ctcf['exact_sign_test_p'], 4)}"],
        ["Median and 10\\% trimmed mean of the contrast", f"{_f(ctcf['contrast_median'], 4)}; {_f(ctcf['contrast_trimmed_mean_10pct'], 4)}"],
        ["Mean motif patch effect / mean motif clean-minus-corrupted gap", f"{_f(ctcf['mean_motif_effect'], 4)} / {_f(ctcf['mean_motif_gap'], 4)} = {_f(ctcf['motif_effect_over_motif_gap'], 3)}"],
        ["Block-bootstrap 95\\% interval of that ratio", _interval(ctcf["motif_effect_over_motif_gap_interval"][0], ctcf["motif_effect_over_motif_gap_interval"][1], digits=3)],
        ["Mean sham patch effect / mean sham gap", f"{_f(ctcf['mean_sham_effect'], 4)} / {_f(ctcf['mean_sham_gap'], 4)}"],
        ["Motif-to-sham ratio of corruption gaps", _f(ctcf["gap_ratio_motif_to_sham"], 2)],
        ["Contrast / gap difference (ratio of means); block 95\\% interval", f"{_f(ctcf['contrast_over_gap_difference'], 3)}; {_interval(ctcf['contrast_over_gap_difference_interval'][0], ctcf['contrast_over_gap_difference_interval'][1], digits=3)}"],
        ["Correlation of motif effect with motif gap; of contrast with gap difference", f"{_f(ctcf['correlation_motif_effect_with_motif_gap'], 3)}; {_f(ctcf['correlation_contrast_with_gap_difference'], 3)}"],
        ["Regression of contrast on gap difference: intercept (SE; $p$)", f"{_f(reg2['coefficients'][0], 4)} ({_f(reg2['standard_errors'][0], 4)}; {_f(reg2['p'][0], 3)})"],
        ["Regression of contrast on gap difference: slope (SE; $p$)", f"{_f(reg2['coefficients'][1], 4)} ({_f(reg2['standard_errors'][1], 4)}; {_f(reg2['p'][1], 3)})"],
    ]
    out.append(r"\begin{table}[h]\centering\small\caption{Scale of the CTCF held-out patch effect (primary scheme: edit, denoise). Effects and gaps are in "
               r"decision-score units, averaged within sequence first. The regression uses block-robust (CR1) standard errors.}" + "\n" +
               _table(["Quantity", "Value"], rows, "p{.68\\linewidth}r") + r"\end{table}")
    out.append(
        f"The motif patch recovers about {100 * ctcf['motif_effect_over_motif_gap']:.1f}\\% of the mean clean-minus-corrupted gap, while motif corruption opens "
        f"a gap {ctcf['gap_ratio_motif_to_sham']:.1f} times that of the sham. The contrast is not proportional to the gap difference here "
        "(the slope is small and imprecise and the intercept stays positive), but the study did not match corruption magnitude, so an unspecific "
        "dependence on corruption size cannot be excluded. On the 12 discovery sequences the selected head " + f"{ctcf['selected_head']} had the largest mean ({_f(d['selected_mean'], 4)}, "
        f"rank {d['selected_rank_by_mean']} of {d['heads']}) but raw $p={_f(d['selected_raw_p'], 4)}$, Holm $p={_f(d['selected_holm_p'], 4)}$ and "
        f"maximum-statistic $p={_f(d['selected_max_stat_p'], 4)}$; {d['heads_raw_p_below_005']} heads have raw $p<0.05$ against about 7 expected by chance, "
        f"and {d['heads_holm_below_005']} survive Holm or maximum-statistic correction. The held-out test of the single frozen head is valid for that head, "
        "but nothing here shows the head is special, because held-out effects of the other 143 heads were not computed."
    )
    return "\n\n".join(out) + "\n"

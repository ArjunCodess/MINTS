"""Run or verify the single frozen X2 severity-matching analysis."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import round3_heads as rh
from src import severity_matched as sm

OUT = ROOT / "paper/severity"
RECEIPTS = OUT / "receipts"
INPUT_DIR = ROOT / "paper/round3/heads"
INTERVENTIONS = "results/hardened/ctcf/interventions"
JASPAR = "data/20260412145746_JASPAR2026_individual_matrices_2313119_jaspar/MA0139.1.jaspar"
PIN = "350cb233e2249f19d6c6aa80f915db29407082f9978167bfbec3a4b903d0baed"
SOURCES = ("src/severity_matched.py", "tools/run_severity_matched.py")
OUTPUTS = {"candidates.csv", "matches.csv", "matched_patch_scores.csv", "head_effects.csv",
           "regression.csv", "results.json", "report.md", "run_metadata.json"}
HEADS = rh.head_grid()
SELECTED = HEADS.index(rh.SELECTED_HEAD)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def digest(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix != ".npz":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def load_design() -> tuple[dict[str, Any], str]:
    rh.require(digest(OUT / "design.json") == PIN, "working design digest differs from pin")
    design = json.loads((OUT / "design.json").read_text(encoding="utf-8"))
    freeze = git("log", "--diff-filter=A", "--format=%H", "--", "paper/severity/design.json")
    rh.require(git("show", "-s", "--format=%B", freeze) == "freeze severity matched design", "unexpected freeze commit message")
    rh.require(git("diff-tree", "--no-commit-id", "--name-only", "-r", freeze) == "paper/severity/design.json",
               "freeze commit must contain only the design")
    committed = subprocess.check_output(["git", "show", f"{freeze}:paper/severity/design.json"], cwd=ROOT)
    rh.require(hashlib.sha256(committed.replace(b"\r\n", b"\n")).hexdigest() == PIN, "committed design digest differs")
    subprocess.run(["git", "merge-base", "--is-ancestor", design["base_commit"], freeze], cwd=ROOT, check=True)
    return design, freeze


def log(message: str) -> None:
    print(message, flush=True)


def write(path: Path, content: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def load_archive(confirmation: rh.ConfirmationSet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edits = {(pair["motif"]["sequence_id"], pair["candidate_index"]): index for index, pair in enumerate(confirmation.pairs)}
    head_slots = {head: i for i, head in enumerate(HEADS)}
    shape = (len(edits), 2)
    clean, corrupted = np.full(shape, np.nan), np.full(shape, np.nan)
    effects = np.full((len(HEADS), *shape), np.nan)
    for name in ("edit_baselines.csv", "edit_scores.csv"):
        with (INPUT_DIR / name).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                edit = edits[(row["sequence_id"], int(row["candidate_index"]))]
                role = rh.ROLES.index(row["role"])
                if name == "edit_baselines.csv":
                    rh.require(np.isnan(clean[edit, role]), "duplicate archived baseline")
                    clean[edit, role] = float(row["clean_score"])
                    corrupted[edit, role] = float(row["corrupted_score"])
                else:
                    slot = head_slots[(int(row["layer"]), int(row["head"]))]
                    rh.require(np.isnan(effects[slot, edit, role]), "duplicate archived head score")
                    effects[slot, edit, role] = float(row["patched_score"]) - corrupted[edit, role]
    rh.require(bool(np.isfinite(clean).all() and np.isfinite(corrupted).all() and np.isfinite(effects).all()),
               "incomplete or nonfinite archived grid")
    return clean, corrupted, effects


def experiment(design: dict[str, Any], state: dict[str, Any]) -> dict[str, str]:
    import torch
    from threadpoolctl import threadpool_limits

    from src.assay_alignment import intervention_positions
    from src.config import DEFAULT_CONFIG
    from src.controlled_edits import MotifDefinition
    from src.modeling import encode_sequences, load_hooked_encoder
    from src.motif_scoring import load_jaspar_ctcf_motif, motif_pssm

    state["stage"] = "load"
    log("Loading frozen cohort, readout and cached model")
    frozen = json.loads((ROOT / "paper/round3/design.json").read_text(encoding="utf-8"))
    scorer_data = frozen["scorer_reconstruction"]
    confirmation = rh.load_confirmation(ROOT)
    rh.require((confirmation.n_edits, confirmation.n_sequences, len(set(confirmation.block_codes))) == (135, 64, 45),
               "confirmation membership counts differ")
    selection = json.loads((ROOT / INTERVENTIONS / "frozen_selection.json").read_text(encoding="utf-8"))
    rh.require((selection["layer"], selection["head"]) == rh.SELECTED_HEAD, "archived selected head differs")
    with threadpool_limits(limits=1):
        readout = rh.load_archived_readout(ROOT, grid=scorer_data["grid"], seed=scorer_data["seed"])
    rh.require(readout.digest == scorer_data["classifier_sha256"] == selection["scorer_sha256"], "readout digest differs")
    clean, corrupted, original_effects = load_archive(confirmation)
    original_gaps = clean - corrupted
    version_expected = design["inputs"]["torch_version"]
    rh.require(torch.__version__ == version_expected, f"expected frozen torch {version_expected}")
    torch.set_num_threads(design["inputs"]["cpu_threads"])
    torch.set_num_interop_threads(1)
    config = replace(DEFAULT_CONFIG.model, revision=design["inputs"]["model_revision"], device="cpu", local_files_only=True)
    bundle = load_hooked_encoder(config)
    bundle.hf_model.eval()
    ops = rh.encoder_ops_from_bundle(torch, bundle, DEFAULT_CONFIG.data.probe_layer)
    motif = MotifDefinition("CTCF", pssm=motif_pssm(load_jaspar_ctcf_motif(path=ROOT / JASPAR)))

    def prefix(sequence: str) -> rh.PrefixCache:
        ids = encode_sequences(bundle.tokenizer, sequence, bundle.device)["input_ids"]
        return rh.prefix_cache(torch, ops, ids)

    def scores(pooled: Any) -> np.ndarray:
        result = np.asarray(readout.model.decision_function(pooled.detach().cpu().numpy()))
        rh.require(bool(np.isfinite(result).all()), "nonfinite decision score")
        return result

    def patched(clean_cache: rh.PrefixCache, corrupt_cache: rh.PrefixCache, layer: int,
                heads: list[int], positions: list[int]) -> np.ndarray:
        return scores(rh.patched_pooled(torch, ops, corrupt_cache, clean_cache, layer, heads, positions))

    state["stage"] = "candidate_scoring"
    log("Scoring unpatched shams and checking archived replay")
    matched_indices: list[int] = []
    best_shams: list[sm.Sham] = []
    best_gaps: list[float] = []
    candidates_csv: list[list[Any]] = []
    matches_csv: list[list[Any]] = []
    candidate_counts: list[int] = []
    replay = {"clean": 0.0, "corrupted": 0.0, "patched_effect_first_edit": 0.0}
    state["replay_max_abs"] = replay
    caliper = design["matching"]["caliper"]
    clean_by_sequence: dict[str, rh.PrefixCache] = {}
    unpatched_scores: dict[str, float] = {}
    with torch.inference_mode():
        for edit, pair in enumerate(confirmation.pairs):
            record = pair["motif"]
            name, candidate = record["sequence_id"], pair["candidate_index"]
            sequence = record["clean_sequence"]
            if sequence not in clean_by_sequence:
                clean_by_sequence[sequence] = prefix(sequence)
            clean_cache = clean_by_sequence[sequence]
            clean_score = float(scores(clean_cache.pooled[None, :])[0])
            replay["clean"] = max(replay["clean"], float(np.abs(clean_score - clean[edit]).max()))
            for role_index, role in enumerate(rh.ROLES):
                cache = prefix(pair[role]["corrupted_sequence"])
                score = float(scores(cache.pooled[None, :])[0])
                unpatched_scores[pair[role]["corrupted_sequence"]] = score
                replay["corrupted"] = max(replay["corrupted"], abs(score - corrupted[edit, role_index]))
                if edit == 0:
                    layer, head = rh.SELECTED_HEAD
                    offsets = pair[f"{role}_alignment"]["clean_offsets"]
                    positions = intervention_positions(offsets, (pair[role]["start"], pair[role]["end"]))
                    head_scores = patched(clean_cache, cache, layer, list(range(12)), positions)
                    discrepancy = abs(head_scores[head] - score - original_effects[SELECTED, edit, role_index])
                    replay["patched_effect_first_edit"] = max(replay["patched_effect_first_edit"], float(discrepancy))
            rh.require(max(replay.values()) <= 0.0002, f"Round 3 score replay differs: {replay}")
            candidates = sm.sham_candidates(pair, motif, bundle.tokenizer)
            gaps = [float(original_gaps[edit, 1])]
            for sham in candidates[1:]:
                if sham.sequence not in unpatched_scores:
                    unpatched_scores[sham.sequence] = float(scores(prefix(sham.sequence).pooled[None, :])[0])
                gaps.append(float(clean[edit, 0]) - unpatched_scores[sham.sequence])
            motif_gap = float(original_gaps[edit, 0])
            best, distance = sm.nearest_sham(candidates, np.asarray(gaps), motif_gap, record["start"])
            accepted = distance <= caliper
            if accepted:
                matched_indices.append(edit)
                best_shams.append(candidates[best])
                best_gaps.append(gaps[best])
            candidate_counts.append(len(candidates))
            for index, (sham, gap) in enumerate(zip(candidates, gaps, strict=True)):
                candidates_csv.append([name, candidate, sham.start, sham.original,
                                       hashlib.sha256(sham.sequence.encode()).hexdigest(), gap, abs(gap),
                                       abs(abs(motif_gap) - abs(gap)), index == best, index == best and accepted])
            chosen = candidates[best]
            matches_csv.append([name, candidate, int(confirmation.block_codes[confirmation.edit_sequence[edit]]),
                                len(candidates), motif_gap, original_gaps[edit, 1], gaps[best], distance,
                                chosen.start, chosen.original, accepted])
            if (edit + 1) % 15 == 0:
                log(f"Scored candidates for {edit + 1}/{confirmation.n_edits} edits")

    state["stage"] = "matched_head_grid"
    log(f"Locked {len(matched_indices)} within-caliper matches. Patching {sum(not s.original for s in best_shams)} new shams")
    indices = np.asarray(matched_indices, dtype=int)
    matched_effects = original_effects[:, indices, :].copy()
    matched_gaps = original_gaps[indices].copy()
    matched_gaps[:, 1] = best_gaps
    score_rows: list[list[Any]] = []
    with torch.inference_mode():
        for slot, (edit, sham) in enumerate(zip(indices, best_shams, strict=True)):
            if sham.original:
                continue
            pair = confirmation.pairs[edit]
            record = pair["motif"]
            clean_cache = clean_by_sequence[record["clean_sequence"]]
            cache = prefix(sham.sequence)
            corrupt_score = unpatched_scores[sham.sequence]
            offsets = pair["motif_alignment"]["clean_offsets"]
            positions = intervention_positions(offsets, (sham.start, sham.start + record["end"] - record["start"]))
            for layer in range(rh.N_LAYERS):
                layer_heads = list(range(rh.N_HEADS_PER_LAYER))
                values = patched(clean_cache, cache, layer, layer_heads, positions)
                for head, value in enumerate(values):
                    matched_effects[layer * rh.N_HEADS_PER_LAYER + head, slot, 1] = value - corrupt_score
                    score_rows.append([record["sequence_id"], pair["candidate_index"], layer, head, corrupt_score, value])
            if (slot + 1) % 10 == 0:
                log(f"Processed head grid through matched edit {slot + 1}/{len(indices)}")

    state["stage"] = "statistics"
    with threadpool_limits(limits=1):
        result, effect_csv, regression_csv = statistics(
            confirmation, original_gaps, original_effects, indices, matched_gaps, matched_effects, design,
        )
    result.update({
        "design_sha256": PIN, "replay_max_abs": replay,
        "candidate_pool": {"total": sum(candidate_counts), "min": min(candidate_counts),
                           "median": float(np.median(candidate_counts)), "max": max(candidate_counts),
                           "original_selected": sum(sham.original for sham in best_shams)},
    })
    return {
        "candidates.csv": rh.csv_text(["sequence_id", "candidate_index", "start", "original", "corrupted_sha256",
                                      "gap", "severity", "distance", "nearest", "matched"], candidates_csv),
        "matches.csv": rh.csv_text(["sequence_id", "candidate_index", "block", "pool_size", "motif_gap", "original_gap",
                                  "nearest_gap", "distance", "sham_start", "original", "matched"], matches_csv),
        "matched_patch_scores.csv": rh.csv_text(["sequence_id", "candidate_index", "layer", "head", "corrupted_score",
                                                "patched_score"], score_rows),
        "head_effects.csv": effect_csv,
        "regression.csv": regression_csv,
        "results.json": rh.json_text(result),
        "report.md": report(result),
    }

def statistics(
    confirmation: rh.ConfirmationSet, original_gaps: np.ndarray, original_effects: np.ndarray,
    indices: np.ndarray, matched_gaps: np.ndarray, matched_effects: np.ndarray, design: dict[str, Any],
) -> tuple[dict[str, Any], str, str]:
    inference = design["inference"]
    full = sm.build_support(confirmation, np.arange(confirmation.n_edits), inference, 0)
    arms = [("original_full", original_gaps, original_effects, full)]
    if len(indices):
        subset = sm.build_support(confirmation, indices, inference, 2)
        arms.extend([
            ("original_on_matched", original_gaps[indices], original_effects[:, indices], subset),
            ("matched", matched_gaps, matched_effects, subset),
        ])
    result: dict[str, Any] = {"balance": {}, "contrasts": {}, "regression": {}}
    effect_rows: list[list[Any]] = []
    regression_rows: list[list[Any]] = []
    terms = ("sham_intercept_at_zero", "severity_slope", "motif_coefficient")
    for arm, gaps, effects, support in arms:
        result["balance"][arm] = sm.balance(gaps, support)
        mean, low, high, cr0, p = sm.contrast(effects, support)
        result["contrasts"][arm] = {
            "estimate": float(mean[SELECTED]), "ci": [float(low[SELECTED]), float(high[SELECTED])],
            "cr0": float(cr0[SELECTED]), "adjusted_p": float(p[SELECTED]),
            "rank": rh.rank_descriptives(mean, SELECTED),
        }
        for slot, (layer, head) in enumerate(HEADS):
            effect_rows.append([arm, layer, head, mean[slot], low[slot], high[slot], cr0[slot], p[slot],
                                int(1 + (mean > mean[slot]).sum()), int((mean >= mean[slot]).sum())])
        if arm == "original_on_matched":
            continue
        regression = sm.dose_response(effects, gaps, support)
        selected: dict[str, Any] = {"valid_bootstrap_draws": regression.valid_draws,
                                    "invalid_bootstrap_draws": inference["bootstrap_draws"] - regression.valid_draws}
        result["regression"][arm] = selected
        if regression.coefficients is None:
            selected.update(dict.fromkeys(terms))
            for layer, head in HEADS:
                regression_rows.extend([[arm, layer, head, term, None, None, None, None, None, None, None] for term in terms])
            continue
        motif_coef = regression.coefficients[2]
        selected["motif_rank"] = rh.rank_descriptives(motif_coef, SELECTED)
        for term_index, term in enumerate(terms):
            for slot, (layer, head) in enumerate(HEADS):
                estimate = float(regression.coefficients[term_index, slot])
                lower = float(regression.low[term_index, slot]) if regression.low is not None else None
                upper = float(regression.high[term_index, slot]) if regression.high is not None else None
                adjusted = float(regression.motif_p[slot]) if term_index == 2 and regression.motif_p is not None else None
                score_cr0 = (float(regression.motif_score_cr0[slot])
                             if term_index == 2 and regression.motif_score_cr0 is not None else None)
                rank_lo = int(1 + (motif_coef > estimate).sum()) if term_index == 2 else None
                rank_hi = int((motif_coef >= estimate).sum()) if term_index == 2 else None
                regression_rows.append([arm, layer, head, term, estimate, lower, upper, adjusted, score_cr0, rank_lo, rank_hi])
                if slot == SELECTED:
                    selected[term] = {"estimate": estimate, "ci": [lower, upper] if lower is not None else None,
                                      "adjusted_p": adjusted, "score_cr0": score_cr0}

    fraction = len(indices) / confirmation.n_edits
    matched_blocks = result["balance"].get("matched", {}).get("blocks", 0)
    adequate = fraction >= design["matching"]["adequacy_fraction"] and matched_blocks >= design["matching"]["adequacy_min_blocks"]
    retained: dict[str, float | None] = {"original_full": None, "original_on_matched": None}
    matched = result["contrasts"].get("matched")
    survives = False
    if matched:
        for arm in retained:
            baseline = result["contrasts"][arm]["estimate"]
            retained[arm] = matched["estimate"] / baseline if baseline else None
        retention = retained["original_full"]
        survives = bool(adequate and result["contrasts"]["original_full"]["estimate"] > 0 and matched["ci"][0] > 0
                        and retention is not None and retention >= inference["retention_threshold"])
    result.update({
        "selected_head": list(rh.SELECTED_HEAD),
        "coverage": {"matched_edits": len(indices), "total_edits": confirmation.n_edits, "edit_fraction": fraction,
                     "matched_sequences": result["balance"].get("matched", {}).get("sequences", 0),
                     "total_sequences": confirmation.n_sequences, "matched_blocks": matched_blocks,
                     "total_blocks": len(full.block_counts), "adequate": adequate},
        "retention": retained,
        "verdict": "inadequate_overlap" if not adequate else "survives" if survives else "survival_criterion_unmet",
        "inference": inference,
    })
    return result, rh.csv_text(
        ["arm", "layer", "head", "estimate", "ci_low", "ci_high", "cr0", "adjusted_p", "best_rank", "worst_rank"], effect_rows,
    ), rh.csv_text(
        ["arm", "layer", "head", "term", "estimate", "ci_low", "ci_high", "motif_adjusted_p", "motif_score_cr0",
         "motif_best_rank", "motif_worst_rank"], regression_rows,
    )


def report(result: dict[str, Any]) -> str:
    coverage = result["coverage"]
    verdict = {
        "inadequate_overlap": "The candidate pool failed the frozen overlap requirement. Matched estimates describe the supported subset.",
        "survives": "The matched contrast met the frozen positive-interval and retention criteria.",
        "survival_criterion_unmet": "The matched contrast fell short of the frozen survival criteria.",
    }[result["verdict"]]
    paragraphs = [
        "# CTCF severity-matched controls", "",
        (f"{verdict} The fixed 0.05 caliper matched {coverage['matched_edits']}/{coverage['total_edits']} "
        f"edits ({coverage['edit_fraction']:.1%}), spanning {coverage['matched_sequences']}/{coverage['total_sequences']} "
        f"sequences and {coverage['matched_blocks']}/{coverage['total_blocks']} genomic blocks."), "",
        (f"The eligible pool contained {result['candidate_pool']['total']} edit-specific sham candidates. "
        f"The original sham was retained for {result['candidate_pool']['original_selected']} matched edits."), "",
        "## Corruption balance", "",
        ("| Control set | Motif absolute gap | Sham absolute gap | Difference | SMD | Mean absolute imbalance | "
        "Median absolute imbalance | Opposite or zero-vs-nonzero signed gaps |"),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, values in result["balance"].items():
        label = arm.replace("_", " ")
        smd = "undefined" if values["severity_smd"] is None else f"{values['severity_smd']:.6f}"
        paragraphs.append(f"| {label} | {values['severity_means'][0]:.6f} | {values['severity_means'][1]:.6f} | "
                          f"{values['severity_difference']:.6f} | {smd} | {values['distance_mean']:.6f} | "
                          f"{values['distance_edit_median']:.6f} | {values['discordant_edit_count']}/{values['edits']} |")
    paragraphs.extend([
        "", "## Layer 5, head 8", "",
        "| Control set | Signed motif-minus-sham effect | 95% block interval | Rank of 144 | Adjusted p |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for arm, values in result["contrasts"].items():
        low, high = values["ci"]
        rank = values["rank"]
        label = arm.replace("_", " ")
        paragraphs.append(f"| {label} | {values['estimate']:.8f} | [{low:.8f}, {high:.8f}] | "
                          f"{rank['best_rank']}–{rank['worst_rank']} | {values['adjusted_p']:.4f} |")
    retention = result["retention"]
    if retention["original_full"] is not None:
        paragraphs.extend(["", (f"The matched estimate retained {retention['original_full']:.2%} of the original "
                           "full-cohort contrast.")])
    if retention["original_on_matched"] is not None:
        paragraphs.extend(["", (f"It retained {retention['original_on_matched']:.2%} of the original contrast "
                           "on the same subset.")])
    paragraphs.extend(["", "## Dose response", "",
                       "| Control set | Term | Estimate | 95% block interval | Motif rank of 144 | Motif adjusted p |",
                       "| --- | --- | ---: | ---: | ---: | ---: |"])
    for arm, fit in result["regression"].items():
        for term in ("sham_intercept_at_zero", "severity_slope", "motif_coefficient"):
            value = fit[term]
            label = arm.replace("_", " ")
            display_term = term.replace("_", " ")
            if value is None:
                paragraphs.append(f"| {label} | {display_term} | unavailable | — | — | — |")
                continue
            interval = f"[{value['ci'][0]:.8f}, {value['ci'][1]:.8f}]" if value["ci"] is not None else "unavailable"
            rank = fit["motif_rank"]
            rank_display = f"{rank['best_rank']}–{rank['worst_rank']}" if term == "motif_coefficient" else "—"
            p = value["adjusted_p"]
            p_display = f"{p:.4f}" if p is not None else "—"
            paragraphs.append(f"| {label} | {display_term} | {value['estimate']:.8f} | {interval} | {rank_display} | {p_display} |")
    for arm, fit in result["regression"].items():
        coef = fit["motif_coefficient"]
        label = arm.replace("_", " ")
        if coef is not None and coef["ci"] is not None:
            meaning = "entirely positive" if coef["ci"][0] > 0 else "entirely negative" if coef["ci"][1] < 0 else "inclusive of zero"
            paragraphs.extend(["", f"The {label} motif coefficient interval is {meaning} after severity adjustment."])
        if fit["invalid_bootstrap_draws"]:
            paragraphs.extend(["", f"The {label} regression had {fit['invalid_bootstrap_draws']} rank-deficient bootstrap draws."])
    paragraphs.extend([
        "", ("The analysis uses a trained peak-overlap readout on previously inspected sequences. Matching on absolute "
        "score change allows different directions of corruption and leaves positional and contextual differences. "
        "The regression assumes a common linear slope. Each adjusted p-value controls its own 144-head family under block "
        "symmetry. Regression sign flips act on fixed-nuisance motif score contributions."), "",
    ])
    return "\n".join(paragraphs)


def check(freeze: str) -> None:
    start = json.loads((RECEIPTS / "started.json").read_text(encoding="utf-8"))
    finish = json.loads((RECEIPTS / "finished.json").read_text(encoding="utf-8"))
    rh.require(finish["status"] == "completed" and not (RECEIPTS / "failure.json").exists(), "run did not complete")
    rh.require(start["design_sha256"] == finish["design_sha256"] == PIN and start["freeze_commit"] == freeze,
               "receipt design provenance differs")
    rh.require(finish["started_sha256"] == digest(RECEIPTS / "started.json"), "started receipt digest differs")
    rh.require(set(finish["outputs"]) == OUTPUTS, "receipt output inventory differs")
    for paths, root in ((start["inputs"], ROOT), (start["sources"], ROOT), (finish["outputs"], OUT)):
        for name, sha in paths.items():
            rh.require(digest(root / name) == sha, f"digest differs for {name}")
    rh.require((OUT / "design.sha256").read_text(encoding="utf-8").strip() == f"{PIN}  design.json", "design checksum differs")
    log(f"Verified X2 design, receipts and {len(OUTPUTS)} outputs")


def run(design: dict[str, Any], freeze: str) -> None:
    inputs = [
        f"{INTERVENTIONS}/controlled_pairs.jsonl", f"{INTERVENTIONS}/frozen_selection.json",
        "results/hardened/ctcf/ctcf_case_control.tsv", "results/hardened/ctcf/ctcf_fresh_residuals.npz",
        "paper/round3/design.json", "paper/round3/heads/edit_baselines.csv", "paper/round3/heads/edit_scores.csv", JASPAR,
    ]
    subprocess.run(["git", "diff", "--quiet", freeze, "--", *inputs, "src/round3_heads.py", "src/controlled_edits.py",
                    "src/assay_alignment.py", "src/intervention_study.py", "src/modeling.py", "src/config.py"],
                   cwd=ROOT, check=True)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    if not (OUT / "design.sha256").exists():
        write(OUT / "design.sha256", f"{PIN}  design.json\n")
    rh.require((OUT / "design.sha256").read_text(encoding="utf-8").strip() == f"{PIN}  design.json", "design checksum differs")
    RECEIPTS.mkdir(exist_ok=True)
    lock = ROOT / ".round3-tmp/severity.lock"
    lock.parent.mkdir(exist_ok=True)
    start_wait = time.perf_counter()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            log("X2 inference lock held. Waiting 30 seconds")
            time.sleep(30)
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"pid": os.getpid(), "package": "severity"}, handle)
            break
    shared = None
    try:
        rh.require(not any(RECEIPTS.iterdir()) and not any((OUT / name).exists() for name in OUTPUTS),
                   "run-once guard found an existing receipt or output")
        shared = rh.acquire_inference_lock(ROOT, owner="severity", poll_seconds=30, log=log)
        lock_wait = time.perf_counter() - start_wait
        start = {
            "design_sha256": PIN, "freeze_commit": freeze, "head": git("rev-parse", "HEAD"),
            "sources": {name: digest(ROOT / name) for name in (*SOURCES, "src/round3_heads.py", "src/controlled_edits.py",
                                                               "src/assay_alignment.py", "src/intervention_study.py",
                                                               "src/modeling.py", "src/config.py", "src/motif_scoring.py")},
            "inputs": {name: digest(ROOT / name) for name in inputs},
            "argv": [sys.executable, *sys.argv], "inference": design["inference"],
            "utc": datetime.now(UTC).isoformat(),
        }
        write(RECEIPTS / "started.json", rh.json_text(start))
        started = time.perf_counter()
        state: dict[str, Any] = {}
        try:
            files = experiment(design, state)
            files["run_metadata.json"] = rh.json_text({
                "elapsed_seconds": time.perf_counter() - started,
                "lock_wait_seconds": lock_wait,
                "peak_working_set_bytes": rh.peak_memory_bytes(),
                "python": sys.version,
                "platform": platform.platform(),
                "torch_threads": design["inputs"]["cpu_threads"],
                "model_revision": design["inputs"]["model_revision"],
                "seed": design["inference"]["seed"], "scorer_seed": 1729,
                "command": start["argv"],
                "packages": {name: version(name) for name in ("torch", "transformers", "scikit-learn", "numpy")},
            })
            rh.require(set(files) == OUTPUTS, "unexpected run output inventory")
            for name, content in files.items():
                write(OUT / name, content)
        except BaseException as error:
            write(RECEIPTS / "failure.json", rh.json_text({
                "status": "failed", "design_sha256": PIN, "started_sha256": digest(RECEIPTS / "started.json"),
                "error": repr(error), "state": state, "elapsed_seconds": time.perf_counter() - started,
                "peak_working_set_bytes": rh.peak_memory_bytes(), "utc": datetime.now(UTC).isoformat(),
            }))
            raise
        write(RECEIPTS / "finished.json", rh.json_text({
            "status": "completed", "design_sha256": PIN, "started_sha256": digest(RECEIPTS / "started.json"),
            "outputs": {name: digest(OUT / name) for name in files}, "utc": datetime.now(UTC).isoformat(),
        }))
    finally:
        if shared is not None:
            rh.release_inference_lock(shared)
        lock.unlink()


def smoke(design: dict[str, Any]) -> None:
    seed = design["inference"]["seed"]
    rng = np.random.default_rng(seed)
    n = 30
    confirmation = rh.ConfirmationSet([str(i) for i in range(n)], np.arange(n), [{} for _ in range(n)], np.arange(n))
    original_gaps = rng.uniform(0.1, 1.0, size=(n, 2))
    effects = 0.2 * original_gaps + np.array([0.1, 0.0]) + rng.normal(0, 0.01, size=(len(HEADS), n, 2))
    result, _, _ = statistics(confirmation, original_gaps, effects, np.arange(n), original_gaps, effects, design)
    rh.require(result["verdict"] == "survives" and len(result["regression"]) == 2, "synthetic smoke check failed")
    log(f"Model-free X2 smoke passed with seed {seed}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    design, freeze = load_design()
    if args.smoke:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            smoke(design)
    elif args.check:
        check(freeze)
    else:
        run(design, freeze)


if __name__ == "__main__":
    main()


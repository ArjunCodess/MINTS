"""Build, check and gate the Round 3 design (package F of ``docs/IMPROVEMENT_PLAN_R3.md``).

Commands::

    python tools/freeze_round3.py build --out paper/round3/design.json
    python tools/freeze_round3.py check [--quick]
    python tools/freeze_round3.py hash
    python tools/freeze_round3.py verify --package heads --freeze-commit SHA

``build`` inventories the real archived inputs and the local Hugging Face cache (no network,
no download), recomputes memberships, replays the archived CTCF scorer, and writes the
design deterministically. It refuses to overwrite. ``check`` regenerates the design in
memory and requires it to equal the file byte for byte; ``--quick`` instead verifies the
structure, the inputs smaller than 64 MB, the legacy source and the memberships. ``verify``
is the gate that every runner calls: see ``src.round3_contract.verify_run``.

Only synthetic timing and numerical replay of already published numbers happen here. No
model is run and no new scientific outcome is produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import round3_contract as contract

HARDENED = "results/hardened/ctcf"
INTERVENTIONS = f"{HARDENED}/interventions"
MAPPED = "results/mapped_variant"
JASPAR = "data/20260412145746_JASPAR2026_individual_matrices_2313119_jaspar/MA0139.1.jaspar"
GENOME = "data/genomes/hg38.fa"
GENOME_INDEX = "data/genomes/hg38.fa.fai"
COUNTERFACTUALS = "results/counterfactuals"
HELDOUT = "results/cross_model/review_tata_heldout/counterfactuals"

COHORT_FILES = [
    f"{HARDENED}/ctcf_case_control.tsv",
    f"{HARDENED}/ctcf_cohort_manifest.json",
    f"{HARDENED}/ctcf_fresh_residuals.npz",
    f"{HARDENED}/ctcf_accessible_peak_overlap_selection.json",
    f"{HARDENED}/ctcf_accessible_peak_overlap_predictions.csv",
    f"{HARDENED}/ctcf_accessible_peak_overlap_metrics.csv",
    f"{HARDENED}/ctcf_accessible_peak_overlap_paired_comparisons.csv",
    f"{HARDENED}/execution.json",
    f"{HARDENED}/target_validation.json",
    "results/hardened/protocol.json",
]
INTERVENTION_FILES = [
    f"{INTERVENTIONS}/controlled_pairs.jsonl",
    f"{INTERVENTIONS}/confirmation_pair_effects.csv",
    f"{INTERVENTIONS}/confirmation_summary.csv",
    f"{INTERVENTIONS}/discovery_pair_effects.csv",
    f"{INTERVENTIONS}/discovery_inference.csv",
    f"{INTERVENTIONS}/eligibility.json",
    f"{INTERVENTIONS}/frozen_selection.json",
    f"{INTERVENTIONS}/study_manifest.json",
]
NATIVE_FILES = [
    f"{MAPPED}/cases.json",
    f"{MAPPED}/scores.json",
    f"{MAPPED}/case_scores.csv",
    f"{MAPPED}/cluster_scores.csv",
    f"{MAPPED}/membership.csv",
    f"{MAPPED}/eligibility.csv",
    f"{MAPPED}/protocol.json",
    f"{MAPPED}/execution.json",
    f"{MAPPED}/summary.json",
    f"{MAPPED}/model.json",
    "results/correspondence_audit/query_certificate.json",
    "results/native_endpoint/summary.json",
    GENOME,
    GENOME_INDEX,
]
CORRESPONDENCE_FILES = [
    f"{COUNTERFACTUALS}/promoter_tata_batch_activation_patching_pairs.tsv",
    f"{COUNTERFACTUALS}/splice_sites_donors_batch_activation_patching_pairs.tsv",
    f"{HELDOUT}/promoter_tata_batch_activation_patching_pairs.tsv",
    "paper/figures/historical_correspondence.json",
]
LEGACY_SOURCE = [
    "src/activations.py",
    "src/assay_stats.py",
    "src/config.py",
    "src/controlled_edits.py",
    "src/data_ingestion.py",
    "src/inference.py",
    "src/incremental_prediction.py",
    "src/integrity.py",
    "src/intervention_study.py",
    "src/mapped_variant.py",
    "src/modeling.py",
    "src/motif_scoring.py",
    "src/patching.py",
    "src/probing.py",
    "src/query_correspondence.py",
    "src/utils.py",
    "src/variant_assay.py",
    "tools/count_historical_correspondence.py",
    "tools/run_hardened_assay.py",
]
MODELS: dict[str, dict[str, str]] = {
    "dnabert2": {
        "repo": "zhihan1996/DNABERT-2-117M",
        "cache_dir": "models--zhihan1996--DNABERT-2-117M",
        "revision": "7bce263b15377fc15361f52cfab88f8b586abda0",
        "license_note": "no explicit checkpoint licence metadata on the pinned revision; use the cache offline, distribute no weights",
    },
    "nt_v2_100m": {
        "repo": "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species",
        "cache_dir": "models--InstaDeepAI--nucleotide-transformer-v2-100m-multi-species",
        "revision": "f34324c6fde36a4f635f0f1f06cac5d25acd6798",
        "license_note": "CC-BY-NC-SA-4.0 recorded on the pinned revision; use the cache offline, distribute no weights",
    },
}
TRACKED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "threadpoolctl",
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "pytest",
    "ruff",
    "mypy",
]
PACKAGE_STREAMS = {
    "heads": {"block_bootstrap": 0, "sign_flip": 1, "label_permutation": 2, "fallback_head_sampling": 3},
    "native": {"block_bootstrap": 0},
    "transfer": {"block_bootstrap": 0},
    "prediction": {"block_bootstrap": 0},
}
FALLBACK_STREAM_ID = PACKAGE_STREAMS["heads"]["fallback_head_sampling"]


# --------------------------------------------------------------------------- inventory


def inventory_files(root: Path, relpaths: list[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for relpath in sorted(set(relpaths)):
        path = root / relpath
        contract.require(path.is_file(), f"input file {relpath} is missing")
        result[relpath] = contract.file_digests(path)
    return result


def inventory_model(hf_cache: Path, spec: dict[str, str]) -> dict[str, Any]:
    snapshot = contract.model_snapshot(hf_cache, spec)
    contract.require(snapshot.is_dir(), f"snapshot {snapshot.name} of {spec['repo']} is absent from the local cache")
    files = {path.name: contract.file_digests(path, text=False) for path in sorted(snapshot.iterdir()) if path.is_file()}
    return {**spec, "files": files}


def installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


# --------------------------------------------------------------------------- design content


def _bootstrap(unit: str) -> dict[str, Any]:
    return {
        "draws": 10000,
        "method": "percentile",
        "level": 0.95,
        "sides": "two-sided",
        "unit": unit,
        "stream": "block_bootstrap",
    }


def _outputs(package: str, retained_mb: int, temporary: str) -> dict[str, Any]:
    return {
        "retained_dir": f"paper/round3/{package}",
        "retained_suffixes": [".csv", ".json", ".md"],
        "retained_max_mb": retained_mb,
        "temporary_dir": f".round3-tmp/{package}",
        "temporary_max": temporary,
        "failure_receipts": f"paper/round3/{package}/receipts/failed/",
        "rules": [
            "Every output path must lie under retained_dir (suffix on the list) or temporary_dir; anything else is refused.",
            "Existing outputs are never overwritten; a rerun needs a fresh directory or a dated design amendment.",
            "Every unsuccessful run writes a new failure receipt that is never deleted or replaced.",
            "Timing, peak memory and disk use go to run_metadata.json, separate from the deterministic content.",
        ],
    }


def heads_spec(fallback_heads: list[list[int]]) -> dict[str, Any]:
    return {
        "letter": "A",
        "title": "CTCF head specificity and shuffled-readout nulls",
        "evidence_class": "newly_frozen_analysis_on_known_population",
        "claim_boundary": (
            "Effects on a trained frozen readout of the archived confirmation edits. No biological randomization, "
            "no native pretrained binding causality, no new confirmation cohort. A newly discovered winner is never "
            "promoted to confirmation."
        ),
        "inputs": {
            "files": "inputs.package_inputs.heads",
            "scorer": "archived residual-only readout, reconstructed and verified before any other head is examined",
        },
        "estimands": {
            "head_effect": {
                "definition": (
                    "For head (layer, head) and each confirmation edit: [patched_score - corrupted_score] of the motif "
                    "edit minus the same quantity of its transition-matched sham edit, scheme=edit, direction=denoise, "
                    "decision function of the frozen residual-only readout. Average the edits within each sequence "
                    "(64 sequence values), then average the 64 sequence values."
                ),
                "archive_identity": (
                    "For direction=denoise the archived absolute_effect column equals patched_score - corrupted_score "
                    "exactly (checked over every archived denoise row); the archived endpoint name 'absolute' refers to "
                    "the score scale, not an absolute value."
                ),
                "observations": {"heads": 144, "layers": 12, "heads_per_layer": 12, "edits": 135, "sequences": 64, "blocks": 45},
                "patched_examples": {"formula": "144 heads x 135 edits x 2 roles (motif, sham)", "value": 38880},
                "selected_head": {"layer": 5, "head": 8, "indexing": "zero-based, as in the archive"},
                "interval": _bootstrap("genomic block"),
            },
            "specificity": {
                "effect_matrix": "complete 12 x 12 matrix of head_effect",
                "selected_head_rank": (
                    "best rank = 1 + number of heads with strictly larger effect; worst rank = number of heads with "
                    "effect >= the selected head's. Both are reported; rank is descriptive because heads are heterogeneous."
                ),
                "random_head_distribution": "exact enumeration over the 144 heads (uniform); no sampling",
                "contrasts": {
                    "vs_other_143": "head_effect(selected) minus mean head_effect of the other 143 heads",
                    "vs_other_11_same_layer": "head_effect(selected) minus mean head_effect of the other 11 heads of layer 5",
                    "paired_interval": "block bootstrap of the paired per-sequence difference, same block resamples for the head and its reference",
                },
            },
            "multiplicity_null": {
                "statistic": (
                    "t_h = mean of the 64 sequence values / cluster-robust standard error over genomic blocks "
                    "(CR0: se^2 = sum_g (sum_{i in g} (y_i - ybar))^2 / n^2)"
                ),
                "procedure": (
                    "synchronized genomic-block sign flips: one Rademacher sign per block, shared by all 144 heads and "
                    "applied to centered-at-zero sequence values; null distribution of max_h |t_h|; adjusted p = "
                    "(1 + #{null >= observed}) / (1 + draws)"
                ),
                "draws": 9999,
                "stream": "sign_flip",
                "assumptions": "symmetry of block-level effects about zero under the zero-effect hypothesis; exchangeable blocks; dependence across heads preserved by the shared signs",
            },
            "readout_dependence": {
                "permutations": 999,
                "stream": "label_permutation",
                "procedure": (
                    "permute training labels within chromosome preserving the class counts of every training chromosome; "
                    "refit the original StandardScaler + LogisticRegression(C=0.01, class_weight=balanced, max_iter=3000, "
                    "random_state=1729) at the frozen C without re-selection; project the cached pooled residual "
                    "differences (patched minus corrupted, motif and sham) through each shuffled readout"
                ),
                "statistics": {
                    "selected_head": "head_effect of layer 5 / head 8 under the shuffled readout (signed)",
                    "across_head_maximum": "max over the 144 heads of the signed head_effect under the shuffled readout",
                    "secondary": "max over the 144 heads of |head_effect| is reported as a descriptive companion",
                },
                "tail_fraction": "(1 + #{shuffled >= observed}) / (1 + 999), one-sided upper tail",
                "reported": ["convergence flag per fit", "quantiles 0.5, 0.9, 0.95, 0.99, 1.0 of each shuffled distribution", "empirical tail fractions"],
                "scope": "tests dependence on learned label structure only",
            },
        },
        "exclusions": {
            "edits": "none; all 135 archived confirmation edits are used",
            "heads": "none in the primary grid; all 144",
            "roles": "motif and sham must both be present for every edit",
            "discovery_sequences": "the 12 discovery sequences are never re-used for inference",
            "nonfinite": "any non-finite value stops the run and writes a failure receipt",
        },
        "multiplicity": {
            "families": [
                {
                    "id": "A1_all_heads_zero_effect",
                    "members": 144,
                    "procedure": "max |t| synchronized block sign flip, FWER control at 0.05",
                },
                {
                    "id": "A2_selected_head_contrasts",
                    "members": ["vs_other_143", "vs_other_11_same_layer"],
                    "procedure": "Holm over the two paired-block bootstrap p-values (add-one two-sided, 10000 draws); report adjusted p and the unadjusted 95% intervals",
                },
            ],
            "readout_null": "two separate comparisons, each against its own shuffled distribution; no further adjustment, reported descriptively",
        },
        "tolerances": {
            "archived_replay": {
                "scope": "layer 5 / head 8, motif and sham, all 135 edits, replayed against the archived clean, corrupted and patched scores",
                "status": "derived_by_package_a_replay_before_other_heads_are_inspected",
                "hard_ceiling_abs": 2e-4,
                "rule": (
                    "Record the maximum absolute replay discrepancy of the three scores per device; if it exceeds the hard "
                    "ceiling (the archived native numerical tolerance) stop before inspecting any other head; otherwise the "
                    "working tolerance is that maximum rounded up to the next power of ten, never above the ceiling."
                ),
            },
            "optimized_vs_single_example": "same working tolerance as the archived replay",
            "arithmetic_identity_abs": 1e-12,
            "cross_platform_float": {"rel_tol": 1e-9, "abs_tol": 1e-12},
        },
        "grids": {"layers": 12, "heads_per_layer": 12, "scheme": "edit", "direction": "denoise", "roles": ["motif", "sham"]},
        "fallback": {
            "trigger": "synthetic timing on non-outcome sequences projects more than 12 hours for the full grid, decided before any new-head result is opened",
            "action": "freeze the reduced grid by dated design amendment before opening results",
            "reduced_grid": {
                "heads": 45,
                "composition": "all 12 heads of layer 5 plus three heads per remaining layer, sampled without replacement",
                "sampling": "numpy PCG64 stream 'fallback_head_sampling'; heads sorted within each layer",
                "frozen_sample_excluding_layer_5": fallback_heads,
            },
            "claims": "the reduced comparison is reported without an exhaustive rank; the selected head is never replaced",
            "multiplicity": "the max |t| family is recomputed over the 45 heads",
        },
        "outputs": _outputs("heads", 100, "1 GiB"),
        "acceptance_checks": [
            "exactly 135 paired edits x 144 heads and 64 sequence-level observations per head",
            "complete role pairing and finite outputs",
            "replay of layer 5 / head 8 against the archived scores within tolerance before any other head",
            "optimized batched inference equals the original single-example implementation within tolerance",
            "reproducible nulls (same seed gives identical draws)",
            "tests for tied heads, swapped roles, duplicated edits, hook cleanup and synchronized resampling",
        ],
    }


def native_spec() -> dict[str, Any]:
    return {
        "letter": "B",
        "title": "Native endpoint noise floor and responsiveness",
        "evidence_class": "newly_frozen_analysis_on_known_population",
        "claim_boundary": (
            "A detectable context-ablation response establishes sensitivity to substantial context disruption only. "
            "It cannot validate real CTCF binding or single-nucleotide sensitivity. The previously failed native gate "
            "remains closed."
        ),
        "inputs": {
            "files": "inputs.package_inputs.native",
            "queries": "all 438 mapped queries of the 61 archived cases; masked query, reference tokenization, vocabulary and width weights as archived",
        },
        "estimands": {
            "unit": "per-query Jensen-Shannon divergence in nats between the masked-position next-token distributions, float64 JS of float32 logits",
            "perturbation_input": "the archived reference sequence of each case, as in the archived scores",
            "numerical_floors": {
                "repeat_forward": "JS between two independent forward passes of the unperturbed masked input",
                "identity_hook": "JS between an unhooked pass and a pass with an identity hook on the studied component",
            },
            "context_ablation": {
                "weak": {"id": "mask_nearest_2", "tokens_each_side": 2},
                "strong": {"id": "mask_nearest_8", "tokens_each_side": 8},
                "rule": "mask the nearest k non-special context tokens on each side of the query, preserving token positions; record clipping at sequence ends and the actual masked count per query",
            },
            "aggregation": {
                "width_weights": "archived query-width weights within a case",
                "case_value": "width-weighted mean over the case's queries",
                "cluster_value": "mean of the case values in the cluster",
                "summary": "equal-cluster mean over the 60 archived clusters",
                "clusters": 60,
            },
            "paired_contrast": {
                "definition": "strong minus weak (mask_nearest_8 minus mask_nearest_2), case then cluster aggregation as above",
                "interval": _bootstrap("archived cluster (60)"),
            },
            "floor_exceedance": {
                "floor": "maximum over all 438 queries of max(repeat_forward JS, identity_hook JS)",
                "counts": "number of queries and of cases whose perturbation JS exceeds the floor; same counts for the archived variant and sham JS",
                "no_ratios": "no ratio is formed when the denominator is below 1e-12; report counts and differences only",
            },
            "archived_scales": "archived variant, sham and contrast distributions are reported alongside, unchanged",
        },
        "exclusions": {
            "queries": "none; any query that cannot be reproduced stops the run",
            "special_tokens": "special tokens are never masked and never counted as context",
            "cases": "none; all 61 cases, 60 clusters",
        },
        "multiplicity": {
            "families": [],
            "note": "estimation only: two perturbation distributions and one paired contrast with unadjusted 95% intervals; no hypothesis test and no significance claim",
        },
        "tolerances": {
            "archived_divergence_replay_abs": 2e-4,
            "maximum_logit_implementation_check_abs": 2e-4,
            "js_independent_recompute_abs": 1e-12,
            "precision": "float32 forward, float64 JS, TF32 off, gradients disabled",
        },
        "grids": {"tokens_each_side": [2, 8]},
        "fallback": {
            "trigger": "synthetic timing projects more than 3 hours",
            "action": "process cases in archived order and report the completed prefix only after a dated design amendment; never subsample after seeing results",
        },
        "outputs": _outputs("native", 30, "400 MB"),
        "acceptance_checks": [
            "replay archived divergences within the frozen tolerance",
            "validate query identity and special-token exclusion",
            "independent recomputation of JS from sampled logits",
            "retain the existing 2e-4 maximum-logit implementation check",
            "report absent or inconsistent dose ordering honestly",
        ],
    }


def transfer_spec() -> dict[str, Any]:
    return {
        "letter": "C",
        "title": "Second tokenizer and checkpoint",
        "evidence_class": "newly_frozen_analysis_on_known_population",
        "claim_boundary": (
            "Prediction transfer permits two-checkpoint prediction claims on the known CTCF cohort. Head intervention "
            "evidence remains DNABERT-2-specific. No new intervention outcome and no independent replication."
        ),
        "inputs": {"files": "inputs.package_inputs.transfer", "models": "NT v2 100M (all files) and DNABERT-2 tokenizer files"},
        "estimands": {
            "tokenizer_correspondence": {
                "populations": {"promoter_tata_all_pairs": 327, "splice_donor_all_pairs": 13303, "promoter_tata_heldout_pairs": 10},
                "stage_zero": "reproduce the archived DNABERT-2 counts exactly before the NT tokenizer is run; any difference stops the package",
                "categories": [
                    "unequal_token_count",
                    "equal_count_with_interval_mismatch",
                    "strict_correspondence",
                ],
                "paired_transitions": "cross-tabulate each pair's DNABERT-2 category against its NT category",
                "edit_local": "mismatches restricted to the tokens overlapping the edit",
                "held_out": "the 10 held-out TATA pairs are reported separately and never pooled",
                "span_reconstruction": "nucleotide spans are rebuilt from the tokens actually emitted; verify complete coverage, ambiguous bases, special tokens and terminal fragments; report the affected denominator when reconstruction fails",
            },
            "prediction_transfer": {
                "representation": "final-layer hidden state of the NT v2 100M encoder, mean-pooled over attention-mask tokens (special tokens included, padding excluded), for the 1,536 archived cohort rows",
                "classifiers": ["residual_only", "baseline_plus_residual"],
                "procedure": "the original select_regularization: StandardScaler + LogisticRegression(class_weight=balanced, max_iter=3000, random_state=1729), grid C in {0.01, 0.1, 1.0}, selection on validation AUROC, fit on train only",
                "reported": "held-out (chr20, chr21) AUROC and AUPRC per classifier",
                "paired_contrasts": [
                    "nt_residual minus motif_position_composition",
                    "nt_baseline_plus_residual minus motif_position_composition",
                    "nt_residual minus dnabert2_residual",
                    "nt_baseline_plus_residual minus dnabert2_baseline_plus_residual",
                ],
                "interval": _bootstrap("genomic block (src.assay_stats.genomic_clusters over test names)"),
                "dnabert2_reference": "archived test predictions in ctcf_accessible_peak_overlap_predictions.csv, unchanged",
            },
        },
        "exclusions": {
            "rows": "none; the 1,536 cohort rows in archived order",
            "truncation": "no silent truncation; a sequence longer than the model context stops the run",
            "nonfinite": "non-finite representations stop the run",
        },
        "multiplicity": {
            "families": [],
            "note": "estimation only: four paired AUROC differences with unadjusted 95% intervals; no hypothesis test and no significance claim",
        },
        "tolerances": {
            "singleton_vs_batched_representation": {"scope": "frozen examples", "status": "derived_by_package_c_before_prediction", "hard_ceiling_abs": 2e-4},
            "auroc_replay_abs": 1e-12,
            "dnabert2_count_replay": "exact",
        },
        "grids": {"C": [0.01, 0.1, 1.0], "pooling": "mean", "layer": "last"},
        "fallback": {
            "model_load_failure": "retain the tokenizer comparison and report the prediction transfer as not run",
            "span_reconstruction_failure": "report the affected denominator and mark the comparison unavailable",
        },
        "outputs": _outputs("transfer", 50, "500 MB"),
        "acceptance_checks": [
            "exact cohort membership and archived order",
            "validated checkpoint loading (no missing, unexpected or mismatched keys)",
            "finite representations and no silent truncation",
            "reconstructed nucleotide coverage",
            "deterministic predictions; singleton and batched inference agree on frozen examples",
        ],
    }


def prediction_spec(scorer_digests: dict[str, str]) -> dict[str, Any]:
    return {
        "letter": "D",
        "title": "Alternative prediction regularization",
        "evidence_class": "newly_frozen_analysis_on_known_population",
        "claim_boundary": "A regularization sensitivity analysis on the archived CTCF cohort and residuals. No new cohort and no biological claim.",
        "inputs": {"files": "inputs.package_inputs.prediction"},
        "estimands": {
            "replay": {
                "classifiers": ["motif_position_composition", "residual", "baseline_plus_residual"],
                "check": "refit with the original procedure and require the archived classifier SHA-256 and selected C",
                "archived_classifier_sha256": scorer_digests,
            },
            "elastic_net": {
                "model": "StandardScaler + LogisticRegression(penalty=elasticnet, solver=saga, l1_ratio=0.5, class_weight=balanced, tol=1e-5, max_iter=10000, random_state=20261223)",
                "grid_C": [0.01, 0.1, 1.0],
                "selection": "highest validation AUROC; ties go to the smallest C; the grid is never expanded after inspection",
                "feature_sets": ["motif_position_composition", "residual", "baseline_plus_residual"],
                "partitions": "archived train, validation and test membership unchanged",
            },
            "reported": [
                "validation AUROC per C and feature set",
                "convergence flag and n_iter per fit",
                "held-out AUROC and AUPRC",
                "paired block interval for baseline_plus_residual minus motif_position_composition",
                "paired block interval of test predictions, elastic net minus archived L2, per feature set",
                "any reversal relative to the archived L2 conclusion, stated as observed",
            ],
            "interval": _bootstrap("genomic block (src.assay_stats.genomic_clusters over test names)"),
        },
        "exclusions": {
            "rows": "none; train 1024, validation 256, test 256",
            "nonconvergence": "kept and flagged, never dropped",
        },
        "multiplicity": {
            "families": [],
            "note": "estimation only; unadjusted 95% intervals; no hypothesis test and no significance claim",
        },
        "tolerances": {
            "scorer_digest": "exact SHA-256 equality",
            "validation_auroc_replay_abs": 1e-12,
            "saga_tol": 1e-5,
            "max_iter": 10000,
        },
        "grids": {"C": [0.01, 0.1, 1.0], "l1_ratio": 0.5, "solver": "saga"},
        "fallback": {"nonconvergence": "report the flag and the unconverged result; no change of solver, tolerance or grid"},
        "outputs": _outputs("prediction", 100, "100 MB"),
        "acceptance_checks": [
            "archived classifiers replayed to their frozen digests",
            "partition isolation (train, validation and test chromosomes disjoint, fit on train only)",
            "tie handling picks the smallest C",
            "nonconvergence and any reversal reported without expanding the grid",
        ],
    }


# --------------------------------------------------------------------------- design


def build_design_data(root: Path, hf_cache: Path) -> dict[str, Any]:
    package_files = {
        "heads": COHORT_FILES + INTERVENTION_FILES,
        "native": NATIVE_FILES,
        "transfer": COHORT_FILES + CORRESPONDENCE_FILES + [JASPAR],
        "prediction": COHORT_FILES + [JASPAR],
    }
    all_files = sorted({path for paths in package_files.values() for path in paths})
    dnabert2_tokenizer = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    package_models: dict[str, dict[str, Any]] = {
        "heads": {"dnabert2": "all"},
        "native": {"dnabert2": "all"},
        "transfer": {"nt_v2_100m": "all", "dnabert2": dnabert2_tokenizer},
        "prediction": {},
    }
    files = inventory_files(root, all_files)
    models = {name: inventory_model(hf_cache, spec) for name, spec in MODELS.items()}
    legacy = inventory_files(root, LEGACY_SOURCE)
    memberships = contract.compute_memberships(root)
    scorer = contract.reconstruct_scorer(root)
    selection = json.loads((root / f"{HARDENED}/ctcf_accessible_peak_overlap_selection.json").read_text(encoding="utf-8"))
    chosen = selection["classifier_selection"]
    contract.require(
        scorer["classifier_sha256"] == chosen["residual"]["classifier_sha256"],
        "the reconstructed scorer does not match the archived selection file",
    )
    frozen_selection = json.loads((root / f"{INTERVENTIONS}/frozen_selection.json").read_text(encoding="utf-8"))
    contract.require(
        frozen_selection["scorer_sha256"] == scorer["classifier_sha256"],
        "the reconstructed scorer does not match the frozen intervention selection",
    )
    scorer_digests = {name: chosen[name]["classifier_sha256"] for name in ("motif_position_composition", "residual", "baseline_plus_residual")}
    fallback = contract.fallback_head_sample(
        contract.SEED, FALLBACK_STREAM_ID, layers=12, heads=12, selected_layer=5, per_layer=3
    )
    native_summary = json.loads((root / f"{MAPPED}/summary.json").read_text(encoding="utf-8"))
    native_stop = json.loads((root / "results/native_endpoint/summary.json").read_text(encoding="utf-8"))
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "round": 3,
        "base_sha": contract.BASE_SHA,
        "plan_path": contract.PLAN_RELPATH,
        "plan_sha256_lf": contract.sha256_lf_bytes((root / contract.PLAN_RELPATH).read_bytes()),
        "evidence_classes": {
            "historical_observation": "numbers already archived or published in this repository; replayed, never re-derived as new evidence",
            "newly_frozen_analysis_on_known_population": "analyses frozen here and run once on populations that were already inspected (the archived CTCF cohort and confirmation edits, the 61 mapped cases, the historical pairs); not independent replication",
            "independent_replication": "none in Round 3; a fresh confirmation cohort, donor- and genotype-resolved validation and biological positive controls are future work",
        },
        "protocol": {
            "seed": contract.SEED,
            "original_scorer_seed": 1729,
            "retrospective": True,
            "rng": {
                "library": "numpy",
                "bit_generator": "PCG64",
                "construction": "numpy.random.SeedSequence(entropy=seed, spawn_key=(package_id, stream_id))",
                "package_ids": dict(contract.PACKAGE_INDEX),
            },
            "streams": PACKAGE_STREAMS,
            "bootstrap_draws": 10000,
            "randomization_draws": 9999,
            "label_permutations": 999,
            "interval": {"level": 0.95, "sides": "two-sided", "method": "percentile"},
            "block_construction": {
                "ctcf_blocks": "src.intervention_study.intervention_clusters over the confirmation pairs (src.assay_stats.genomic_clusters, block_bp=1000000, joins overlapping windows and exact or reverse-complement inputs)",
                "test_blocks": "src.assay_stats.genomic_clusters(test names, test sequences) as in src.incremental_prediction.compare_readouts",
                "edit_aggregation": "average candidate edits within sequence, then genomic-block inference (as in src.intervention_study)",
                "native_clusters": "the archived 60 clusters of results/mapped_variant/cases.json",
            },
            "previous_stopping_decisions": {
                "native_endpoint_discovery": {
                    "status": native_stop["status"],
                    "next_action": native_stop["next_action"],
                    "source": "results/native_endpoint/summary.json",
                },
                "mapped_variant_gates": {"gates": native_summary["gates"], "source": f"{MAPPED}/summary.json"},
                "ctcf_validation_gate": "validation AUROC >= 0.6, passed in the archive (0.68585205078125)",
                "rule": "Round 3 reopens none of these gates; any outcome-informed change is a separately labeled exploratory analysis.",
            },
            "amendment_policy": "A resource amendment needs a new dated design commit before the affected results are examined. Outcome-informed changes are labeled exploratory.",
            "offline": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "downloads": "forbidden"},
        },
        "environment": {
            "python": "3.14",
            "packages": installed_versions(),
            "pinned_by": ["requirements-cpu.txt", "requirements-quality.txt"],
            "virtualenv": ".venv-cpu-check",
            "resources": {
                "free_disk_reserve_gib": 8,
                "additional_working_storage_cap_gib": 3,
                "models_loaded_at_once": 1,
                "precision": "float32 evaluation with gradients disabled",
                "torch_threads_initial": 8,
                "blas_threads": 1,
            },
            "machine_observed_by_planner": "i7-14700K, 20 cores, 28 logical processors, 32 GB RAM, about 16.7 GiB free on C: (planning observation, not enforced)",
            "determinism": "timing and peak memory are recorded in run metadata only",
        },
        "inputs": {
            "files": files,
            "models": models,
            "legacy_source": legacy,
            "package_inputs": {
                name: {"files": sorted(set(paths)), "models": package_models[name]} for name, paths in package_files.items()
            },
            "hash_policy": "sha256 over raw bytes; sha256_lf (text files) over bytes with CRLF read as LF and accepted on checkouts that convert line endings. Models live in the local Hugging Face cache and are found through HF_HUB_CACHE, HF_HOME or ~/.cache/huggingface/hub.",
            "archive_cross_checks": {
                "genome_sha256_recorded_in_archive": json.loads((root / f"{MAPPED}/model.json").read_text(encoding="utf-8")).get("genome_sha256"),
                "motif_sha256_recorded_in_archive": json.loads((root / f"{MAPPED}/model.json").read_text(encoding="utf-8")).get("motif_sha256"),
            },
        },
        "memberships": memberships,
        "scorer_reconstruction": {
            "source": "src.incremental_prediction.select_regularization on archived residuals, train and validation partitions, threadpoolctl BLAS limit 1",
            "seed": 1729,
            "grid": [0.01, 0.1, 1.0],
            "selected_c": scorer["c"],
            "classifier_sha256": scorer["classifier_sha256"],
            "validation_scores": scorer["validation_scores"],
            "auroc_abs_tol": 1e-12,
            "archived_test_auroc": selection["independent_test_auroc"],
            "archived_validation_auroc": selection["validation_auroc"],
            "archived_classifier_sha256": scorer_digests,
            "no_new_outcomes": "the replay reads only the archived residual cache and cohort table",
        },
        "packages": {
            "heads": heads_spec(fallback),
            "native": native_spec(),
            "transfer": transfer_spec(),
            "prediction": prediction_spec(scorer_digests),
        },
        "verification": {
            "runner_gate": "src.round3_contract.verify_run(package, freeze_commit) before any outcome is generated",
            "checks": [
                "design bytes hash to the pinned SHA-256 (CRLF read as LF) and validate structurally",
                "freeze commit descends from base_sha, is an ancestor of HEAD and carries byte-identical design bytes",
                "reviews.md at the freeze commit is marked FROZEN, not DRAFT",
                "the freeze commit contains no Round 3 output directory",
                "src, tools, design, plan and pinned requirement files are clean (no uncommitted or untracked change)",
                "results/, paper/sensitivity/ and paper/round2/ are byte-identical to the base commit",
                "every input the package reads, and the legacy modules it imports, hash to their frozen SHA-256",
                "memberships and counts recompute to the frozen values",
                "installed package versions equal the frozen versions",
                "outputs are allowlisted and none exists yet",
            ],
            "timing_before_freeze": "synthetic sequences only",
            "replay_before_freeze": "archived published numbers only",
        },
        "amendments": [],
    }


def build(out: Path, *, hf_cache: Path | None = None) -> bytes:
    if out.exists():
        raise contract.Round3Error(f"refusing to overwrite {out}")
    data = build_design_data(ROOT, hf_cache or contract.hf_cache_dir())
    raw = contract.encode_design(data)
    contract.load_design(raw)  # structure check before anything is written
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as handle:
        handle.write(raw)
    return raw


def check(path: Path, *, quick: bool, hf_cache: Path | None = None) -> None:
    raw = path.read_bytes()
    design = contract.load_design(raw)
    if quick:
        problems = contract.verify_inputs(
            design, ROOT, contract.PACKAGES, hf_cache=hf_cache, max_bytes=64 * 1024 * 1024
        )
        problems += contract.verify_memberships(design, ROOT)
        if problems:
            raise contract.Round3Error("quick check failed:\n" + "\n".join(problems))
        return
    regenerated = contract.encode_design(build_design_data(ROOT, hf_cache or contract.hf_cache_dir()))
    if contract.lf_normalize(raw) != regenerated:
        raise contract.Round3Error("design differs from a fresh inventory of the inputs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build", help="write the design (refuses to overwrite)")
    build_parser.add_argument("--out", type=Path, default=ROOT / contract.DESIGN_RELPATH)
    check_parser = sub.add_parser("check", help="check the design against the inputs")
    check_parser.add_argument("--design", type=Path, default=ROOT / contract.DESIGN_RELPATH)
    check_parser.add_argument("--quick", action="store_true")
    hash_parser = sub.add_parser("hash", help="print the design SHA-256")
    hash_parser.add_argument("--design", type=Path, default=ROOT / contract.DESIGN_RELPATH)
    verify_parser = sub.add_parser("verify", help="the gate every runner passes before generating outcomes")
    verify_parser.add_argument("--package", required=True, choices=contract.PACKAGES)
    verify_parser.add_argument("--freeze-commit", required=True)
    verify_parser.add_argument("--design-sha256", default=None)
    verify_parser.add_argument("--scorer", action="store_true", help="also refit and compare the archived scorer")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            raw = build(args.out)
            print(f"wrote {args.out} sha256 {contract.design_sha256(raw)}")
        elif args.command == "check":
            check(args.design, quick=args.quick)
            print("design check passed")
        elif args.command == "hash":
            print(contract.design_sha256(args.design.read_bytes()))
        else:
            receipt = contract.verify_run(
                args.package,
                args.freeze_commit,
                expected_design_sha256=args.design_sha256,
                check_scorer=args.scorer,
            )
            print(json.dumps(receipt, indent=2, sort_keys=True))
    except contract.Round3Error as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

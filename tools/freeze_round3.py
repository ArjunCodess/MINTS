"""Build, check and gate the Round 3 design (package F of ``docs/IMPROVEMENT_PLAN_R3.md``).

Commands::

    python tools/freeze_round3.py build --out paper/round3/design.json
    python tools/freeze_round3.py check [--quick]
    python tools/freeze_round3.py hash
    python tools/freeze_round3.py verify --package heads --design-sha256 HASH --entry-point tools/run_round3_heads.py

``build`` inventories the real archived inputs and the local Hugging Face cache (no network,
no download), recomputes memberships, replays the archived CTCF scorer, and writes the
design deterministically. It refuses to overwrite. ``check`` regenerates the design in
memory and requires it to equal the file byte for byte; ``--quick`` instead verifies the
structure, the inputs smaller than 64 MB, the legacy source and the memberships. ``verify``
is the gate that every runner calls: see ``src.round3_contract.verify_run``. The design pin is required, the
membership, scorer and environment checks are on by default and the freeze commit is derived from history.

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
# Every ``src/*.py`` and ``tools/*.py`` that exists at the base commit is pinned (see ``base_source_files``).
# These git-ignored local helpers exist on the planning machine only; Round 3 code never imports them.
IGNORED_LOCAL_TOOLS = [
    "tools/audit_headline_numbers.py",
    "tools/audit_submission.py",
    "tools/build_submission.py",
    "tools/minimal_example.py",
    "tools/package_submission.py",
    "tools/verify_clean_package.py",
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
    "heads": {
        "block_bootstrap": 0,
        "sign_flip": 1,
        "label_permutation": 2,
        "fallback_head_sampling": 3,
        "timing_sequences": 4,
        "readout_swap": 5,
    },
    "native": {"block_bootstrap": 0, "timing_sequences": 1},
    "transfer": {"block_bootstrap": 0},
    "prediction": {"block_bootstrap": 0},
}
FALLBACK_STREAM_ID = PACKAGE_STREAMS["heads"]["fallback_head_sampling"]
SYNTHETIC_TIMING_LENGTH = 204  # nt, the length of every archived confirmation sequence (chrN:start-end spans 204 bp)


# --------------------------------------------------------------------------- inventory


def base_source_files(root: Path) -> list[str]:
    """Every ``src`` and ``tools`` Python file tracked at the base commit, from git, in sorted order."""
    listing = contract.git(root, "ls-tree", "-r", "--name-only", contract.BASE_SHA, "--", "src", "tools").stdout
    return sorted(line for line in listing.splitlines() if line.strip())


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
            "promoted to confirmation. The sign-flip p-values are conditional on a symmetry assumption and are not design-based."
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
                    "paired_interval": (
                        "block bootstrap of the paired per-sequence difference (selected minus reference), using the same "
                        "shared resample array as the head intervals"
                    ),
                    "p_value": (
                        "two-sided add-one bootstrap p-value: with B = 10000 and theta*_k the paired contrast of resample k, "
                        "p = min(1, 2 * min((1 + #{theta*_k <= 0}) / (B + 1), (1 + #{theta*_k >= 0}) / (B + 1))); "
                        "Holm is applied to the two p-values (family A2)"
                    ),
                },
            },
            "bootstrap_recipe": {
                "draws": 10000,
                "resample_array": (
                    "drawn once, before any other draw of the block_bootstrap stream: idx = rng.integers(0, 45, size=(10000, 45)) "
                    "with the 45 blocks indexed in ascending block-code order (the codes of src.intervention_study."
                    "intervention_clusters); the same array is reused for every head interval and both contrasts"
                ),
                "statistic": (
                    "theta*_k = (sum over the 45 sampled blocks of the block sum of sequence values) / (sum of the sampled "
                    "blocks' sequence counts), the mean over the sequences of the resampled blocks, as in "
                    "src.assay_stats.cluster_draws"
                ),
                "interval": "percentile interval at 2.5% and 97.5% with numpy.percentile method='linear' (the default)",
                "order": "head intervals in layer-major head order, then the contrast vs_other_143, then vs_other_11_same_layer; no additional draws",
            },
            "multiplicity_null": {
                "statistic": (
                    "For head h let y_h be its 64 sequence values in the fixed sorted sequence order, ybar_h their mean and "
                    "CR0_h = sqrt(sum_g (sum_{i in g} (y_hi - ybar_h))^2) / 64 over the 45 genomic blocks g. "
                    "t_h = ybar_h / CR0_h. CR1 is not used: it would multiply the standard error by sqrt(45/44) (+1.1% on "
                    "the archived head 5/8 values), which is immaterial because the same statistic is recomputed per flip. "
                    "A head with CR0_h < 1e-12 gets t_h = 0, is flagged in the output and is never dropped."
                ),
                "procedure": (
                    "synchronized genomic-block sign flips on the raw sequence values: signs = rng.integers(0, 2, "
                    "size=(9999, 45)) * 2 - 1 drawn in one call from the sign_flip stream (a fresh generator, nothing drawn "
                    "before), blocks in ascending block-code order, one sign per block shared by all 144 heads. For flip k "
                    "every sequence value is multiplied by the sign of its block (no centering: the flip itself imposes the "
                    "zero-effect null), t*_hk = mean(flipped y_h) / CR0(flipped y_h) is recomputed with CR0 taken around the "
                    "flipped mean, and M*_k = max_h |t*_hk|."
                ),
                "adjusted_p": (
                    "reported for every head: p_adj,h = (1 + #{k : M*_k >= |t_h|}) / 10000, where t_h is that head's own "
                    "observed statistic; the selected head is one row of the table"
                ),
                "draws": 9999,
                "stream": "sign_flip",
                "assumptions": (
                    "These p-values are conditional on the assumption that block-level motif-minus-sham effects are "
                    "symmetric about zero under the zero-effect hypothesis, with exchangeable blocks; the shared signs "
                    "preserve dependence across heads. They are not design-based: no randomization assigned motif and sham "
                    "edits. The test is not a test that no head has any effect, and 64 sequences cannot establish symmetry."
                ),
            },
            "readout_dependence": {
                "permutations": 999,
                "primary_null": {
                    "stream": "readout_swap",
                    "name": "within-pair label swap",
                    "procedure": (
                        "the 512 archived training pairs (pair_id; each has one label-1 and one label-0 row on the same chromosome and "
                        "partition) are taken in ascending numeric order of the integer after the colon in pair_id (train:0, train:1, ..., train:10), each pair holding its two rows in cohort-file order; each of the 999 draws is one call "
                        "rng.integers(0, 2, size=512), and a pair whose draw is 1 has the two labels swapped. Class counts "
                        "per chromosome and the matching are preserved exactly."
                    ),
                },
                "sensitivity_null": {
                    "stream": "label_permutation",
                    "name": "unrestricted within-chromosome label permutation",
                    "procedure": (
                        "permute training labels within each training chromosome (chromosomes in plain Python string order, rows of a chromosome in cohort-file order, one "
                        "rng.permutation of the label vector per chromosome per draw), preserving every chromosome's class "
                        "counts but not the matched pairs; 999 draws; pre-declared sensitivity analysis, reported beside the primary null"
                    ),
                },
                "refit": (
                    "refit the original StandardScaler + LogisticRegression(C=0.01, class_weight=balanced, max_iter=3000, "
                    "random_state=1729) at the frozen C without re-selection; project the cached pooled residual "
                    "differences (patched minus corrupted, motif and sham) through each shuffled readout"
                ),
                "statistics": {
                    "selected_head": "head_effect of layer 5 / head 8 under the shuffled readout (signed)",
                    "across_head_maximum": "max over the 144 heads of the signed head_effect under the shuffled readout",
                    "studentized_maximum": "scale-free companion: max over the 144 heads of the signed t_h (CR0 studentized as above) under the shuffled readout",
                    "secondary": "max over the 144 heads of |head_effect| is reported as a descriptive companion",
                },
                "tail_fraction": "(1 + #{shuffled >= observed}) / (1 + 999), one-sided upper tail, for each null and each statistic",
                "reported": [
                    "convergence flag per fit",
                    "readout norm of every shuffled fit beside the true readout norm",
                    "quantiles 0.5, 0.9, 0.95, 0.99, 1.0 of each shuffled distribution",
                    "empirical tail fractions",
                ],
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
                    "procedure": "max |t| synchronized block sign flip (estimands.multiplicity_null), per-head adjusted p, FWER control at 0.05, conditional on the symmetry assumption",
                },
                {
                    "id": "A2_selected_head_contrasts",
                    "members": ["vs_other_143", "vs_other_11_same_layer"],
                    "procedure": "Holm over the two add-one two-sided paired-block bootstrap p-values defined in estimands.specificity.contrasts.p_value (B = 10000); report adjusted p and the unadjusted 95% intervals",
                },
            ],
            "readout_null": "the selected-head statistic and the across-head maximum, each against its own shuffled distribution under the primary within-pair swap null and the pre-declared sensitivity null; no further adjustment, reported descriptively",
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
            "optimized_vs_single_example": {
                "tolerance": "same working tolerance as the archived replay",
                "frozen_examples": (
                    "all 135 confirmation edits (motif and sham) for head 5/8, and the same 135 edits for head 0/0 and for "
                    "head 11/0, chosen now and not after any result"
                ),
                "heads": [[5, 8], [0, 0], [11, 0]],
            },
            "arithmetic_identity_abs": 1e-12,
            "cross_platform_float": {"rel_tol": 1e-9, "abs_tol": 1e-12},
        },
        "grids": {"layers": 12, "heads_per_layer": 12, "scheme": "edit", "direction": "denoise", "roles": ["motif", "sham"]},
        "fallback": {
            "trigger": "the frozen timing protocol (protocol.timing_protocol.heads) projects more than 12 hours for the full grid, decided before any new-head result is opened",
            "expectation": "the planner expects about 0.6 to 1.5 hours for the 38,880-pass grid (one idle-machine estimate, not a benchmark), so the fallback is expected to be unused",
            "action": "freeze the reduced grid by dated design amendment before opening results",
            "reduced_grid": {
                "heads": 45,
                "composition": "all 12 heads of layer 5 plus three heads per remaining layer, sampled without replacement",
                "sampling": "numpy PCG64 stream 'fallback_head_sampling'; heads sorted within each layer",
                "frozen_sample_excluding_layer_5": fallback_heads,
            },
            "claims": "the reduced comparison is reported without an exhaustive rank; the selected head is never replaced; the reduced-grid contrast (12 of 45 heads from layer 5, so the other-heads mean is layer-5 heavy) is not comparable to the full-grid contrast",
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
            "A detectable context-ablation response (criterion in estimands.detectable) establishes sensitivity to "
            "substantial context disruption only. It cannot validate real CTCF binding or single-nucleotide sensitivity. "
            "The previously failed native gate remains closed. The numerical floors are expected to be at or near zero on "
            "the archived CUDA numbers (archived maximum-logit repeat and identity errors are exactly 0.0 for all 438 "
            "queries), so exceedance counts are a diagnostic and the headline comparison is the ablation response against "
            "the archived sham scale. With about 42 non-special tokens per case and at least 9 on each side of every "
            "query, nearest-8 masking alters up to about 16 context tokens (about 38% of the sequence) and is expected to be clipped for no query; clipping is recorded."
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
                "identity_hook": (
                    "JS between an unhooked pass and a pass with an identity hook that replays the pass's own cached head "
                    "output; reported for head 0/0 (the component the archived identity control used) and for head 5/8 "
                    "(layer 5), separately"
                ),
            },
            "context_ablation": {
                "weak": {"id": "mask_nearest_2", "tokens_each_side": 2},
                "strong": {"id": "mask_nearest_8", "tokens_each_side": 8},
                "rule": (
                    "starting from the archived reference input of the case with the query position already masked as in "
                    "the archive, replace the token id of each of the nearest k non-special context tokens on each side of "
                    "the query by tokenizer.mask_token_id, positions preserved (adjacent masks are expected and allowed); "
                    "the query position is left as in the archive; special tokens are never replaced; record clipping at "
                    "sequence ends and the actual masked count per query"
                ),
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
                "resample_array": (
                    "drawn once from the block_bootstrap stream: idx = rng.integers(0, 60, size=(10000, 60)) with the 60 "
                    "clusters in ascending archived cluster id; reused for every interval below in the order weak, strong, "
                    "archived sham, strong minus weak, weak minus archived sham, strong minus archived sham; "
                    "percentile method 'linear'"
                ),
            },
            "detectable": {
                "definition": (
                    "An ablation strength is detectable iff the 95% paired cluster interval of (ablation cluster-mean JS "
                    "minus archived sham cluster-mean JS) has a lower bound above 0. Dose ordering is consistent iff the "
                    "lower bound of the strong-minus-weak interval is above 0. Both are descriptive criteria, not tests."
                ),
                "headline": "the ablation-minus-archived-sham intervals, with the archived variant and sham cluster means (about 0.0290 and 0.0131) and their contrast stated alongside",
                "otherwise": "if either criterion fails, the result is reported as not detectable or as inconsistent dose ordering, as observed",
            },
            "floor_exceedance": {
                "floor": "maximum over all 438 queries of max(repeat_forward JS, identity_hook JS)",
                "role": "diagnostic only; the floor is expected to be 0 or about 1e-16, so every nonzero response will exceed it",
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
            "archived_js_replay": {
                "rule": "|JS_replay - JS_archived| <= 1e-6 + 1e-3 * JS_archived, for every one of the 438 variant and 438 sham archived JS values",
                "separate_from": "the 2e-4 maximum-logit tolerance, which is an absolute bound on logits and is not applied to JS",
                "weak_check": (
                    "an archived JS below 1e-5 is counted and reported as weakly checked (the absolute term dominates); it "
                    "must still satisfy the rule and is never dropped; the maximum of |difference| / (1e-6 + 1e-3 * "
                    "JS_archived) is reported; a value above 1 stops the run"
                ),
                "basis": "JS is second order in the logit error, so a bound relative to the archived value is attainable; the rule is fixed now and chosen from no outcome",
            },
            "maximum_logit_implementation_check_abs": 2e-4,
            "js_independent_recompute_abs": 1e-12,
            "precision": "float32 forward, float64 JS, TF32 off, gradients disabled",
        },
        "grids": {"tokens_each_side": [2, 8]},
        "fallback": {
            "trigger": "the frozen timing protocol (protocol.timing_protocol.native) projects more than 3 hours",
            "expectation": "about 3,066 forwards, minutes of compute; the fallback is expected to be unused",
            "action": "process cases in archived order and report the completed prefix only after a dated design amendment; never subsample after seeing results",
        },
        "outputs": _outputs("native", 30, "400 MB"),
        "acceptance_checks": [
            "replay archived variant and sham divergences within the frozen JS rule (tolerances.archived_js_replay)",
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
                "edit_local": (
                    "mismatches restricted to the tokens overlapping the edit; the edit-local token width (the number of "
                    "tokens whose nucleotide interval overlaps the edit) is reported per tokenizer and is the informative "
                    "quantity. The interval definition and the category semantics follow tools/count_historical_correspondence.py "
                    "(pinned) exactly."
                ),
                "expectation": (
                    "Declared before the run: the NT v2 tokenizer tiles non-overlapping 6-mers plus <cls>, so a "
                    "single-nucleotide substitution of equal length changes exactly one token and keeps the token count. "
                    "Strict correspondence for NT is therefore expected to be about 100% by construction, except around "
                    "ambiguous bases and terminal fragments. A near-100% NT result is not a finding about robustness."
                ),
                "held_out": "the 10 held-out TATA pairs are reported separately and never pooled",
                "span_reconstruction": "nucleotide spans are rebuilt from the tokens actually emitted; verify complete coverage, ambiguous bases, special tokens and terminal fragments; report the affected denominator when reconstruction fails",
            },
            "prediction_transfer": {
                "representation": (
                    "outputs.hidden_states[-1] of the NT v2 100M encoder (output_hidden_states=True; the last tuple element, "
                    "which includes the final emb_layer_norm_after; it is not hidden_states[-2] and not an unnormalized layer "
                    "output), mean-pooled over attention_mask tokens, for the 1,536 archived cohort rows. The NT tokenizer "
                    "emits only <cls> as a special token; it is included in the pool and padding is excluded. DNABERT-2 "
                    "reference: the archived probe_layer=11 of 12 layer outputs is already the last layer, so 'last layer' "
                    "means the same relative depth for both checkpoints."
                ),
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
        "grids": {"C": [0.01, 0.1, 1.0], "pooling": "mean", "layer": "hidden_states[-1]"},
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
                "model": (
                    "StandardScaler + LogisticRegression(solver='saga', l1_ratio=0.5, C=C, class_weight='balanced', "
                    "tol=1e-5, max_iter=10000, random_state=20261223) with no penalty argument: in scikit-learn 1.8.0 "
                    "penalty='elasticnet' is deprecated (FutureWarning, removal in 1.10) and l1_ratio in (0, 1) alone selects "
                    "the identical elastic-net objective (checked on synthetic data before the freeze)"
                ),
                "solver_policy": (
                    "Solver, tolerance, iteration cap and grid are fixed here and are never tuned. Warnings do not change "
                    "behavior. Nonconvergence (n_iter_ == max_iter) is reported, not repaired. Nonconvergence at C = 1 is "
                    "expected because saga did not converge at 10,000 iterations on the archived residual features in a "
                    "pre-freeze convergence-only check. If the selected model is unconverged it is reported as provisional "
                    "and a pre-declared companion selection among converged fits only is reported beside it."
                ),
                "ties": "a tie is exact float equality of validation AUROC; the smallest C wins",
                "budget": "about 10 to 15 minutes of fitting for the three feature sets",
                "grid_C": [0.01, 0.1, 1.0],
                "selection": "highest validation AUROC; ties (exact float equality) go to the smallest C; the grid is never expanded after inspection",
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
        "fallback": {
            "nonconvergence": "report the flag and the unconverged result as provisional, plus the converged-only companion selection; no change of solver, tolerance, iteration cap or grid"
        },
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
    legacy = inventory_files(root, base_source_files(root))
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
            "sign_flip_symmetry": "A1 sign-flip p-values are conditional on symmetry about zero of block-level effects; they are not design-based.",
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
            "amendment_policy": (
                "A resource amendment needs a new dated design commit before the affected results are examined. "
                "Outcome-informed changes are labeled exploratory. An amendment is one commit that appends exactly one "
                "entry {date, package, parent_design_sha256, text} to design.amendments, changes nothing outside "
                "packages[<that package>] and amendments (every other package, protocol, inputs, memberships, scorer and "
                "environment subtree stays byte-equal), carries reviews.md with Status: FROZEN and the new design SHA-256, "
                "and is made before that package has any retained output other than receipts. The runner of the touched "
                "package pins the new design SHA-256."
            ),
            "timing_protocol": {
                "rule": "timing uses synthetic sequences only and its projection is the only input to the fallback triggers",
                "heads": {
                    "sequences": 16,
                    "sequence_source": f"{SYNTHETIC_TIMING_LENGTH} nt sequences: rng.integers(0, 4, size=(16, {SYNTHETIC_TIMING_LENGTH})) from stream timing_sequences mapped to ACGT (the archived confirmation sequences are 204 nt); the corrupted sequence differs at the 19 nt positions 3 to 22 by the complement base, the sham edit by the transition base at the same positions (timing only, no outcome)",
                    "unit": "evaluate_pair of the original single-example code path for head 5/8, motif and sham roles, CPU, torch threads 8",
                    "repeats": "1 untimed warm-up pass over the 16 sequences, then 3 timed passes; the median over the 48 timed per-sequence times",
                    "projection": "projected_hours = median_seconds_per_edit_pair * 144 * 135 / 3600, where one edit pair is the motif and sham patched pass of one head",
                    "trigger_hours": 12,
                    "planner_expectation": "about 0.6 to 1.5 hours (single idle-machine estimate, not a benchmark)",
                },
                "native": {
                    "sequences": 16,
                    "sequence_source": f"{SYNTHETIC_TIMING_LENGTH} nt sequences: rng.integers(0, 4, size=(16, {SYNTHETIC_TIMING_LENGTH})) from stream timing_sequences mapped to ACGT",
                    "unit": "one masked-position forward of DNABERT-2 on CPU, torch threads 8",
                    "repeats": "1 untimed warm-up pass over the 16 sequences, then 3 timed passes; the median over the 48 timed per-sequence times",
                    "projection": "projected_hours = median_seconds_per_forward * 438 * 7 / 3600 (baseline, repeat, identity hook, weak, strong, archived variant and sham replay)",
                    "trigger_hours": 3,
                },
            },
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
            "legacy_source_policy": "every src/*.py and tools/*.py tracked at base_sha is pinned (including src/__init__.py); the gate rejects any modification, deletion, type change or replacement of them after the base; additions such as src/round3_*.py are allowed",
            "ignored_local_tools": IGNORED_LOCAL_TOOLS,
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
            "runner_gate": "src.round3_contract.verify_run(package, expected_design_sha256=...) before any outcome is generated; the design pin is required and the membership, scorer and environment checks are on by default",
            "checks": [
                "design bytes hash to the pinned SHA-256 (CRLF read as LF; the runner must supply the pin) and validate structurally",
                "reviews.md carries exactly one structured line 'Status: DRAFT|FROZEN', the FROZEN status, an approved verdict on every reviewer row and the design SHA-256 of its own commit",
                "the freeze commit is derived as the first commit after the base whose tree holds design.json and a FROZEN reviews.md with the matching hash; a caller-supplied commit must equal it",
                "freeze commit descends from base_sha, is an ancestor of HEAD, and contains no Round 3 output directory",
                "every later design.json commit is a valid one-package amendment of its parent (amendments list, parent hash, other subtrees byte-equal, FROZEN reviews with the new hash, no retained output of the touched package)",
                "src, tools, design, plan and pinned requirement files are clean, with no uncommitted, untracked or ignored (outside the declared local tools) file in src or tools",
                "every src and tools file tracked at the base commit is pinned and unmodified, undeleted and unreplaced since the base (additions such as round3 modules are allowed)",
                "the gate files (src/round3_contract.py, tools/freeze_round3.py) are unchanged since the freeze commit",
                "results/, paper/sensitivity/ and paper/round2/ are byte-identical to the base commit",
                "every input the package reads, and every pinned source file, hash to their frozen SHA-256",
                "the optional runner entry points import only pinned or Round 3 modules (AST import closure)",
                "memberships and counts recompute to the frozen values; the archived scorer replays to its frozen digest",
                "installed package versions equal the frozen versions",
                "outputs are allowlisted, none exists yet, no earlier run of the package is unfinished, and no committed output was deleted since the freeze",
            ],
            "gate_files": list(contract.GATE_FILES),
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
    verify_parser.add_argument("--freeze-commit", default=None, help="optional; must equal the commit derived from history")
    verify_parser.add_argument("--design-sha256", required=True, help="the design SHA-256 the runner pins")
    verify_parser.add_argument("--no-scorer", action="store_true", help="skip the scorer refit (diagnostics only; recorded in the receipt)")
    verify_parser.add_argument("--entry-point", action="append", required=True, help="runner file whose import closure is checked (required)")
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
                check_scorer=not args.no_scorer,
                entry_points=args.entry_point,
            )
            print(json.dumps(receipt, indent=2, sort_keys=True))
    except contract.Round3Error as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

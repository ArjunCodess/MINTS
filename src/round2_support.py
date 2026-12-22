"""Observed support for the archived matched-case contrasts."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import fsum
from typing import Literal, TypedDict

Cohort = Literal["original4096", "expansion"]


@dataclass(frozen=True, kw_only=True)
class SupportRow:
    variant_id: str
    cohort: Cohort
    chrom: str
    reference: str
    alternate: str
    reference_verified: bool
    motif_eligible: bool
    correspondence_eligible: bool
    matched_control: bool
    reason: str
    trinucleotide_candidates: int
    cluster: int | None
    variant_divergence: float | None
    sham_divergence: float | None
    contrast: float | None


@dataclass(frozen=True, kw_only=True)
class OpportunityBin:
    id: str
    minimum: int
    maximum: int | None


@dataclass(frozen=True, kw_only=True)
class SupportCounts:
    eligible: int
    matched: int
    unmatched: int
    distinct_matched_clusters: int


@dataclass(frozen=True, kw_only=True)
class StratumGate:
    minimum_distinct_matched_clusters: int
    minimum_unmatched: int


@dataclass(frozen=True, kw_only=True)
class PublicationGate:
    minimum_eligible_fraction: float
    minimum_matched_fraction: float
    minimum_cluster_ess: int
    maximum_cluster_weight: float


@dataclass(frozen=True, kw_only=True)
class SupportDesign:
    covariates: tuple[str, ...]
    cohort_order: tuple[Cohort, ...]
    opportunity_bins: tuple[OpportunityBin, ...]
    stratum_axes: tuple[str, ...]
    marginal_axes: tuple[str, ...]
    transition_pairs: tuple[str, ...]
    substitution_class_order: tuple[str, ...]
    expected_counts: SupportCounts
    stratum_gate: StratumGate
    publication_gate: PublicationGate
    stratum_failure_order: tuple[str, ...]
    publication_failure_order: tuple[str, ...]


class CountResult(TypedDict):
    eligible: int
    matched: int
    unmatched: int
    distinct_matched_clusters: int


class MarginalResult(CountResult):
    match_rate: float | None


class StratumResult(MarginalResult):
    status: Literal["retained", "unsupported"]
    reasons: list[str]


class AuditGates(TypedDict):
    retained_eligible: int
    retained_matched: int
    eligible_fraction: float
    matched_fraction: float
    cluster_ess: float | None
    largest_cluster_weight: float | None
    publish: bool
    reasons: list[str]


class Estimands(TypedDict):
    standardized_mean: float | None
    retained_matched_case_mean: float | None
    all_matched_case_mean: float | None


class WeightRow(TypedDict):
    variant_id: str
    cluster: int
    weight: float


class SupportResult(TypedDict):
    scope: str
    counts: CountResult
    strata: dict[Cohort, dict[str, StratumResult]]
    marginals: dict[str, dict[str, MarginalResult]]
    audit_gates: AuditGates
    estimands: Estimands
    weights: list[WeightRow]


def _counts(rows: Sequence[SupportRow]) -> CountResult:
    clusters = [row.cluster for row in rows if row.matched_control]
    return {
        "eligible": len(rows),
        "matched": len(clusters),
        "unmatched": len(rows) - len(clusters),
        "distinct_matched_clusters": len(set(clusters)),
    }


def _with_rate(counts: CountResult) -> MarginalResult:
    return {
        **counts,
        "match_rate": counts["matched"] / counts["eligible"]
        if counts["eligible"]
        else None,
    }


def audit_support(rows: Sequence[SupportRow], design: SupportDesign) -> SupportResult:
    """Audit the validated correspondence-eligible projection of the archive."""
    by_stratum: dict[tuple[Cohort, str], list[SupportRow]] = defaultdict(list)
    by_chrom: dict[str, list[SupportRow]] = defaultdict(list)
    by_substitution: dict[str, list[SupportRow]] = defaultdict(list)
    matched_scores: dict[str, tuple[int, float]] = {}
    seen: set[str] = set()
    for row in sorted(rows, key=lambda row: row.variant_id):
        if row.variant_id in seen:
            raise ValueError(f"Duplicate support row {row.variant_id!r}")
        seen.add(row.variant_id)
        if not (
            row.reference_verified
            and row.motif_eligible
            and row.correspondence_eligible
        ):
            raise ValueError(
                f"Support row {row.variant_id!r} is outside the correspondence risk set"
            )
        scores = (
            row.cluster,
            row.variant_divergence,
            row.sham_divergence,
            row.contrast,
        )
        if row.matched_control:
            if (
                row.cluster is None
                or row.variant_divergence is None
                or row.sham_divergence is None
                or row.contrast is None
            ):
                raise ValueError(f"Missing matched scores for {row.variant_id!r}")
            matched_scores[row.variant_id] = (row.cluster, row.contrast)
        elif any(score is not None for score in scores):
            raise ValueError(f"Unexpected scores for unmatched row {row.variant_id!r}")

        opportunity = next(
            (
                bin_.id
                for bin_ in design.opportunity_bins
                if bin_.minimum <= row.trinucleotide_candidates
                and (
                    bin_.maximum is None or row.trinucleotide_candidates <= bin_.maximum
                )
            ),
            None,
        )
        if opportunity is None or row.cohort not in design.cohort_order:
            raise ValueError(f"No support stratum for {row.variant_id!r}")
        by_stratum[row.cohort, opportunity].append(row)
        by_chrom[row.chrom].append(row)
        pair = row.reference + row.alternate
        substitution = (
            "transition" if pair in design.transition_pairs else "transversion"
        )
        by_substitution[substitution].append(row)

    counts = _counts(rows)
    actual_counts = SupportCounts(**counts)
    if actual_counts != design.expected_counts:
        raise ValueError(
            f"Support counts {actual_counts} differ from {design.expected_counts}"
        )

    strata: dict[Cohort, dict[str, StratumResult]] = {}
    retained: list[tuple[list[SupportRow], int]] = []
    stratum_gate = design.stratum_gate
    for cohort in design.cohort_order:
        strata[cohort] = {}
        for bin_ in design.opportunity_bins:
            group = by_stratum[cohort, bin_.id]
            summary = _with_rate(_counts(group))
            failures = {
                "insufficient_matched_clusters": summary["distinct_matched_clusters"]
                < stratum_gate.minimum_distinct_matched_clusters,
                "insufficient_unmatched": summary["unmatched"]
                < stratum_gate.minimum_unmatched,
            }
            reasons = [code for code in design.stratum_failure_order if failures[code]]
            strata[cohort][bin_.id] = {
                **summary,
                "status": "unsupported" if reasons else "retained",
                "reasons": reasons,
            }
            if not reasons:
                retained.append((group, summary["matched"]))

    retained_eligible = sum(len(group) for group, _ in retained)
    retained_matched = sum(matched for _, matched in retained)
    eligible_fraction = (
        retained_eligible / counts["eligible"] if counts["eligible"] else 0.0
    )
    matched_fraction = (
        retained_matched / counts["matched"] if counts["matched"] else 0.0
    )
    weights: list[WeightRow] = []
    cluster_weights: dict[int, Fraction] = defaultdict(Fraction)
    for group, matched in retained:
        # Keep cluster sums exact through the ESS calculation at inclusive gate edges.
        weight = Fraction(len(group), retained_eligible * matched)
        for row in group:
            if row.matched_control:
                cluster, _ = matched_scores[row.variant_id]
                weights.append(
                    {
                        "variant_id": row.variant_id,
                        "cluster": cluster,
                        "weight": float(weight),
                    }
                )
                cluster_weights[cluster] += weight

    weights.sort(key=lambda row: row["variant_id"])
    cluster_ess = None
    largest_cluster_weight = None
    if cluster_weights:
        squared_sum = sum(weight**2 for weight in cluster_weights.values())
        cluster_ess = float(1 / squared_sum)
        largest_cluster_weight = float(max(cluster_weights.values()))

    gate = design.publication_gate
    publication_failures = {
        "no_retained_strata": not retained,
        "insufficient_eligible_fraction": eligible_fraction
        < gate.minimum_eligible_fraction,
        "insufficient_matched_fraction": matched_fraction
        < gate.minimum_matched_fraction,
        "insufficient_cluster_ess": cluster_ess is not None
        and cluster_ess < gate.minimum_cluster_ess,
        "excessive_cluster_weight": (
            largest_cluster_weight is not None
            and largest_cluster_weight > gate.maximum_cluster_weight
        ),
    }
    reasons = [
        code for code in design.publication_failure_order if publication_failures[code]
    ]
    publish = not reasons
    contrasts = (
        [matched_scores[row["variant_id"]][1] for row in weights] if publish else []
    )
    return {
        "scope": "Finite-archive descriptive comparison of matched contrasts under different composition.",
        "counts": counts,
        "strata": strata,
        "marginals": {
            "chrom": {
                chrom: _with_rate(_counts(by_chrom[chrom]))
                for chrom in sorted(by_chrom)
            },
            "substitution_class": {
                name: _with_rate(_counts(by_substitution[name]))
                for name in design.substitution_class_order
            },
        },
        "audit_gates": {
            "retained_eligible": retained_eligible,
            "retained_matched": retained_matched,
            "eligible_fraction": eligible_fraction,
            "matched_fraction": matched_fraction,
            "cluster_ess": cluster_ess,
            "largest_cluster_weight": largest_cluster_weight,
            "publish": publish,
            "reasons": reasons,
        },
        "estimands": {
            "standardized_mean": (
                fsum(
                    row["weight"] * contrast
                    for row, contrast in zip(weights, contrasts)
                )
                if publish
                else None
            ),
            "retained_matched_case_mean": fsum(contrasts) / retained_matched
            if publish
            else None,
            "all_matched_case_mean": (
                fsum(contrast for _, contrast in matched_scores.values())
                / counts["matched"]
                if matched_scores
                else None
            ),
        },
        "weights": weights,
    }

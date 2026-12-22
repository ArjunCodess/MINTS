import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.round2_support import (
    Cohort,
    OpportunityBin,
    PublicationGate,
    StratumGate,
    SupportCounts,
    SupportDesign,
    SupportRow,
    audit_support,
)


@pytest.fixture
def design() -> SupportDesign:
    path = Path(__file__).resolve().parents[1] / "paper/round2/design.json"
    fields = json.loads(path.read_text(encoding="utf-8"))["support"]
    return SupportDesign(
        **{
            key: tuple(value)
            for key, value in fields.items()
            if isinstance(value, list) and key != "opportunity_bins"
        },
        opportunity_bins=tuple(
            OpportunityBin(**item) for item in fields["opportunity_bins"]
        ),
        expected_counts=SupportCounts(**fields["expected_counts"]),
        stratum_gate=StratumGate(**fields["stratum_gate"]),
        publication_gate=PublicationGate(**fields["publication_gate"]),
    )


def _group(
    opportunity: int,
    clusters: list[int],
    unmatched: int,
    *,
    cohort: Cohort = "original4096",
    contrast: float = 0.25,
) -> list[SupportRow]:
    return [
        SupportRow(
            variant_id=f"{cohort}-{opportunity}-{index:02}",
            cohort=cohort,
            chrom="chr2" if cluster is None else "chr10",
            reference="A",
            alternate="C" if cluster is None else "G",
            reference_verified=True,
            motif_eligible=True,
            correspondence_eligible=True,
            matched_control=cluster is not None,
            reason="synthetic",
            trinucleotide_candidates=opportunity,
            cluster=cluster,
            variant_divergence=0.25 + contrast if cluster is not None else None,
            sham_divergence=0.25 if cluster is not None else None,
            contrast=contrast if cluster is not None else None,
        )
        for index, cluster in enumerate([*clusters, *([None] * unmatched)])
    ]


def _with_counts(design: SupportDesign, rows: list[SupportRow]) -> SupportDesign:
    matched = [row for row in rows if row.matched_control]
    return replace(
        design,
        expected_counts=SupportCounts(
            eligible=len(rows),
            matched=len(matched),
            unmatched=len(rows) - len(matched),
            distinct_matched_clusters=len({row.cluster for row in matched}),
        ),
    )


def test_frozen_archive_count_contract(design: SupportDesign) -> None:
    assert design.expected_counts == SupportCounts(
        eligible=433,
        matched=61,
        unmatched=372,
        distinct_matched_clusters=60,
    )
    assert design.expected_counts.eligible == (
        design.expected_counts.matched + design.expected_counts.unmatched
    )
    with pytest.raises(ValueError, match="Support counts"):
        audit_support(_group(0, [1], 2), design)


def test_no_support_preserves_all_match_zero_match_and_empty_strata(
    design: SupportDesign,
) -> None:
    rows = _group(0, list(range(5)), 0) + _group(1, [], 5)
    result = audit_support(rows, _with_counts(design, rows))
    assert list(result["strata"]) == ["original4096", "expansion"]
    for cohort in result["strata"].values():
        assert list(cohort) == ["0", "1", "2+"]
    all_match = result["strata"]["original4096"]["0"]
    assert all_match == {
        "eligible": 5,
        "matched": 5,
        "unmatched": 0,
        "distinct_matched_clusters": 5,
        "match_rate": 1.0,
        "status": "unsupported",
        "reasons": ["insufficient_unmatched"],
    }
    zero_match = result["strata"]["original4096"]["1"]
    assert zero_match["match_rate"] == 0.0
    assert zero_match["reasons"] == ["insufficient_matched_clusters"]
    empty = result["strata"]["expansion"]["2+"]
    assert empty["match_rate"] is None
    assert empty["reasons"] == [
        "insufficient_matched_clusters",
        "insufficient_unmatched",
    ]
    assert result["audit_gates"] == {
        "retained_eligible": 0,
        "retained_matched": 0,
        "eligible_fraction": 0.0,
        "matched_fraction": 0.0,
        "cluster_ess": None,
        "largest_cluster_weight": None,
        "publish": False,
        "reasons": [
            "no_retained_strata",
            "insufficient_eligible_fraction",
            "insufficient_matched_fraction",
        ],
    }
    assert result["estimands"] == {
        "standardized_mean": None,
        "retained_matched_case_mean": None,
        "all_matched_case_mean": 0.25,
    }
    assert result["weights"] == []
    assert list(result["marginals"]) == ["chrom", "substitution_class"]
    assert list(result["marginals"]["chrom"]) == ["chr10", "chr2"]
    substitutions = result["marginals"]["substitution_class"]
    assert list(substitutions) == ["transition", "transversion"]
    assert substitutions["transition"]["match_rate"] == 1.0
    assert substitutions["transversion"]["match_rate"] == 0.0


def test_zero_matched_denominator(design: SupportDesign) -> None:
    rows = _group(0, [], 1)
    result = audit_support(rows, _with_counts(design, rows))
    assert result["audit_gates"]["matched_fraction"] == 0.0
    assert result["estimands"]["all_matched_case_mean"] is None
    assert result["marginals"]["substitution_class"]["transition"]["match_rate"] is None


def test_stratum_gate_uses_distinct_clusters_and_unmatched_count(
    design: SupportDesign,
) -> None:
    rows = (
        _group(0, [0, 1, 2, 3, 4], 5)
        + _group(1, [0, 1, 2, 3, 3], 5)
        + _group(2, [0, 1, 2, 3, 4], 4)
    )
    design = _with_counts(design, rows)
    result = audit_support(rows, design)
    strata = result["strata"]["original4096"]
    assert strata["0"]["status"] == "retained"
    assert strata["1"]["reasons"] == ["insufficient_matched_clusters"]
    assert strata["2+"]["reasons"] == ["insufficient_unmatched"]

    changed = [replace(rows[0], cluster=5), *rows[1:]]
    with pytest.raises(ValueError, match="distinct_matched_clusters"):
        audit_support(changed, design)


def test_hand_weighted_means_and_repeated_clusters(design: SupportDesign) -> None:
    rows = (
        _group(0, [0, 1, 2, 3, 4], 5)
        + _group(3, [0, 5, 6, 7, 8], 15, cohort="expansion", contrast=-0.25)
        + _group(1, [9], 0, contrast=0.5)
    )
    design = replace(
        _with_counts(design, rows),
        publication_gate=replace(
            design.publication_gate, minimum_cluster_ess=7, maximum_cluster_weight=0.2
        ),
    )
    result = audit_support(rows, design)
    assert result["counts"] == {
        "eligible": 31,
        "matched": 11,
        "unmatched": 20,
        "distinct_matched_clusters": 10,
    }
    assert result["strata"]["original4096"]["0"]["status"] == "retained"
    assert result["strata"]["expansion"]["2+"]["status"] == "retained"
    gates = result["audit_gates"]
    assert gates["publish"]
    assert gates["cluster_ess"] == pytest.approx(225 / 29)
    assert gates["largest_cluster_weight"] == 0.2
    assert [row["weight"] for row in result["weights"]] == pytest.approx(
        [2 / 15] * 5 + [1 / 15] * 5
    )
    ids = [row["variant_id"] for row in result["weights"]]
    assert ids == sorted(ids)
    assert result["estimands"] == pytest.approx(
        {
            "standardized_mean": -1 / 12,
            "retained_matched_case_mean": 0.0,
            "all_matched_case_mean": 0.5 / 11,
        }
    )
    assert json.dumps(result, allow_nan=False) == json.dumps(
        audit_support(list(reversed(rows)), design),
        allow_nan=False,
    )

    changed = [
        replace(
            row,
            contrast=-row.contrast,
            variant_divergence=0.25,
            sham_divergence=row.variant_divergence,
        )
        if row.contrast is not None
        else row
        for row in rows
    ]
    changed_result = audit_support(changed, design)
    assert changed_result == {**result, "estimands": changed_result["estimands"]}
    assert changed_result["estimands"]["standardized_mean"] == pytest.approx(1 / 12)


def test_inclusive_publication_coverage_and_ess(design: SupportDesign) -> None:
    rows = (
        _group(0, list(range(20)), 20)
        + _group(1, list(range(20, 40)), 0)
        + _group(2, [], 20)
    )
    design = _with_counts(design, rows)
    assert audit_support(rows, design)["audit_gates"] == {
        "retained_eligible": 40,
        "retained_matched": 20,
        "eligible_fraction": 0.5,
        "matched_fraction": 0.5,
        "cluster_ess": 20.0,
        "largest_cluster_weight": 0.05,
        "publish": True,
        "reasons": [],
    }
    below = rows + _group(0, [40], 0, cohort="expansion")
    result = audit_support(below, _with_counts(design, below))
    assert result["audit_gates"]["reasons"] == [
        "insufficient_eligible_fraction",
        "insufficient_matched_fraction",
    ]
    assert result["estimands"] == {
        "standardized_mean": None,
        "retained_matched_case_mean": None,
        "all_matched_case_mean": 0.25,
    }


def test_inclusive_maximum_weight_and_failed_weight_gates(
    design: SupportDesign,
) -> None:
    rows = _group(0, list(range(10)), 5)
    design = _with_counts(design, rows)
    result = audit_support(rows, design)
    assert result["audit_gates"]["largest_cluster_weight"] == 0.10
    assert result["audit_gates"]["reasons"] == ["insufficient_cluster_ess"]
    repeated = [replace(rows[0], cluster=1), *rows[1:]]
    result = audit_support(repeated, _with_counts(design, repeated))
    assert result["audit_gates"]["reasons"] == [
        "insufficient_cluster_ess",
        "excessive_cluster_weight",
    ]
    assert result["estimands"]["standardized_mean"] is None
    assert result["estimands"]["retained_matched_case_mean"] is None
    assert len(result["weights"]) == 10


def test_rejects_invalid_projected_joins(design: SupportDesign) -> None:
    matched, unmatched = _group(0, [1], 1)
    design = _with_counts(design, [matched, unmatched])
    with pytest.raises(ValueError, match="Duplicate support row"):
        audit_support([matched, matched], design)
    for invalid in (
        replace(matched, cluster=None),
        replace(matched, variant_divergence=None),
        replace(matched, sham_divergence=None),
        replace(matched, contrast=None),
    ):
        with pytest.raises(ValueError, match="Missing matched scores"):
            audit_support([invalid, unmatched], design)
    with pytest.raises(ValueError, match="Unexpected scores"):
        audit_support([matched, replace(unmatched, contrast=0.25)], design)
    with pytest.raises(ValueError, match="outside the correspondence risk set"):
        audit_support(
            [matched, replace(unmatched, correspondence_eligible=False)], design
        )

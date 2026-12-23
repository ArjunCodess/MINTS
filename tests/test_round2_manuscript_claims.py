"""Typed Round 2 values in the manuscript, README, docs and venue generator must equal the saved bundle.

The tests read the tracked bundle in paper/round2 only. They run no model and use no network.
"""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "paper/round2"
SEED = 2026122202


def load(name: str):
    return json.loads((R2 / name).read_text(encoding="utf-8"))


SUPPORT = load("support.json")
BENCH = load("benchmark.json")
SMOKE = load("benchmark_smoke.json")
LINEAGE = load("lineage.json")
DESIGN_SHA = hashlib.sha256((R2 / "design.json").read_bytes()).hexdigest()


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def f4(value: float) -> str:
    return f"{value:.4f}"


def f6(value: float) -> str:
    return f"{abs(value):.6f}"


LAYOUT = {"archive": 0, "stress": 1}
REGIME = {"independent": 0, "clustered": 1, "skewed": 2, "shock": 3}
METHODS = ("cluster_percentile_bootstrap", "cluster_sign_flip", "cluster_t", "paired_case_t")


def row(layout: str, regime: str, effect_id: int, method: str) -> dict:
    found = [
        r for r in BENCH["rows"]
        if (r["layout_id"], r["regime_id"], r["effect_id"], r["method"]) == (LAYOUT[layout], REGIME[regime], effect_id, method)
    ]
    assert len(found) == 1
    return found[0]


def rate(layout: str, regime: str, method: str, kind: str = "rejection", effect_id: int = 0) -> dict:
    return row(layout, regime, effect_id, method)[kind]


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def interval_text(r: dict) -> str:
    low, high = r["mc_interval"]
    return f"[{f4(low)}, {f4(high)}]"


# ---------------------------------------------------------------- bundle self-consistency

def test_design_hash_seed_and_grid_are_consistent_across_the_bundle():
    assert LINEAGE["design"]["sha256"] == DESIGN_SHA == "88d61f4e58a39f9307e974f50502e85b9db2bcc4f1b3f9d4be49f0921f3e304a"
    for report in (SUPPORT, BENCH, SMOKE):
        assert report["design_sha256"] == DESIGN_SHA
    design = load("design.json")
    assert design["benchmark"]["rng"]["base_seed"] == SEED
    assert (BENCH["profile"], SMOKE["profile"]) == ("full", "smoke")
    assert len(BENCH["rows"]) == len(SMOKE["rows"]) == 160
    assert {(r["layout_id"], r["regime_id"], r["effect_id"]) for r in BENCH["rows"]}.__len__() == 40
    assert {r["replicates"] for r in BENCH["rows"]} == {2000}
    assert {r["bootstrap_draws"] for r in BENCH["rows"]} == {0, 999}
    assert {r["sign_flip_draws"] for r in BENCH["rows"]} == {0, 999}
    assert {r["replicates"] for r in SMOKE["rows"]} == {12}
    assert BENCH["diagnostics"]["normal_t_calibration"] == {"status": "pass", "rejection_pass": True, "coverage_pass": True}
    assert SMOKE["diagnostics"]["normal_t_calibration"]["status"] == "not_run"
    assert [layout["sizes"] for layout in BENCH["layouts"]] == [[1] * 59 + [2], [3] * 20]


def test_wilson_intervals_and_counts_match_an_independent_formula():
    for r in BENCH["rows"]:
        for kind in ("rejection", "coverage"):
            entry = r[kind]
            if entry is None:
                assert kind == "coverage" and r["method"] == "cluster_sign_flip"
                continue
            assert entry["denominator"] == r["replicates"] == 2000
            assert entry["rate"] == entry["successes"] / entry["denominator"]
            low, high = wilson(entry["successes"], entry["denominator"])
            assert math.isclose(low, entry["mc_interval"][0], rel_tol=1e-9, abs_tol=1e-12)
            assert math.isclose(high, entry["mc_interval"][1], rel_tol=1e-9, abs_tol=1e-12)


def test_support_report_reconciles_and_gates_pass():
    counts, gates, est = SUPPORT["counts"], SUPPORT["audit_gates"], SUPPORT["estimands"]
    assert counts == {"eligible": 433, "matched": 61, "unmatched": 372, "distinct_matched_clusters": 60}
    cells = [cell for cohort in SUPPORT["strata"].values() for cell in cohort.values()]
    assert len(cells) == 6
    assert sum(c["eligible"] for c in cells) == 433 and sum(c["matched"] for c in cells) == 61
    assert all(c["eligible"] == c["matched"] + c["unmatched"] for c in cells)
    retained = [c for c in cells if c["status"] == "retained"]
    assert len(retained) == 3
    assert sum(c["eligible"] for c in retained) == gates["retained_eligible"] == 313
    assert sum(c["matched"] for c in retained) == gates["retained_matched"] == 60
    assert gates["publish"] is True and gates["reasons"] == []
    assert gates["eligible_fraction"] >= 0.5 and gates["matched_fraction"] >= 0.5
    assert gates["cluster_ess"] >= 20 and gates["largest_cluster_weight"] <= 0.10
    assert math.isclose(sum(w["weight"] for w in SUPPORT["weights"]), 1.0, rel_tol=1e-9)
    assert est["standardized_mean"] is not None and "interval" not in json.dumps(est)


# ---------------------------------------------------------------- typed prose values

SUPPORT_STRINGS = (
    f4(SUPPORT["audit_gates"]["eligible_fraction"]),
    f4(SUPPORT["audit_gates"]["matched_fraction"]),
    f"{SUPPORT['audit_gates']['cluster_ess']:.3f}",
    f4(SUPPORT["audit_gates"]["largest_cluster_weight"]),
    f6(SUPPORT["estimands"]["standardized_mean"]),
    f6(SUPPORT["estimands"]["retained_matched_case_mean"]),
    f6(SUPPORT["estimands"]["all_matched_case_mean"]),
    "313", "433", "372", "60 of 61",
)


@pytest.mark.parametrize("name", ["paper/main.tex", "README.md", "docs/round2_evidence.md"])
def test_support_values_appear_in_prose(name):
    content = text(name)
    for value in SUPPORT_STRINGS:
        assert value in content, (name, value)


def test_stratum_table_matches_report_in_evidence_and_generated_insert():
    evidence, insert = text("docs/round2_evidence.md"), text("paper/round2/round2.tex")
    for cohort, cells in SUPPORT["strata"].items():
        for opportunity, c in cells.items():
            label = opportunity
            line = f"| {cohort} | {label} | {c['eligible']} | {c['matched']} | {c['unmatched']} | {c['distinct_matched_clusters']} | {f4(c['match_rate'])} | {c['status']} |"
            assert line in evidence, line
            tex = f"{cohort} & {label} & {c['eligible']} & {c['matched']} & {c['unmatched']} & {c['distinct_matched_clusters']} & {f4(c['match_rate'])} & {c['status']}"
            assert tex in insert, tex
    marg = SUPPORT["marginals"]["substitution_class"]
    assert (marg["transition"]["eligible"], marg["transition"]["matched"], f4(marg["transition"]["match_rate"])) == (311, 42, "0.1350")
    assert (marg["transversion"]["eligible"], marg["transversion"]["matched"], f4(marg["transversion"]["match_rate"])) == (122, 19, "0.1557")
    chrom = SUPPORT["marginals"]["chrom"]
    lowest = min(chrom.items(), key=lambda kv: kv[1]["match_rate"])
    highest = max(chrom.items(), key=lambda kv: kv[1]["match_rate"])
    assert (lowest[0], lowest[1]["eligible"], highest[0], highest[1]["eligible"], f4(highest[1]["match_rate"])) == ("chrX", 5, "chr16", 13, "0.3077")
    for name in ("paper/supplement.tex", "docs/round2_evidence.md"):
        content = text(name)
        assert "311" in content and "0.1350" in content and "0.1557" in content and "chrX" in content and "0.3077" in content, name


CITED_CELLS = [
    # (layout, regime, method, kind, files that must show the rate)
    ("stress", "independent", "cluster_t", "rejection", ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md")),
    ("stress", "independent", "cluster_t", "coverage", ("paper/supplement.tex", "docs/round2_evidence.md")),
    ("stress", "clustered", "paired_case_t", "rejection", ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md", "README.md")),
    ("stress", "clustered", "paired_case_t", "coverage", ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md")),
    ("stress", "clustered", "cluster_t", "rejection", ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md", "README.md")),
    ("stress", "clustered", "cluster_sign_flip", "rejection", ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md")),
    ("stress", "clustered", "cluster_percentile_bootstrap", "rejection", ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md")),
    ("stress", "clustered", "cluster_percentile_bootstrap", "coverage", ("paper/main.tex", "docs/round2_evidence.md")),
    ("stress", "skewed", "cluster_t", "rejection", ("paper/main.tex", "docs/round2_evidence.md")),
    ("stress", "skewed", "cluster_sign_flip", "rejection", ("paper/main.tex", "docs/round2_evidence.md")),
    ("stress", "skewed", "cluster_percentile_bootstrap", "rejection", ("paper/main.tex", "docs/round2_evidence.md")),
    ("stress", "skewed", "paired_case_t", "rejection", ("paper/main.tex", "docs/round2_evidence.md")),
    ("archive", "independent", "cluster_t", "rejection", ("paper/supplement.tex", "docs/round2_evidence.md")),
    ("archive", "independent", "paired_case_t", "rejection", ("paper/supplement.tex", "docs/round2_evidence.md")),
]


@pytest.mark.parametrize("layout,regime,method,kind,files", CITED_CELLS)
def test_cited_synthetic_rates_match_the_benchmark(layout, regime, method, kind, files):
    entry = rate(layout, regime, method, kind)
    for name in files:
        assert f4(entry["rate"]) in text(name), (name, layout, regime, method, kind)


def test_wilson_intervals_cited_in_prose_match_the_benchmark():
    for layout, regime, method, kind, files in (
        ("stress", "independent", "cluster_t", "rejection", ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md")),
        ("stress", "independent", "cluster_t", "coverage", ("paper/supplement.tex", "docs/round2_evidence.md")),
        ("stress", "clustered", "paired_case_t", "rejection", ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md", "README.md")),
        ("stress", "clustered", "cluster_t", "rejection", ("docs/round2_evidence.md", "README.md")),
    ):
        wanted = interval_text(rate(layout, regime, method, kind))
        for name in files:
            assert wanted in text(name), (name, wanted)
    # every delta = 0 cell is tabulated with its Wilson interval in the evidence page
    evidence = text("docs/round2_evidence.md")
    for r in BENCH["rows"]:
        if r["target"] == 0.0:
            assert interval_text(r["rejection"]) in evidence, (r["layout_id"], r["regime_id"], r["method"])


def test_range_claims_in_prose_match_the_benchmark():
    null_rows = [r for r in BENCH["rows"] if r["effect_id"] == 0]
    archive_normal_family = [r["rejection"]["rate"] for r in null_rows if r["layout_id"] == 0 and r["regime_id"] in (0, 1, 2)]
    assert (f4(min(archive_normal_family)), f4(max(archive_normal_family))) == ("0.0460", "0.0595")
    assert "0.0460 and 0.0595" in text("paper/main.tex")
    shock = [r["rejection"]["rate"] for r in null_rows if r["regime_id"] == 3]
    assert f4(min(shock)) == "0.4430" and "0.4430" in text("paper/main.tex") and "0.4430" in text("paper/supplement.tex")
    archive_shock = [r["rejection"]["rate"] for r in null_rows if r["regime_id"] == 3 and r["layout_id"] == 0]
    assert (f4(min(archive_shock)), f4(max(archive_shock)), f4(max(shock))) == ("0.6185", "0.6315", "0.6390")
    assert "0.6185 to 0.6315" in text("paper/supplement.tex") and "0.4430 to 0.6390" in text("paper/supplement.tex")
    for effect_id, (low, high) in ((1, ("0.4740", "0.4960")), (3, ("0.9715", "0.9750"))):
        powers = [rate("archive", "independent", m, "rejection", effect_id)["rate"] for m in METHODS]
        assert (f4(min(powers)), f4(max(powers))) == (low, high)
        assert f"{low} to {high}" in text("paper/main.tex")
    normal_stress = [r["rejection"]["rate"] for r in null_rows if r["layout_id"] == 1 and r["regime_id"] in (0, 1) and r["method"] in ("cluster_t", "cluster_sign_flip")]
    assert (f4(min(normal_stress)), f4(max(normal_stress))) == ("0.0455", "0.0495")
    assert "0.0455 to 0.0495" in text("paper/main.tex")
    boot = [rate("stress", g, "cluster_percentile_bootstrap")["rate"] for g in ("independent", "clustered")]
    assert (f4(boot[0]), f4(boot[1])) == ("0.0695", "0.0720") and "0.0695 to 0.0720" in text("paper/main.tex")


def test_calibration_diagnostic_prose_matches_report():
    r = row("stress", "independent", 0, "cluster_t")
    assert (r["rejection"]["successes"], r["coverage"]["successes"]) == (95, 1905)
    assert 0.03 <= r["rejection"]["rate"] <= 0.07 and 0.93 <= r["coverage"]["rate"] <= 0.97
    for name in ("paper/main.tex", "paper/supplement.tex", "docs/round2_evidence.md"):
        assert "95 of 2000" in text(name) or "95/2000" in text(name), name
    assert "round2.tex" in LINEAGE["artifacts"] and "pass" in text("paper/round2/round2.tex")


# ---------------------------------------------------------------- scope, seeds, preserved Round 1 evidence

def test_seed_commands_and_hash_are_recorded_in_every_editorial_source():
    for name in ("paper/main.tex", "paper/supplement.tex", "README.md", "docs/round2_evidence.md", "docs/offline_cpu.md"):
        assert str(SEED) in text(name), name
    for name in ("README.md", "docs/offline_cpu.md", "docs/round2_evidence.md"):
        content = text(name)
        for command in LINEAGE["canonical_commands"]:
            assert command in content, (name, command)
    assert DESIGN_SHA in text("docs/round2_evidence.md")
    for artifact, digest in LINEAGE["artifacts"].items():
        assert digest in text("docs/round2_evidence.md"), artifact
        assert hashlib.sha256((R2 / artifact).read_bytes()).hexdigest() == digest, artifact


def test_round1_numbers_and_decisions_are_preserved():
    main = text("paper/main.tex")
    for value in ("0.0157", "[0.0066, 0.0251]", "at least 29 of 60 clusters", "20261221", "stopped gates"):
        assert value in main, value
    # the hypothetical bounds moved from the abstract to the body table (red-team: abstract density)
    assert "[-0.5977,0.5933]" in main.replace(" ", ""), "bounds"
    for value in ("-0.015966", "[-0.024454, -0.009146]", "29 of 60", "[-0.5977, 0.5933]"):
        assert value in text("docs/round2_evidence.md"), value
    summary = json.loads((ROOT / "results/mapped_variant/summary.json").read_text(encoding="utf-8"))
    assert summary  # archived primary result is read, never rewritten, by Round 2
    for name in ("paper/main.tex", "paper/supplement.tex", "README.md", "docs/round2_evidence.md"):
        assert "stopping decision" in text(name) or "head search remains stopped" in text(name) or "remain in force" in text(name) or "remains failed" in text(name), name


REQUIRED_SCOPE = {
    "paper/main.tex": ("No inference about the 372 unmatched scenarios", "not an estimate for unmatched scenarios", "effect of matching", "cannot set the power of the real study", "Strict mode was run on the Windows machine that generated the bundle and, for the committed state, once in a local Linux container"),
    "paper/supplement.tex": ("no interval or $p$-value", "unmatched", "Layout versus regime", "one local Linux container", "not recorded"),
    "README.md": ("no interval or p-value", "372 unmatched scenarios", "local Linux Docker container", "Still not tested"),
    "docs/round2_evidence.md": ("Not run, not established", "No inference about the 372 unmatched scenarios", "observed green on hosted Ubuntu 24.04", "Rebuilt and verified locally", "Not tested"),
    "docs/offline_cpu.md": ("Linux", "unverified", "hash-only"),
}


@pytest.mark.parametrize("name", sorted(REQUIRED_SCOPE))
def test_scope_and_limitations_are_stated(name):
    content = text(name)
    for phrase in REQUIRED_SCOPE[name]:
        assert phrase in content, (name, phrase)


FORBIDDEN = (
    r"statistically significant",
    r"\bproves?\b.*\b(?:causal|binding)",
    r"standardized[^.]*\b(?:confidence|credible) interval",
    r"matching (?:causes|improves|effect (?:is|was) estimated)",
    r"\brobust(?:ly)? (?:to|against) (?:shared|shocks?)",
    r"independence (?:is|was) (?:verified|established) in the archive",
)


@pytest.mark.parametrize("name", ["paper/main.tex", "paper/supplement.tex", "README.md", "docs/round2_evidence.md", "docs/offline_cpu.md", "tools/build_venue_materials.py"])
def test_no_overclaiming_phrases(name):
    content = text(name)
    for pattern in FORBIDDEN:
        assert not re.search(pattern, content, re.IGNORECASE), (name, pattern)


def test_frozen_plan_and_design_are_unchanged_since_head():
    """The design file is byte-identical to HEAD; the plan may only grow by appended text.

    Edited after the red-team fix pass, which appended a "Fix pass" section to the plan: the
    committed plan must remain an exact prefix of the working file, so no frozen line can change."""
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    result = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "paper/round2/design.json"], cwd=ROOT, check=False)
    assert result.returncode == 0
    committed = subprocess.run(["git", "show", "HEAD:docs/IMPROVEMENT_PLAN_R2.md"], cwd=ROOT, check=True, capture_output=True).stdout
    assert (ROOT / "docs/IMPROVEMENT_PLAN_R2.md").read_bytes().startswith(committed)


def test_plan_status_page_marks_unverified_work():
    content = text("docs/round2_evidence.md")
    for phrase in ("Hosted Ubuntu and Windows jobs on the integration SHA", "Linux execution of the Round 2 bundle",
                   "tracked PDFs", "50828121507", "hosted checks ran on it", "51150084365", "51150084577",
                   "123d41214ee7620a92935b2095d549538cbe72dc"):
        assert phrase in content, phrase


# ---------------------------------------------------------------- venue limits and packaging

def venue_module():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import build_venue_materials as module
    finally:
        sys.path.pop(0)
    return module


def abstract_words() -> int:
    module = venue_module()
    main = text("paper/main.tex")
    abstract = main.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0].strip()
    numbers = text("paper/generated/numbers.tex")
    for name, value in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", numbers):
        abstract = abstract.replace("\\" + name + "{}", value)
    round3 = text("paper/generated/round3_macros.tex")
    for name, value in re.findall(r"\\providecommand\{\\(\w+)\}\{(.*)\}", round3):
        abstract = abstract.replace("\\" + name + "{}", value)
    return len(module.plain(abstract).split())


def test_abstract_and_highlight_limits_hold_with_round2_text():
    module = venue_module()
    assert abstract_words() <= 250
    assert module.plain(r"$-0.019561$ and $t$ for Jensen--Shannon at 95\%") == (
        "-0.019561 and t for Jensen-Shannon at 95%"
    )
    assert len(module.COMMUNITY.split()) <= 250
    assert len(module.plain(module.STRUCTURED).split()) <= 250
    assert 3 <= len(module.HIGHLIGHTS) <= 5 and all(len(h) <= 85 for h in module.HIGHLIGHTS)
    main_text = text("paper/main.tex")
    main_abstract = main_text.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]
    # The abstracts were deliberately thinned after the red-team review (abstract density):
    # the abstract keeps only the retrospective-sensitivity seed; the support and benchmark
    # values must still be typed in the manuscript body, and the venue abstracts must not drift.
    assert "20261221" in main_abstract
    for value in (str(SEED), "0.2195", "0.0455", f6(SUPPORT["estimands"]["standardized_mean"]), f6(SUPPORT["estimands"]["retained_matched_case_mean"]), "372"):
        assert value in main_text, value
    for value in ("20261221", "253 of 327", "3,513 of 13,303"):
        assert value in module.COMMUNITY or value in module.STRUCTURED or value in main_abstract, value
    for value in (str(SEED), "0.2195", "0.0455", "-0.019561"):
        assert value not in module.COMMUNITY and value not in module.STRUCTURED, value  # not claimed in venue abstracts


def test_supplement_inputs_round2_insert_and_figure_exist():
    supplement = text("paper/supplement.tex")
    assert r"\input{round2/round2}" in supplement
    insert = text("paper/round2/round2.tex")
    assert r"\includegraphics[width=\linewidth]{round2/round2.pdf}" in insert
    assert (R2 / "round2.pdf").is_file() and (R2 / "round2.tex").is_file()


def test_clean_extraction_build_packages_round2_insert_and_figure(tmp_path):
    """Build the CBM source ZIP from a copy that holds only the declared inputs."""
    checkout = tmp_path / "checkout"
    builder = "tools/build_venue_materials.py"
    figures = {
        "paper/figures/mapped_effect.pdf",
        "paper/sensitivity/sensitivity.pdf",
        "paper/figures/round3_auroc.pdf",
        "paper/figures/round3_heads.pdf",
        "paper/figures/round3_native.pdf",
        "paper/figures/round3_tokenizer.pdf",
        "paper/round2/round2.pdf",
        "results/hardened/figures/calibration.png",
        "results/hardened/figures/controlled_interventions.png",
        "results/mapped_variant/report/study.png",
        "results/native_followup/pilot_diagnostics.png",
        "results/native_followup/recovery_calibration.png",
        "results/review/ctcf_native_controls.png",
        "results/review/heldout_patching.png",
    }
    generated = {p.relative_to(ROOT).as_posix() for p in (ROOT / "paper/generated").glob("*.tex")}
    sources = {"paper/supplement.tex", "paper/references.bib", "paper/sensitivity/sensitivity.tex", "paper/round2/round2.tex"}
    for name in figures | generated | sources | {builder, "paper/main.tex"}:
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    result = subprocess.run([sys.executable, builder], check=False, cwd=checkout, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with zipfile.ZipFile(checkout / "submission/glbio-selected/cbm-source.zip") as bundle:
        manifest = json.loads(bundle.read("source-manifest.json"))
        assert {"paper/round2/round2.tex", "paper/round2/round2.pdf", "paper/supplement.tex"} <= manifest.keys()
        assert {"paper/figures/round3_heads.pdf", "paper/figures/round3_native.pdf", "paper/figures/round3_auroc.pdf", "paper/figures/round3_tokenizer.pdf"} <= manifest.keys()
        assert set(bundle.namelist()) == manifest.keys() | {"source-manifest.json"}
        for name, digest in manifest.items():
            assert hashlib.sha256(bundle.read(name)).hexdigest() == digest, name
        assert manifest["paper/round2/round2.pdf"] == load("run_metadata.json")["pdf_sha256"]["round2.pdf"]
        assert manifest["paper/round2/round2.tex"] == LINEAGE["artifacts"]["round2.tex"]
    counts = json.loads((checkout / "paper/venues/manifest.json").read_text(encoding="utf-8"))["word_counts"]
    assert all(count <= 250 for count in counts.values()), counts

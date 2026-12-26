"""The numbers and framing of the three added analyses (X1 naive versus repaired, X2 severity matched, X3 sign-flip calibration).

Prose numbers come from ``paper/generated/x_macros.tex``, which ``tools/build_x_reports.py`` renders from the saved
summaries. These tests check that the generated inserts are current, recompute the headline counts independently from the
saved per-row CSV files (not from the summaries the generator reads), tie the few typed values in the manuscript to the
summaries, and keep the framing honest: single-checkpoint limit stated, negative results present, the freeze status of
each package stated accurately, and the CI wording limited to observed runs.
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import build_x_reports as bx  # noqa: E402

NAIVE, SEV, SIGN = ROOT / "paper/naive_vs_repaired", ROOT / "paper/severity", ROOT / "paper/signflip"
X1 = json.loads((NAIVE / "summary.json").read_text(encoding="utf-8"))
X2 = json.loads((SEV / "results.json").read_text(encoding="utf-8"))
X3 = json.loads((SIGN / "summary.json").read_text(encoding="utf-8"))
MACROS = dict(re.findall(r"\\providecommand\{\\(x(?:nv|sm|sf)\w+)\}\{(.*)\}", (ROOT / "paper/generated/x_macros.tex").read_text(encoding="utf-8")))
SOURCES = ("paper/main.tex", "paper/workshop.tex", "paper/supplement.tex")


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plain(value: str) -> str:
    return value.replace("\\%", "%").replace("$", "")


# ------------------------------------------------------------------ generated inserts


def test_generated_inserts_are_exactly_what_the_generator_writes():
    assert bx.check() == []
    data = bx.load()
    for stem, body in bx.render(data).items():
        assert text(f"paper/generated/{stem}.tex") == body, stem
    assert set(bx.render(data)) >= {"x_macros", "x_table_naive_observed", "x_table_severity_contrast", "x_table_signflip_methods"}


def test_rounding_is_half_up_on_the_saved_decimal_so_the_head_layout_rate_matches_the_report():
    assert bx._pct(0.06225, 2) == "6.23\\%" and MACROS["xnvHeadsNaiveFpr"] == "6.23\\%"
    assert bx._round(-0.0000001, 4) == "0.0000"
    assert bx._round(0.05, 3) == "0.050"


@pytest.mark.parametrize("name", SOURCES)
def test_x_macros_used_in_prose_are_defined(name):
    used = set(re.findall(r"\\(x(?:nv|sm|sf)[A-Za-z]+)\{\}", text(name)))
    assert used <= set(MACROS), (name, sorted(used - set(MACROS)))


# ------------------------------------------------------- independent recomputation from per-row files


def test_x1_headline_counts_are_recomputed_from_the_per_row_files():
    pairs = {r["population"]: r for r in rows(NAIVE / "correspondence.csv")}
    assert (int(pairs["promoter_tata_all_pairs"]["equal_count_with_interval_mismatch"]), int(pairs["promoter_tata_all_pairs"]["strict_correspondence"])) == (253, 74)
    assert (int(pairs["splice_donor_all_pairs"]["equal_count_with_interval_mismatch"]), int(pairs["splice_donor_all_pairs"]["strict_correspondence"])) == (3513, 9790)
    assert int(pairs["promoter_tata_heldout_pairs"]["equal_count_with_interval_mismatch"]) == 6
    assert all(int(r["unequal_token_count"]) == 0 for r in pairs.values())
    assert (MACROS["xnvTataFalse"], MACROS["xnvDonorFalse"], MACROS["xnvHeldoutFalse"]) == ("253", "3,513", "6")
    family = rows(NAIVE / "head_family.csv")
    adjusted = {(r["method"], int(r["head_index"])): float(r["p_adjusted"]) for r in family}
    flagged = {m: sorted(i for (mm, i), p in adjusted.items() if mm == m and p <= 0.05) for m in ("naive", "repaired")}
    assert flagged == {"naive": [6 * 12 + 7], "repaired": []}
    assert MACROS["xnvFlipHead"] == "6/7" and f"{adjusted[('naive', 79)]:.4f}" == MACROS["xnvFlipNaiveP"] and f"{adjusted[('repaired', 79)]:.3f}" == MACROS["xnvFlipBlockP"]
    calibration = rows(NAIVE / "planted_calibration.csv")

    def rate(condition, arm):
        selected = [r for r in calibration if r["condition"] == condition and r["layout"] == "tight" and r["metric"] == "familywise sign-flip"]
        assert len(selected) == 20
        return sum(int(r[arm]) for r in selected) / sum(int(r["total"]) for r in selected)

    assert round(100 * rate("null_decoy", "naive"), 1) == float(plain(MACROS["xnvReplayDecoySequence"]).rstrip("%")) == 63.1
    assert round(100 * rate("null_decoy", "repaired"), 1) == float(plain(MACROS["xnvReplayDecoyBlock"]).rstrip("%")) == 34.1
    assert round(100 * rate("null_noise", "naive"), 1) == float(plain(MACROS["xnvReplayNoiseSequence"]).rstrip("%")) == 50.5
    assert abs(100 * rate("null_noise", "repaired") - 5.05) < 1e-9 and MACROS["xnvReplayNoiseBlock"] == "5.05\\%"


def test_x2_headline_counts_are_recomputed_from_the_per_row_files():
    matches = rows(SEV / "matches.csv")
    matched = [r for r in matches if r["matched"] == "True"]
    assert (len(matches), len(matched)) == (135, 32) and (MACROS["xsmEdits"], MACROS["xsmMatched"]) == ("135", "32")
    assert all(float(r["distance"]) <= 0.05 for r in matched)
    assert len({r["sequence_id"] for r in matched}) == int(MACROS["xsmSequences"]) == 25
    assert len({(r["block"]) for r in matched}) == int(MACROS["xsmBlocks"]) == 24
    assert sum(r["original"] == "True" for r in matched) == int(MACROS["xsmOriginalKept"]) == 16
    assert len(rows(SEV / "candidates.csv")) == int(MACROS["xsmCandidates"]) == 480
    discordant = sum(1 for r in matched if (float(r["motif_gap"]) > 0) != (float(r["nearest_gap"]) > 0) or 0.0 in (float(r["motif_gap"]), float(r["nearest_gap"])))
    assert discordant == int(MACROS["xsmDiscordant"]) == 22
    effects = {r["arm"]: r for r in rows(SEV / "head_effects.csv") if (r["layer"], r["head"]) == ("5", "8")}
    assert f"{float(effects['matched']['estimate']):.4f}" == MACROS["xsmMatchEffect"] == "0.0047"
    assert int(effects["matched"]["best_rank"]) == int(MACROS["xsmMatchRank"]) == 25
    assert int(effects["original_full"]["best_rank"]) == int(MACROS["xsmFullRank"]) == 10
    # the survival criteria fixed in the design were not met
    assert len(matched) / len(matches) < 0.7
    assert float(effects["matched"]["ci_low"]) < 0 and float(effects["matched"]["estimate"]) / float(effects["original_full"]["estimate"]) < 0.5


def test_x3_headline_counts_are_recomputed_from_the_per_row_files():
    calibration = rows(SIGN / "calibration.csv")
    methods = ("signflip", "cr2_holm", "pairs_bootstrap", "webb", "median_sign_holm", "material_signflip")
    labels = {"signflip": "Sign", "cr2_holm": "Cr", "pairs_bootstrap": "Pairs", "webb": "Webb", "median_sign_holm": "Median", "material_signflip": "Gate"}
    counts = {}
    for condition in ("null_decoy", "null_noise"):
        selected = [r for r in calibration if r["condition"] == condition]
        assert len(selected) == 800
        for method in methods:
            counts[(condition, method)] = sum(int(r[method]) > 0 for r in selected)
    assert counts[("null_decoy", "signflip")] == 380 and counts[("null_noise", "signflip")] == 41
    assert counts[("null_decoy", "pairs_bootstrap")] == 59 and counts[("null_decoy", "median_sign_holm")] == 775
    for method in methods:
        for condition, tag in (("null_decoy", "Decoy"), ("null_noise", "Noise")):
            reported = float(plain(MACROS[f"xsf{labels[method]}{tag}"]).rstrip("%")) / 100
            assert abs(reported - counts[(condition, method)] / 800) < 0.0006, (method, condition)
    # no mean-null method met both bars (false flags at most 0.07 in both nulls and 0.9 power in both planted conditions)
    planted = rows(SIGN / "planted.csv")
    for method in methods:
        power = {c: sum(int(r["selected_flagged"]) for r in planted if r["method"] == method and r["condition"] == c) / 2 for c in ("planted", "planted_rep")}
        meets_flags = all(counts[(c, method)] / 800 <= 0.07 for c in ("null_decoy", "null_noise"))
        meets_power = all(v >= 0.9 for v in power.values())
        if method not in ("median_sign_holm", "material_signflip"):
            assert not (meets_flags and meets_power), method
        assert X3["methods"][method]["power"]["planted"]["successes"] == int(power["planted"] * 2)
    assert X3["mean_methods_meeting_both_bars"] == [] and X3["mean_methods_meeting_rate_bar"] == []
    assert not any(counts[(c, m)] / 800 <= 0.07 for c in ("null_decoy",) for m in ("signflip", "cr2_holm", "webb"))


def test_typed_values_in_the_manuscript_match_the_saved_summaries():
    main, supplement = text("paper/main.tex"), text("paper/supplement.tex")
    archive = X3["archived_calibration"]["null_decoy/tight"]
    assert "-0.420" in main and "0.850" in main and "0.880" in main  # Spearman values of the report
    assert abs(archive["model_spearman_with_block_familywise"]["mean_icc"] + 0.420) < 5e-4
    assert abs(archive["model_spearman_with_block_familywise"]["mean_abs_skew"] - 0.850) < 5e-4
    assert abs(archive["model_spearman_with_block_familywise"]["mean_excess_kurtosis"] - 0.880) < 5e-4
    layouts = X1["layouts"]
    assert f"{layouts['Mapped variant minus sham']['repaired_design_effect']:.3f}" == "1.015" and "design effect 1.015" in main
    assert f"{layouts['Mapped variant minus sham']['icc']:.3f}" == "0.745"
    effects = [layouts[k]["repaired_design_effect"] for k in ("Head 5/8", "Head 5/8 vs other 143", "Head 5/8 vs same-layer 11")]
    assert round(min(effects), 2) == 1.07 and round(max(effects), 2) == 1.11 and "design effects of 1.07 to 1.11" in main
    widths = [X1["observed"][k]["width_ratio"] for k in ("Head 5/8", "Head 5/8 vs other 143", "Head 5/8 vs same-layer 11")]
    assert [f"{w:.3f}" for w in widths] == ["1.000", "1.005", "1.017"] and "1.000, 1.005 and 1.017" in main
    assert f"{X3['scales']['synthetic_threshold']:.4f}" == "0.0191" and f"{X3['scales']['round3_threshold']:.4f}" == "0.0011"
    assert "0.0191" in supplement and "0.0011" in supplement
    assert X3["archived_direct_audit"]["planted"]["head00_flagged"]["successes"] == 18 and X3["archived_direct_audit"]["planted_rep"]["head00_flagged"]["successes"] == 15
    x1_hash = json.loads((NAIVE / "run_metadata.json").read_text(encoding="utf-8"))["design_sha256"]
    x2_hash = (SEV / "design.sha256").read_text(encoding="utf-8").split()[0]
    assert X3["design_sha256"].startswith("84ec91bafd66") and x2_hash.startswith("350cb233e224") and x1_hash.startswith("29c2beb2da7b")
    for prefix in ("84ec91bafd66", "350cb233e224", "29c2beb2da7b"):
        assert prefix in supplement
    assert float(X2["coverage"]["edit_fraction"]) < 0.7 and X2["coverage"]["matched_blocks"] >= 20 and X2["coverage"]["adequate"] is False


# ------------------------------------------------------------------ framing


def test_contributions_come_first_in_the_abstract_and_the_negative_results_are_in_it():
    abstract = text("paper/main.tex").split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]
    assert abstract.index("frozen calibration benchmark") < abstract.index("ranks")
    for phrase in ("mints-benchmark", "freeze-before-run", "one checkpoint", "cannot distinguish", "None of six", "No independent replication", r"\xsmMatchEffect", r"\rIIIHeadsSelectedAdjP"):
        assert phrase in abstract, phrase
    workshop = text("paper/workshop.tex").split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]
    for phrase in ("mints-benchmark", "one checkpoint", "cannot distinguish", "None of six", "no replication"):
        assert phrase in workshop, phrase


@pytest.mark.parametrize("name", ("paper/main.tex", "paper/workshop.tex"))
def test_the_single_checkpoint_limit_is_stated_prominently(name):
    content = text(name)
    intro = content.split(r"\section{Introduction}", 1)[1][:6000]
    assert "ingle-checkpoint limitation" in intro and "DNABERT-2" in intro
    assert "Nucleotide Transformer v2" in intro and "no head was patched there" in intro or "used only for tokenizer correspondence" in intro


def test_freeze_status_is_stated_accurately_and_the_naive_and_signflip_packages_are_not_called_frozen_before_running():
    main, supplement, workshop = text("paper/main.tex"), text("paper/supplement.tex"), text("paper/workshop.tex")
    for content in (main, supplement):
        assert "703f9e8" in content and "not committed before" in content
    assert "only the severity-matched design" in main and "only the severity-matched design" in workshop
    assert "design file whose SHA-256 is recorded in a receipt written before its run" in main
    # the sentences that introduce packages X1 and X3 never claim a git freeze
    for sentence in re.split(r"(?<=[.])\s+", main + supplement):
        if re.search(r"\bX[13]\b", sentence) and "frozen" in sentence.lower():
            assert "not" in sentence.lower() or "only" in sentence.lower(), sentence[:200]
    assert "replay_attempt1_failed" in supplement and "aborted" in supplement


def test_negative_results_stay_in_the_main_text_with_bounded_wording():
    main = text("paper/main.tex")
    results = main.split(r"\section{Results}", 1)[1].split(r"\section{Discussion}", 1)[0]
    for phrase in ("Overlap was inadequate", "cannot be separated from perturbation severity", "neither show that head 5/8 has no motif-specific effect nor support one", "no sign-flip alternative met both bars".replace("no sign-flip alternative", "No sign-flip alternative")):
        assert phrase.lower() in results.lower(), phrase
    for pattern in (r"(?<!that )head 5/8 (?:has|is) no motif", r"\bproves?\b", r"confirms? that head", r"severity (?:explains|accounts for) (?:all|the whole)"):
        assert not re.search(pattern, main + text("paper/workshop.tex"), re.IGNORECASE), pattern
    box = main.split("What this paper does and does not show", 1)[1].split(r"\end{framed}", 1)[0]
    assert "neither supports nor excludes" in box and r"\xsmEditPercent" in box


def test_hosted_ci_wording_for_the_new_commits_is_limited_to_the_observed_runs():
    for name in ("paper/main.tex", "paper/workshop.tex"):
        content = text(name)
        assert "51615426932" in content and "51615426754" in content and "6b75d41" in content
        assert re.search(r"will be recorded after", content), name
    assert not (Counter(re.findall(r"\b[45]\d{10}\b", text("paper/main.tex"))) - Counter({"51615426932": 5, "51615426754": 5, "51344378331": 5, "51344378375": 5, "51150084577": 5, "51150084365": 5}))


# ------------------------------------------------------------------ CI wiring


def test_reproduction_runner_and_workflow_check_the_three_packages():
    from tools import reproduce_cpu

    commands = [c[1:] for _, c in reproduce_cpu.STEPS]
    for command in (["tools/run_naive_vs_repaired.py", "check"], ["tools/run_severity_matched.py", "--check"],
                    ["tools/run_signflip_calibration.py", "check"], ["tools/build_x_reports.py", "check"]):
        assert command in commands, command
    for module in ("src/naive_vs_repaired.py", "src/severity_matched.py", "src/signflip_calibration.py", "tools/build_x_reports.py"):
        assert module in reproduce_cpu.NEW_MODULES and (ROOT / module).is_file()
    workflow = text(".github/workflows/cpu.yml")
    for command in ("python tools/run_naive_vs_repaired.py check", "python tools/run_severity_matched.py --check",
                    "python tools/run_signflip_calibration.py check", "python tools/build_x_reports.py check"):
        assert command in workflow, command
    assert "tests/test_x_manuscript_claims.py" in workflow

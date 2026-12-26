"""Round 3 manuscript, supplement, README and docs must say what the saved Round 3 outputs say.

Numbers in prose come from the generated macros (``paper/generated/round3_macros.tex``, a copy of the
Round 3 report macros); the few typed values are compared with the saved files they come from. Wording
checks keep the epistemic status, the claim boundaries and the CI statements honest.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "paper/round3/report"
CLAIMS = json.loads((REPORT / "claims.json").read_text(encoding="utf-8"))
VALUES = {key: entry["value"] for key, entry in CLAIMS["values"].items()}
MACROS = dict(re.findall(r"\\providecommand\{\\(rIII\w+)\}\{(.*)\}", (REPORT / "macros.tex").read_text(encoding="utf-8")))


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def tex_to_plain(value: str) -> str:
    return value.replace("$-$", "-").replace("{,}", ",").replace("$", "")


def macro(name: str) -> str:
    return tex_to_plain(MACROS["rIII" + name])


def venue_module():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import build_venue_materials as module
    finally:
        sys.path.pop(0)
    return module


# ---------------------------------------------------------------------------- generated inserts


def test_generated_macros_tables_and_figures_are_exact_copies_of_the_report():
    assert text("paper/generated/round3_macros.tex") == text("paper/round3/report/macros.tex")
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", text("paper/round3/report/tables.tex"), flags=re.DOTALL)
    assert len(tables) == 9
    for block in tables:
        label = re.search(r"\\label\{tab:r3-([a-z-]+)\}", block).group(1).replace("-", "_")
        assert text(f"paper/generated/round3_table_{label}.tex") == block + "\n", label
    figures = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", text("paper/round3/report/figures.tex"), flags=re.DOTALL)
    assert len(figures) == 4
    for block in figures:
        key = re.search(r"\\label\{fig:r3-([a-z]+)\}", block).group(1)
        reference = f"round3/report/fig_{key}.pdf"
        assert text(f"paper/generated/round3_figure_{key}.tex") == block.replace(reference, f"figures/round3_{key}.pdf") + "\n"
        assert (ROOT / f"paper/figures/round3_{key}.pdf").read_bytes() == (REPORT / f"fig_{key}.pdf").read_bytes(), key


def test_every_round3_macro_used_in_prose_is_defined_and_macros_match_claims():
    used = set()
    for name in ("paper/main.tex", "paper/supplement.tex", "tools/build_venue_materials.py"):
        used |= set(re.findall(r"\\(rIII\w+)", text(name)))
    # macros defined by the manuscript itself for the venue-specific cross references
    own = set(re.findall(r"\\newcommand\{\\(rIII\w+)\}", text("paper/main.tex")))
    assert not (used - own - set(MACROS)), sorted(used - own - set(MACROS))
    for name, entry in CLAIMS["macros"].items():
        assert tex_to_plain(MACROS["rIII" + name]) == tex_to_plain(entry["tex"]), name


def test_round3_inserts_are_wired_into_main_and_supplement():
    main, supplement = text("paper/main.tex"), text("paper/supplement.tex")
    for name in ("paper/main.tex", "paper/supplement.tex"):
        assert r"\input{generated/round3_macros}" in text(name)
    for table in ("heads_effect", "heads_rank", "heads_contrasts", "heads_null", "native_floor", "native_ablation", "tokenizer", "nt_prediction", "elastic_net"):
        assert rf"\input{{generated/round3_table_{table}}}" in supplement, table
    for figure in ("heads", "native", "tokenizer", "auroc"):
        assert rf"\input{{generated/round3_figure_{figure}}}" in supplement, figure
    assert r"\input{generated/round3_table_heads_rank}" in main and r"\input{generated/round3_figure_heads}" in main


# ---------------------------------------------------------------------------- headline statements


def test_head_specificity_statements_match_the_saved_values():
    assert (macro("HeadsRankBest"), macro("HeadsRankWorst"), macro("HeadsNHeads")) == ("10", "10", "144")
    assert VALUES["heads/selected_head/signflip_adjusted_p"] > 0.05
    assert VALUES["heads/multiplicity_signflip/heads_with_adjusted_p_le_0.05"] == 0
    assert VALUES["heads/holm_family_A2/vs_other_143"] < 0.05 and VALUES["heads/holm_family_A2/vs_other_11_same_layer"] < 0.05
    assert VALUES["heads/head_effect_range/heads_with_ci_excluding_zero"] == 31
    assert macro("HeadsSelectedAdjP") == "0.1620"
    main = text("paper/main.tex")
    for phrase in ("not head-unique", r"\rIIIHeadsSelectedAdjP", "moderately unusual", "conditional on symmetry"):
        assert phrase in main, phrase
    assert "head specificity is untested" not in main.lower() and "head specificity untested" not in main.lower()


def test_native_statements_keep_the_gross_disruption_boundary_and_the_closed_gate():
    assert VALUES["native/result/floors/value"] < 1e-12
    assert "lies below 0" in CLAIMS["claims"][[c["id"] for c in CLAIMS["claims"]].index("native.archived_scale")]["flags"]["interval_position"]
    for name in ("paper/main.tex", "paper/supplement.tex"):
        content = text(name)
        assert "gross" in content, name
        assert "single-nucleotide" in content, name
        assert "gate" in content, name
    main = text("paper/main.tex")
    assert "the failed native gate stays closed" in main
    assert "saturation" in main


def test_second_checkpoint_statements_do_not_present_the_tokenizer_result_as_robustness():
    assert (macro("TransferTataNtStrict"), macro("TransferSpliceNtStrict"), macro("TransferHeldoutNtStrict")) == ("327", "13,303", "10")
    assert (macro("TransferTataDnabertStrict"), macro("TransferSpliceDnabertStrict")) == ("74", "9,790")
    for name in ("paper/main.tex", "paper/supplement.tex"):
        content = text(name)
        assert "by construction" in content, name
        assert "not a finding about robustness" in content or "not a finding about robustness" in content.replace("\n", " "), name
    assert "No head interventions were run on NT" in text("paper/main.tex")


def test_elastic_net_statement_matches_the_saved_values():
    assert macro("PredictionElasticCombinedMinusBaseline") == "-0.0211"
    assert macro("PredictionElasticCombinedMinusBaselineHigh") == "0.0004"
    assert macro("PredictionArchivedCombinedMinusBaseline") == "-0.0454"
    main = text("paper/main.tex")
    assert "The sign is unchanged and the interval now touches zero" in main


# ---------------------------------------------------------------------------- epistemic status and history


def test_epistemic_status_is_stated_in_every_editorial_source():
    required = {
        "paper/main.tex": ("AI agents", "not independent replication", "dbca6f1", "4bae82c", "no external registration"),
        "paper/supplement.tex": ("AI agents", "not independent replication", "dbca6f1", "4bae82c", "198cd4e4d822a76add39ea075fb69339518d34c52311882470ebe453dfc33309"),
        "README.md": ("AI agents", "independent replication", "dbca6f1", "4bae82c", "198cd4e4d822"),
        "docs/round3_evidence.md": ("AI agents", "independent replication", "dbca6f1", "4bae82c", "198cd4e4d822a76add39ea075fb69339518d34c52311882470ebe453dfc33309"),
    }
    for name, phrases in required.items():
        content = text(name)
        for phrase in phrases:
            assert phrase in content, (name, phrase)


def test_failed_first_attempt_and_amendment_match_the_design_file():
    design = json.loads(text("paper/round3/design.json"))
    amendment = design["amendments"][0]
    assert amendment["date"] == "2026-12-23" and amendment["package"] == "heads"
    assert "198cd4e4d822a76add39ea075fb69339518d34c52311882470ebe453dfc33309" in amendment["text"]
    assert "2.582e-4" in amendment["text"] and "2.0e-4" in amendment["text"]
    assert "chr21:31098588-31098792" in amendment["text"]
    receipt = ROOT / "paper/round3/heads/receipts/failed/failure_0000.json"
    import hashlib

    assert hashlib.sha256(receipt.read_bytes()).hexdigest() == "198cd4e4d822a76add39ea075fb69339518d34c52311882470ebe453dfc33309"
    for name in ("paper/main.tex", "paper/supplement.tex"):
        assert r"2.582\times10^{-4}" in text(name), name
    detail = text("paper/round3/heads/earlier_replay_diagnostic.md")
    assert "2.18e-4 / 2 / 64 = 1.7e-6" in detail and "1.46e-4" in detail
    grid = json.loads(text("paper/round3/heads/replay_and_validation.json"))
    assert 2.2e-4 < grid["grid_vs_validation_batch_max_abs"] < 2.3e-4
    assert r"2.2\times10^{-4}" in text("paper/main.tex") and r"1.7\times10^{-6}" in text("paper/main.tex")


def test_commit_hashes_cited_exist_and_describe_what_is_claimed():
    try:
        subjects = {
            sha: subprocess.run(["git", "log", "-1", "--format=%s", sha], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
            for sha in ("dbca6f1", "4bae82c")
        }
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history is not available")
    assert subjects["dbca6f1"] == "freeze round three design"
    assert subjects["4bae82c"] == "amend round three heads replay tolerance"


# ---------------------------------------------------------------------------- red-team ledger, README, docs


def test_redteam_ledger_marks_what_round_three_closed_and_keeps_the_rest_open():
    ledger = text("docs/redteam_review.md")
    section = ledger.split("## Round 3 resolution of open items", 1)[1]
    for phrase in (
        "Partly closed",  # native positive control
        "context-ablation responsiveness only",
        "Closed (other-head and shuffled-readout nulls)",
        "tokenizer and prediction only",
        "no cross-checkpoint head interventions",
        "Closed (second regularization)",
        "Still open",
        "independent biological positive control",
    ):
        assert phrase in section, phrase


def test_ci_statements_cite_the_hosted_runs_of_the_round3_commits():
    """Round 3 was pushed after these statements were first written; every hosted claim must now name its run."""
    readme = text("README.md")
    assert "51240710558" in readme and "51240710607" in readme and "f81cb89" in readme
    assert "51235179047" in readme and "5dd6e43" in readme
    # the failed first run, and the green runs after the fixes (run ids are the evidence for any hosted claim)
    assert "51319958271" in readme and "51341991655" in readme and "51341991598" in readme
    for name in ("README.md", "docs/round3_evidence.md", "docs/linux_reproduction.md", "docs/offline_cpu.md"):
        content = text(name)
        assert not re.search(r"Round 3[^.\n]*hosted[^.\n]*(?:passed|green|succeeded)(?![^.\n]*actions/runs/)", content), name


def test_readme_documents_round3_commands_and_results():
    readme = text("README.md")
    assert "python tools/build_round3.py check --strict" in readme
    assert "docs/round3_evidence.md" in readme
    for value in (macro("HeadsSelectedEffect"), macro("HeadsSelectedAdjP"), macro("NativeFloorMax").split("\\")[0], macro("TransferNtCombinedAuroc"), macro("PredictionElasticCombinedMinusBaseline")):
        assert value in readme, value


def test_round3_evidence_page_values_match_the_saved_report():
    page = text("docs/round3_evidence.md")
    for name in ("HeadsSelectedEffect", "HeadsSelectedLow", "HeadsSelectedHigh", "HeadsSelectedAdjP", "HeadsAllOtherHolm", "HeadsSameLayerHolm",
                 "NativeWeakMeanJS", "NativeStrongMeanJS", "NativeShamMeanJS", "NativeVariantMinusShamEstimate",
                 "TransferNtResidualAuroc", "TransferNtCombinedAuroc", "TransferBaselineAuroc", "TransferNtMinusDnabertCombined",
                 "PredictionElasticCombinedMinusBaseline", "PredictionElasticCombinedMinusBaselineHigh", "PredictionArchivedCombinedMinusBaseline"):
        assert macro(name) in page, name
    for claim in CLAIMS["claims"]:
        assert claim["id"] in page, claim["id"]
        assert claim["evidence_class"] in page


def test_model_card_records_the_second_checkpoint_and_licences():
    card = text("docs/model_data_card.md")
    assert "f34324c6fde36a4f635f0f1f06cac5d25acd6798" in card
    assert "CC-BY-NC-SA-4.0" in card
    assert "no checkpoint license" in card.lower() or "licence metadata is absent" in card.lower() or "license metadata is absent" in card.lower()
    assert "No model weights" in card or "no weights" in card.lower() or "No model is packaged" in card


def test_citation_audit_keeps_unverified_candidates_out_of_the_bibliography():
    """Unverified related-work candidates must stay out of ``references.bib``; verified ones must be recorded.

    This replaces ``test_citation_audit_lists_round3_candidates_only_as_unverified_todos``, which forbade every
    candidate key in the bibliography. That was right while the candidates were unverified. The final pass verified
    them against primary sources and appended them, with the table ``Added and verified`` in the audit. The guard
    now says: (1) the candidate list is still marked UNVERIFIED, (2) any bibliography key that matches a candidate
    name belongs to the verified table, (3) every bibliography key has a record in the audit, and (4) the items the
    audit lists under ``Unverified, not added`` are not in the bibliography.
    """
    audit = text("docs/citation_audit.md")
    bib = text("paper/references.bib")
    assert "dallatorre2025nt" in bib and "dallatorre2025nt" in audit
    section = audit.split("Round 3 related-work candidates", 1)[1]
    assert "UNVERIFIED" in section
    verified = section.split("### Added and verified", 1)[1].split("### Unverified, not added", 1)[0]
    verified_keys = set(re.findall(r"^\| (\w+) \|", verified, flags=re.MULTILINE)) - {"key"}
    bib_keys = set(re.findall(r"^@\w+\{([^,\s]+),", bib, flags=re.MULTILINE))
    assert len(verified_keys) >= 50 and verified_keys <= bib_keys
    for name in ("Geiger", "Wang", "Conmy", "Syed", "Meng", "Jain", "Tang", "BEND"):
        assert name in section, name
        matching = {key for key in bib_keys if key.lower().startswith(name.lower())}
        assert matching <= verified_keys, (name, sorted(matching - verified_keys))
    for key in sorted(bib_keys):
        assert key in audit, f"bibliography key without a record in docs/citation_audit.md: {key}"
    unverified = section.split("### Unverified, not added", 1)[1].split("### Seen but not added", 1)[0]
    assert "Manski (1990)" in unverified
    assert not any(key.startswith("manski1990") for key in bib_keys)


# ---------------------------------------------------------------------------- venue materials


def test_venue_abstract_numbers_match_the_saved_values_and_limits():
    module = venue_module()
    abstract = (ROOT / "paper/venues/cbm_abstract.txt").read_text(encoding="utf-8")
    assert len(abstract.split()) <= 250
    assert "ranks 10 of 144" in abstract and "0.162" in abstract
    assert "0.162" in macro("HeadsSelectedAdjP") and macro("HeadsRankBest") == "10"
    assert "ranks 10 of 144" in module.ROUND3_ALT["heads"].replace("which ranks", "ranks") or "ranks 10 of 144" in module.ROUND3_ALT["heads"]
    assert any("10 of 144" in item and len(item) <= 85 for item in module.HIGHLIGHTS)


def test_venue_candidates_match_the_checked_page_counts_and_the_iscb_venues_are_gone():
    import hashlib

    checks = json.loads(text("docs/venue_checks.json"))
    entry = checks["x4_rebuild"]
    for name, info in entry["pdfs"].items():
        path = ROOT / info.get("path", "paper/venues/%s.pdf" % name if name not in ("main", "supplement", "workshop") else "paper/%s.pdf" % name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], name
    main = text("paper/main.tex")
    # the GLBIO omission markers were removed with the venue; the full text is in every build
    assert "venue:glbio" not in main
    assert "Selection support and synthetic calibration (descriptive)" in text("paper/venues/cbm.tex")
    for name in ("glbio.tex", "glbio.pdf", "glbio_abstract.pdf", "glbio_abstract.txt", "ismb_abstract.txt", "oup_waiver_request.txt"):
        assert not (ROOT / "paper/venues" / name).exists(), name
    assert not (ROOT / "paper/venues/vendor").exists()


FORBIDDEN = (
    r"head 5/8 is (?:a )?(?:specific|unique)",
    r"validat\w+ (?:the )?native endpoint",
    r"(?:confirms?|establishes?|shows?) (?:real |native )?(?:ctcf )?binding (?:causality|sensitivity)\b(?! is not)",
    r"independent(?:ly)? replicat(?:ed|ion) (?:was|is) (?:achieved|performed|obtained)",
    r"round 3[^.]{0,80}\bconfirm(?:s|ed) the (?:selected )?head",
)


@pytest.mark.parametrize("name", ["paper/main.tex", "paper/supplement.tex", "README.md", "docs/round3_evidence.md", "docs/redteam_review.md", "tools/build_venue_materials.py"])
def test_no_round3_overclaiming_phrases(name):
    content = text(name)
    for pattern in FORBIDDEN:
        assert not re.search(pattern, content, re.IGNORECASE), (name, pattern)

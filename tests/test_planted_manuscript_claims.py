"""The planted-control numbers in the manuscript, workshop paper, supplement and docs must be the saved ones.

Numbers in prose come from ``paper/generated/planted_macros.tex``, which ``tools/build_paper_artifacts.py`` writes from
``paper/planted/summary.json``. These tests recompute the headline counts independently from ``per_seed.csv``, check that
the generated inserts are exactly what the generator writes, and keep the framing honest: the control is synthetic, the six
unmet criteria and the interrupted first launch are stated, and the CI wording cites only the observed hosted runs.
"""

import csv
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLANTED = ROOT / "paper/planted"
SUMMARY = json.loads((PLANTED / "summary.json").read_text(encoding="utf-8"))
MACROS = dict(re.findall(r"\\providecommand\{\\(pc\w+)\}\{(.*)\}", (ROOT / "paper/generated/planted_macros.tex").read_text(encoding="utf-8")))
ROWS = list(csv.DictReader((PLANTED / "per_seed.csv").open(encoding="utf-8")))
NOT_MET = ["C1", "C2", "C4", "C5", "C9", "C12"]


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def rows(condition: str) -> list[dict[str, str]]:
    return [r for r in ROWS if r["condition"] == condition]


def detected(row: dict[str, str]) -> bool:
    return float(row["selected_best_rank"]) == 1 and float(row["selected_adjusted_p"]) <= 0.05 and float(row["contrast_all_p_holm"]) <= 0.05


def test_generated_inserts_are_exactly_what_the_generator_writes():
    sys.path.insert(0, str(ROOT))
    from tools import build_paper_artifacts as b

    posthoc = {}
    for line in text("paper/planted/receipts/posthoc_training_success.txt").splitlines():
        found = re.match(r"(\w+): learned (\d+)/(\d+); detected among learned (\d+)/(\d+)", line)
        if found:
            posthoc[found.group(1)] = f"{found.group(4)}/{found.group(5)}"
    assert text("paper/generated/planted_macros.tex") == b.planted_macros(SUMMARY, posthoc)
    for name, body in b.planted_tables(SUMMARY).items():
        assert text(f"paper/generated/{name}.tex") == body + "\n", name


def test_headline_counts_are_recomputed_from_the_per_seed_file():
    assert sum(detected(r) for r in rows("planted")) == int(MACROS["pcDetPlantedK"]) == 17
    assert sum(detected(r) for r in rows("planted_rep")) == int(MACROS["pcDetRepK"]) == 15
    assert sum(detected(r) for r in rows("distributed")) == int(MACROS["pcDistDetK"]) == 0
    assert sum(int(r["any_flagged"]) for r in rows("null_decoy")) == int(MACROS["pcDecoyAnyK"]) == 11
    assert sum(int(r["any_flagged"]) for r in rows("null_noise")) == int(MACROS["pcNoiseAnyK"]) == 19
    assert int(MACROS["pcSeeds"]) == len(rows("planted")) == 20
    learned = lambda cond: [r for r in rows(cond) if float(r["val_accuracy"]) >= 0.80]  # noqa: E731
    assert (sum(detected(r) for r in learned("planted")), len(learned("planted"))) == (16, 16) and MACROS["pcLearnedPlanted"] == "16/16"
    assert (sum(detected(r) for r in learned("planted_rep")), len(learned("planted_rep"))) == (13, 14) and MACROS["pcLearnedRep"] == "13/14"


def test_the_criteria_outcome_is_ten_of_sixteen_with_the_six_named_failures():
    criteria = SUMMARY["criteria"]
    assert [c["id"] for c in criteria if not c["met"]] == NOT_MET
    assert (MACROS["pcCritMet"], MACROS["pcCritTotal"]) == ("10", "16")
    assert MACROS["pcCritMissed"] == "C1, C2, C4, C5, C9 and C12"
    # the null models are not silent under the literal criterion, but the flagged effects are tiny
    assert SUMMARY["derived"]["null_decoy_material_flag"]["successes"] == 1 and SUMMARY["derived"]["null_noise_material_flag"]["successes"] == 0
    assert float(MACROS["pcDecoyMaxEffect"]) < 0.02 and float(MACROS["pcNoiseMaxEffect"]) < 0.001 < float(MACROS["pcPlantedMedianEffect"])
    cal = SUMMARY["calibration"]
    assert (round(cal["pooled/tight"]["case_t_per_head"]["rate"], 3), round(cal["pooled/tight"]["cluster_t_per_head"]["rate"], 4)) == (0.241, 0.0687)
    assert (round(cal["anchor_gaussian"]["case_t_per_head"]["rate"], 4), round(cal["anchor_gaussian"]["cluster_t_per_head"]["rate"], 3)) == (0.2125, 0.052)


SOURCES = ("paper/main.tex", "paper/workshop.tex", "paper/supplement.tex")


@pytest.mark.parametrize("name", SOURCES)
def test_planted_macros_used_in_prose_are_defined(name):
    content = text(name)
    assert r"\input{generated/planted_macros}" in content
    used = set(re.findall(r"\\(pc[A-Z]\w+)", content))
    assert not used - set(MACROS), sorted(used - set(MACROS))


@pytest.mark.parametrize("name", ("paper/main.tex", "paper/workshop.tex"))
def test_the_control_is_framed_as_synthetic_and_its_failures_are_in_the_paper(name):
    content = text(name)
    for phrase in ("toy", "DNABERT-2", "any-head", "interrupted"):
        assert phrase in content, (name, phrase)
    assert r"\pcCritMissed" in content or "C1, C2, C4, C5, C9 and C12" in content, name
    # the honest limits of the planted control are stated next to its positive result
    assert "says nothing about DNABERT-2" in content or "nothing about DNABERT-2" in content
    abstract = content.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]
    assert r"\pcDetPlantedK" in abstract and r"\pcDecoyAnyK" in abstract and "toy" in abstract
    assert "No independent replication" in abstract or "no replication" in abstract


def test_main_text_keeps_the_negative_results_next_to_the_positive_framing():
    main = text("paper/main.tex")
    for phrase in ("What this paper does and does not show", "not head-unique", "gross context", "residual features", "Negative results as findings about evaluation practice",
                   r"\rIIIHeadsSelectedAdjP", "attempt1_interrupted", "The audit does not stay silent on null models"):
        assert phrase in main, phrase
    # nothing pushed to an appendix: the head, native and NT results are in the numbered main sections
    results = main.split(r"\section{Results}", 1)[1].split(r"\section{Discussion}", 1)[0]
    for phrase in (r"\paragraph{The selected head is not head-unique.}", r"\paragraph{The native endpoint responds to gross context ablation; motif-scale sensitivity was not shown.}", r"\paragraph{Second tokenizer and checkpoint.}"):
        assert phrase in results, phrase


@pytest.mark.parametrize("name", ("paper/workshop.tex", "docs/final_pass.md"))
def test_no_forbidden_wording_in_the_new_files(name):
    content = text(name)
    for pattern in (r"pre-?specified", r"pre-frozen", r"\bcontradict", r"\bproves? contract", r"independent checker", r"statistically significant"):
        assert not re.search(pattern, content, re.IGNORECASE), (name, pattern)


HOSTED_CPU, HOSTED_STRICT = "51615426932", "51615426754"  # hosted runs at 6b75d41; earlier runs stay in the known set below


@pytest.mark.parametrize("name", ("paper/main.tex", "paper/workshop.tex", "paper/supplement.tex", "README.md", "docs/final_pass.md"))
def test_hosted_ci_wording_cites_only_the_observed_runs(name):
    content = text(name)
    assert HOSTED_CPU in content and HOSTED_STRICT in content and "6b75d41" in content, name
    # no run id is cited for a commit that was not pushed when this text was written: every long run id is a known one
    known = {"51615426932", "51615426754", "51344378331", "51344378375", "51150084577", "51150084365", "51235179047", "51235179087", "51240710558", "51240710607",
             "51319958271", "51341991655", "51341991598", "51007500786", "50828121507", "51339083364"}
    unknown = set(re.findall(r"\b[45]\d{10}\b", content)) - known
    assert not unknown, (name, sorted(unknown))


def test_reproduction_runner_and_workflow_are_wired_to_the_planted_control():
    sys.path.insert(0, str(ROOT))
    from tools import reproduce_cpu

    for module in ("src/planted_control.py", "tools/run_planted_control.py", "tools/check_blind.py", "tools/build_blind.py"):
        assert module in reproduce_cpu.NEW_MODULES
        assert (ROOT / module).is_file()
    commands = [c[1:] for _, c in reproduce_cpu.STEPS]
    assert ["tools/run_planted_control.py", "check"] in commands
    assert ["tools/check_blind.py"] in commands
    workflow = text(".github/workflows/cpu.yml")
    assert "python tools/run_planted_control.py check" in workflow and "tests/test_planted_control.py" in workflow
    assert "python tools/check_blind.py" in workflow

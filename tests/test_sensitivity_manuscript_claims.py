"""Typed manuscript, README and docs values must equal the saved sensitivity report."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = json.loads((ROOT / "paper/sensitivity/sensitivity.json").read_text(encoding="utf-8"))
PRIMARY_SEED = json.loads((ROOT / "results/mapped_variant/protocol.json").read_text(encoding="utf-8"))["seed"]


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def six(value: float) -> str:
    return f"{abs(value):.6f}"


def four(value: float) -> str:
    return f"{abs(value):.4f}"


def test_main_text_values_match_saved_report():
    main = text("paper/main.tex")
    estimators = REPORT["robustness"]["estimators"]
    for entry in estimators.values():
        for key in ("estimate", "bootstrap_ci_low", "bootstrap_ci_high"):
            assert six(entry[key]) in main, key
    equal = estimators["equal_cluster_mean"]
    assert six(equal["leave_one_cluster_out_min"]) in main
    assert six(equal["leave_one_cluster_out_max"]) in main
    erase = {key: value["minimum_clusters_to_erase_sign"] for key, value in estimators.items()}
    assert (erase["equal_cluster_mean"], erase["median_cluster_mean"]) == (29, 39)
    assert "at least 29 of 60 clusters" in main and "(39 for the median)" in main
    assert "fewer than 29" in main
    assert {value["exceedances"] for value in REPORT["sign_flip"]["estimators"].values()} == {0}
    assert "zero exceedances in 10,000 flips" in main
    bounds = REPORT["selection_bounds"]
    eligible, screen = bounds["correspondence_eligible"], bounds["full_screen"]
    assert (eligible["observed"], eligible["total"], screen["observed"], screen["total"]) == (61, 433, 61, 12288)
    assert (eligible["undefined_endpoint_scenarios"], screen["total"]) == (372, 12288)
    for label, entry in (("eligible", eligible), ("screen", screen)):
        interval = f"[-{four(entry['lower'])},{four(entry['upper'])}]"
        assert interval in main.replace(", ", ","), label
    assert four(eligible["coverage"]) == "0.1409" and "0.1409" in main
    assert four(screen["coverage"]) == "0.0050" and "0.0050" in main
    assert four(eligible["tipping_missing_mean"]) == "0.0026" and "0.0026" in main
    assert f"{screen['tipping_missing_mean']:.6f}" == "0.000079" and "0.000079" in main
    assert eligible["tipping_feasible"] and screen["tipping_feasible"]
    assert "372" in main and "433" in main and "12,288" in main


def test_seeds_and_scope_are_stated_with_each_other():
    assert (REPORT["seed"], REPORT["repetitions"], PRIMARY_SEED) == (20261221, 10000, 1731)
    for name in ("paper/main.tex", "paper/supplement.tex", "README.md", "docs/sensitivity_evidence.md"):
        content = text(name)
        assert "20261221" in content, name
        assert "1731" in content, name
    for name in ("paper/main.tex", "paper/supplement.tex", "README.md", "docs/sensitivity_evidence.md"):
        assert "stopping decision" in text(name) or "head search remains stopped" in text(name), name


def test_readme_and_evidence_page_values_match_saved_report():
    estimators = REPORT["robustness"]["estimators"]
    for name in ("README.md", "docs/sensitivity_evidence.md"):
        content = text(name)
        for entry in estimators.values():
            for key in ("estimate", "bootstrap_ci_low", "bootstrap_ci_high"):
                assert six(entry[key]) in content, (name, key)
        digits = six if name.startswith("docs/") else four
        for bound in REPORT["selection_bounds"].values():
            assert digits(bound["lower"]) in content, name
            assert digits(bound["upper"]) in content, name


def test_venue_generator_abstract_bounds_match_saved_report():
    """The bounds are no longer in the abstracts (red-team: abstract density); they must be
    correct in the body table, and no stale or different bound may remain in the abstracts."""
    generator = text("tools/build_venue_materials.py")
    lower = REPORT["selection_bounds"]["correspondence_eligible"]["lower"]
    upper = REPORT["selection_bounds"]["correspondence_eligible"]["upper"]
    wanted = f"[-{four(lower)},{four(upper)}]"
    main = text("paper/main.tex")
    assert wanted in main.replace(" ", "")
    abstract = main.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]
    assert wanted not in abstract.replace(" ", "") and wanted not in generator.replace(" ", "")
    assert "20261221" in abstract

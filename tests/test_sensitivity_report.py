import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import build_sensitivity as bs

TOP_LEVEL_FILES = [p.name for p in bs.SOURCE_DIR.iterdir() if p.is_file()]


def copy_source(destination: Path) -> Path:
    destination.mkdir()
    for name in TOP_LEVEL_FILES:
        shutil.copy2(bs.SOURCE_DIR / name, destination / name)
    return destination


def retag(source: Path, name: str) -> None:
    """Keep execution.json self-consistent after deliberately editing one artifact."""
    path = source / "execution.json"
    execution = json.loads(path.read_text(encoding="utf-8"))
    execution["artifacts"][name] = hashlib.sha256((source / name).read_bytes()).hexdigest()
    path.write_text(json.dumps(execution, indent=2), encoding="utf-8")


def snapshot(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


def refreshed_copy(first: Path, destination: Path, *, report=None, lineage=None, tex=None, pdf=None) -> Path:
    """Copy built outputs, tamper with them, then refresh every lineage hash so only content checks can object."""
    shutil.copytree(first, destination)
    if tex is not None:
        (destination / "sensitivity.tex").write_bytes(tex((destination / "sensitivity.tex").read_bytes()))
    if pdf is not None:
        (destination / "sensitivity.pdf").write_bytes(pdf((destination / "sensitivity.pdf").read_bytes()))
    stored = json.loads((destination / "sensitivity.json").read_text(encoding="utf-8"))
    if report is not None:
        report(stored)
    (destination / "sensitivity.json").write_bytes(bs.dump_json(stored))
    refreshed = bs.build_lineage(stored, destination)
    refreshed["seed"], refreshed["repetitions"] = bs.SEED, bs.REPETITIONS
    refreshed["commands"], refreshed["scope"] = list(bs.COMMANDS), bs.SCOPE
    if lineage is not None:
        lineage(refreshed)
    (destination / "lineage.json").write_bytes(bs.dump_json(refreshed))
    return destination


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    first = tmp_path_factory.mktemp("first")
    second = tmp_path_factory.mktemp("second")
    report = bs.write_outputs(first)
    bs.write_outputs(second)
    return report, first, second


def test_regeneration_is_byte_deterministic_including_figure(built):
    _, first, second = built
    assert snapshot(first) == snapshot(second)
    assert sorted(snapshot(first)) == ["lineage.json", "sensitivity.json", "sensitivity.pdf", "sensitivity.tex"]


def test_fresh_outputs_pass_read_only_check_and_do_not_write(built):
    _, first, _ = built
    before = snapshot(first)
    assert bs.check(first) == []
    assert snapshot(first) == before


def test_committed_outputs_match_fresh_numbers(built):
    report, _, _ = built
    stored = json.loads((bs.OUTPUT_DIR / "sensitivity.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    bs.numbers_match(stored, report, "report", problems)
    assert problems == []
    assert (bs.OUTPUT_DIR / "sensitivity.tex").read_bytes() == bs.render_tex(stored).encode("utf-8")


def test_report_records_commands_seed_hashes_and_exploratory_scope(built):
    report, first, _ = built
    assert report["seed"] == bs.SEED == 20261221 and report["repetitions"] == bs.REPETITIONS == 10000
    assert report["commands"] == [
        "python tools/build_sensitivity.py",
        "python tools/build_sensitivity.py --check",
        "python tools/build_sensitivity.py --check --strict",
    ]
    assert report["scope"] == bs.SCOPE
    assert "no gate or stopping-decision change" in report["status"]
    assert "cannot establish transport" in report["scope"]
    hashes = report["source"]["input_sha256"]
    assert set(hashes) == {f"results/mapped_variant/{name}" for name in bs.INPUT_FILES}
    lineage = json.loads((first / "lineage.json").read_text(encoding="utf-8"))
    assert set(lineage) == {"commands", "generators", "inputs", "outputs", "repetitions", "scope", "seed"}
    assert lineage["inputs"] == hashes
    assert set(lineage["generators"]) == set(bs.GENERATORS)
    tex = (first / "sensitivity.tex").read_text(encoding="utf-8")
    for phrase in ("exploratory", "hypothetical", "stopping decision unchanged", "not corrected p-values"):
        assert phrase in tex


def test_archived_identity_and_arithmetic_are_connected(built):
    report, _, _ = built
    verification = report["verification"]
    assert verification["execution_digests_checked"] == 11
    assert verification["cases"] == verification["matched_controls"] == 61
    assert verification["clusters"] == 60
    summary = json.loads((bs.SOURCE_DIR / "summary.json").read_text(encoding="utf-8"))
    assert report["archived_primary"]["mean"] == summary["primary"]["mean"]
    equal = report["robustness"]["estimators"]["equal_cluster_mean"]["estimate"]
    assert equal == pytest.approx(summary["primary"]["mean"], abs=1e-12)
    # The case-weighted estimand bounded below is distinct from the archived equal-cluster primary.
    assert report["case_weighted"]["mean"] != report["archived_primary"]["mean"]
    assert report["case_weighted"]["minus_archived_primary"] == pytest.approx(
        report["case_weighted"]["mean"] - report["archived_primary"]["mean"], abs=1e-15
    )


def test_both_denominators_are_hypothetical_and_bounds_are_sharp(built):
    report, _, _ = built
    bounds = report["selection_bounds"]
    assert bounds["correspondence_eligible"]["total"] == 433
    assert bounds["full_screen"]["total"] == 12288
    for item in bounds.values():
        assert item["hypothetical_extension"] is True
        assert item["observed"] == 61 and item["missing"] == item["total"] - 61
        assert item["undefined_endpoint_scenarios"] == item["missing"]
        assert "undefined outside" in item["hypothetical_extension_label"]
        p = item["coverage"]
        m = item["observed_mean"]
        assert item["lower"] == pytest.approx(p * m - (1 - p) * report["js_limit_nats"], abs=1e-12)
        assert item["upper"] == pytest.approx(p * m + (1 - p) * report["js_limit_nats"], abs=1e-12)
        assert item["tipping_missing_mean"] == pytest.approx(-m * item["observed"] / item["missing"], abs=1e-15)
    assert report["verification"]["ineligible_reasons"]["no matched sham"] == 433 - 61


def test_check_rejects_tampered_outputs(built, tmp_path):
    _, first, _ = built
    for name, edit in (
        ("sensitivity.json", lambda b: b.replace(b'"seed": 20261221', b'"seed": 20261222')),
        ("sensitivity.tex", lambda b: b + b"%\n"),
        ("sensitivity.pdf", lambda b: b[:-1] + b"X"),
        ("lineage.json", lambda b: b.replace(b'"repetitions": 10000', b'"repetitions": 9999')),
    ):
        copy = tmp_path / name
        shutil.copytree(first, copy)
        target = copy / name
        changed = edit(target.read_bytes())
        assert changed != target.read_bytes()
        target.write_bytes(changed)
        assert bs.check(copy), name


def test_refreshed_helper_alone_leaves_a_passing_check(built, tmp_path):
    _, first, _ = built
    assert bs.check(refreshed_copy(first, tmp_path / "plain")) == []


@pytest.mark.parametrize(
    ("label", "report", "lineage", "expected"),
    [
        ("report seed", lambda r: r.update(seed=1729), None, "report seed"),
        ("lineage seed", None, lambda x: x.update(seed=1729), "lineage seed"),
        ("report repetitions", lambda r: r.update(repetitions=9999), None, "report repetitions"),
        ("lineage repetitions", None, lambda x: x.update(repetitions=9999), "lineage repetitions"),
        ("seed as float", None, lambda x: x.update(seed=float(bs.SEED)), "lineage seed"),
        ("seed as bool-like", lambda r: r.update(seed=True), lambda x: x.update(seed=True), "seed True"),
        ("report commands", lambda r: r.update(commands=["python tools/build_sensitivity.py"]), None, "report commands"),
        ("lineage commands", None, lambda x: x["commands"].append("python tools/build_sensitivity.py --force"), "lineage commands"),
        ("report scope", lambda r: r.update(scope=bs.SCOPE + " Confirmatory."), None, "report scope"),
        ("lineage scope", None, lambda x: x.update(scope="Confirmatory replication."), "lineage scope"),
        ("lineage extra key", None, lambda x: x.update(note="extra"), "lineage keys"),
        ("lineage input removed", None, lambda x: x["inputs"].pop("results/mapped_variant/case_scores.csv"), "lineage inputs"),
        ("lineage generator removed", None, lambda x: x["generators"].pop("src/selection_bounds.py"), "lineage generators"),
    ],
)
def test_check_enforces_published_constants_when_hashes_and_both_files_agree(built, tmp_path, label, report, lineage, expected):
    _, first, _ = built
    tampered = refreshed_copy(first, tmp_path / "constants", report=report, lineage=lineage)
    problems = bs.check(tampered)
    assert problems and any(expected in p for p in problems), (label, problems)


def test_seed_and_draws_tampered_consistently_in_report_and_lineage_are_rejected(built, tmp_path):
    _, first, _ = built
    tampered = refreshed_copy(
        first, tmp_path / "both",
        report=lambda r: r.update(seed=7, repetitions=500),
        lineage=lambda x: x.update(seed=7, repetitions=500),
    )
    problems = bs.check(tampered)
    assert sum("seed 7" in p for p in problems) == 2 and sum("repetitions 500" in p for p in problems) == 2


def test_tex_and_numbers_tampered_with_refreshed_hashes_are_rejected(built, tmp_path):
    _, first, _ = built
    tex = refreshed_copy(first, tmp_path / "tex", tex=lambda b: b.replace(b"exploratory", b"confirmatory", 1))
    assert any("sensitivity.tex differs" in p for p in bs.check(tex))
    pdf = refreshed_copy(first, tmp_path / "junk", pdf=lambda b: b"not a pdf")
    assert any("not a complete PDF" in p for p in bs.check(pdf))
    truncated = refreshed_copy(first, tmp_path / "trunc", pdf=lambda b: b[:200])
    assert any("not a complete PDF" in p for p in bs.check(truncated))

    def flip_count(report):
        report["sign_flip"]["estimators"]["case_mean"]["exceedances"] += 1

    assert any("exceedances" in p for p in bs.check(refreshed_copy(first, tmp_path / "count", report=flip_count)))


def test_default_check_is_hash_only_for_pdf_content_but_strict_regeneration_catches_it(built, tmp_path):
    _, first, _ = built

    def swap_figure_content(data: bytes) -> bytes:
        # Still a complete PDF whose lineage hash is refreshed, but not the drawing the report produces.
        return data[: data.rindex(b"%%EOF")] + b"%junk\n%%EOF\n"

    swapped = refreshed_copy(first, tmp_path / "figure", pdf=swap_figure_content)
    assert (swapped / "sensitivity.pdf").read_bytes() != (first / "sensitivity.pdf").read_bytes()
    assert bs.check(swapped) == []  # documented limitation: header, trailer and recorded hash only
    problems = bs.check(swapped, strict=True)
    assert any("strict: sensitivity.pdf differs" in p for p in problems)


def test_strict_check_passes_on_fresh_outputs_and_does_not_write(built):
    _, first, _ = built
    before = snapshot(first)
    assert bs.check(first, strict=True) == []
    assert snapshot(first) == before


def test_strict_cli_requires_check_and_runs_with_check(built, capsys):
    _, first, _ = built
    with pytest.raises(SystemExit) as raised:
        bs.main(["--strict", "--output-dir", str(first)])
    assert raised.value.code == 2
    assert "--strict requires --check" in capsys.readouterr().err
    assert bs.main(["--check", "--strict", "--output-dir", str(first)]) == 0
    assert "strict: byte-identical regeneration" in capsys.readouterr().out


def test_sign_flip_counts_floor_and_symmetry_caveat_are_reported_and_printed(built, capsys):
    report, first, _ = built
    flips = report["sign_flip"]
    draws = report["repetitions"]
    assert flips["draws"] == draws and flips["monte_carlo_floor"] == pytest.approx(1 / (draws + 1), rel=1e-15)
    assert "symmetric" in flips["symmetry_caveat"] and "cannot establish" in flips["symmetry_caveat"]
    for key, item in flips["estimators"].items():
        p = report["robustness"]["estimators"][key]["sign_flip_p"]
        assert item["add_one_p"] == p
        assert (1 + item["exceedances"]) / (draws + 1) == pytest.approx(p, rel=1e-12)
        assert 0 <= item["exceedances"] <= draws
        assert p >= flips["monte_carlo_floor"] - 1e-15
        assert item["at_monte_carlo_floor"] == (item["exceedances"] == 0)
    lines = "\n".join(bs.format_sign_flip_lines(report))
    assert "Monte Carlo floor" in lines and f"{1 / (draws + 1):.6f}" in lines and "caveat" in lines
    assert all(f"k={item['exceedances']} of {draws}" in lines for item in flips["estimators"].values())
    assert bs.main(["--check", "--output-dir", str(first)]) == 0
    printed = capsys.readouterr().out
    assert "sign-flip exceedances" in printed and "sign-symmetric" in printed
    tex = (first / "sensitivity.tex").read_text(encoding="utf-8")
    assert "Monte Carlo floor" in tex and "not $p=0$" in tex and "sign-symmetric" in tex


def test_sign_flip_summary_rejects_non_add_one_values_and_recovers_counts():
    robustness = {
        "repetitions": 99,
        "estimators": {k: {"sign_flip_p": (1 + n) / 100} for k, n in zip(bs.ESTIMATOR_LABELS, (0, 4, 99), strict=True)},
    }
    summary = bs.sign_flip_summary(robustness)
    assert [v["exceedances"] for v in summary["estimators"].values()] == [0, 4, 99]
    assert summary["monte_carlo_floor"] == 0.01
    robustness["estimators"]["case_mean"]["sign_flip_p"] = 0.0
    with pytest.raises(bs.SensitivityError, match="add-one"):
        bs.sign_flip_summary(robustness)


def test_check_numeric_tolerance_boundary_is_one_part_in_a_billion(built, tmp_path):
    _, first, _ = built
    assert (bs.CHECK_RELATIVE_TOLERANCE, bs.CHECK_ABSOLUTE_TOLERANCE) == (1e-9, 1e-12)

    def scale(factor):
        def apply(report):
            report["robustness"]["estimators"]["case_mean"]["bootstrap_ci_low"] *= factor
        return apply

    assert bs.check(refreshed_copy(first, tmp_path / "inside", report=scale(1 + 1e-10))) == []
    assert bs.check(refreshed_copy(first, tmp_path / "outside", report=scale(1 + 1e-8)))


def test_check_rejects_numeric_drift_even_when_hashes_are_refreshed(built, tmp_path):
    _, first, _ = built
    copy = tmp_path / "drift"
    shutil.copytree(first, copy)
    stored = json.loads((copy / "sensitivity.json").read_text(encoding="utf-8"))
    stored["robustness"]["estimators"]["case_mean"]["bootstrap_ci_low"] += 1e-6
    (copy / "sensitivity.json").write_bytes(bs.dump_json(stored))
    lineage = bs.build_lineage(stored, copy)
    (copy / "lineage.json").write_bytes(bs.dump_json(lineage))
    problems = bs.check(copy)
    assert any("bootstrap_ci_low" in p for p in problems)


def test_check_tolerates_harmless_floating_point_noise(built, tmp_path):
    _, first, _ = built
    copy = tmp_path / "noise"
    shutil.copytree(first, copy)
    stored = json.loads((copy / "sensitivity.json").read_text(encoding="utf-8"))
    stored["robustness"]["estimators"]["case_mean"]["bootstrap_ci_low"] *= 1 + 1e-12
    (copy / "sensitivity.json").write_bytes(bs.dump_json(stored))
    (copy / "lineage.json").write_bytes(bs.dump_json(bs.build_lineage(stored, copy)))
    assert bs.check(copy) == []


def test_changed_input_is_rejected_by_execution_digest(tmp_path):
    source = copy_source(tmp_path / "source")
    path = source / "case_scores.csv"
    path.write_bytes(path.read_bytes().replace(b"-0.0667792", b"-0.0667793", 1))
    with pytest.raises(bs.SensitivityError, match="digest mismatch for case_scores.csv"):
        bs.load_source(source)


def test_consistent_but_wrong_case_identity_or_arithmetic_is_rejected(tmp_path):
    identity = copy_source(tmp_path / "identity")
    path = identity / "case_scores.csv"
    path.write_bytes(path.read_bytes().replace(b"chr4:132227817:C>G", b"chr4:132227817:C>T", 1))
    retag(identity, "case_scores.csv")
    with pytest.raises(bs.SensitivityError, match="case IDs differ"):
        bs.load_source(identity)

    arithmetic = copy_source(tmp_path / "arithmetic")
    path = arithmetic / "case_scores.csv"
    path.write_bytes(path.read_bytes().replace(b",-0.06677920154458739,", b",-0.06677820154458739,", 1))
    retag(arithmetic, "case_scores.csv")
    with pytest.raises(bs.SensitivityError, match="contrast arithmetic fails"):
        bs.load_source(arithmetic)


def test_eligibility_flag_inconsistency_is_rejected(tmp_path):
    source = copy_source(tmp_path / "eligibility")
    path = source / "eligibility.csv"
    text = path.read_text(encoding="utf-8")
    first_ineligible = text.index("absent reference motif")
    row_start = text.rfind("\n", 0, first_ineligible) + 1
    row = text[row_start : text.index("\n", first_ineligible)]
    path.write_text(text.replace(row, row.replace(",False,False,False,", ",True,True,True,", 1), 1), encoding="utf-8")
    retag(source, "eligibility.csv")
    with pytest.raises(bs.SensitivityError, match="count"):
        bs.load_source(source)


def test_cli_help_and_missing_output_check(capsys, tmp_path):
    with pytest.raises(SystemExit) as raised:
        bs.main(["--help"])
    assert raised.value.code == 0
    assert "--check" in capsys.readouterr().out
    assert bs.main(["--check", "--output-dir", str(tmp_path / "absent")]) == 1
    assert "FAILED" in capsys.readouterr().err

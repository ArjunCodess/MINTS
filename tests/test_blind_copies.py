"""The double-blind copies must contain nothing that identifies the author, the project or the AI tools.

``tools/check_blind.py`` does the scanning; these tests run it on the committed blinded sources and PDFs and show that it
catches planted leaks (so a passing result is not a vacuous one).
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_blind  # noqa: E402
import check_blind  # noqa: E402

BLIND = ROOT / "paper/blind"


def test_the_committed_blinded_copies_pass_the_leak_check(capsys):
    strict = shutil.which("pdftotext") is not None
    assert check_blind.main.__module__ == "check_blind"
    sys.argv = ["check_blind.py"] + (["--strict"] if strict else [])
    assert check_blind.main() == 0, capsys.readouterr().out


def test_every_source_has_a_blinded_copy_that_is_current_and_marker_free():
    for name, source in build_blind.SOURCES.items():
        blinded = (BLIND / f"{name}.tex").read_text(encoding="utf-8")
        original = (ROOT / "paper" / source).read_text(encoding="utf-8")
        assert blinded == build_blind.blind_text(original), name
        assert "% public:" not in blinded and "%BLIND%" not in blinded
        assert original.count("% public:begin") == original.count("% public:end") > 0
        assert (BLIND / f"{name}.pdf").is_file()


def test_blinded_copies_use_the_neutral_ai_statement_and_anonymous_pointers():
    for name in build_blind.SOURCES:
        blinded = (BLIND / f"{name}.tex").read_text(encoding="utf-8")
        assert "Anonymous authors" in blinded
        assert "AI-assisted tooling was used" in blinded
        assert "pdfauthor={}" in blinded
    extended = (BLIND / "extended_blind.tex").read_text(encoding="utf-8")
    assert "anonymous repository" in extended
    # the unblinded sources keep the full, accurate statement
    main = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    assert "Claude" in main and "GPT-6.3 Astra" in main and "AI agents" in main


@pytest.mark.skipif(shutil.which("pdfinfo") is None, reason="pdfinfo (Poppler) is not installed")
@pytest.mark.parametrize("name", sorted(build_blind.SOURCES))
def test_blinded_pdf_metadata_is_empty_of_names(name):
    info = subprocess.run(["pdfinfo", str(BLIND / f"{name}.pdf")], capture_output=True, text=True, check=True).stdout
    assert re.search(r"^Author:[ \t]*$", info, re.M), info
    assert re.search(r"^Creator:[ \t]*$", info, re.M), info


@pytest.mark.parametrize(
    "leak",
    ["Arjun Vijay Prakash", "Prakash", "arjunv.prakash12345@gmail.com", "someone@example.org", "https://github.com/ArjunCodess/MINTS",
     "10.5281/zenodo.23267982", "Claude agents", "Anthropic", "Codex", "GPT-6.3 Astra", "MINTS", "Lucknow", "ORCID 0000", "City Montessori School"],
)
def test_the_scanner_catches_planted_leaks(leak):
    rules = check_blind.patterns()
    assert check_blind.scan("probe", f"harmless text {leak} more text", rules), leak


@pytest.mark.parametrize("fine", ["GPT-2 small", "locating and editing factual associations in GPT.", "the audit", "anonymous repository", "DNABERT-2"])
def test_the_scanner_does_not_flag_ordinary_text(fine):
    assert not check_blind.scan("probe", fine, check_blind.patterns()), fine


def test_a_stale_or_edited_blinded_source_is_reported(tmp_path, monkeypatch, capsys):
    shutil.copytree(BLIND, tmp_path / "blind")
    (tmp_path / "blind/workshop_blind.tex").write_text((BLIND / "workshop_blind.tex").read_text(encoding="utf-8") + "\n% Arjun\n", encoding="utf-8")
    monkeypatch.setattr(check_blind, "BLIND", tmp_path / "blind")
    monkeypatch.setattr(sys, "argv", ["check_blind.py"])
    assert check_blind.main() == 1
    out = capsys.readouterr().out
    assert "workshop_blind.tex" in out and "stale" in out

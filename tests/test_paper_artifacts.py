import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.artifact
def test_public_paper_artifacts_have_complete_lineage():
    lineage = json.loads((ROOT/'paper/figures/lineage.json').read_text())
    for category in ('inputs','generators','outputs'):
        for name, expected in lineage[category].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    assert lineage['scientific_revision'] == 'cc09923652f0b361f73a36f382c4358dcf8b8100'


@pytest.mark.artifact
def test_saved_correspondence_certificate_matches_every_saved_query():
    certificate = json.loads((ROOT/'results/correspondence_audit/query_certificate.json').read_text())
    cases = json.loads((ROOT/'results/mapped_variant/cases.json').read_text())
    assert certificate['query_count'] == sum(len(c['queries']) for c in cases) == 438
    assert len(cases) == certificate['cases'] == 61
    for case, checked in zip(cases,certificate['cases_checked'],strict=True):
        assert case['variant_id'] == checked['variant_id']
        assert case['queries'] == checked['queries']
        assert checked['candidate_accounting_complete']
        assert checked['token_counts'] == [len(ids) for ids in case['ids']]


@pytest.mark.artifact
def test_public_supplement_has_no_private_build_dependency():
    """A GitHub source download must contain every transitive TeX/image input."""
    seen = set()
    graphics = set()

    def visit(path):
        if path in seen:
            return
        seen.add(path)
        text = path.read_text()
        assert 'generated_v1/' not in text
        for name in re.findall(r'\\input\{([^}]+)\}', text):
            child = ROOT / 'paper' / (name + '.tex')
            assert child.is_file(), name
            visit(child)
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', text):
            graphic = (ROOT / 'paper' / name).resolve()
            assert graphic.is_file(), name
            graphics.add(graphic)

    visit(ROOT / 'paper/supplement.tex')
    assert ROOT / 'paper/generated/supp_diagnostics.tex' in seen
    lineage = json.loads((ROOT / 'paper/figures/lineage.json').read_text())
    assert 'paper/diagnostic_scope.tex' in lineage['inputs']
    sensitivity = json.loads((ROOT / 'paper/sensitivity/lineage.json').read_text())
    round2_dir = ROOT / 'paper/round2'
    round2 = json.loads((round2_dir / 'lineage.json').read_text())
    assert ROOT / 'paper/sensitivity/sensitivity.tex' in seen
    assert round2_dir / 'round2.tex' in seen
    assert round2_dir / 'round2.pdf' in graphics

    # lineage.json identifies the PDF by decoded content; its file hash is in run_metadata.json.
    recorded = round2['artifacts'] | json.loads((round2_dir / 'run_metadata.json').read_text())['pdf_sha256']
    round2_paths = {path for path in seen | graphics if path.is_relative_to(round2_dir)}
    for path in round2_paths:
        name = path.relative_to(round2_dir).as_posix()
        assert name in recorded, name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == recorded[name], name

    outputs = lineage['outputs'].keys() | sensitivity['outputs'].keys()
    for path in seen - round2_paths - {ROOT / 'paper/supplement.tex'}:
        name = path.relative_to(ROOT).as_posix()
        assert name in outputs, name


@pytest.mark.artifact
def test_sensitivity_lineage_is_separate_hashed_and_cross_platform_checked():
    """The sensitivity lineage is independent of the frozen paper lineage and is verified read-only."""
    lineage = json.loads((ROOT / 'paper/sensitivity/lineage.json').read_text())
    for category in ('inputs', 'generators', 'outputs'):
        assert lineage[category], category
        for name, expected in lineage[category].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    assert all(name.startswith('paper/sensitivity/') for name in lineage['outputs'])
    assert all(name.startswith('results/mapped_variant/') for name in lineage['inputs'])
    assert set(lineage['outputs']).isdisjoint(json.loads((ROOT / 'paper/figures/lineage.json').read_text())['outputs'])
    assert 'python tools/build_sensitivity.py --check' in lineage['commands']
    result = subprocess.run([sys.executable, 'tools/build_sensitivity.py', '--check'], check=False, cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

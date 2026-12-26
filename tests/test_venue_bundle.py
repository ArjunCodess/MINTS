import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cbm_bundle_contains_transitive_tex_and_graphics(tmp_path):
    checkout = tmp_path / "checkout"
    builder = "tools/build_venue_materials.py"
    figures = {
        "paper/figures/mapped_effect.pdf",
        "paper/round2/round2.pdf",
        "paper/figures/round3_auroc.pdf",
        "paper/figures/round3_heads.pdf",
        "paper/figures/round3_native.pdf",
        "paper/figures/round3_tokenizer.pdf",
        "paper/sensitivity/sensitivity.pdf",
        "results/hardened/figures/calibration.png",
        "results/hardened/figures/controlled_interventions.png",
        "results/mapped_variant/report/study.png",
        "results/native_followup/pilot_diagnostics.png",
        "results/native_followup/recovery_calibration.png",
        "results/review/ctcf_native_controls.png",
        "results/review/heldout_patching.png",
    }
    generated = {
        path.relative_to(ROOT).as_posix() for path in (ROOT / "paper/generated").glob("*.tex")
    }
    supplement_inputs = {
        "paper/supplement.tex",
        "paper/references.bib",
        "paper/round2/round2.tex",
        "paper/sensitivity/sensitivity.tex",
    }
    for name in figures | generated | supplement_inputs | {builder, "paper/main.tex", "paper/workshop.tex"}:
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)

    result = subprocess.run([sys.executable, builder], check=False, cwd=checkout, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    archive = checkout / "submission/cbm-fallback/cbm-source.zip"
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("source-manifest.json"))
        required = figures | supplement_inputs | {
            "paper/generated/geometry.tex",
            "paper/generated/supp_diagnostics.tex",
            "paper/generated/supp_hardened_results.tex",
            "paper/venues/cbm.tex",
            "paper/venues/cbm_highlights.tex",
            "paper/venues/references.bib",
        }
        assert required <= manifest.keys()
        assert {f"paper/figures/round3_{key}.pdf" for key in ("heads", "native", "tokenizer", "auroc")} <= manifest.keys()
        assert "paper/generated/round3_macros.tex" in manifest
        assert set(bundle.namelist()) == manifest.keys() | {"source-manifest.json"}
        for name, digest in manifest.items():
            assert hashlib.sha256(bundle.read(name)).hexdigest() == digest, name
        for name in ("paper/round2/round2.tex", "paper/round2/round2.pdf"):
            assert bundle.read(name) == (checkout / name).read_bytes(), name

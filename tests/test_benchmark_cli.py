import json
import math
import tomllib
from pathlib import Path
from typing import Any

import pytest

from src import benchmark_cli as cli

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "paper" / "round2" / "design.json"
STORED_SMOKE = ROOT / "paper" / "round2" / "benchmark_smoke.json"


def close(left: Any, right: Any) -> bool:
    """Compare nested JSON values with the bundle's cross-platform float tolerance."""
    if isinstance(left, float) or isinstance(right, float):
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(close(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(close(a, b) for a, b in zip(left, right))
    return bool(left == right)


def test_help_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "mints-benchmark" in out and "--profile" in out


def test_smoke_run_matches_stored_smoke_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "smoke.json"
    assert cli.main(["--out", str(out_file)]) == 0
    printed = capsys.readouterr().out
    assert "profile=smoke cells=40 methods=4 rows=160" in printed
    assert "normal_t_calibration=not_run" in printed

    result = json.loads(out_file.read_text(encoding="utf-8"))
    stored = json.loads(STORED_SMOKE.read_text(encoding="utf-8"))
    assert result["design_sha256"] == stored["design_sha256"]
    assert len(result["rows"]) == 160
    assert close(result["rows"], stored["rows"])
    assert close(result["layouts"], stored["layouts"])
    assert result["diagnostics"] == stored["diagnostics"]


def test_out_refuses_to_overwrite_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "result.json"
    target.write_text("keep", encoding="utf-8")
    assert cli.main(["--quiet", "--out", str(target)]) == 2
    assert "pass --force" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == "keep"
    assert cli.main(["--quiet", "--force", "--out", str(target)]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["profile"] == "smoke"


def test_missing_design_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--design", str(tmp_path / "absent.json")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("mints-benchmark: error:") and "--design" in err


def test_design_with_unknown_key_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(DESIGN.read_text(encoding="utf-8"))
    data["benchmark"]["surprise"] = 1
    bad = tmp_path / "design.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["--design", str(bad)]) == 2
    assert "unknown keys ['surprise']" in capsys.readouterr().err


def test_design_that_disagrees_with_the_protocol_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(DESIGN.read_text(encoding="utf-8"))
    data["benchmark"]["alpha"] = 0.1  # interval_level no longer equals 1 - alpha
    bad = tmp_path / "design.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["--design", str(bad)]) == 2
    assert "interval_level" in capsys.readouterr().err


def test_archive_layout_is_expanded_to_cluster_sizes() -> None:
    design, digest = cli.load_design(DESIGN, "smoke")
    sizes = cli.archive_cluster_sizes(design)
    assert sorted(sizes) == [1] * 59 + [2]
    assert len(digest) == 64


def test_console_script_points_at_main() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["scripts"]["mints-benchmark"] == "src.benchmark_cli:main"
    assert callable(cli.main)

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import reproduce_cpu


@pytest.mark.parametrize("option", ["--list", "--help"])
def test_inspection_does_not_create_scratch(
    option: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected_run(*args: object, **kwargs: object) -> None:
        pytest.fail("Inspecting the CLI must not launch a subprocess")

    monkeypatch.setattr(reproduce_cpu, "ROOT", tmp_path)
    monkeypatch.setattr(reproduce_cpu.subprocess, "run", unexpected_run)
    monkeypatch.setattr(sys, "argv", ["reproduce_cpu.py", option])

    if option == "--help":
        with pytest.raises(SystemExit) as exc:
            reproduce_cpu.main()
        assert exc.value.code == 0
        assert "--quality-only" in capsys.readouterr().out
    else:
        assert reproduce_cpu.main() == 0
        output = capsys.readouterr().out
        assert ".test-tmp/<run>/unit" in output
        assert ".test-tmp/<run>/artifact" in output

    assert not (tmp_path / ".test-tmp").exists()


def test_pytest_failure_stops_runner_and_preserves_unrelated_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / ".test-tmp"
    unrelated = scratch / "artifact" / "keep.txt"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("existing work", encoding="utf-8")
    started: list[list[str]] = []
    bases: list[Path] = []
    fail_unit = True

    def run(command: list[str], *, cwd: Path, **kwargs: object) -> subprocess.CompletedProcess[str]:
        started.append(command)
        if "--basetemp" in command:
            base = cwd / command[command.index("--basetemp") + 1]
            assert base.parent.parent == scratch
            assert base.parent.is_dir()
            bases.append(base)
            base.mkdir()
            (base / "pytest-output.txt").write_text("test output", encoding="utf-8")
            if fail_unit:
                raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, stdout="false\n")

    monkeypatch.setattr(reproduce_cpu, "ROOT", tmp_path)
    monkeypatch.setattr(reproduce_cpu.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["reproduce_cpu.py"])

    with pytest.raises(subprocess.CalledProcessError) as exc:
        reproduce_cpu.main()

    assert started[-1] == exc.value.cmd
    assert bases[0].name == "unit"
    assert list(scratch.iterdir()) == [unrelated.parent]
    assert unrelated.read_text(encoding="utf-8") == "existing work"

    fail_unit = False
    assert reproduce_cpu.main() == 0
    failed_unit_base, unit_base, artifact_base = bases
    assert unit_base != failed_unit_base
    assert unit_base.parent == artifact_base.parent
    assert (unit_base.name, artifact_base.name) == ("unit", "artifact")
    assert list(scratch.iterdir()) == [unrelated.parent]
    assert unrelated.read_text(encoding="utf-8") == "existing work"


ROUND2_CHECK = ["tools/build_round2.py", "check", "--bundle", "paper/round2"]
ROUND3_CHECK = ["tools/build_round3.py", "check"]


def _names() -> list[str]:
    return [name for name, _ in reproduce_cpu.STEPS]


def _args(name: str) -> list[str]:
    return [str(arg) for step, command in reproduce_cpu.STEPS if step == name for arg in command[1:]]


def test_round2_modules_are_in_quality_checks() -> None:
    required = {"src/round2_support.py", "src/round2_benchmark.py", "tools/build_round2.py"}
    assert required <= set(reproduce_cpu.NEW_MODULES)
    for tool in ("ruff", "mypy"):
        assert required <= set(_args(tool))
    for path in reproduce_cpu.NEW_MODULES:
        assert (reproduce_cpu.ROOT / path).is_file()


def test_mypy_uses_package_bases_and_disables_disk_cache() -> None:
    args = _args("mypy")
    assert "--explicit-package-bases" in args
    assert "--no-sqlite-cache" in args
    assert args[args.index("--cache-dir") + 1] == os.devnull


def test_round2_check_is_smoke_only_and_ordered() -> None:
    names = _names()
    assert _args("round 2 bundle check") == ROUND2_CHECK
    assert not {"--full", "--strict", "build"} & set(_args("round 2 bundle check"))
    check = names.index("round 2 bundle check")
    # Quality and frozen audits gate the check, which gates every pytest phase.
    assert max(names.index("ruff"), names.index("mypy"), names.index("audit mapped variant")) < check
    assert check < names.index("tests (not artifact)") < names.index("tests (artifact)")
    # Pre-existing steps are preserved, in their original relative order.
    for kept in ("pip check", "preflight", "compile", "audit variant study", "audit ADASTRA feasibility",
                 "query correspondence", "sensitivity report check", "paper artifacts"):
        assert kept in names
    assert names.index("sensitivity report check") < names.index("paper artifacts")
    assert len(names) == len(set(names))


def test_workflow_runs_the_shared_runner_on_both_platforms() -> None:
    text = (reproduce_cpu.ROOT / ".github/workflows/cpu.yml").read_text(encoding="utf-8")
    assert "ubuntu-latest" in text and "windows-latest" in text
    assert "fetch-depth: 0" in text
    assert "python tools/reproduce_cpu.py" in text
    assert "--full" not in text and "--strict" not in text


def test_quality_only_excludes_round2_check_and_pytest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        started.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="false\n")

    monkeypatch.setattr(reproduce_cpu, "ROOT", tmp_path)
    monkeypatch.setattr(reproduce_cpu.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["reproduce_cpu.py", "--quality-only"])
    assert reproduce_cpu.main() == 0
    assert [command[2] for command in started] == ["ruff", "mypy"]
    assert not (tmp_path / ".test-tmp").exists()


def test_round2_check_failure_stops_before_any_test_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        started.append(command)
        if command[1:3] == ["tools/build_round2.py", "check"]:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, stdout="false\n")

    monkeypatch.setattr(reproduce_cpu, "ROOT", tmp_path)
    monkeypatch.setattr(reproduce_cpu.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["reproduce_cpu.py"])
    with pytest.raises(subprocess.CalledProcessError):
        reproduce_cpu.main()
    assert started[-1][1:] == ROUND2_CHECK
    assert not any("--basetemp" in command for command in started)
    assert not (tmp_path / ".test-tmp").exists()


def test_round2_bundle_bytes_are_not_normalised() -> None:
    attrs = (reproduce_cpu.ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    rules = {line.split()[0]: line.split()[1:] for line in attrs if line.strip() and not line.startswith("#")}
    assert "-text" in rules["paper/round2/**"]
    assert "paper/round2/**" not in {rule for rule in rules if "eol=" in " ".join(rules[rule])}
    assert rules["paper/sensitivity/**"] == ["-text"]


def test_round3_module_is_in_quality_checks() -> None:
    assert "tools/build_round3.py" in reproduce_cpu.NEW_MODULES
    for tool in ("ruff", "mypy"):
        assert "tools/build_round3.py" in _args(tool)


def test_round3_check_is_default_route_and_ordered() -> None:
    names = _names()
    assert _args("round 3 bundle check") == ROUND3_CHECK
    # The strict regeneration is the Linux job's work, never the default CPU route.
    assert not {"--strict", "build", "--out"} & set(_args("round 3 bundle check"))
    check = names.index("round 3 bundle check")
    assert max(names.index("ruff"), names.index("mypy"), names.index("round 2 bundle check")) < check
    assert check < names.index("tests (not artifact)") < names.index("tests (artifact)")


def test_round3_check_failure_stops_before_any_test_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        started.append(command)
        if command[1:3] == ROUND3_CHECK:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, stdout="false\n")

    monkeypatch.setattr(reproduce_cpu, "ROOT", tmp_path)
    monkeypatch.setattr(reproduce_cpu.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["reproduce_cpu.py"])
    with pytest.raises(subprocess.CalledProcessError):
        reproduce_cpu.main()
    assert started[-1][1:] == ROUND3_CHECK
    assert any(command[1:] == ROUND2_CHECK for command in started)
    assert not any("--basetemp" in command for command in started)
    assert not (tmp_path / ".test-tmp").exists()


def test_round3_bundle_bytes_are_not_normalised() -> None:
    attrs = (reproduce_cpu.ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    rules = {line.split()[0]: line.split()[1:] for line in attrs if line.strip() and not line.startswith("#")}
    assert "-text" in rules["paper/round3/**"]

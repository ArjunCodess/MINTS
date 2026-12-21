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
